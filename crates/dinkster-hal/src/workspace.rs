//! `ManagedWorkspace`: a model's scratch memory on the device.
//!
//! A model says how many bytes its next piece of work needs and gets them at one address.
//! It keeps no headroom for the workspace and does not look at free memory: when the device
//! is short, the pool takes pages back from weights, and the request is refused only when
//! nothing more can give way. A workspace larger than the work in hand needs gives the
//! difference back while weights are waiting for device memory.
//!
//! Work that can be laid out in more than one way gives its layouts in the order it prefers
//! them, and `ManagedWorkspace::place` takes the first that the device has room for. A layout
//! may keep part of the scratch in page-locked host memory (`HostWorkspace`), for work that
//! brings to the device only the part it has in hand.

use super::*;

/// See `ManagedWorkspace::pick`.
const ROOMY_SHARE: usize = 4;

struct IdleWorkspace {
    slot: Mutex<Option<VmmAllocation>>,
}

impl VramReclaimer for IdleWorkspace {
    fn reclaim_idle_scratch(&self) -> usize {
        self.give_way()
    }

    fn reclaimable_idle_bytes(&self) -> usize {
        self.slot
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, VmmAllocation::mapped_bytes)
    }

    fn reclaim(&self, _bytes: usize, _idle: bool) -> usize {
        0
    }

    fn give_way(&self) -> usize {
        let Some(mut alloc) = self.slot.lock().unwrap().take() else {
            return 0;
        };
        let _ = alloc.backend().sync_all();
        alloc.unmap()
    }
}

pub struct ManagedWorkspace {
    mem: VmmAllocation,
    idle: Arc<IdleWorkspace>,
}

/// One way to lay out a piece of work's scratch: bytes on the device, and bytes in
/// page-locked host memory beside them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkspaceLayout {
    pub device_bytes: usize,
    pub host_bytes: usize,
}

/// The layout `ManagedWorkspace::place` took.
pub struct WorkspacePlacement {
    /// Its index among the layouts given.
    pub layout: usize,
    /// Whether the workspace's address changed, as `ManagedWorkspace::fit` returns it.
    pub moved: bool,
    /// The layout's host bytes, when it has any.
    pub host: Option<HostWorkspace>,
}

/// Scratch in page-locked host memory, for work that keeps on the device only the part it
/// has in hand and moves the rest by whole copies. It is admitted with the host pool as
/// memory running work must hold, counted there while it is held, and unlocked and returned
/// when dropped, after device work queued against it has finished.
pub struct HostWorkspace {
    backend: Arc<CudaBackend>,
    buf: Option<PinnedHostBuffer>,
    bytes: usize,
    counted: usize,
}

impl HostWorkspace {
    fn alloc(backend: &Arc<CudaBackend>, bytes: usize) -> Result<Self> {
        let pool = HostRamPool::global();
        let counted = PinnedHostBuffer::allocation_bytes(bytes);
        let admission = pool.admit_required(counted);
        let ram = query_host_ram_info();
        let over = ram
            .pinned_used_bytes
            .saturating_add(counted)
            .saturating_sub(ram.pinned_quota_bytes);
        if ram.pinned_quota_bytes > 0
            && over > 0
            && pool.reclaim_pinned_quota(over, usize::MAX) < over
        {
            bail!(
                "{} MiB of page-locked host workspace is over the quota ({} of {} MiB locked)",
                counted >> 20,
                ram.pinned_used_bytes >> 20,
                ram.pinned_quota_bytes >> 20
            );
        }
        let buf = Self::locked_pages(bytes)?;
        admission.note_allocated(counted);
        pool.note_alloc(counted);
        Ok(Self {
            backend: Arc::clone(backend),
            buf: Some(buf),
            bytes,
            counted,
        })
    }

    /// Page-locked memory for a workspace that work is waiting for: on ordinary pages,
    /// which take the same time to lock whatever huge pages the system has to hand.
    fn locked_pages(bytes: usize) -> Result<PinnedHostBuffer> {
        if PinnedHostBuffer::allocation_bytes(bytes) != bytes.max(64) {
            if let Ok(mut buf) = PinnedHostBuffer::alloc_huge_unpinned(bytes) {
                buf.use_ordinary_pages();
                buf.touch_on_every_core();
                if buf.register_cuda().is_ok() {
                    return Ok(buf);
                }
            }
        }
        PinnedHostBuffer::alloc(bytes)
    }

    fn buf(&self) -> &PinnedHostBuffer {
        self.buf.as_ref().expect("held until drop")
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Queues a copy of `len` bytes at `host_offset` to `device_offset` of `device` on the
    /// backend's compute stream.
    pub fn copy_to_device(
        &self,
        host_offset: usize,
        len: usize,
        device: &VmmAllocation,
        device_offset: usize,
    ) -> Result<()> {
        self.buf().copy_to_vmm(
            host_offset,
            len,
            device,
            device_offset,
            self.backend.compute_stream(),
        )
    }

    /// Queues a copy of `len` bytes at `device_offset` of `device` to `host_offset` on the
    /// backend's compute stream. The bytes are there once the stream has been waited for.
    pub fn copy_from_device(
        &mut self,
        host_offset: usize,
        len: usize,
        device: &VmmAllocation,
        device_offset: usize,
    ) -> Result<()> {
        let stream = self.backend.compute_stream();
        self.buf.as_mut().expect("held until drop").copy_from_vmm(
            host_offset,
            len,
            device,
            device_offset,
            stream,
        )
    }
}

impl Drop for HostWorkspace {
    fn drop(&mut self) {
        // A copy still queued would read or write memory that is about to be unlocked.
        let _ = self.backend.sync_all();
        self.buf = None;
        HostRamPool::global().note_free(self.counted);
    }
}

/// Declare after the weight leases and host buffers used by queued transfers.
/// An early return must drain the streams before those owners go away.
pub struct WorkspaceSubmission<'a> {
    pub workspace: &'a mut ManagedWorkspace,
    finished: bool,
}

impl WorkspaceSubmission<'_> {
    pub fn finish(mut self) -> Result<()> {
        self.workspace.mem.backend().sync_all()?;
        self.workspace.leave_idle();
        self.finished = true;
        Ok(())
    }
}

impl Drop for WorkspaceSubmission<'_> {
    fn drop(&mut self) {
        if !self.finished && self.workspace.mem.backend().sync_all().is_ok() {
            self.workspace.leave_idle();
        }
    }
}

impl ManagedWorkspace {
    pub fn submission(&mut self) -> WorkspaceSubmission<'_> {
        WorkspaceSubmission { workspace: self, finished: false }
    }

    /// A workspace that holds no memory yet.
    pub fn new(backend: &Arc<CudaBackend>) -> Self {
        let idle = Arc::new(IdleWorkspace {
            slot: Mutex::new(None),
        });
        let holder: Arc<dyn VramReclaimer> = Arc::clone(&idle) as _;
        backend.register_reclaimer(Arc::downgrade(&holder));
        Self {
            mem: VmmAllocation::unmapped(backend, PoolUse::Workspace),
            idle,
        }
    }

    /// A workspace of `bytes`.
    pub fn with_bytes(backend: &Arc<CudaBackend>, bytes: usize) -> Result<Self> {
        let mut ws = Self::new(backend);
        ws.fit(bytes)?;
        Ok(ws)
    }

    /// Moves any idle-parked span back into active ownership so it cannot give way while its
    /// owner runs. Returns `true` when the workspace holds mapped memory afterwards.
    pub fn take_active(&mut self) -> bool {
        if let Some(prev) = self.idle.slot.lock().unwrap().take() {
            self.mem = prev;
        }
        !self.mem.is_unmapped()
    }

    /// Marks the workspace idle between calls so `PhysicalVmmPool` may reclaim its pages via
    /// `VramReclaimer::give_way` if another model needs device memory. Costs zero driver calls
    /// while device memory is roomy.
    pub fn leave_idle(&mut self) {
        if self.mem.is_unmapped() {
            return;
        }
        let backend = Arc::clone(self.mem.backend());
        let active = std::mem::replace(
            &mut self.mem,
            VmmAllocation::unmapped(&backend, PoolUse::Workspace),
        );
        *self.idle.slot.lock().unwrap() = Some(active);
    }

    #[inline]
    pub fn is_unmapped(&self) -> bool {
        self.mem.is_unmapped()
            && self
                .idle
                .slot
                .lock()
                .unwrap()
                .as_ref()
                .map_or(true, VmmAllocation::is_unmapped)
    }

    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        if !self.mem.is_unmapped() {
            self.mem.mapped_bytes()
        } else {
            self.idle
                .slot
                .lock()
                .unwrap()
                .as_ref()
                .map_or(0, VmmAllocation::mapped_bytes)
        }
    }

    /// Picks one of several layouts of a model's scratch memory, given by their sizes in
    /// bytes, largest first, and returns its index. A larger layout runs an operation in
    /// fewer pieces; it is picked only while it takes no more than `1 / ROOMY_SHARE` of the
    /// device memory the process holds or can take, because beyond that the weights it
    /// keeps off the device cost more than the pieces do. The last layout is the fallback.
    pub fn pick(backend: &CudaBackend, layouts: &[usize]) -> usize {
        let reachable = backend.pool().reachable_bytes(backend);
        layouts
            .iter()
            .position(|&bytes| bytes.saturating_mul(ROOMY_SHARE) <= reachable)
            .unwrap_or(layouts.len().saturating_sub(1))
    }

    /// Makes the workspace hold at least `bytes` and returns whether its address changed,
    /// in which case what was in it is gone and addresses taken from it are stale.
    ///
    /// It is replaced when it is too small, and also when it is two pages or more too large
    /// while weights wait for device memory: a workspace that only grows would keep them off
    /// the device after a larger piece of work is over. Device work queued against the old
    /// workspace is waited for first.
    pub fn fit(&mut self, bytes: usize) -> Result<bool> {
        self.take_active();
        let backend = Arc::clone(self.mem.backend());
        if !self.mem.is_unmapped() && bytes <= self.mem.mapped_bytes() {
            let over = self.mem.mapped_bytes() - bytes;
            let pool = backend.pool();
            if over < 2 * pool.page_bytes(&backend) || pool.waiting_bytes(&backend) == 0 {
                return Ok(false);
            }
        }
        backend.sync_all()?;
        self.mem.unmap();
        self.mem = VmmAllocation::alloc_for(&backend, bytes, PoolUse::Workspace)?;
        if std::env::var("DK_ARENA_TRACE").as_deref() == Ok("1") {
            eprintln!(
                "workspace: {} MiB, pool has {} MiB free",
                bytes >> 20,
                backend.free_device_bytes() >> 20
            );
        }
        Ok(true)
    }

    /// Whether the device could hold a workspace of `bytes`: they are no more than what
    /// the device has free for this backend and what the pool holds that can give way at
    /// all, which is weights, their rings and workspaces, this one included once. Advisory:
    /// nothing is mapped, no holder is asked for memory and no refusal is recorded, and a
    /// yes still leaves `fit` to decide, since a holder that is in use gives nothing and
    /// another process may take the memory first. A no is final: nothing the pool could do
    /// makes the room.
    pub fn could_fit(&self, bytes: usize) -> bool {
        let backend = self.mem.backend();
        let pool = backend.pool();
        let held = pool.stats();
        let could_give = held.held_for(PoolUse::Weights)
            + held.held_for(PoolUse::WeightRing)
            + held.held_for(PoolUse::Workspace)
            + held.spare_bytes;
        bytes <= pool.free_bytes(backend) + could_give
    }

    /// Takes the first of `layouts`, given in the caller's order of preference, that there
    /// is room for: fits the workspace to its device bytes and allocates its host bytes.
    ///
    /// The last layout is fitted as `fit` fits it, and its refusal is the call's error. An
    /// earlier layout is passed over without being attempted when the workspace does not
    /// hold its bytes already and `could_fit` rules it out, and otherwise attempted for
    /// real; when it is refused, the refusal is not counted as one, because the work has a
    /// later layout to run in.
    pub fn place(&mut self, layouts: &[WorkspaceLayout]) -> Result<WorkspacePlacement> {
        let Some(last) = layouts.len().checked_sub(1) else {
            bail!("a workspace needs at least one layout");
        };
        // An attempt that is refused has given the old workspace up before it asked.
        let mut moved = false;
        for (at, layout) in layouts.iter().enumerate() {
            let fitted = if at == last {
                self.fit(layout.device_bytes)
            } else if layout.device_bytes > self.mapped_bytes()
                && !self.could_fit(layout.device_bytes)
            {
                continue;
            } else {
                pool::with_uncounted_refusal(|| self.fit(layout.device_bytes))
            };
            match fitted {
                Ok(changed) => moved |= changed,
                Err(refused) if at == last => return Err(refused),
                Err(_) => {
                    moved = true;
                    continue;
                }
            }
            let backend = Arc::clone(self.mem.backend());
            let host = match layout.host_bytes {
                0 => None,
                bytes => Some(HostWorkspace::alloc(&backend, bytes)?),
            };
            return Ok(WorkspacePlacement {
                layout: at,
                moved,
                host,
            });
        }
        unreachable!("the last layout returns")
    }

    /// Gives all of the workspace's memory back; returns the bytes freed. Device work
    /// queued against it is waited for first.
    pub fn release(&mut self) -> Result<usize> {
        self.take_active();
        if self.mem.is_unmapped() {
            return Ok(0);
        }
        self.mem.backend().sync_all()?;
        Ok(self.mem.unmap())
    }
}

impl std::ops::Deref for ManagedWorkspace {
    type Target = VmmAllocation;

    fn deref(&self) -> &VmmAllocation {
        &self.mem
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `place` passes over a layout the device cannot hold without attempting it, attempts
    /// one it might hold and does not count its refusal, and takes the first that fits. The
    /// host bytes of the layout taken are page-locked and counted while the placement lives
    /// and are gone when it is dropped. A refusal of the last layout is the call's error
    /// and is counted.
    #[test]
    fn place_takes_the_first_layout_with_room_and_counts_only_a_final_refusal() {
        const MIB: usize = 1 << 20;
        let _device = crate::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(4096 * MIB).unwrap();
        if be.kind() != BackendKind::Cuda {
            return;
        }
        // Memory that gives nothing back, and a workspace in use: one of the kinds of
        // holder that can give way, which this one does not while its work runs.
        let in_use = VmmAllocation::alloc(&be, 2048 * MIB).unwrap();
        let running = ManagedWorkspace::with_bytes(&be, 1024 * MIB).unwrap();
        let mut ws = ManagedWorkspace::new(&be);
        let device = |device_bytes| WorkspaceLayout {
            device_bytes,
            host_bytes: 0,
        };
        assert!(!ws.could_fit(8192 * MIB));
        assert!(ws.could_fit(1536 * MIB));

        let refused = be.pool().stats().refused;
        let held = HostRamPool::global().held_bytes();
        let locked = query_host_ram_info().pinned_used_bytes;
        let required = HostRamPool::global().required_bytes();
        let placement = ws
            .place(&[
                device(8192 * MIB),
                device(1536 * MIB),
                WorkspaceLayout {
                    device_bytes: 256 * MIB,
                    host_bytes: 96 * MIB,
                },
                device(MIB),
            ])
            .unwrap();
        assert_eq!(placement.layout, 2);
        assert!(placement.moved);
        assert_eq!(ws.mapped_bytes(), 256 * MIB);
        assert_eq!(be.pool().stats().refused, refused);
        let host = placement.host.as_ref().unwrap();
        assert_eq!(host.bytes(), 96 * MIB);
        assert_eq!(HostRamPool::global().held_bytes(), held + 96 * MIB);
        assert!(query_host_ram_info().pinned_used_bytes >= locked + 96 * MIB);

        // What is written on the host comes back from the device.
        let pattern: Vec<u8> = (0..4 * MIB).map(|i| (i * 31 % 251) as u8).collect();
        let mut placement = placement;
        let host = placement.host.as_mut().unwrap();
        host.buf.as_mut().unwrap().as_mut_slice()[MIB..5 * MIB].copy_from_slice(&pattern);
        host.copy_to_device(MIB, 4 * MIB, &ws, 2 * MIB).unwrap();
        host.copy_from_device(50 * MIB, 4 * MIB, &ws, 2 * MIB)
            .unwrap();
        be.sync_all().unwrap();
        assert!(host.buf().as_slice()[50 * MIB..54 * MIB] == pattern[..]);

        drop(placement);
        assert_eq!(HostRamPool::global().held_bytes(), held);
        assert_eq!(query_host_ram_info().pinned_used_bytes, locked);
        assert_eq!(HostRamPool::global().required_bytes(), required);

        // The same workspace fits again without moving, and the only layout's refusal counts.
        assert!(!ws.place(&[device(256 * MIB)]).unwrap().moved);
        assert!(ws.place(&[device(1536 * MIB)]).is_err());
        assert_eq!(be.pool().stats().refused, refused + 1);
        drop((in_use, running));
    }
}
