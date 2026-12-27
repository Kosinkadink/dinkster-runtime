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
    fn reclaim_idle_scratch(&self) -> Result<usize> {
        self.give_way()
    }

    fn reclaimable_idle_bytes(&self) -> usize {
        self.slot
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, VmmAllocation::mapped_bytes)
    }

    fn reclaim(&self, _bytes: usize, _idle: bool) -> Result<usize> {
        Ok(0)
    }

    fn give_way(&self) -> Result<usize> {
        let mut slot = self.slot.lock().unwrap();
        let Some(alloc) = slot.as_mut() else {
            return Ok(0);
        };
        // Taking the allocation before the wait would unmap it on error via Drop.
        alloc.wait_before_release().map_err(|e| e.context("waiting for idle workspace"))?;
        Ok(slot.take().unwrap().unmap())
    }
}

impl VmmAllocation {
    fn wait_before_release(&mut self) -> Result<()> {
        let result = queued_work_finished(self.backend());
        self.failed_wait = result.is_err();
        result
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
/// memory running work must hold and that the host has room to lock, counted there while it
/// is held, and unlocked and returned once the device work queued against it has finished.
pub struct HostWorkspace {
    backend: Arc<CudaBackend>,
    buf: Option<PinnedHostBuffer>,
    bytes: usize,
    counted: usize,
}

impl HostWorkspace {
    /// Bytes the system maps and locks for a workspace of `bytes`: a whole number of the
    /// 2 MiB steps its mapping is made in.
    fn locked_bytes(bytes: usize) -> usize {
        bytes.max(1).next_multiple_of(2 << 20)
    }

    fn alloc(backend: &Arc<CudaBackend>, bytes: usize) -> Result<Self> {
        let pool = HostRamPool::global();
        let counted = Self::locked_bytes(bytes);
        // Idle copies give way to the admission, and it is counted with every other one
        // that is live until this returns.
        let admission = pool.admit_required(counted);
        // Locked pages cannot be paged out, so they are touched only when the host has the
        // memory and the commit for them beside what running work was admitted to
        // allocate and has not yet, these bytes among it once. Work that the system can
        // page out is admitted without this.
        let short = pool.compute_tier2_shortfall(pool.required_bytes());
        if short > 0 {
            bail!(
                "{} MiB of page-locked host workspace is {} MiB more than the host has room for",
                counted >> 20,
                short.div_ceil(1 << 20)
            );
        }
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
        let counted = buf.host_mapped_bytes();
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
    ///
    /// The pages are locked by registering them, which reserves them in the quota of
    /// locked pages or refuses. A refusal is returned: there is no second way to lock
    /// them that the quota does not see, and no second mapping is touched.
    fn locked_pages(bytes: usize) -> Result<PinnedHostBuffer> {
        let mut buf = PinnedHostBuffer::alloc_huge_unpinned(bytes)?;
        buf.use_ordinary_pages();
        buf.touch_on_every_core();
        buf.register_cuda()?;
        Ok(buf)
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

impl HostWorkspace {
    /// Ends the work the workspace was for: waits for the device work queued against it,
    /// returns its memory, and returns that work's failure if it had one. Work that
    /// succeeded ends here; dropping the workspace instead is for work that has failed
    /// already, and tells nothing about what was queued.
    ///
    /// When the wait itself fails, nothing says that the device is done with the memory.
    /// It is then neither unlocked nor unmapped nor taken out of the host pool's count: it
    /// stays as it is for as long as the process runs.
    pub fn finish(mut self) -> Result<()> {
        self.end()
    }

    fn end(&mut self) -> Result<()> {
        let Some(buf) = self.buf.take() else {
            return Ok(());
        };
        match queued_work_finished(&self.backend) {
            Ok(()) => {
                drop(buf);
                HostRamPool::global().note_free(self.counted);
                Ok(())
            }
            Err(failed) => {
                std::mem::forget(buf);
                Err(failed)
            }
        }
    }
}

impl Drop for HostWorkspace {
    fn drop(&mut self) {
        let _ = self.end();
    }
}

/// Waits for everything queued on `backend`'s streams. A failure of any of it is returned.
fn queued_work_finished(backend: &CudaBackend) -> Result<()> {
    #[cfg(test)]
    if tests::QUEUED_WORK_FAILS.with(|fails| fails.replace(false)) {
        bail!("device work queued before this point failed");
    }
    backend.sync_all()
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
        if !self.gives_up_for(bytes)? {
            return Ok(false);
        }
        let backend = Arc::clone(self.mem.backend());
        self.mem = VmmAllocation::alloc_for(&backend, bytes, PoolUse::Workspace)?;
        Self::trace_fit(&backend, bytes);
        Ok(true)
    }

    /// `fit` for a caller that has another way to run when the device has no room for
    /// `bytes`: that outcome is `None`, the workspace then holds nothing, and it is not
    /// counted as a refused request. Every other failure is returned as `fit` returns it:
    /// of device work queued against the old workspace, and of the device or its driver
    /// while the new one is mapped.
    fn fit_if_room(&mut self, bytes: usize) -> Result<Option<bool>> {
        if !self.gives_up_for(bytes)? {
            return Ok(Some(false));
        }
        let backend = Arc::clone(self.mem.backend());
        match VmmAllocation::alloc_if_room(&backend, bytes, PoolUse::Workspace) {
            Ok(mem) => {
                self.mem = mem;
                Self::trace_fit(&backend, bytes);
                Ok(Some(true))
            }
            Err(refused) if refused.is::<DeviceMemoryRefused>() => Ok(None),
            Err(failed) => Err(failed),
        }
    }

    /// What a fit does before it asks for memory. Returns false when the workspace stays
    /// as it is for `bytes`. Otherwise waits for the device work queued against it, whose
    /// failure is returned with the workspace left as it was, and then gives it up.
    fn gives_up_for(&mut self, bytes: usize) -> Result<bool> {
        self.take_active();
        let backend = Arc::clone(self.mem.backend());
        if !self.mem.is_unmapped() && bytes <= self.mem.mapped_bytes() {
            let over = self.mem.mapped_bytes() - bytes;
            let pool = backend.pool();
            if over < 2 * pool.page_bytes(&backend) || pool.waiting_bytes(&backend) == 0 {
                return Ok(false);
            }
        }
        self.mem.wait_before_release()?;
        self.mem.unmap();
        Ok(true)
    }

    fn trace_fit(backend: &CudaBackend, bytes: usize) {
        if std::env::var("DK_ARENA_TRACE").as_deref() == Ok("1") {
            eprintln!(
                "workspace: {} MiB, pool has {} MiB free",
                bytes >> 20,
                backend.free_device_bytes() >> 20
            );
        }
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
    /// real. Only the device having no room for it sends the call on to the next layout,
    /// and that is not counted as a refused request, because the work has a layout left to
    /// run in. Any other failure is the call's error whichever layout it met: a smaller
    /// layout is no answer to device work that failed or to a driver call that did.
    pub fn place(&mut self, layouts: &[WorkspaceLayout]) -> Result<WorkspacePlacement> {
        let Some(last) = layouts.len().checked_sub(1) else {
            bail!("a workspace needs at least one layout");
        };
        // An attempt that found no room has given the old workspace up before it asked.
        let mut moved = false;
        for (at, layout) in layouts.iter().enumerate() {
            let changed = if at == last {
                self.fit(layout.device_bytes)?
            } else if layout.device_bytes > self.mapped_bytes()
                && !self.could_fit(layout.device_bytes)
            {
                continue;
            } else {
                match self.fit_if_room(layout.device_bytes)? {
                    Some(changed) => changed,
                    None => {
                        moved = true;
                        continue;
                    }
                }
            };
            moved |= changed;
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
        self.mem.wait_before_release()?;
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

    thread_local! {
        /// Set to make the next wait for queued device work on this thread report a failure.
        pub(super) static QUEUED_WORK_FAILS: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
    }

    #[test]
    fn graph_upload_stops_at_failed_idle_wait_even_after_partial_reclaim() {
        let _device = crate::device_test_guard();
        let be = CudaBackend::open_kind(BackendKind::Cpu, 0, 1 << 30).unwrap();
        let page = be.pool().page_bytes(&be);
        let mut later = ManagedWorkspace::with_bytes(&be, page).unwrap();
        let mut failed = ManagedWorkspace::with_bytes(&be, page).unwrap();
        later.leave_idle();
        failed.leave_idle();
        let before = be.allocated_vram_bytes();
        be.upload_block_graph(|| 0).unwrap();
        let error = be.upload_block_graph(|| -7).unwrap_err();
        assert!(error.to_string().contains("-7"));
        assert_eq!(be.allocated_vram_bytes(), before);

        // A smaller release before the failed wait must not authorize a retry.
        let pool = be.pool();
        let reclaimed = pool.stats().reclaimed_bytes;
        pool.set_host_reclaimer(Some(Arc::new(|_| 1)));
        QUEUED_WORK_FAILS.set(true);
        let mut attempts = [-2].into_iter();
        let result = be.upload_block_graph(|| attempts.next().unwrap());
        pool.set_host_reclaimer(None);
        let error = format!("{:#}", result.unwrap_err());
        assert!(error.contains("idle workspace") && error.contains("queued"), "{error}");
        assert_eq!(pool.stats().reclaimed_bytes, reclaimed + 1);
        assert_eq!(be.allocated_vram_bytes(), before);
        assert!(failed.mapped_bytes() >= page && later.mapped_bytes() >= page);

        let mut attempts = [-2, 0].into_iter();
        be.upload_block_graph(|| attempts.next().unwrap()).unwrap();
        assert!(failed.is_unmapped());
        assert!(later.mapped_bytes() >= page);
        let mut attempts = [-2, -2].into_iter();
        assert!(be.upload_block_graph(|| attempts.next().unwrap()).is_err());
        assert!(later.is_unmapped());
        let mut attempts = [-2].into_iter();
        assert!(be.upload_block_graph(|| attempts.next().unwrap()).is_err());
    }

    /// The flags of the mapping that holds `address`, when one does.
    #[cfg(target_os = "linux")]
    fn mapping_flags(address: usize) -> Option<Vec<String>> {
        let maps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let mut inside = false;
        for line in maps.lines() {
            let range = line
                .split(' ')
                .next()
                .and_then(|range| range.split_once('-'));
            let bounds = range.and_then(|(start, end)| {
                Some((
                    usize::from_str_radix(start, 16).ok()?,
                    usize::from_str_radix(end, 16).ok()?,
                ))
            });
            if let Some((start, end)) = bounds {
                inside = (start..end).contains(&address);
            } else if inside && line.starts_with("VmFlags:") {
                return Some(line.split_whitespace().skip(1).map(String::from).collect());
            }
        }
        None
    }

    /// Whether the mapping that holds `address` was told to stay off huge pages.
    #[cfg(target_os = "linux")]
    fn huge_pages_are_off(address: usize) -> bool {
        mapping_flags(address)
            .unwrap()
            .iter()
            .any(|flag| flag == "nh")
    }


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
        // A size that is a whole number of huge pages is on ordinary pages like any other.
        #[cfg(target_os = "linux")]
        assert!(huge_pages_are_off(host.buf().as_slice().as_ptr() as usize));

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

    /// Device work that failed is the error of the placement that waits for it, whichever
    /// layout the placement was at, and of the host workspace that ends with it. No later
    /// layout is taken in its place, nothing is counted as refused, the workspace is as it
    /// was and the host memory is returned. The same calls succeed when the work did not
    /// fail.
    #[test]
    fn a_failure_of_queued_work_is_not_answered_with_a_smaller_layout() {
        const MIB: usize = 1 << 20;
        let _device = crate::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2048 * MIB).unwrap();
        if be.kind() != BackendKind::Cuda {
            return;
        }
        let mut ws = ManagedWorkspace::with_bytes(&be, 64 * MIB).unwrap();
        let layouts = [
            WorkspaceLayout {
                device_bytes: 256 * MIB,
                host_bytes: 0,
            },
            WorkspaceLayout {
                device_bytes: 32 * MIB,
                host_bytes: 16 * MIB,
            },
        ];
        let refused = be.pool().stats().refused;
        let held = HostRamPool::global().held_bytes();

        QUEUED_WORK_FAILS.set(true);
        let Err(failed) = ws.place(&layouts) else {
            panic!("a placement that waited for failed work returned a layout");
        };
        assert!(
            !QUEUED_WORK_FAILS.get(),
            "the placement did not wait for queued work"
        );
        assert!(!failed.is::<DeviceMemoryRefused>(), "{failed:#}");
        assert_eq!(ws.mapped_bytes(), 64 * MIB);
        assert_eq!(be.pool().stats().refused, refused);
        assert_eq!(HostRamPool::global().held_bytes(), held);

        let placement = ws.place(&layouts).unwrap();
        assert_eq!(placement.layout, 0);
        assert!(placement.moved && placement.host.is_none());

        // The only layout, which `fit` fits.
        let larger = WorkspaceLayout {
            device_bytes: 512 * MIB,
            host_bytes: 0,
        };
        QUEUED_WORK_FAILS.set(true);
        assert!(ws.place(&[larger]).is_err());
        assert_eq!(ws.mapped_bytes(), 256 * MIB);
        assert_eq!(be.pool().stats().refused, refused);

        // A host workspace that ends its work reports what was queued against it. Its
        // memory is returned when that work finished. When the wait for it failed, the
        // device may still read or write the memory, which then stays mapped, locked and
        // counted, whether the workspace was ended or dropped.
        let with_host = [WorkspaceLayout {
            device_bytes: 256 * MIB,
            host_bytes: 16 * MIB,
        }];
        let locked = query_host_ram_info().pinned_used_bytes;
        let mut kept = 0;
        for (fails, ended) in [(false, true), (false, false), (true, true), (true, false)] {
            let host = ws.place(&with_host).unwrap().host.unwrap();
            let address = host.buf().as_slice().as_ptr() as usize;
            assert_eq!(HostRamPool::global().held_bytes(), held + kept + 16 * MIB);
            QUEUED_WORK_FAILS.set(fails);
            if ended {
                assert_eq!(host.finish().is_err(), fails);
            } else {
                drop(host);
            }
            assert!(
                !QUEUED_WORK_FAILS.get(),
                "the workspace went without a wait"
            );
            kept += if fails { 16 * MIB } else { 0 };
            assert_eq!(HostRamPool::global().held_bytes(), held + kept);
            assert_eq!(query_host_ram_info().pinned_used_bytes, locked + kept);
            #[cfg(target_os = "linux")]
            if fails {
                crate::flush_async_host_decommits();
                assert!(
                    mapping_flags(address).is_some(),
                    "memory the device may still use was unmapped"
                );
            }
            let _ = address;
        }
        // What was kept is the process's from here on; the pool's count says so.
        assert_eq!(kept, 32 * MIB);
    }

    /// The CPU device, whose memory only its budget limits, passes a layout the budget has
    /// no room for on to the next one as every device does: nothing of the layout given up
    /// stays held and no refusal is counted while a layout is left. The refusal of the only
    /// layout is the call's error and is counted. A failure that is not about room is the
    /// call's error whatever layouts are left: of device work queued against the
    /// workspace, and of a mapping the system refuses within the budget.
    #[test]
    fn a_layout_past_the_cpu_budget_gives_way_to_the_next_and_other_failures_do_not() {
        const MIB: usize = 1 << 20;
        let _device = crate::device_test_guard();
        let be = CudaBackend::open_kind(BackendKind::Cpu, 0, 64 * MIB).unwrap();
        // A workspace in use: `could_fit` counts it as memory that can give way, and it
        // gives nothing while its work runs, so the larger layout is asked of the device.
        let running = ManagedWorkspace::with_bytes(&be, 40 * MIB).unwrap();
        let mut ws = ManagedWorkspace::new(&be);
        let larger = WorkspaceLayout {
            device_bytes: 48 * MIB,
            host_bytes: 0,
        };
        let layouts = [
            larger,
            WorkspaceLayout {
                device_bytes: 16 * MIB,
                host_bytes: 2 * MIB,
            },
        ];
        assert!(ws.could_fit(larger.device_bytes));
        let pool = HostRamPool::global();
        let _room = HostRoom::of(2 * MIB);
        let refused = be.pool().stats().refused;
        let (held, required) = (pool.held_bytes(), pool.required_bytes());

        let placement = ws.place(&layouts).unwrap();
        assert_eq!(placement.layout, 1);
        assert_eq!(ws.mapped_bytes(), 16 * MIB);
        assert_eq!(be.allocated_vram_bytes(), 56 * MIB);
        assert_eq!(be.pool().stats().refused, refused);
        assert_eq!(pool.held_bytes(), held + 2 * MIB);
        drop(placement);
        assert_eq!((pool.held_bytes(), pool.required_bytes()), (held, required));

        // Queued work that failed is not answered with the smaller layout.
        QUEUED_WORK_FAILS.set(true);
        let Err(failed) = ws.place(&layouts) else {
            panic!("a placement that waited for failed work returned a layout");
        };
        assert!(!failed.is::<DeviceMemoryRefused>(), "{failed:#}");
        assert_eq!(ws.mapped_bytes(), 16 * MIB);
        assert_eq!(be.pool().stats().refused, refused);

        // The only layout has no other to give way to.
        let Err(no_room) = ws.place(&[larger]) else {
            panic!("a workspace was placed past the budget");
        };
        assert!(no_room.is::<DeviceMemoryRefused>(), "{no_room:#}");
        assert_eq!(be.pool().stats().refused, refused + 1);
        assert_eq!(ws.mapped_bytes(), 0);
        assert_eq!(be.allocated_vram_bytes(), 40 * MIB);

        // The budget has room for this one and no system can map it.
        be.set_budget_bytes(usize::MAX);
        let Err(unmapped) = ws.place(&[WorkspaceLayout {
            device_bytes: 1 << 60,
            host_bytes: 0,
        }]) else {
            panic!("the system mapped an exbibyte");
        };
        assert!(!unmapped.is::<DeviceMemoryRefused>(), "{unmapped:#}");
        assert_eq!(be.allocated_vram_bytes(), 40 * MIB);
        assert_eq!((pool.held_bytes(), pool.required_bytes()), (held, required));
        drop(running);
        assert_eq!(be.allocated_vram_bytes(), 0);
    }

    /// Puts the host pool's own measure back when a test that set it ends.
    struct HostRoom;

    impl HostRoom {
        /// The host has room for `room` bytes more than the pool holds, whatever the
        /// machine has.
        fn of(room: usize) -> Self {
            let pool = HostRamPool::global();
            pool.set_high_ram(true);
            pool.set_explicit_cap_bytes(Some(pool.held_bytes() + room));
            Self
        }
    }

    impl Drop for HostRoom {
        fn drop(&mut self) {
            let pool = HostRamPool::global();
            pool.set_explicit_cap_bytes(None);
            pool.set_high_ram(false);
            std::env::remove_var("DK_MAX_PINNED_HOST_MIB");
        }
    }

    /// A host workspace is locked only when the host has room for it beside what running
    /// work was admitted to allocate, its own bytes counted once, and only within the
    /// quota of locked pages. One that is refused for either leaves nothing mapped, locked,
    /// counted or admitted, and is not locked some other way.
    #[test]
    fn a_host_workspace_without_room_or_quota_is_refused_and_leaves_nothing() {
        const MIB: usize = 1 << 20;
        let _device = crate::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2048 * MIB).unwrap();
        if be.kind() != BackendKind::Cuda {
            return;
        }
        let pool = HostRamPool::global();
        let mut ws = ManagedWorkspace::new(&be);
        let layout = [WorkspaceLayout {
            device_bytes: 32 * MIB,
            host_bytes: 64 * MIB,
        }];
        let held = pool.held_bytes();
        let required = pool.required_bytes();
        let locked = query_host_ram_info().pinned_used_bytes;
        let nothing_left = || {
            assert_eq!(pool.held_bytes(), held);
            assert_eq!(pool.required_bytes(), required);
            assert_eq!(query_host_ram_info().pinned_used_bytes, locked);
        };

        // Room for exactly the workspace: it fits, counted once.
        let room = HostRoom::of(64 * MIB);
        ws.place(&layout).unwrap().host.unwrap().finish().unwrap();
        nothing_left();
        // Other work was admitted to allocate 8 MiB of that room and has not yet.
        let other = pool.admit_required(8 * MIB);
        let Err(refused) = ws.place(&layout) else {
            panic!("a host workspace was locked in room that other work was admitted to");
        };
        assert!(
            format!("{refused:#}").contains("more than the host has room for"),
            "{refused:#}"
        );
        assert_eq!(pool.required_bytes(), required + 8 * MIB);
        drop(other);
        nothing_left();
        // One byte less room than the workspace takes.
        drop(room);
        let room = HostRoom::of(64 * MIB - 1);
        assert!(ws.place(&layout).is_err());
        nothing_left();
        drop(room);

        // A quota of locked pages with 8 MiB left. The registration refuses, and that is
        // the error: the pages are not locked by an allocator the quota does not see.
        let room = HostRoom::of(1024 * MIB);
        let quota_mib = (locked >> 20) + 8;
        std::env::set_var("DK_MAX_PINNED_HOST_MIB", quota_mib.to_string());
        assert_eq!(query_host_ram_info().pinned_quota_bytes, quota_mib * MIB);
        let Err(refused) = HostWorkspace::locked_pages(64 * MIB) else {
            panic!("pages were locked past the quota");
        };
        assert!(format!("{refused:#}").contains("refused"), "{refused:#}");
        crate::flush_async_host_decommits();
        nothing_left();
        // Asked for as a layout, it is refused before its pages are touched.
        let Err(refused) = ws.place(&layout) else {
            panic!("a host workspace was locked past the quota");
        };
        assert!(
            format!("{refused:#}").contains("over the quota"),
            "{refused:#}"
        );
        nothing_left();
        std::env::remove_var("DK_MAX_PINNED_HOST_MIB");
        ws.place(&layout).unwrap().host.unwrap().finish().unwrap();
        nothing_left();
        drop(room);
    }
}
