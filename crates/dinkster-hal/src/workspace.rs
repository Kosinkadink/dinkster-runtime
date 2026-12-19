//! `ManagedWorkspace`: a model's scratch memory on the device.
//!
//! A model says how many bytes its next piece of work needs and gets them at one address.
//! It keeps no headroom for the workspace and does not look at free memory: when the device
//! is short, the pool takes pages back from weights, and the request is refused only when
//! nothing more can give way. A workspace larger than the work in hand needs gives the
//! difference back while weights are waiting for device memory.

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
