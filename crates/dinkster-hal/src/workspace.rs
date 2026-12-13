//! `ManagedWorkspace`: a model's scratch memory on the device.
//!
//! A model says how many bytes its next piece of work needs and gets them at one address.
//! It keeps no headroom for the workspace and does not look at free memory: when the device
//! is short, the pool takes pages back from weights, and the request is refused only when
//! nothing more can give way. A workspace larger than the work in hand needs gives the
//! difference back while weights are waiting for device memory.

use super::*;

pub struct ManagedWorkspace {
    mem: VmmAllocation,
}

impl ManagedWorkspace {
    /// A workspace that holds no memory yet.
    pub fn new(backend: &Arc<CudaBackend>) -> Self {
        Self {
            mem: VmmAllocation::unmapped(backend, PoolUse::Workspace),
        }
    }

    /// A workspace of `bytes`.
    pub fn with_bytes(backend: &Arc<CudaBackend>, bytes: usize) -> Result<Self> {
        let mut ws = Self::new(backend);
        ws.fit(bytes)?;
        Ok(ws)
    }

    /// A workspace of `bytes` when the device has them free; weights are not asked to give
    /// way. For memory a model can do without, such as state it would otherwise keep on the
    /// host.
    pub fn with_free_bytes(backend: &Arc<CudaBackend>, bytes: usize) -> Option<Self> {
        let page = backend.pool().page_bytes(backend);
        if backend.free_device_bytes() < bytes.saturating_add(page) {
            return None;
        }
        Self::with_bytes(backend, bytes).ok()
    }

    /// Makes the workspace hold at least `bytes` and returns whether its address changed,
    /// in which case what was in it is gone and addresses taken from it are stale.
    ///
    /// It is replaced when it is too small, and also when it is two pages or more too large
    /// while weights wait for device memory: a workspace that only grows would keep them off
    /// the device after a larger piece of work is over. Device work queued against the old
    /// workspace is waited for first.
    pub fn fit(&mut self, bytes: usize) -> Result<bool> {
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
        Ok(true)
    }

    /// Gives all of the workspace's memory back; returns the bytes freed. Device work
    /// queued against it is waited for first.
    pub fn release(&mut self) -> Result<usize> {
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
