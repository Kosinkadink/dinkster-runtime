//! The weights of a model that runs with all of them on the device (`ResidentWeights`).
//!
//! They keep one device address for the life of the model, so addresses held by captured
//! graphs stay valid, and hold device memory only while that helps: when an allocation is
//! refused or another user of the device asks for room, weights that no pass is using are
//! copied to the host once and unmapped. The next pass maps and loads them again.
//!
//! The address is reachable only through `pin`, so a model cannot run on weights that have
//! left the device.

use super::*;
use dinkster_hal::{VmmSpanRange, VramReclaimer};

struct State {
    range: VmmSpanRange,
    /// The weights as loaded, kept from the first time they leave the device.
    host: Option<PinnedHostBuffer>,
    /// Passes using the weights now.
    pins: usize,
    /// Set once the model first uses or parks the weights. Until then the caller is still
    /// filling them, and they hold nothing worth copying to the host.
    filled: bool,
}

struct Shared {
    backend: Arc<CudaBackend>,
    len: usize,
    state: Mutex<State>,
}

impl Shared {
    /// Copies the weights to the host unless a copy exists, then unmaps them. Returns the
    /// bytes freed. Waits for all queued device work, which may still read them.
    fn unload(&self, st: &mut State) -> Result<usize> {
        if st.range.mapped_bytes() == 0 {
            return Ok(0);
        }
        self.backend.sync_all()?;
        if st.host.is_none() {
            let mut buf = PinnedHostBuffer::alloc_huge_unpinned(self.len.max(4096))?;
            buf.try_register_cuda();
            let pinned = buf.is_registered();
            st.range.copy_to_host(
                0,
                &mut buf.as_mut_slice()[..self.len],
                self.backend.dma_stream(),
                pinned,
            )?;
            self.backend.sync_dma()?;
            st.host = Some(buf);
        }
        Ok(st.range.unmap_all())
    }

    fn load(&self, st: &mut State) -> Result<()> {
        if st.range.mapped_bytes() != 0 {
            return Ok(());
        }
        let span = st.range.len_bytes();
        if st.range.map(0, span).is_err() {
            self.backend.reclaim_vram(span, false);
            st.range.map(0, span)?;
        }
        if let Some(host) = st.host.as_ref() {
            st.range.copy_from_host(
                0,
                &host.as_slice()[..self.len],
                self.backend.dma_stream(),
                host.is_registered(),
            )?;
            self.backend.sync_dma()?;
        }
        Ok(())
    }
}

impl VramReclaimer for Shared {
    fn reclaim(&self, _bytes: usize, _idle: bool) -> usize {
        let Ok(mut st) = self.state.try_lock() else {
            return 0;
        };
        if st.pins > 0 || !st.filled || self.backend.is_capturing_graph() {
            return 0;
        }
        self.unload(&mut st).unwrap_or(0)
    }
}

/// See the module documentation.
pub struct ResidentWeights(Arc<Shared>);

/// Keeps the weights on the device at `as_ptr` until dropped.
pub struct PinnedWeights(Arc<Shared>, *const c_void);

impl ResidentWeights {
    /// Maps device memory for `bytes` of weights, which the caller then fills with
    /// `copy_from_host_async`.
    pub fn alloc(backend: &Arc<CudaBackend>, bytes: usize) -> Result<Self> {
        let mut range = VmmSpanRange::reserve(backend, bytes)?;
        let span = range.len_bytes();
        if range.map(0, span).is_err() {
            backend.reclaim_vram(span, false);
            range.map(0, span)?;
        }
        let shared = Arc::new(Shared {
            backend: Arc::clone(backend),
            len: bytes,
            state: Mutex::new(State {
                range,
                host: None,
                pins: 0,
                filled: false,
            }),
        });
        let weak: std::sync::Weak<dyn VramReclaimer> = Arc::downgrade(&shared) as _;
        backend.register_reclaimer(weak);
        Ok(Self(shared))
    }

    /// Queues a copy of `src` to `dst_offset` on `stream`. Only for filling the weights
    /// after `alloc`, before anything else can ask for their memory.
    pub fn copy_from_host_async(
        &self,
        dst_offset: usize,
        src: &[u8],
        stream: *mut c_void,
    ) -> Result<()> {
        let st = self.0.state.lock().unwrap();
        st.range.copy_from_host(dst_offset, src, stream, false)
    }

    /// Puts the weights on the device if they have left it and keeps them there until the
    /// returned value is dropped.
    pub fn pin(&self) -> Result<PinnedWeights> {
        let mut st = self.0.state.lock().unwrap();
        st.filled = true;
        self.0.load(&mut st)?;
        st.pins += 1;
        Ok(PinnedWeights(
            Arc::clone(&self.0),
            st.range.ptr_offset(0) as *const c_void,
        ))
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.0.len
    }

    /// Device memory the weights hold now.
    pub fn mapped_bytes(&self) -> usize {
        self.0.state.lock().unwrap().range.mapped_bytes()
    }

    pub fn is_unmapped(&self) -> bool {
        self.mapped_bytes() == 0
    }

    /// Takes the weights off the device; returns the bytes freed. Fails while a pass uses
    /// them.
    pub fn park(&self) -> Result<usize> {
        let mut st = self.0.state.lock().unwrap();
        if st.pins > 0 {
            bail!("weights are in use by a running pass");
        }
        st.filled = true;
        self.0.unload(&mut st)
    }

    /// Puts the weights back on the device; returns the bytes they hold.
    pub fn resume(&self) -> Result<usize> {
        let mut st = self.0.state.lock().unwrap();
        self.0.load(&mut st)?;
        Ok(st.range.mapped_bytes())
    }
}

impl PinnedWeights {
    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.1
    }
}

impl Drop for PinnedWeights {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().pins -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(seed: usize, len: usize) -> Vec<u8> {
        (0..len).map(|i| ((i * 31 + seed * 7 + (i >> 11)) % 251) as u8).collect()
    }

    fn read_back(w: &ResidentWeights) -> Vec<u8> {
        let pin = w.pin().unwrap();
        let st = pin.0.state.lock().unwrap();
        let mut out = vec![0u8; pin.0.len];
        st.range
            .copy_to_host(0, &mut out, pin.0.backend.dma_stream(), false)
            .unwrap();
        pin.0.backend.sync_dma().unwrap();
        out
    }

    /// Weights no pass is using give their memory to an allocation that would otherwise be
    /// refused and read back as loaded when next pinned, at the same address; pinned weights
    /// keep their memory.
    #[test]
    fn idle_weights_give_way_to_an_allocation_and_read_back_as_loaded() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        // Each of the two weights takes three eighths of the room.
        let eighth = (be.vram_budget_bytes() - be.allocated_vram_bytes()) / 8;
        let len = 3 * eighth - 4096;
        let load = |seed: usize| {
            let w = ResidentWeights::alloc(&be, len).unwrap();
            w.copy_from_host_async(0, &pattern(seed, len), be.compute_stream())
                .unwrap();
            be.sync_compute().unwrap();
            w
        };
        let (a, b) = (load(1), load(2));
        let addr_a = a.pin().unwrap().as_ptr();
        drop(b.pin().unwrap());

        let big = VmmAllocation::alloc(&be, 4 * eighth).unwrap();
        assert!(a.is_unmapped() || b.is_unmapped());
        drop(big);
        assert_eq!(read_back(&a), pattern(1, len));
        assert_eq!(read_back(&b), pattern(2, len));
        assert_eq!(a.pin().unwrap().as_ptr(), addr_a);

        let held = a.pin().unwrap();
        assert!(VmmAllocation::alloc(&be, 6 * eighth).is_err());
        assert!(!a.is_unmapped());
        drop(held);
        assert!(a.park().unwrap() > 0);
        assert_eq!(read_back(&a), pattern(1, len));
    }
}
