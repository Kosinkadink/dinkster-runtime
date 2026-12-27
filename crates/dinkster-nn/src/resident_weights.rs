//! The weights of a model that runs with all of them on the device (`ResidentWeights`).
//!
//! They keep one device address for the life of the model, so addresses held by captured
//! graphs stay valid, and hold device memory only while that helps: when an allocation is
//! refused or another user of the device asks for room, weights that no pass is using are
//! copied to the host once and unmapped. The next pass maps and loads them again.
//!
//! The address is reachable only through `pin`, so a model cannot run on weights that have
//! left the device.
//!
//! On a backend that computes in host memory there is no device to leave: the weights are
//! one allocation the backend computes on in place, and they give nothing back.

use super::*;
use crate::shared_host::AccountedHostBuffer;
use dinkster_hal::{VmmSpanRange, VramReclaimer};

/// Where the weights are computed on.
enum Place {
    /// A device address range whose memory is mapped while the weights are on the device.
    Device(VmmSpanRange),
    /// Memory of a backend that computes in host memory.
    InPlace(VmmAllocation),
}

impl Place {
    fn mapped_bytes(&self) -> usize {
        match self {
            Place::Device(range) => range.mapped_bytes(),
            Place::InPlace(mem) => mem.mapped_bytes(),
        }
    }

    fn as_ptr(&self) -> *const c_void {
        match self {
            Place::Device(range) => range.ptr_offset(0) as *const c_void,
            Place::InPlace(mem) => mem.as_ptr(),
        }
    }
}

struct State {
    place: Place,
    /// The weights as loaded, kept from the first time they leave the device. The host
    /// pool counts the copy, which is the only one, and cannot take it.
    host: Option<AccountedHostBuffer>,
    /// Passes using the weights now.
    pins: usize,
    /// Set once the model first uses or parks the weights. Until then the caller is still
    /// filling them, and they hold nothing worth copying to the host.
    filled: bool,
    failed_wait: bool,
}

struct Shared {
    backend: Arc<CudaBackend>,
    len: usize,
    state: Mutex<State>,
}

impl Drop for Shared {
    fn drop(&mut self) {
        let st = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        if st.failed_wait && crate::weight_arena::wait_for_weights(&self.backend).is_err() {
            if let Place::Device(range) = &mut st.place {
                range.retain_after_failed_wait(None);
            }
            std::mem::forget(st.host.take());
        }
    }
}

impl Shared {
    /// Copies the weights to the host unless a copy exists, then unmaps them. Returns the
    /// bytes freed. Waits for all queued device work, which may still read them.
    fn unload(&self, st: &mut State) -> Result<usize> {
        let Place::Device(range) = &mut st.place else {
            return Ok(0);
        };
        if range.mapped_bytes() == 0 {
            return Ok(0);
        }
        st.failed_wait = true;
        crate::weight_arena::wait_for_weights(&self.backend)?;
        st.failed_wait = false;
        if st.host.is_none() {
            if host_copy_is_uncounted(&self.backend) {
                return Err(UncountedHostCopy { bytes: self.len }.into());
            }
            let mut buf = AccountedHostBuffer::owned(PinnedHostBuffer::alloc_huge_unpinned(
                self.len.max(4096),
            )?);
            buf.inner_mut().try_register_cuda();
            let pinned = buf.is_registered();
            range.copy_to_host(
                0,
                &mut buf.as_mut_slice()[..self.len],
                self.backend.dma_stream(),
                pinned,
            )?;
            if let Err(e) = self.backend.sync_dma() {
                st.failed_wait = true;
                // The device can still be writing the destination. Do not publish it
                // as a valid host copy or free it while the transfer may be in flight.
                std::mem::forget(buf);
                return Err(e);
            }
            st.host = Some(buf);
        }
        Ok(range.unmap_all())
    }

    fn load(&self, st: &mut State) -> Result<()> {
        let Place::Device(range) = &mut st.place else {
            return Ok(());
        };
        if range.mapped_bytes() != 0 {
            return Ok(());
        }
        let span = range.len_bytes();
        if range.map(0, span).is_err() {
            self.backend.reclaim_vram(span, false);
            range.map(0, span)?;
        }
        if let Some(host) = st.host.as_ref() {
            range.copy_from_host(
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
    fn reclaim(&self, _bytes: usize, _idle: bool) -> Result<usize> {
        let Ok(mut st) = self.state.try_lock() else {
            return Ok(0);
        };
        if st.pins > 0 || !st.filled || self.backend.is_capturing_graph() {
            return Ok(0);
        }
        match self.unload(&mut st) {
            Err(e) if e.is::<UncountedHostCopy>() => Ok(0),
            result => result.map_err(|e| e.context("unloading resident weights")),
        }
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
        let place = if backend.computes_in_host_memory() {
            Place::InPlace(VmmAllocation::alloc_for(backend, bytes.max(1), dinkster_hal::PoolUse::Weights)?)
        } else {
            let mut range = VmmSpanRange::reserve(backend, bytes)?;
            let span = range.len_bytes();
            if range.map(0, span).is_err() {
                backend.reclaim_vram(span, false);
                range.map(0, span)?;
            }
            Place::Device(range)
        };
        let shared = Arc::new(Shared {
            backend: Arc::clone(backend),
            len: bytes,
            state: Mutex::new(State {
                place,
                host: None,
                pins: 0,
                filled: false,
                failed_wait: false,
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
        match &st.place {
            Place::Device(range) => range.copy_from_host(dst_offset, src, stream, false),
            Place::InPlace(mem) => mem.copy_from_host_async(dst_offset, src, stream),
        }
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
            st.place.as_ptr(),
        ))
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.0.len
    }

    /// Memory of the backend the weights hold now.
    pub fn mapped_bytes(&self) -> usize {
        self.0.state.lock().unwrap().place.mapped_bytes()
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
        match self.0.unload(&mut st) {
            // Beside an open managed call the weights stay where they are until their
            // host copy would be counted, and a park gives back nothing of them.
            Err(error) if error.is::<UncountedHostCopy>() => Ok(0),
            ended => ended,
        }
    }

    /// Puts the weights back on the device; returns the bytes they hold.
    pub fn resume(&self) -> Result<usize> {
        let mut st = self.0.state.lock().unwrap();
        self.0.load(&mut st)?;
        Ok(st.place.mapped_bytes())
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
        match &st.place {
            Place::Device(range) => range
                .copy_to_host(0, &mut out, pin.0.backend.dma_stream(), false)
                .unwrap(),
            Place::InPlace(mem) => mem.copy_to_host_sync(0, &mut out).unwrap(),
        }
        pin.0.backend.sync_dma().unwrap();
        out
    }

    /// Weights no pass is using give their memory to an allocation that would otherwise be
    /// refused and read back as loaded when next pinned, at the same address, from a host
    /// copy the host pool counts; pinned weights keep their memory.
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

        let host_pool = dinkster_hal::HostRamPool::global();
        let counted = host_pool.held_bytes();
        let big = VmmAllocation::alloc(&be, 4 * eighth).unwrap();
        assert!(a.is_unmapped() || b.is_unmapped());
        // The host copy a weight left behind is memory the host pool counts.
        assert!(host_pool.held_bytes() >= counted + len);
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

    /// Weights loaded without a grant that have no host copy yet keep their device memory
    /// while a managed call is open in the process: no admission would count the copy.
    /// Parked, or asked for room by an allocation, they give nothing back, the host
    /// pool holds what it held, and they read as loaded. Once the call has closed they
    /// leave as before, and with their host copy made they leave beside a later call too.
    #[test]
    fn weights_with_no_host_copy_stay_on_the_device_beside_a_managed_call() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let len = (be.vram_budget_bytes() - be.allocated_vram_bytes()) / 2;
        let weights = ResidentWeights::alloc(&be, len).unwrap();
        weights
            .copy_from_host_async(0, &pattern(3, len), be.compute_stream())
            .unwrap();
        be.sync_compute().unwrap();
        drop(weights.pin().unwrap());

        let host_pool = dinkster_hal::HostRamPool::global();
        host_pool.reset_stats();
        let held = (host_pool.held_bytes(), weights.mapped_bytes());
        let call = dinkster_hal::ManagedCall::open();
        assert_eq!(weights.park().unwrap(), 0);
        // More than is free beside the weights, which would have to give way for it.
        assert!(VmmAllocation::alloc(&be, len + len / 2).is_err());
        assert_eq!((host_pool.held_bytes(), weights.mapped_bytes()), held);
        assert_eq!(host_pool.stats().peak_held_host_bytes, held.0);
        drop(call);
        assert_eq!(read_back(&weights), pattern(3, len));

        assert!(weights.park().unwrap() > 0);
        assert!(host_pool.held_bytes() >= held.0 + len);
        drop(weights.pin().unwrap());
        let call = dinkster_hal::ManagedCall::open();
        assert!(weights.park().unwrap() > 0);
        drop(call);
        assert_eq!(read_back(&weights), pattern(3, len));
    }

    /// On a backend that computes in host memory the weights are filled and read where they
    /// are, and parking them frees nothing and moves nothing.
    #[test]
    fn weights_of_a_backend_that_computes_in_host_memory_stay_in_place() {
        let Ok(be) = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, 0) else {
            return;
        };
        let len = (3 << 20) + 123;
        let w = ResidentWeights::alloc(&be, len).unwrap();
        w.copy_from_host_async(0, &pattern(5, len), be.compute_stream())
            .unwrap();
        be.sync_compute().unwrap();
        let addr = w.pin().unwrap().as_ptr();
        assert_eq!(read_back(&w), pattern(5, len));
        assert_eq!(w.park().unwrap(), 0);
        assert!(!w.is_unmapped());
        assert_eq!(w.pin().unwrap().as_ptr(), addr);
        assert_eq!(read_back(&w), pattern(5, len));
    }
}
