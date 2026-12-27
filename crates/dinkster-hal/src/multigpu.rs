//! Multi-GPU Communication Clique (`dinkster-hal::multigpu`).
//.
//! Unifies:
//! 1. Direct CUDA VMM Peer-to-Peer (`cuCtxEnablePeerAccess` + `cuMemSetAccess`) across `2..=8` GPUs.
//! 2. Coherent `MappedPortableBuffer` (`cudaHostAllocPortable | cudaHostAllocMapped`) system-atomic
//!    barrier flags + 8-slot ring buffers so multi-GPU `AllReduce` and token `Broadcast` capture
//!    natively inside whole-model `CUgraph`s on both Linux and Windows (`0` `libnccl.so` dependency).
//! 3. High-bandwidth P2P / pinned-staging transfers for DiT `Guidance` (split-CFG), `Window`
//!    scatter-gather (with `58b51618`-style rank failure propagation), and `Ulysses` `AllToAll`.

use crate::{d2d_copy_async, d2d_peer_copy_async, CudaBackend, MappedPortableBuffer, PinnedHostBuffer, PoolUse, VmmAllocation};
use anyhow::{bail, Result};
use std::ffi::c_void;
use std::sync::Arc;

pub const MAX_WORKGROUP_RANKS: usize = 8;
pub const MGPU_RING_SLOTS: usize = 8;
pub const MGPU_FLAG_STRIDE_U64: usize = 16; // 128-byte cache-line isolation per rank

/// Shared communication clique across `world_size` (`1..=8`) GPU ranks in one Rust process.
pub struct MultiGpuCommClique {
    backends: Vec<Arc<CudaBackend>>,
    all_p2p: bool,
    /// Shared coherent mapped host flags:
    /// - `[0 .. 128)`: `ready_flags` (`8 * 16` `u64`s) for `1cta` AllReduce
    /// - `[128 .. 256)`: `ack_flags` (`8 * 16` `u64`s) for `1cta` AllReduce
    /// - `[256 .. 384)`: `barrier_ready_flags` (`8 * 16` `u64`s) for multi-CTA barrier
    /// - `[384 .. 392)`: `tok_ready_flag` (`u64`)
    /// - `[392 .. 408)`: `tok_ring` (`8` `i32`s)
    /// - `[408 .. 424)`: `rank_failure_flags` (`8` `u32`s, `0` = healthy, `1` = rank failed)
    ctrl_mapped: MappedPortableBuffer,
    // Host observers can still be polling when the last worker resets the control block.
    host_flags: std::sync::Mutex<()>,
    /// Per-rank local GPU sequence counters (`[0]=allreduce_seq, [1]=barrier_seq, [2]=tok_seq`).
    rank_seq_vmms: Vec<VmmAllocation>,
    /// 8-slot small-message AllReduce ring per rank (`MGPU_RING_SLOTS * small_ring_elems * 2` bytes).
    /// Backed by peer-mapped `VmmAllocation`s when `all_p2p` is true, or `MappedPortableBuffer`s otherwise!
    p2p_rings: Option<Vec<VmmAllocation>>,
    mapped_rings: Option<Vec<MappedPortableBuffer>>,
    ring_ptrs_dev: Vec<*mut c_void>,
    small_ring_stride_elems: usize,
    /// Large collective scratch buffer per rank (used for prefill AllReduce, Ulysses AllToAll, Guidance/Window gather).
    large_p2p_vmms: Option<Vec<VmmAllocation>>,
    large_mapped: Option<Vec<MappedPortableBuffer>>,
    large_ptrs_dev: Vec<*mut c_void>,
    large_cap_bytes: usize,
}

unsafe impl Send for MultiGpuCommClique {}
unsafe impl Sync for MultiGpuCommClique {}

impl MultiGpuCommClique {
    pub const CONTROL_BYTES: usize = 8192;
    pub const SEQUENCE_BYTES: usize = 4096;

    pub fn buffer_sizes(small_ring_elems: usize, large_cap_bytes: usize) -> (usize, usize) {
        let small_stride = ((small_ring_elems.max(1024) + 127) & !127).min(32768);
        let large_bytes = ((large_cap_bytes.max(1 << 20)) + 4095) & !4095;
        (MGPU_RING_SLOTS * small_stride * 2, large_bytes)
    }

    /// Initializes a Multi-GPU communication clique over `backends` (`1..=8` GPUs).
    /// - `small_ring_elems`: max BF16 elements per `1-CTA` `CUgraph`-capturable AllReduce (e.g. `16384`).
    /// - `large_cap_bytes`: per-rank high-bandwidth P2P buffer capacity for Ulysses `AllToAll` / Window gather (e.g. `64 MiB`).
    ///
    /// Two ranks may share a GPU only in a process that started CUDA with
    /// `CUDA_MODULE_LOADING=EAGER`; otherwise this fails, because a rank waiting in a kernel for
    /// the other rank on its GPU can wait forever while CUDA loads a kernel on first use.
    pub fn new(
        backends: Vec<Arc<CudaBackend>>,
        small_ring_elems: usize,
        large_cap_bytes: usize,
    ) -> Result<Arc<Self>> {
        Self::linked(backends, small_ring_elems, large_cap_bytes, true)
    }

    /// `new` for ranks that exchange through host memory whether or not their devices
    /// have peer access, as the ranks of devices without it do.
    pub fn through_host_memory(
        backends: Vec<Arc<CudaBackend>>,
        small_ring_elems: usize,
        large_cap_bytes: usize,
    ) -> Result<Arc<Self>> {
        Self::linked(backends, small_ring_elems, large_cap_bytes, false)
    }

    fn linked(
        backends: Vec<Arc<CudaBackend>>,
        small_ring_elems: usize,
        large_cap_bytes: usize,
        direct: bool,
    ) -> Result<Arc<Self>> {
        let world_size = backends.len();
        if world_size == 0 || world_size > MAX_WORKGROUP_RANKS {
            bail!("MultiGpuCommClique requires 1..={MAX_WORKGROUP_RANKS} GPUs, got {world_size}");
        }
        backends[0].bind_thread();
        let all_p2p = CudaBackend::enable_p2p_clique(&backends)? && direct;
        let ctrl_mapped = MappedPortableBuffer::alloc(Self::CONTROL_BYTES)?;
        ctrl_mapped.zero_host();

        let (small_bytes, large_bytes) = Self::buffer_sizes(small_ring_elems, large_cap_bytes);
        let small_stride = small_bytes / (MGPU_RING_SLOTS * 2);

        let mut rank_seq_vmms = Vec::with_capacity(world_size);
        for be in &backends {
            be.bind_thread();
            let seq_vmm = VmmAllocation::alloc_for(be, Self::SEQUENCE_BYTES, PoolUse::Exportable)?;
            seq_vmm.zero_async(be.compute_stream())?;
            be.sync_compute()?;
            rank_seq_vmms.push(seq_vmm);
        }

        let (p2p_rings, mapped_rings, ring_ptrs_dev) = if all_p2p {
            let mut vmms = Vec::with_capacity(world_size);
            let mut ptrs = Vec::with_capacity(world_size);
            for be in &backends {
                be.bind_thread();
                let v = VmmAllocation::alloc_for(be, small_bytes, PoolUse::Exportable)?;
                v.zero_async(be.compute_stream())?;
                v.grant_peer_access()?;
                be.sync_compute()?;
                ptrs.push(v.as_mut_ptr());
                vmms.push(v);
            }
            (Some(vmms), None, ptrs)
        } else {
            let mut bufs = Vec::with_capacity(world_size);
            let mut ptrs = Vec::with_capacity(world_size);
            for _ in 0..world_size {
                let m = MappedPortableBuffer::alloc(small_bytes)?;
                m.zero_host();
                ptrs.push(m.dev_ptr());
                bufs.push(m);
            }
            (None, Some(bufs), ptrs)
        };

        let (large_p2p_vmms, large_mapped, large_ptrs_dev) = if all_p2p {
            let mut vmms = Vec::with_capacity(world_size);
            let mut ptrs = Vec::with_capacity(world_size);
            for be in &backends {
                be.bind_thread();
                let v = VmmAllocation::alloc_for(be, large_bytes, PoolUse::Exportable)?;
                v.zero_async(be.compute_stream())?;
                v.grant_peer_access()?;
                be.sync_compute()?;
                ptrs.push(v.as_mut_ptr());
                vmms.push(v);
            }
            (Some(vmms), None, ptrs)
        } else {
            let mut bufs = Vec::with_capacity(world_size);
            let mut ptrs = Vec::with_capacity(world_size);
            for _ in 0..world_size {
                let m = MappedPortableBuffer::alloc(large_bytes)?;
                m.zero_host();
                ptrs.push(m.dev_ptr());
                bufs.push(m);
            }
            (None, Some(bufs), ptrs)
        };

        Ok(Arc::new(Self {
            backends,
            all_p2p,
            ctrl_mapped,
            host_flags: std::sync::Mutex::new(()),
            rank_seq_vmms,
            p2p_rings,
            mapped_rings,
            ring_ptrs_dev,
            small_ring_stride_elems: small_stride,
            large_p2p_vmms,
            large_mapped,
            large_ptrs_dev,
            large_cap_bytes: large_bytes,
        }))
    }

    /// Creates a clique over the first `num_gpus` visible CUDA devices, each with `per_gpu_budget_bytes`.
    pub fn from_visible_devices(num_gpus: usize, per_gpu_budget_bytes: usize, large_cap_bytes: usize) -> Result<Arc<Self>> {
        let avail = CudaBackend::device_count();
        if avail < num_gpus {
            bail!("Requested {num_gpus} GPUs, but only {avail} CUDA device(s) are visible");
        }
        let mut backends = Vec::with_capacity(num_gpus);
        for ord in 0..num_gpus {
            backends.push(CudaBackend::new_on_device(ord, per_gpu_budget_bytes)?);
        }
        Self::new(backends, 16384, large_cap_bytes)
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.backends.len()
    }

    #[inline]
    pub fn has_direct_p2p(&self) -> bool {
        self.all_p2p
    }

    /// Device memory the clique holds on the backend of `rank`: its sequence counters, and
    /// its ring and large buffer where peers map them. Buffers the ranks share through host
    /// memory are not on a device.
    pub fn mapped_bytes(&self, rank: usize) -> usize {
        let of = |held: &Option<Vec<VmmAllocation>>| {
            held.as_ref().map_or(0, |vmms| vmms[rank].mapped_bytes())
        };
        self.rank_seq_vmms[rank].mapped_bytes() + of(&self.p2p_rings) + of(&self.large_p2p_vmms)
    }

    #[inline]
    pub fn backend(&self, rank: usize) -> &Arc<CudaBackend> {
        &self.backends[rank]
    }

    #[inline]
    pub fn backends(&self) -> &[Arc<CudaBackend>] {
        &self.backends
    }

    #[inline]
    pub fn small_ring_stride_elems(&self) -> usize {
        self.small_ring_stride_elems
    }

    #[inline]
    pub fn large_cap_bytes(&self) -> usize {
        self.large_cap_bytes
    }

    #[inline]
    pub fn ring_ptrs_dev(&self) -> &[*mut c_void] {
        &self.ring_ptrs_dev
    }

    #[inline]
    pub fn large_ptrs_dev(&self) -> &[*mut c_void] {
        &self.large_ptrs_dev
    }

    #[inline]
    pub fn large_rank_ptr(&self, rank: usize) -> *mut c_void {
        self.large_ptrs_dev[rank]
    }

    /// Snapshot of rank zero's published short-reduction and barrier sequences.
    pub fn collective_progress(&self) -> (u64, u64) {
        let _lock = self.host_flags.lock().unwrap();
        let base = self.ctrl_mapped.host_ptr().cast::<u64>();
        unsafe { (base.read_volatile(), base.add(256).read_volatile()) }
    }

    /// Resets all GPU/host sequence counters and failure flags after draining the rank streams.
    pub fn reset_sequences_sync(&self) -> Result<()> {
        for be in &self.backends {
            be.bind_thread();
            be.sync_compute()?;
        }
        {
            let _lock = self.host_flags.lock().unwrap();
            self.ctrl_mapped.zero_host();
        }
        for (r, be) in self.backends.iter().enumerate() {
            be.bind_thread();
            self.rank_seq_vmms[r].zero_async(be.compute_stream())?;
            be.sync_compute()?;
        }
        let _ = (&self.p2p_rings, &self.mapped_rings, &self.large_p2p_vmms, &self.large_mapped);
        Ok(())
    }

    /// Release peers waiting in system barriers or short reductions, including ring reuse.
    pub fn mark_rank_failed(&self, rank: usize) {
        if rank < MAX_WORKGROUP_RANKS {
            let _lock = self.host_flags.lock().unwrap();
            unsafe {
                let flags = (self.ctrl_mapped.host_ptr() as *mut u64).add(408) as *mut u32;
                std::ptr::write_volatile(flags.add(rank), 1u32);
            }
        }
    }

    /// Checks whether any rank flagged a failure.
    pub fn any_rank_failed(&self) -> bool {
        let _lock = self.host_flags.lock().unwrap();
        unsafe {
            let flags = (self.ctrl_mapped.host_ptr() as *const u64).add(408) as *const u32;
            for r in 0..self.backends.len() {
                if std::ptr::read_volatile(flags.add(r)) != 0 {
                    return true;
                }
            }
            false
        }
    }

    /// Raw device pointers `(local_allreduce_seq, ready_flags, ack_flags)` for `dk_mgpu_allreduce_1cta_bf16`.
    #[inline]
    pub fn allreduce_1cta_ptrs(&self, rank: usize) -> (*mut u64, *mut u64, *mut u64) {
        unsafe {
            let seq = self.rank_seq_vmms[rank].as_mut_ptr() as *mut u64;
            let base = self.ctrl_mapped.dev_ptr() as *mut u64;
            (seq, base, base.add(128))
        }
    }

    /// Raw device pointers `(local_barrier_seq, barrier_ready_flags)` for `dk_mgpu_system_barrier`.
    #[inline]
    pub fn barrier_ptrs(&self, rank: usize) -> (*mut u64, *mut u64) {
        unsafe {
            let seq = (self.rank_seq_vmms[rank].as_mut_ptr() as *mut u64).add(8);
            let base = (self.ctrl_mapped.dev_ptr() as *mut u64).add(256);
            (seq, base)
        }
    }

    /// Raw device pointers `(local_tok_seq, tok_ready_flag, tok_ring_i32)` for `dk_mgpu_bcast_sampled_token`.
    #[inline]
    pub fn token_bcast_ptrs(&self, rank: usize) -> (*mut u64, *mut u64, *mut i32) {
        unsafe {
            let seq = (self.rank_seq_vmms[rank].as_mut_ptr() as *mut u64).add(16);
            let base_u64 = self.ctrl_mapped.dev_ptr() as *mut u64;
            let tok_ready = base_u64.add(384);
            let tok_ring = base_u64.add(392) as *mut i32;
            (seq, tok_ready, tok_ring)
        }
    }

    /// Transfers `bytes` asynchronously from `(src_ptr, src_rank)` to `(dst_ptr, dst_rank)` on `stream`,
    /// using direct `cuMemcpyPeerAsync` when P2P is active or a pinned host bounce buffer otherwise!
    pub unsafe fn copy_between_ranks(
        &self,
        dst_ptr: *mut c_void,
        dst_rank: usize,
        src_ptr: *const c_void,
        src_rank: usize,
        bytes: usize,
        bounce: Option<&mut PinnedHostBuffer>,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if dst_rank == src_rank {
            let be = &self.backends[dst_rank];
            be.bind_thread();
            d2d_copy_async(dst_ptr, src_ptr, bytes, be.compute_stream())?;
            return Ok(());
        }
        if self.all_p2p {
            let dst_be = &self.backends[dst_rank];
            let src_be = &self.backends[src_rank];
            src_be.bind_thread();
            src_be.sync_compute()?;
            dst_be.bind_thread();
            d2d_peer_copy_async(
                dst_ptr,
                dst_be,
                src_ptr,
                src_be,
                bytes,
                dst_be.compute_stream(),
            )?;
            return Ok(());
        }
        let mut owned_bounce;
        let pbuf: &mut PinnedHostBuffer = match bounce {
            Some(b) if b.as_slice().len() >= bytes => b,
            _ => {
                owned_bounce = PinnedHostBuffer::alloc(bytes)?;
                &mut owned_bounce
            }
        };
        let src_be = &self.backends[src_rank];
        src_be.bind_thread();
        let rc1 = (src_be.hal.memcpy_d2h_async)(
            pbuf.as_mut_ptr() as *mut c_void,
            src_ptr,
            bytes,
            src_be.compute_stream(),
        );
        if rc1 != 0 {
            bail!("copy_between_ranks D2H failed");
        }
        src_be.sync_compute()?;

        let dst_be = &self.backends[dst_rank];
        dst_be.bind_thread();
        let rc2 = (dst_be.hal.memcpy_h2d_async)(
            dst_ptr,
            pbuf.as_slice().as_ptr() as *const c_void,
            bytes,
            dst_be.compute_stream(),
        );
        if rc2 != 0 {
            bail!("copy_between_ranks H2D failed");
        }
        dst_be.sync_compute()
    }

    #[inline]
    fn mapped_host_ptr_for_dev(&self, ptr: *const c_void, bytes: usize) -> Option<*mut c_void> {
        let bufs = self.large_mapped.as_ref()?;
        let addr = ptr as usize;
        for m in bufs {
            let base = m.dev_ptr() as usize;
            let end = base.saturating_add(m.len_bytes());
            if addr >= base && addr.saturating_add(bytes) <= end {
                let off = addr - base;
                return Some(unsafe { m.host_ptr().add(off) as *mut c_void });
            }
        }
        None
    }

    /// Asynchronously transfers `bytes` from `(src_ptr, src_be)` on `transfer_stream` to
    /// `(dst_ptr, dst_be)` using intra-device `d2d_copy_async` when ordinals match, direct
    /// `d2d_peer_copy_async` when P2P is active, zero-alloc async UVA DMA when either endpoint
    /// lies in `MappedPortableBuffer` (`large_mapped`), or a pinned host bounce buffer otherwise.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn copy_between_backends_on_stream(
        &self,
        dst_ptr: *mut c_void,
        dst_be: &CudaBackend,
        src_ptr: *const c_void,
        src_be: &CudaBackend,
        bytes: usize,
        transfer_stream: *mut c_void,
        bounce: Option<&mut PinnedHostBuffer>,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let dst_mapped = self.mapped_host_ptr_for_dev(dst_ptr as *const c_void, bytes);
        let src_mapped = self.mapped_host_ptr_for_dev(src_ptr, bytes);
        match (dst_mapped, src_mapped) {
            (Some(_), Some(_)) => {
                // Both endpoints are `cudaHostAllocPortable | cudaHostAllocMapped` UVA pointers:
                // launch `dk_uva_stream_memcpy_async` directly on `transfer_stream` WITHOUT making
                // a failing `cudaMemcpyDeviceToDevice` runtime call (`0` host allocs, `0` CPU syncs!).
                src_be.bind_thread();
                #[cfg(dk_has_cuda_hal)]
                if src_be.kind == crate::BackendKind::Cuda {
                    extern "C" {
                        fn dk_uva_stream_memcpy_async(
                            dst: *mut c_void,
                            src: *const c_void,
                            bytes: usize,
                            stream: *mut c_void,
                        );
                    }
                    dk_uva_stream_memcpy_async(dst_ptr, src_ptr, bytes, transfer_stream);
                    return Ok(());
                }
                return d2d_copy_async(dst_ptr, src_ptr, bytes, transfer_stream);
            }
            (Some(dst_hp), None) => {
                // `src` is on `src_be` and `dst` is portable mapped host memory: async D2H on `transfer_stream`!
                src_be.bind_thread();
                let rc = (src_be.hal.memcpy_d2h_async)(dst_hp, src_ptr, bytes, transfer_stream);
                if rc != 0 {
                    bail!("copy_between_backends_on_stream mapped D2H failed");
                }
                return Ok(());
            }
            (None, Some(src_hp)) => {
                // `src` is portable mapped host memory and `dst` is on `dst_be`:
                // - When `transfer_stream` belongs to `dst_be` (`dst_be == src_be`), queue async
                //   `cudaMemcpyHostToDevice` directly on `transfer_stream`.
                // - When `transfer_stream` belongs to `src_be` (`dst_be != src_be`), `dst_ptr` is
                //   ONLY mapped in `dst_be`'s VMM context (`!all_p2p`), so we MUST NOT pass `src_be`'s
                //   `transfer_stream` to `dst_be`'s context! Instead, synchronize `transfer_stream` via
                //   a lightweight event and copy asynchronously on `dst_be.dma_stream()`.
                if dst_be.device_ordinal() == src_be.device_ordinal() {
                    dst_be.bind_thread();
                    let rc = (dst_be.hal.memcpy_h2d_async)(
                        dst_ptr,
                        src_hp as *const c_void,
                        bytes,
                        transfer_stream,
                    );
                    if rc != 0 {
                        bail!("copy_between_backends_on_stream mapped H2D failed");
                    }
                    return Ok(());
                }
                let ev = crate::GpuEvent::new_on(src_be)?;
                src_be.bind_thread();
                ev.record(transfer_stream)?;
                ev.synchronize()?;
                dst_be.bind_thread();
                let rc = (dst_be.hal.memcpy_h2d_async)(
                    dst_ptr,
                    src_hp as *const c_void,
                    bytes,
                    dst_be.dma_stream(),
                );
                if rc != 0 {
                    bail!("copy_between_backends_on_stream cross-device mapped H2D failed");
                }
                return dst_be.sync_dma();
            }
            (None, None) => {}
        }
        if dst_be.device_ordinal() == src_be.device_ordinal() {
            src_be.bind_thread();
            return d2d_copy_async(dst_ptr, src_ptr, bytes, transfer_stream);
        }
        if self.all_p2p {
            src_be.bind_thread();
            return d2d_peer_copy_async(dst_ptr, dst_be, src_ptr, src_be, bytes, transfer_stream);
        }
        let mut owned_bounce;
        let pbuf: &mut PinnedHostBuffer = match bounce {
            Some(b) if b.as_slice().len() >= bytes => b,
            _ => {
                owned_bounce = PinnedHostBuffer::alloc(bytes)?;
                &mut owned_bounce
            }
        };
        let ev = crate::GpuEvent::new_on(src_be)?;
        src_be.bind_thread();
        let rc1 = (src_be.hal.memcpy_d2h_async)(
            pbuf.as_mut_ptr() as *mut c_void,
            src_ptr,
            bytes,
            transfer_stream,
        );
        if rc1 != 0 {
            bail!("copy_between_backends_on_stream D2H failed");
        }
        ev.record(transfer_stream)?;
        ev.synchronize()?;
        dst_be.bind_thread();
        let rc2 = (dst_be.hal.memcpy_h2d_async)(
            dst_ptr,
            pbuf.as_slice().as_ptr() as *const c_void,
            bytes,
            dst_be.dma_stream(),
        );
        if rc2 != 0 {
            bail!("copy_between_backends_on_stream H2D failed");
        }
        dst_be.sync_dma()
    }
}

/// The error a rank returns when it stops because another rank of its pass failed.
#[derive(Debug, Clone, Copy)]
pub struct PeerRankFailedError;

impl std::fmt::Display for PeerRankFailedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "another rank of this multi-GPU pass failed")
    }
}

impl std::error::Error for PeerRankFailedError {}

/// Where the rank threads of one pass meet on the host. Each `wait` returns once every rank
/// has called it, like `std::sync::Barrier`, but returns an error as soon as a rank has
/// failed, so a rank that stopped early cannot leave the others waiting.
pub struct RankRendezvous {
    ranks: usize,
    state: std::sync::Mutex<RendezvousState>,
    changed: std::sync::Condvar,
}

struct RendezvousState {
    arrived: usize,
    meetings: u64,
    failed: bool,
}

impl RankRendezvous {
    pub fn new(ranks: usize) -> Self {
        Self {
            ranks,
            state: std::sync::Mutex::new(RendezvousState { arrived: 0, meetings: 0, failed: false }),
            changed: std::sync::Condvar::new(),
        }
    }

    pub fn wait(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.failed {
            return Err(PeerRankFailedError.into());
        }
        state.arrived += 1;
        if state.arrived == self.ranks {
            state.arrived = 0;
            state.meetings += 1;
            self.changed.notify_all();
            return Ok(());
        }
        let meeting = state.meetings;
        while state.meetings == meeting && !state.failed {
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if state.meetings == meeting {
            return Err(PeerRankFailedError.into());
        }
        Ok(())
    }

    fn fail(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).failed = true;
        self.changed.notify_all();
    }
}

thread_local! {
    /// The `RankPassGuard`s this thread holds.
    static RANK_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether this thread runs a rank of a pass whose ranks wait for each other in kernels:
/// it holds a `RankPassGuard`.
///
/// Such a thread must not give memory back to the driver between meeting its peers and
/// the end of the pass. A peer queues its whole pass without waiting for this thread, and
/// that can include a copy from or to this rank's device (`cuMemcpyPeerAsync`: Ring's key
/// and value transfers, the gather of the ranks' results) behind a kernel that waits for
/// work this thread has yet to queue. While such a copy is queued, `cudaHostUnregister`,
/// `cudaFreeHost` and `cudaFree` on this rank's device wait for it, so the thread waits
/// for the peer and the peer for the thread, and neither returns
/// (`benches/driver_calls_during_spin.cu` measures the calls). So the ranks meet inside
/// the first block their weight passes run, and a weight arena whose pass begins on such
/// a thread reads the blocks a placement left to the pass, and lets go of the buffers it
/// read them through, before it runs that block.
pub fn in_rank_pass() -> bool {
    RANK_PASSES.with(|held| held.get() > 0)
}

/// Held by a rank thread for the length of its pass, on that thread (`in_rank_pass`).
/// Dropped before `finish`, by an early return or a panic, it marks the rank failed on the
/// clique, which ends the waits of peers inside `dk_mgpu_system_barrier`, and on the
/// rendezvous, which ends their waits on the host.
pub struct RankPassGuard<'a> {
    clique: &'a MultiGpuCommClique,
    rendezvous: &'a RankRendezvous,
    rank: usize,
    finished: bool,
    /// Made and dropped on the rank's thread, which it marks.
    _on_the_ranks_thread: std::marker::PhantomData<*const ()>,
}

impl<'a> RankPassGuard<'a> {
    pub fn new(clique: &'a MultiGpuCommClique, rendezvous: &'a RankRendezvous, rank: usize) -> Self {
        RANK_PASSES.with(|held| held.set(held.get() + 1));
        Self { clique, rendezvous, rank, finished: false, _on_the_ranks_thread: std::marker::PhantomData }
    }

    pub fn finish(mut self) {
        self.finished = true;
    }
}

impl Drop for RankPassGuard<'_> {
    fn drop(&mut self) {
        RANK_PASSES.with(|held| held.set(held.get() - 1));
        if !self.finished {
            self.clique.mark_rank_failed(self.rank);
            self.rendezvous.fail();
            // Drain before releasing the pass's weight lease. The joined reset checks
            // every stream again and reports sync errors to the caller.
            let _ = self.clique.backend(self.rank).sync_compute();
        }
    }
}

#[cfg(test)]
mod rendezvous_tests {
    use super::RankRendezvous;

    #[test]
    fn a_wait_ends_with_an_error_when_a_rank_fails_instead_of_arriving() {
        let meet = RankRendezvous::new(3);
        std::thread::scope(|s| {
            let waiting: Vec<_> = (0..2).map(|_| s.spawn(|| meet.wait())).collect();
            std::thread::sleep(std::time::Duration::from_millis(50));
            meet.fail();
            for w in waiting {
                assert!(w.join().unwrap().is_err());
            }
        });
        assert!(meet.wait().is_err());
    }

    #[test]
    fn every_rank_passes_each_meeting_in_turn() {
        let meet = RankRendezvous::new(4);
        std::thread::scope(|s| {
            let ranks: Vec<_> = (0..4)
                .map(|_| s.spawn(|| (0..100).all(|_| meet.wait().is_ok())))
                .collect();
            for r in ranks {
                assert!(r.join().unwrap());
            }
        });
    }
}
