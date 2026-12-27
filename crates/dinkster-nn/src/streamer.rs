//! GPU VMM Block Residency, Hugepage Pinned Parking, and Chunked CUDA Graph Replay (`dinkster-nn::streamer`).

use super::*;
pub use crate::weight_arena::AddressLease;
use crate::shared_host::{
    checkpoint_slot, AccountedHostBuffer, CachedCheckpointEntry, DiskBlockRepacker,
    DiskSourceStamp, HostSliceHandle, SharedCheckpointKey, SharedHostWeights,
};
use crate::weight_arena::{PagingScope, SharedArena, WeightArena};
use anyhow::Context as _;

enum ResidentStorage {
    Arena {
        arena: Option<VmmAllocation>,
        arena_count: usize,
        stride: usize,
        extra: Vec<VmmAllocation>,
    },
    /// Resident blocks packed tightly into consecutive chunks, each no larger than the backend's
    /// `max_single_alloc_bytes()`; `locs[i]` is block `i`'s `(chunk, byte offset)`.
    VarArena {
        arenas: Vec<VmmAllocation>,
        locs: Vec<(usize, usize)>,
    },
    Blocks(Vec<VmmAllocation>),
    /// Every block at a fixed address in one paged range; see `weight_arena`.
    Paged(Arc<SharedArena>),
    /// Every block read where it was packed, on a backend that computes in host memory.
    Host(HostBlocks),
}

/// A model's blocks on a backend that computes in host memory. The packed host copy that
/// other backends keep beside their device memory is the only copy here, and the kernels
/// read it in place.
///
/// A block's buffer is held only while a pass or a `ResidentPtrs` reads it. Between passes
/// `HostRamPool` may give any block back to the host, and the next pass packs it again from
/// the checkpoint.
struct HostBlocks {
    host: Arc<SharedHostWeights>,
    held: Arc<Mutex<HeldHostBlocks>>,
}

#[derive(Default)]
struct HeldHostBlocks {
    readers: usize,
    /// Each block's buffer while `readers > 0`; `None` for a block that packed to nothing.
    views: Vec<Option<HostSliceHandle>>,
}

/// Keeps the buffers of a `HostBlocks` in host memory, at their addresses, until dropped.
struct HostBlocksHold(Arc<Mutex<HeldHostBlocks>>);

impl Drop for HostBlocksHold {
    fn drop(&mut self) {
        let mut held = self.0.lock().unwrap();
        held.readers -= 1;
        if held.readers == 0 {
            held.views.clear();
        }
    }
}

impl HostBlocks {
    fn new(host: Arc<SharedHostWeights>) -> Self {
        Self {
            host,
            held: Arc::default(),
        }
    }

    /// Brings every block into host memory, packing again from the checkpoint those given
    /// back since the last pass, and keeps them there while the returned value lives.
    fn hold(&self) -> Result<HostBlocksHold> {
        let mut held = self.held.lock().unwrap();
        if held.readers == 0 {
            // Two CPU handles may start together after eviction. Only one should rebuild the blocks.
            let _save = self.host.lock_save();
            let n = self.host.num_blocks();
            let whole: Vec<(usize, usize, usize)> =
                (0..n).map(|i| (i, 0, self.host.packed_len(i))).collect();
            // Blocks given back are packed side by side here; one given back between this
            // call and its view below is packed again by `host_slices`.
            self.host.ensure_ranges_in_ram(&whole)?;
            held.views = whole
                .iter()
                .map(|&(i, _, len)| {
                    let mut views = self.host.host_slices(i, 0, len)?;
                    if views.len() > 1 {
                        bail!(
                            "weight block {i} is in {} host buffers and cannot be read in place",
                            views.len()
                        );
                    }
                    Ok(views.pop())
                })
                .collect::<Result<_>>()?;
        }
        held.readers += 1;
        Ok(HostBlocksHold(Arc::clone(&self.held)))
    }

    fn block_ptr(&self, i: usize) -> *const c_void {
        match self.held.lock().unwrap().views.get(i) {
            Some(Some(view)) => view.as_ptr() as *const c_void,
            Some(None) => std::ptr::NonNull::<u8>::dangling().as_ptr() as *const c_void,
            None => panic!("weight block {i} is read in place in host memory outside a pass"),
        }
    }
}

/// Splits blocks of sizes `aligned_caps` into consecutive chunks of whole blocks, each at most
/// `limit` bytes unless a single block is larger. Returns each chunk's size and each block's
/// `(chunk, byte offset)`.
fn plan_arena_chunks(aligned_caps: &[usize], limit: usize) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut chunks: Vec<usize> = Vec::new();
    let mut locs = Vec::with_capacity(aligned_caps.len());
    for &cap in aligned_caps {
        let n = chunks.len();
        match chunks.last_mut() {
            Some(last) if *last + cap <= limit => {
                locs.push((n - 1, *last));
                *last += cap;
            }
            _ => {
                locs.push((n, 0));
                chunks.push(cap);
            }
        }
    }
    (chunks, locs)
}

fn arena_chunk_limit(backend: &Arc<CudaBackend>) -> usize {
    let hw_limit = backend.max_single_alloc_bytes();
    if backend.memory_telemetry().is_integrated {
        // Bound unified-memory resident chunks to 2 GiB so incremental park/resume releases
        // physical DRAM per chunk instead of holding a duplicate whole-model copy.
        hw_limit.min(2 << 30)
    } else {
        hw_limit
    }
}

/// Allocates the resident chunks for blocks of sizes `aligned_caps`.
fn alloc_var_arena(
    backend: &Arc<CudaBackend>,
    aligned_caps: &[usize],
) -> Result<(Vec<VmmAllocation>, Vec<(usize, usize)>)> {
    let (chunks, locs) = plan_arena_chunks(aligned_caps, arena_chunk_limit(backend));
    let arenas = chunks
        .iter()
        .map(|&bytes| VmmAllocation::alloc(backend, bytes))
        .collect::<Result<Vec<_>>>()?;
    Ok((arenas, locs))
}

impl ResidentStorage {
    #[inline]
    fn block_ptr(&self, i: usize) -> *const c_void {
        match self {
            ResidentStorage::Arena {
                arena,
                arena_count,
                stride,
                extra,
            } => {
                if i < *arena_count {
                    arena.as_ref().unwrap().ptr_offset(i * *stride) as *const c_void
                } else {
                    extra[i - *arena_count].as_ptr()
                }
            }
            ResidentStorage::VarArena { arenas, locs } => {
                let (c, off) = locs[i];
                arenas[c].ptr_offset(off) as *const c_void
            }
            ResidentStorage::Blocks(v) => v[i].as_ptr(),
            ResidentStorage::Paged(a) => a.0.lock().unwrap().block_ptr(i),
            ResidentStorage::Host(h) => h.block_ptr(i),
        }
    }
}

/// `DK_BLOCK_GRAPHS=0` runs every block without capturing or replaying a graph, to measure
/// what the graphs are worth.
fn block_graphs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Replaying a captured block bypasses per-call eligibility and dispatch reporting.
    crate::current_attention_step_context().schedule.is_none()
        && *ENABLED.get_or_init(|| std::env::var("DK_BLOCK_GRAPHS").as_deref() != Ok("0"))
}

/// Ends the arena's pass when the run that started it returns.
struct ArenaPass(Arc<SharedArena>);

impl Drop for ArenaPass {
    fn drop(&mut self) {
        self.0 .0.lock().unwrap().end_pass();
    }
}

/// A pass over a model's blocks in order, for a model whose pass cannot be written as one
/// closure a block, as `BlockStreamer::run_all` takes it. See `BlockStreamer::begin_pass`.
pub struct BlockPass {
    arena: Arc<SharedArena>,
    _stem: Option<ResidentPtrs>,
    /// Lets the operations of a block streamed by operation announce their weights; set
    /// before `_pass`, so it is dropped first.
    _paging: Option<PagingScope>,
    _pass: ArenaPass,
    compute_stream: *mut c_void,
    /// The block the work being queued reads.
    open: Option<usize>,
}

impl BlockPass {
    /// Returns the address of block `i`, readable by work queued on the compute stream from
    /// now until the next call. Blocks are asked for in ascending order, each once.
    pub fn block(&mut self, i: usize) -> Result<*const c_void> {
        let mut a = self.arena.0.lock().unwrap();
        if let Some(prev) = self.open.replace(i) {
            a.done(prev, self.compute_stream)?;
        }
        a.acquire(i, self.compute_stream)
    }

    /// Ends the pass once the work that reads the last block is queued.
    pub fn finish(mut self) -> Result<()> {
        match self.open.take() {
            Some(last) => self.arena.0.lock().unwrap().done(last, self.compute_stream),
            None => Ok(()),
        }
    }
}

const MAX_GRAPH_BUCKETS: usize = 8;
const PREFIX_GRAPH_CHUNK_BLOCKS: usize = 8;

pub(crate) struct GraphBucket {
    pub(crate) sig: u64,
    pub(crate) last_used: u64,
    pub(crate) unwarmed_cudnn: bool,
    pub(crate) resident_prefix_chunks: Option<(usize, Vec<CudaGraph>)>,
    pub(crate) resident_prefix_failed: bool,
    pub(crate) graphs: Vec<Option<CudaGraph>>,
}

impl GraphBucket {
    pub(crate) fn new(sig: u64, tick: u64, num_blocks: usize) -> Self {
        let mut graphs = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            graphs.push(None);
        }
        Self {
            sig,
            last_used: tick,
            unwarmed_cudnn: true,
            resident_prefix_chunks: None,
            resident_prefix_failed: false,
            graphs,
        }
    }
}

/// Blocks held on the heap, which the pool counts for as long as this holds them.
#[derive(Default)]
struct CountedBlobs(Vec<Vec<u8>>);

impl CountedBlobs {
    fn new(blobs: Vec<Vec<u8>>) -> Self {
        let held = Self(blobs);
        dinkster_hal::HostRamPool::global().note_alloc(held.bytes());
        held
    }

    fn bytes(&self) -> usize {
        self.0.iter().map(Vec::len).sum()
    }
}

impl std::ops::Deref for CountedBlobs {
    type Target = [Vec<u8>];

    fn deref(&self) -> &[Vec<u8>] {
        &self.0
    }
}

impl Drop for CountedBlobs {
    fn drop(&mut self) {
        dinkster_hal::HostRamPool::global().note_free(self.bytes());
    }
}

/// The bytes one host buffer of `bytes` maps: whole huge pages.
fn host_mapping_bytes(bytes: usize) -> usize {
    bytes.max(4096).next_multiple_of(2 << 20)
}

/// Whether the host pool has room to page-lock a buffer that a model holds on the host for
/// as long as it is loaded, and that the model was admitted for whole as `admitted`: beside
/// the pool's floor, what other running work was admitted to allocate, and the models that
/// are loading, after idle copies have given way. The system cannot page out what is
/// page-locked, so without that room the bytes are held on the heap.
/// `DK_DISABLE_PINNED_OFFLOAD=1` says there is none.
fn host_has_room_to_lock(admitted: &dinkster_hal::RequiredHostBytes) -> bool {
    if admitted.bytes() == 0
        || std::env::var("DK_DISABLE_PINNED_OFFLOAD").as_deref() == Ok("1")
    {
        return false;
    }
    let pool = dinkster_hal::HostRamPool::global();
    // What the pool has admitted counts this buffer once, with every other admission.
    let required = pool.required_bytes();
    pool.compute_tier2_shortfall(required.saturating_add(pool.expected_load_bytes())) == 0
}

pub(crate) enum ContextPassKind<'a> {
    ParallelResident {
        arena_id: usize,
        arena_epoch: u64,
        ws_ptr: usize,
        block_ptrs: Vec<*const c_void>,
        _lease: AddressLease,
    },
    SerializedPaged {
        _gpu_lock: dinkster_hal::StreamingPassGuard<'a>,
        arena: Arc<SharedArena>,
        arena_id: usize,
        arena_epoch: u64,
        ws_ptr: usize,
    },
    /// On a backend that computes in host memory: every block held where it was packed for
    /// the length of the pass.
    HostInPlace { ws_ptr: usize, blocks: ResidentPtrs },
}

/// Guard holding either a lock-free `AddressLease` for parallel dual-stream resident execution or
/// the device's `lock_streaming_pass()` mutex for step-interleaved streaming / tight-VRAM passes,
/// along with any attached stem weights kept resident across the pass.
pub struct ContextPassGuard<'a> {
    pub(crate) kind: ContextPassKind<'a>,
    pub(crate) stem_ptrs: Option<ResidentPtrs>,
}

impl<'a> ContextPassGuard<'a> {
    #[inline]
    pub fn ws_ptr(&self) -> usize {
        match &self.kind {
            ContextPassKind::ParallelResident { ws_ptr, .. } => *ws_ptr,
            ContextPassKind::SerializedPaged { ws_ptr, .. } => *ws_ptr,
            ContextPassKind::HostInPlace { ws_ptr, .. } => *ws_ptr,
        }
    }

    #[inline]
    pub fn is_parallel_resident(&self) -> bool {
        matches!(self.kind, ContextPassKind::ParallelResident { .. })
    }

    #[inline]
    pub fn stem_ptr(&self, idx: usize) -> Option<*const c_void> {
        self.stem_ptrs.as_ref().and_then(|p| p.get(idx).copied())
    }

    #[inline]
    pub fn stem_ptr0(&self) -> Result<*const c_void> {
        self.stem_ptr(0)
            .ok_or_else(|| anyhow::anyhow!("BlockStreamer has no attached stem block 0"))
    }

    /// Completes one pass: in serialized streaming/tight-VRAM mode, synchronizes the lane's
    /// compute stream and marks `ctx.ws` idle BEFORE releasing `_gpu_lock` so a concurrent
    /// workflow waiting on the same GPU can reclaim `ctx.ws`'s pages cleanly if needed.
    pub fn finish_pass(self, ctx: &mut crate::ExecutionContext) -> Result<()> {
        let Self { kind, stem_ptrs } = self;
        drop(stem_ptrs);
        match kind {
            ContextPassKind::ParallelResident { .. } => Ok(()),
            ContextPassKind::SerializedPaged { .. } | ContextPassKind::HostInPlace { .. } => {
                ctx.backend().sync_compute()?;
                ctx.leave_workspace_idle();
                Ok(())
            }
        }
    }
}

/// Completes a block in `buf` that a pack only laid out (`SliceBlobWriter::for_layout`)
/// and that is wanted whole after all: `buf` holds what the pack function produced, and
/// the rest is read from the checkpoint `st`. Only a reservation the pack function makes
/// when asked takes a second call of it, `pack_again`. Returns what the pack reserved.
fn complete_laid_out(
    st: &SafetensorsFile,
    buf: &mut [u8],
    part: crate::PartPacked,
    pack_again: impl FnOnce(&mut SliceBlobWriter<'_>) -> Result<()>,
) -> Result<PackTrace> {
    let len = part.len;
    let mut held = part.wrote;
    for (r, file_off) in &part.left.in_file {
        let src = st
            .mapped_range(*file_off..*file_off + r.len())
            .context("the checkpoint is shorter than the block laid out from it")?;
        let dst = buf.get_mut(r.clone()).context("a block was laid out past its size")?;
        par_copy_bytes(dst, src);
        crate::add_range(&mut held, r.clone());
    }
    let mut trace = part.trace;
    if !crate::range_is_covered(&held, &(0..len)) {
        let mut sw = SliceBlobWriter::for_part(buf, 0, 0..len, held.clone());
        pack_again(&mut sw)?;
        let again = sw.finish_part();
        if again.len != len {
            bail!("a block packed a second time changed size from {len} to {}", again.len);
        }
        for r in again.wrote {
            crate::add_range(&mut held, r);
        }
        trace = again.trace;
    }
    if !crate::range_is_covered(&held, &(0..len)) {
        bail!("a block of {len} bytes was packed with bytes missing");
    }
    Ok(trace)
}

pub(crate) fn ensure_graph_bucket_in(
    graph_buckets: &mut Vec<GraphBucket>,
    graph_tick: &mut u64,
    sig: u64,
    num_blocks: usize,
) -> usize {
    *graph_tick = graph_tick.wrapping_add(1);
    let tick = *graph_tick;
    if let Some(pos) = graph_buckets.iter().position(|b| b.sig == sig) {
        graph_buckets[pos].last_used = tick;
        return pos;
    }
    if graph_buckets.len() >= MAX_GRAPH_BUCKETS {
        let lru_pos = graph_buckets
            .iter()
            .enumerate()
            .min_by_key(|(_, b)| b.last_used)
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        graph_buckets[lru_pos] = GraphBucket::new(sig, tick, num_blocks);
        return lru_pos;
    }
    let pos = graph_buckets.len();
    graph_buckets.push(GraphBucket::new(sig, tick, num_blocks));
    pos
}
/// Multi-Bucket `CUgraph` Replay, and Window-Fused Multimodal Context Window Streaming (`run_windows`).
/// The device address of every block of a fully resident model. See
/// `BlockStreamer::all_resident_ptrs`.
pub struct ResidentPtrs {
    ptrs: Vec<*const c_void>,
    _lease: Option<AddressLease>,
    _host: Option<HostBlocksHold>,
}

// The addresses are the backend's: this value reads through none of them.
unsafe impl Send for ResidentPtrs {}
unsafe impl Sync for ResidentPtrs {}

impl std::ops::Deref for ResidentPtrs {
    type Target = Vec<*const c_void>;
    fn deref(&self) -> &Self::Target {
        &self.ptrs
    }
}

/// Where a streamer's blocks are at one moment: how many are whole on the device, and
/// whether the others are read block by block or one operation at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightPlacement {
    pub blocks: usize,
    pub resident_blocks: usize,
    pub by_operation: bool,
    pub device_bytes: usize,
}

pub struct BlockStreamer {
    backend: Arc<CudaBackend>,
    num_blocks: usize,
    num_resident: usize,
    resident_storage: ResidentStorage,
    stream_slots: Vec<VmmAllocation>,
    // The host pool counts every buffer the staging-slot streamer holds on the host: the two
    // buffers blocks pass through, the blocks the device does not hold, and the parked mirror.
    host_slots: Option<[AccountedHostBuffer; 2]>,
    offloaded_pinned: Option<(AccountedHostBuffer, Vec<(usize, usize)>)>,
    /// The blocks the device does not hold, when the host has no room to page-lock them.
    offloaded_blobs: CountedBlobs,
    /// Full `0..num_blocks` 2 MiB hugepage pinned host mirror populated on first `park_to_pinned_host()`,
    /// enabling `< 0.2 ms` subsequent `cuMemUnmap` parks and zero-disk PCIe DMA `resume_from_pinned_host()`.
    parked_mirror: Option<(AccountedHostBuffer, Vec<(usize, usize)>, bool)>,
    dma_done: [GpuEvent; 3],
    compute_done: [GpuEvent; 3],
    graph_buckets: Vec<GraphBucket>,
    graph_tick: u64,
    residency_epoch: u64,
    skip_next_entry_govern: bool,
    /// The arena's epoch this streamer's graphs and `num_resident` were taken at.
    arena_epoch: u64,
    _cached_checkpoint: Option<Arc<CachedCheckpointEntry>>,
    /// Optional non-block stem/embed/final-head weights attached to this streamer so models
    /// own a single `BlockStreamer` that holds stem weights resident across passes automatically.
    stem: Option<Box<BlockStreamer>>,
}

/// The error of a managed load on a device that can hold a model's blocks only outside a
/// weight arena: one that does not map pages, or shares its memory with the host. There
/// the blocks' device memory states no use, and a model that is parked leaves a mirror
/// of every block on the host that no call's layout counted.
#[derive(Debug)]
pub struct ManagedBackingUnavailable {
    pub device_ordinal: usize,
}

impl std::fmt::Display for ManagedBackingUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Device {} is under managed execution and cannot hold weights in a weight arena, \
             which a managed load needs",
            self.device_ordinal
        )
    }
}

impl std::error::Error for ManagedBackingUnavailable {}

/// Why weights that were loaded without a grant stay on their device while a managed call
/// is open in the process: taking them off would copy `bytes` of them to the host, and
/// no admission counted the copy. Nothing has left the device or reached the host when
/// this is returned. A park does not fail with it: the weights it cannot take off for
/// free stay where they are, whole, and it reports the device memory the rest gave back.
/// They leave once the call has closed.
#[derive(Debug)]
pub struct UncountedHostCopy {
    pub bytes: usize,
}

impl std::fmt::Display for UncountedHostCopy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "A managed call is open: taking this model, which was loaded without a grant, \
             off its device would copy {} bytes to the host that no grant counted",
            self.bytes
        )
    }
}

impl std::error::Error for UncountedHostCopy {}

/// Whether a copy to the host of weights on `backend` would be counted by no admission:
/// its models were loaded without a grant and a managed call is open in the process.
pub(crate) fn host_copy_is_uncounted(backend: &CudaBackend) -> bool {
    !backend.is_managed() && dinkster_hal::managed_call_open()
}

impl BlockStreamer {
    pub fn uses_weight_arena(backend: &Arc<CudaBackend>) -> bool {
        #[cfg(test)]
        if tests::NO_WEIGHT_ARENA.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        !backend.computes_in_host_memory()
            && backend.pool().maps_pages(backend)
            && !backend.memory_telemetry().is_integrated
    }

    /// Refuses a load on a backend under managed execution that would hold the blocks
    /// outside a weight arena (`ManagedBackingUnavailable`), before the checkpoint is
    /// opened or a buffer is made for it. A backend that computes in host memory holds
    /// them in place, and a load on a backend no grant was given is as it was.
    pub fn ensure_managed_backing(backend: &Arc<CudaBackend>) -> Result<()> {
        if backend.is_managed()
            && !backend.computes_in_host_memory()
            && !Self::uses_weight_arena(backend)
        {
            let device_ordinal = backend.device_ordinal();
            return Err(ManagedBackingUnavailable { device_ordinal }.into());
        }
        Ok(())
    }

    /// Streams resident blocks `0..num_resident` directly from `.safetensors` mmap into `ping_pong` -> GPU VMM
    /// (0 heap `Vec<u8>` allocations for resident blocks) and packs offloaded blocks `num_resident..num_blocks`
    /// directly into a contiguous `PinnedHostBuffer` when host RAM permits!
    pub fn build_streaming<Spec, PackPinned, PackVec>(
        backend: &Arc<CudaBackend>,
        num_blocks: usize,
        block_cap_bytes: usize,
        headroom_bytes: usize,
        pack_into_pinned: PackPinned,
        pack_offloaded_vec: PackVec,
    ) -> Result<(Vec<Spec>, Self)>
    where
        Spec: Send,
        PackPinned: Fn(usize, &mut SliceBlobWriter<'_>) -> Result<Spec> + Sync,
        PackVec: Fn(usize) -> Result<(Spec, Vec<u8>)> + Sync,
    {
        let caps = vec![block_cap_bytes; num_blocks];
        Self::build_streaming_with_caps(
            backend,
            &caps,
            headroom_bytes,
            pack_into_pinned,
            pack_offloaded_vec,
        )
    }

    /// Heterogeneous-block variant of `build_streaming` (e.g. `Flux` MMDiT DoubleStream + SingleStream blocks),
    /// packing resident blocks tightly into one contiguous `VmmAllocation` arena and respecting both
    /// `vram_budget_bytes()` and real-time `free_hardware_vram_bytes()` when co-resident with PyTorch!
    pub fn build_streaming_with_caps<Spec, PackPinned, PackVec>(
        backend: &Arc<CudaBackend>,
        block_caps_bytes: &[usize],
        headroom_bytes: usize,
        pack_into_pinned: PackPinned,
        pack_offloaded_vec: PackVec,
    ) -> Result<(Vec<Spec>, Self)>
    where
        Spec: Send,
        PackPinned: Fn(usize, &mut SliceBlobWriter<'_>) -> Result<Spec> + Sync,
        PackVec: Fn(usize) -> Result<(Spec, Vec<u8>)> + Sync,
    {
        Self::ensure_managed_backing(backend)?;
        let num_blocks = block_caps_bytes.len();
        let gran = backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
        let aligned_caps: Vec<usize> = block_caps_bytes.iter().map(|&c| align_vmm(c)).collect();
        let total_all_aligned: usize = aligned_caps.iter().sum();

        let avail = backend.free_device_bytes().saturating_sub(headroom_bytes);

        if let Some(built) = Self::build_host_in_place(backend, block_caps_bytes, &pack_into_pinned)? {
            return Ok(built);
        }
        if let Some(built) = Self::build_paged(
            backend,
            block_caps_bytes,
            &aligned_caps,
            avail,
            false,
            &pack_into_pinned,
        )? {
            return Ok(built);
        }

        let (num_resident, num_slots, slot_aligned) = if total_all_aligned <= avail {
            (num_blocks, 0usize, 0usize)
        } else {
            let mut suffix_max = vec![gran; num_blocks + 1];
            for i in (0..num_blocks).rev() {
                suffix_max[i] = aligned_caps[i].max(suffix_max[i + 1]);
            }
            if avail < 2 * suffix_max[0] {
                bail!(
                    "VRAM budget too tight even for 2 block staging slots: avail={:.2} MiB, need={:.2} MiB",
                    avail as f64 / 1048576.0,
                    (2 * suffix_max[0]) as f64 / 1048576.0
                );
            }
            let mut prefix_sum = 0usize;
            let mut best_res = 0usize;
            let mut best_res_prefix = 0usize;
            for r in 0..num_blocks {
                prefix_sum += aligned_caps[r];
                let tail_slot = suffix_max[r + 1];
                if r + 1 < num_blocks && prefix_sum + 2 * tail_slot <= avail {
                    best_res = r + 1;
                    best_res_prefix = prefix_sum;
                }
            }
            let s_align = suffix_max[best_res];
            let rem_after_res = avail.saturating_sub(best_res_prefix);
            let k_slots = if num_blocks - best_res >= 3 && rem_after_res >= 3 * s_align {
                3usize
            } else {
                2usize
            };
            (best_res, k_slots, s_align)
        };

        let mut stream_slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            stream_slots.push(VmmAllocation::alloc(backend, slot_aligned)?);
        }

        let max_raw_cap = block_caps_bytes
            .iter()
            .copied()
            .max()
            .unwrap_or(4096)
            .max(4096);
        let dma_done = [
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
        ];
        let compute_done = [
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
        ];
        let mut ping_pong = [
            AccountedHostBuffer::pinned(max_raw_cap)?,
            AccountedHostBuffer::pinned(max_raw_cap)?,
        ];

        let dma_stream = backend.dma_stream();
        let mut specs = Vec::with_capacity(num_blocks);
        // Resident blocks share as few VMM allocations as the backend allows (one on CUDA: 1
        // cuMemCreate/cuMemMap/cuMemUnmap instead of 56).
        let (arenas, locs) = alloc_var_arena(backend, &aligned_caps[..num_resident])?;

        for idx in 0..num_resident {
            let p = idx % 2;
            if idx >= 2 {
                dma_done[p].synchronize()?;
            }
            let cap_i = block_caps_bytes[idx];
            let (sp, written_len) = {
                let mut sw = SliceBlobWriter::new(&mut ping_pong[p].as_mut_slice()[..cap_i]);
                let sp = pack_into_pinned(idx, &mut sw)?;
                (sp, sw.len())
            };
            let (c, off) = locs[idx];
            arenas[c].copy_from_host_async(
                off,
                &ping_pong[p].as_slice()[..written_len],
                dma_stream,
            )?;
            dma_done[p].record(dma_stream)?;
            specs.push(sp);
        }

        let mut offloaded_pinned = None;
        let mut offloaded_blobs = CountedBlobs::default();
        let mut need_host_slots = false;

        if num_resident < num_blocks {
            // Precompute strictly disjoint 256-byte-aligned `[off_i .. off_i + cap_i]` slices
            // so all Rayon worker threads can fault 2 MiB HugePages and pack weights concurrently
            // while `dma_stream` finishes transferring the tail resident blocks!
            let mut slice_layout = Vec::with_capacity(num_blocks - num_resident);
            let mut total_offload_cap = 0usize;
            for &c in &block_caps_bytes[num_resident..] {
                let cap_i = (c + 255) & !255;
                slice_layout.push((total_offload_cap, cap_i));
                total_offload_cap += cap_i;
            }
            // The model runs from these blocks on the host for as long as it is loaded, so
            // idle copies give way to them.
            let admitted = dinkster_hal::HostRamPool::global()
                .admit_required(host_mapping_bytes(total_offload_cap));
            let huge_opt = if total_offload_cap > 0 && host_has_room_to_lock(&admitted) {
                PinnedHostBuffer::alloc_huge_unpinned(total_offload_cap)
                    .ok()
                    .map(AccountedHostBuffer::owned)
            } else {
                None
            };
            if let Some(pbuf) = &huge_opt {
                admitted.note_allocated(pbuf.accounted_bytes());
            }

            if let Some(mut pbuf) = huge_opt {
                let base_addr = pbuf.as_mut_ptr() as usize;
                let packed_tail: Vec<(Spec, usize, usize)> = slice_layout
                    .into_par_iter()
                    .enumerate()
                    .map(|(rel_i, (off_i, cap_i))| {
                        let idx = num_resident + rel_i;
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut((base_addr + off_i) as *mut u8, cap_i)
                        };
                        let mut sw = SliceBlobWriter::new(dst);
                        let sp = pack_into_pinned(idx, &mut sw)?;
                        Ok((sp, off_i, sw.len()))
                    })
                    .collect::<Result<Vec<_>>>()?;

                let registered = if backend.memory_telemetry().is_integrated {
                    false
                } else {
                    pbuf.try_register_cuda()
                };
                backend.sync_dma()?;
                let mut spans = Vec::with_capacity(packed_tail.len());
                for (sp, off_i, wlen) in packed_tail {
                    specs.push(sp);
                    spans.push((off_i, wlen));
                }
                offloaded_pinned = Some((pbuf, spans));
                let host_slots = if registered {
                    drop(ping_pong);
                    None
                } else {
                    // Under Windows/WSL2 WDDM NonLocal aperture limits, keep the 2 MiB-aligned
                    // VirtualAlloc/mmap backing store unregistered (0 heap clones!) and stream
                    // blocks through the 2 small pinned `ping_pong` DMA slots.
                    Some(ping_pong)
                };
                return Ok((
                    specs,
                    Self {
                        backend: Arc::clone(backend),
                        num_blocks,
                        num_resident,
                        resident_storage: ResidentStorage::VarArena { arenas, locs },
                        stream_slots,
                        host_slots,
                        offloaded_pinned,
                        offloaded_blobs,
                        parked_mirror: None,
                        dma_done,
                        compute_done,
                        graph_buckets: Vec::new(),
                        graph_tick: 0,
                        residency_epoch: 0,
                        skip_next_entry_govern: false,
                        arena_epoch: 0,
                        _cached_checkpoint: None,
                        stem: None,
                    },
                ));
            } else {
                need_host_slots = true;
                let tail: Vec<(Spec, Vec<u8>)> = (num_resident..num_blocks)
                    .into_par_iter()
                    .map(&pack_offloaded_vec)
                    .collect::<Result<Vec<_>>>()?;
                let mut blobs = Vec::with_capacity(tail.len());
                for (sp, bl) in tail {
                    specs.push(sp);
                    blobs.push(bl);
                }
                offloaded_blobs = CountedBlobs::new(blobs);
                admitted.note_allocated(usize::MAX);
            }
        }
        backend.sync_dma()?;

        let host_slots = if need_host_slots {
            Some(ping_pong)
        } else {
            drop(ping_pong);
            None
        };

        Ok((
            specs,
            Self {
                backend: Arc::clone(backend),
                num_blocks,
                num_resident,
                resident_storage: ResidentStorage::VarArena { arenas, locs },
                stream_slots,
                host_slots,
                offloaded_pinned,
                offloaded_blobs,
                parked_mirror: None,
                dma_done,
                compute_done,
                graph_buckets: Vec::new(),
                graph_tick: 0,
                residency_epoch: 0,
                skip_next_entry_govern: false,
                arena_epoch: 0,
                _cached_checkpoint: None,
                stem: None,
            },
        ))
    }

    /// A checkpoint read as a single block by `hold_all`. Include the final padding
    /// counted by `SliceBlobWriter` even when the last tensor ends mid-alignment.
    pub fn build_checkpoint_block<Spec: Clone + Send + Sync + 'static>(
        backend: &Arc<CudaBackend>,
        st: &SafetensorsFile,
        role: &str,
        layout: WindowBlobSink<'_>,
        pack: impl Fn(&SafetensorsFile, &mut SliceBlobWriter<'_>) -> Result<Spec>
            + Send
            + Sync
            + 'static,
    ) -> Result<(Spec, Self, usize)> {
        let bytes = layout.next_offset();
        let (mut specs, weights) = Self::build_streaming_from_checkpoint(
            backend,
            st.path(),
            role,
            &[bytes],
            0,
            move |st, _, writer| pack(st, writer),
        )?;
        Ok((
            specs.pop().context("missing checkpoint block")?,
            weights,
            bytes,
        ))
    }

    /// Translate an explicit caller limit into space to leave outside the weight arena.
    /// With no limit, managed workspaces reclaim pages as they grow.
    pub fn headroom_for_limit(backend: &CudaBackend, limit: usize) -> usize {
        backend.pool().reachable_bytes(backend).saturating_sub(limit)
    }

    /// Checkpoint-backed `BlockStreamer` constructor that:
    /// 1. Deduplicates packed host backing (`1x` `Arc<SharedHostWeights>`) across multiple GPUs
    ///    and concurrent model handles loading the same checkpoint & role in this process.
    /// 2. Attaches a deterministic `DiskBlockRepacker` (guarded by `< 5 us` `(size, mtime_ns)`
    ///    `stat()` verification) so `dinkster_hal::HostRamPool` can evict idle host blocks to
    ///    `EvictedToDisk` under RAM pressure and reload them in parallel on demand.
    pub fn build_streaming_from_checkpoint<Spec, PackFn>(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<std::path::Path>,
        role_tag: &str,
        block_caps_bytes: &[usize],
        headroom_bytes: usize,
        pack_fn: PackFn,
    ) -> Result<(Vec<Spec>, Self)>
    where
        Spec: Clone + Send + Sync + 'static,
        PackFn: Fn(&SafetensorsFile, usize, &mut SliceBlobWriter<'_>) -> Result<Spec>
            + Send
            + Sync
            + 'static,
    {
        Self::ensure_managed_backing(backend)?;
        let stamp = DiskSourceStamp::capture(ckpt_path.as_ref())?;
        let host_in_place = backend.computes_in_host_memory();
        let key = SharedCheckpointKey {
            host_in_place,
            stamp: stamp.clone(),
            role_tag: role_tag.to_string(),
            block_caps: block_caps_bytes.to_vec(),
        };
        let pack_arc = Arc::new(pack_fn);

        let slot = (host_in_place || Self::uses_weight_arena(backend))
            .then(|| checkpoint_slot(key));
        // Only a complete entry is published. A failed pack leaves the slot reusable.
        let loading = slot.as_ref().map(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(cached) = loading.as_ref().and_then(|entry| entry.upgrade()) {
            if let Some(specs) = cached.specs_any.downcast_ref::<Vec<Spec>>() {
                drop(loading);
                let specs = specs.clone();
                if host_in_place {
                    let mut streamer = Self::from_host_blocks(backend, Arc::clone(&cached.host))?;
                    streamer._cached_checkpoint = Some(cached);
                    return Ok((specs, streamer));
                }
                let streamer = Self::attach_to_cached_checkpoint(
                    backend,
                    block_caps_bytes,
                    headroom_bytes,
                    cached,
                    &pack_arc,
                )?;
                return Ok((specs, streamer));
            }
        }

        let st = SafetensorsFile::open(&stamp.canonical_path)?;
        let gran = backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
        let aligned_caps: Vec<usize> = block_caps_bytes.iter().map(|&c| align_vmm(c)).collect();
        let avail = backend.free_device_bytes().saturating_sub(headroom_bytes);

        let pack_for_st = {
            let st_ref = &st;
            let p_ref = &pack_arc;
            move |idx: usize, sw: &mut SliceBlobWriter<'_>| -> Result<Spec> {
                sw.reads_from(st_ref.mapped_addresses(), crate::shared_host::is_read_again(st_ref));
                p_ref(st_ref, idx, sw)
            }
        };

        let built = if let Some((specs, streamer)) =
            Self::build_host_in_place(backend, block_caps_bytes, &pack_for_st)?
        {
            Some((specs, streamer, Vec::new(), Vec::new()))
        } else {
            Self::build_paged_inner(
                backend,
                block_caps_bytes,
                &aligned_caps,
                avail,
                false,
                backend.requires_host_grants().then_some((&st, headroom_bytes)),
                &pack_for_st,
            )?
        };
        if let Some((specs, mut streamer, block_ops, linear_scratch_shapes)) = built {
            drop(st);
            dinkster_safetensors::release_open_file_pages();
            if let Some(shared_host) = streamer.shared_host_weights() {
                let p_for_repack = Arc::clone(&pack_arc);
                let repacker = Arc::new(DiskBlockRepacker {
                    stamp,
                    repack_fn: Box::new(move |st_file, idx, sw| {
                        let _ = p_for_repack(st_file, idx, sw)?;
                        Ok(())
                    }),
                });
                shared_host.set_disk_repacker(repacker);
                let entry = Arc::new(CachedCheckpointEntry {
                    host: shared_host,
                    block_ops,
                    linear_scratch_shapes,
                    specs_any: Arc::new(specs.clone()),
                });
                if let Some(mut slot) = loading {
                    *slot = Arc::downgrade(&entry);
                }
                streamer._cached_checkpoint = Some(entry);
            }
            return Ok((specs, streamer));
        }

        let p_vec = Arc::clone(&pack_arc);
        let st_vec = &st;
        Self::build_streaming_with_caps(
            backend,
            block_caps_bytes,
            headroom_bytes,
            pack_for_st,
            move |idx| {
                let mut b = BlobBuilder::with_capacity(block_caps_bytes[idx]);
                let mut tmp = vec![0u8; block_caps_bytes[idx].max(4096)];
                let mut sw = SliceBlobWriter::new(&mut tmp);
                let sp = p_vec(st_vec, idx, &mut sw)?;
                let len = sw.len();
                drop(sw);
                b.push_aligned(&tmp[..len]);
                Ok((sp, b.finish_vec()))
            },
        )
    }

    /// Loads a contiguous slice of blocks `start_block..end_block` onto `backend` for universal
    /// Multi-GPU `BlockShard` / `PipelineParallel` weight splitting (supporting both equal splits
    /// and unequal ratios for heterogeneous VRAM cards).
    ///
    /// Each shard registers under `"{role_tag}[{start_block}..{end_block}]"` in `SharedHostWeights`,
    /// so disjoint shards across `P` GPUs hold at most `1.0x` total host RAM combined (and `0`
    /// host RAM bytes whenever each shard fits in its GPU's `PhysicalVmmPool` budget).
    pub fn build_streaming_from_checkpoint_range<Spec, PackFn>(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<std::path::Path>,
        role_tag: &str,
        full_block_caps_bytes: &[usize],
        start_block: usize,
        end_block: usize,
        headroom_bytes: usize,
        pack_fn: PackFn,
    ) -> Result<(Vec<Spec>, Self)>
    where
        Spec: Clone + Send + Sync + 'static,
        PackFn: Fn(&SafetensorsFile, usize, &mut SliceBlobWriter<'_>) -> Result<Spec>
            + Send
            + Sync
            + 'static,
    {
        if start_block >= end_block || end_block > full_block_caps_bytes.len() {
            bail!(
                "build_streaming_from_checkpoint_range: invalid range {start_block}..{end_block} (total blocks {})",
                full_block_caps_bytes.len()
            );
        }
        if start_block == 0 && end_block == full_block_caps_bytes.len() {
            return Self::build_streaming_from_checkpoint(
                backend,
                ckpt_path,
                role_tag,
                full_block_caps_bytes,
                headroom_bytes,
                pack_fn,
            );
        }
        let range_role = format!("{role_tag}[{start_block}..{end_block}]");
        let slice_caps = &full_block_caps_bytes[start_block..end_block];
        Self::build_streaming_from_checkpoint(
            backend,
            ckpt_path,
            &range_role,
            slice_caps,
            headroom_bytes,
            move |st_file, local_idx, sw| pack_fn(st_file, start_block + local_idx, sw),
        )
    }

    fn attach_to_cached_checkpoint<Spec, PackFn>(
        backend: &Arc<CudaBackend>,
        block_caps_bytes: &[usize],
        headroom_bytes: usize,
        cached: Arc<CachedCheckpointEntry>,
        pack_arc: &Arc<PackFn>,
    ) -> Result<Self>
    where
        PackFn: Fn(&SafetensorsFile, usize, &mut SliceBlobWriter<'_>) -> Result<Spec>
            + Send
            + Sync
            + 'static,
    {
        let gran = backend.vmm_granularity();
        let aligned_caps: Vec<usize> = block_caps_bytes
            .iter()
            .map(|&c| c.max(256).div_ceil(gran) * gran)
            .collect();
        let mut arena = WeightArena::reserve_with_shared_host(
            backend,
            &aligned_caps,
            block_caps_bytes,
            Arc::clone(&cached.host),
        )
        .context("reserving secondary GPU weight arena on shared host backing")?;
        let num_blocks = block_caps_bytes.len();
        for (idx, ops) in cached.block_ops.iter().enumerate() {
            arena.set_block_ops(idx, ops.clone());
        }
        arena.set_linear_scratch_shapes(cached.linear_scratch_shapes.clone());

        // A managed load places nothing, here as when the checkpoint is first laid out
        // (`build_paged_inner`): the first pass places the blocks and reads them once.
        let deferred = backend.requires_host_grants();
        let mut avail = backend.free_device_bytes().saturating_sub(headroom_bytes);
        if !deferred && arena.total_bytes() > avail {
            avail += backend.reclaim_vram(arena.total_bytes() - avail, true);
            avail = avail.min(backend.free_device_bytes());
        }
        let placed = if deferred {
            arena.defer_placement(headroom_bytes);
            vec![(0, true); block_caps_bytes.len()]
        } else {
            arena.begin_load(avail, false)?
        };
        let parked = arena.is_parked();
        let fits = !parked && placed.iter().all(|&(_, tail)| !tail);

        // Any tail needed for streaming on `backend` goes into `cached.host` (`1x` shared across
        // all GPUs). Any prefix that is resident on `backend` AND has no tail (`!has_tail`) does
        // NOT pollute `cached.host` if `cached.host` did not already hold it: we stream-pack it
        // straight onto `backend` through the pack buffers, which keep no host copy.
        let mut tail_reqs: Vec<(usize, usize, usize)> = Vec::new();
        let mut direct_dev_only: Vec<usize> = Vec::new();
        let mut copy_from_shared_prefix: Vec<usize> = Vec::new();
        for i in 0..num_blocks {
            let (resident, has_tail) = placed[i];
            let known_len = cached.host.packed_len(i);
            let cap_i = if known_len > 0 {
                known_len
            } else {
                block_caps_bytes[i]
            };
            if has_tail {
                let need_from = if resident > 0 && cached.host.host_start(i) > 0 {
                    // Resident part will be packed straight to GPU if host only holds a tail > 0.
                    if cached.host.host_start(i) <= resident {
                        tail_reqs.push((i, resident, cap_i));
                        direct_dev_only.push(i);
                        continue;
                    }
                    0
                } else if resident > 0 {
                    0
                } else {
                    0
                };
                tail_reqs.push((i, need_from, cap_i));
                if resident > 0 {
                    copy_from_shared_prefix.push(i);
                }
            } else if resident > 0 {
                if known_len > 0 && cached.host.host_start(i) == 0 {
                    copy_from_shared_prefix.push(i);
                } else {
                    direct_dev_only.push(i);
                }
            }
        }

        let _active = cached.host.enter_active();
        if backend.requires_host_grants() {
            copy_from_shared_prefix.append(&mut direct_dev_only);
            tail_reqs.clear();
        }
        if !tail_reqs.is_empty() {
            cached.host.ensure_ranges_in_ram(&tail_reqs)?;
            for i in 0..num_blocks {
                let pl = cached.host.packed_len(i);
                if pl > 0 {
                    arena.set_known_packed_len(i, pl);
                }
            }
        }

        for &i in &copy_from_shared_prefix {
            arena.load_resident_prefix_from_shared(i)?;
        }

        if !direct_dev_only.is_empty() {
            cached.stamp_verify()?;
            let st = SafetensorsFile::open(&cached.stamp_path()?)?;
            let max_cap = direct_dev_only
                .iter()
                .map(|&i| block_caps_bytes[i])
                .max()
                .unwrap_or(4096)
                .max(4096);
            let mut ping_pong = Self::alloc_pack_staging_buffers(
                arena.shared_host(),
                direct_dev_only.len(),
                max_cap,
            )?;
            let mut done = Vec::with_capacity(ping_pong.len());
            for _ in 0..ping_pong.len() {
                done.push((GpuEvent::new_on(backend)?, false));
            }
            let dma_stream = backend.dma_stream();
            for (n, &idx) in direct_dev_only.iter().enumerate() {
                // All buffers but one go when the pool has no room left for them, once
                // the device has read them.
                if ping_pong.len() > 1
                    && dinkster_hal::HostRamPool::global().optional_room_bytes() == 0
                {
                    backend.sync_dma()?;
                    ping_pong.truncate(1);
                }
                let p = n % ping_pong.len();
                if done[p].1 {
                    done[p].0.synchronize()?;
                }
                let cap_i = block_caps_bytes[idx];
                let written_len = {
                    let mut sw = SliceBlobWriter::new(&mut ping_pong[p].as_mut_slice()[..cap_i]);
                    let _ = pack_arc(&st, idx, &mut sw)?;
                    sw.len()
                };
                let is_reg = ping_pong[p].is_registered();
                arena.copy_block_in(
                    idx,
                    &ping_pong[p].as_slice()[..written_len],
                    dma_stream,
                    is_reg,
                )?;
                done[p].0.record(dma_stream)?;
                done[p].1 = true;
            }
            drop(st);
            dinkster_safetensors::release_open_file_pages();
        }

        backend.sync_dma()?;
        if !fits && !parked {
            arena.finish_load();
        } else if fits {
            arena.publish_gpu_resident_prefixes();
        }

        let num_resident = arena.resident_prefix();
        let arena_epoch = arena.epoch();
        let arena = Arc::new(SharedArena(Mutex::new(arena)));
        let as_reclaimer: Arc<dyn dinkster_hal::VramReclaimer> = arena.clone();
        backend.register_reclaimer(Arc::downgrade(&as_reclaimer));
        Ok(Self {
            backend: Arc::clone(backend),
            num_blocks,
            num_resident,
            resident_storage: ResidentStorage::Paged(arena),
            stream_slots: Vec::new(),
            host_slots: None,
            offloaded_pinned: None,
            offloaded_blobs: CountedBlobs::default(),
            parked_mirror: None,
            dma_done: [
                GpuEvent::new_on(backend)?,
                GpuEvent::new_on(backend)?,
                GpuEvent::new_on(backend)?,
            ],
            compute_done: [
                GpuEvent::new_on(backend)?,
                GpuEvent::new_on(backend)?,
                GpuEvent::new_on(backend)?,
            ],
            graph_buckets: Vec::new(),
            graph_tick: 0,
            residency_epoch: 0,
            skip_next_entry_govern: false,
            arena_epoch,
            _cached_checkpoint: Some(cached),
            stem: None,
        })
    }

    #[inline]
    pub fn shared_host_weights(&self) -> Option<Arc<SharedHostWeights>> {
        match &self.resident_storage {
            ResidentStorage::Paged(a) => Some(Arc::clone(a.0.lock().unwrap().shared_host())),
            ResidentStorage::Host(h) => Some(Arc::clone(&h.host)),
            _ => None,
        }
    }

    pub fn host_weight_owners(&self) -> impl Iterator<Item = Arc<SharedHostWeights>> + '_ {
        std::iter::successors(Some(self), |s| s.stem.as_deref())
            .filter_map(Self::shared_host_weights)
    }

    pub fn factor_owner(&self) -> Option<Arc<dyn dinkster_hal::HostWeightOwner>> {
        let ResidentStorage::Paged(arena) = &self.resident_storage else { return None };
        arena.0.lock().unwrap().static_lora.as_ref()?.factor_owner()
    }

    pub(crate) fn arrival_modules(&self) -> std::collections::HashSet<String> {
        let ResidentStorage::Paged(arena) = &self.resident_storage else { return Default::default() };
        arena.0.lock().unwrap().static_lora.as_ref().map(|ctrl| ctrl.arrival_modules()).unwrap_or_default()
    }

    /// Count each packed host allocation once, including stems shared by several ranks.
    pub fn held_checkpoint_bytes_for<'a>(streams: impl IntoIterator<Item = &'a Self>) -> usize {
        use dinkster_hal::HostRamReclaimer;
        let mut seen = std::collections::HashSet::new();
        streams
            .into_iter()
            .flat_map(Self::host_weight_owners)
            .filter(|host| seen.insert(Arc::as_ptr(host)))
            .map(|host| host.held_host_bytes())
            .sum()
    }

    pub fn held_checkpoint_bytes(&self) -> usize {
        Self::held_checkpoint_bytes_for([self])
    }

    /// Keeps blocks that are read in place in host memory there for a pass.
    fn hold_host_blocks(&self) -> Result<Option<HostBlocksHold>> {
        match &self.resident_storage {
            ResidentStorage::Host(h) => h.hold().map(Some),
            _ => Ok(None),
        }
    }

    /// Packs every block into a host buffer of its own, which the backend's kernels then
    /// read in place. `None`, having packed nothing, unless the backend computes in host
    /// memory.
    fn build_host_in_place<Spec, PackPinned>(
        backend: &Arc<CudaBackend>,
        block_caps_bytes: &[usize],
        pack_into_pinned: &PackPinned,
    ) -> Result<Option<(Vec<Spec>, Self)>>
    where
        Spec: Send,
        PackPinned: Fn(usize, &mut SliceBlobWriter<'_>) -> Result<Spec> + Sync,
    {
        if !backend.computes_in_host_memory() {
            return Ok(None);
        }
        let num_blocks = block_caps_bytes.len();
        let total: usize = block_caps_bytes.iter().sum();
        let host = SharedHostWeights::new(block_caps_bytes);
        let pool = dinkster_hal::HostRamPool::global();
        let _load = pool.begin_load(total);
        pool.ensure_host_ram_budget(total, host.id());
        let _read_ahead = dinkster_safetensors::OpenFileReadAhead::start();
        // The buffers are made on this thread, which is bound to `backend`; the thread pool
        // that fills them is not.
        let mut bufs = block_caps_bytes
            .iter()
            .map(|&cap| {
                PinnedHostBuffer::alloc_huge_unpinned(cap.max(4096)).map(AccountedHostBuffer::owned)
            })
            .collect::<Result<Vec<_>>>()?;
        // File pages of weights already packed are dropped as the load goes, so the process
        // does not hold the checkpoint file beside its packed copy.
        let release_every = (total / 16).max(64 << 20);
        let packed_since_release = std::sync::atomic::AtomicUsize::new(0);
        let packed: Vec<(Spec, usize)> = bufs
            .par_iter_mut()
            .enumerate()
            .map(|(idx, buf)| {
                use std::sync::atomic::Ordering::Relaxed;
                let mut sw = SliceBlobWriter::new(&mut buf.as_mut_slice()[..block_caps_bytes[idx]]);
                let sp = pack_into_pinned(idx, &mut sw)?;
                let len = sw.len();
                drop(sw);
                buf.inner_mut().give_back_unused(len);
                if packed_since_release.fetch_add(len, Relaxed) + len >= release_every {
                    packed_since_release.store(0, Relaxed);
                    dinkster_safetensors::release_open_file_pages();
                }
                Ok((sp, len))
            })
            .collect::<Result<_>>()?;
        dinkster_safetensors::release_open_file_pages();
        let mut specs = Vec::with_capacity(num_blocks);
        for (idx, ((sp, len), buf)) in packed.into_iter().zip(bufs).enumerate() {
            host.set_accounted_block(idx, len, buf);
            specs.push(sp);
        }
        Ok(Some((specs, Self::from_host_blocks(backend, host)?)))
    }

    fn from_host_blocks(backend: &Arc<CudaBackend>, host: Arc<SharedHostWeights>) -> Result<Self> {
        let num_blocks = host.num_blocks();
        let dma_done = [
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
        ];
        let compute_done = [
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
        ];
        Ok(Self {
            backend: Arc::clone(backend),
            num_blocks,
            num_resident: num_blocks,
            resident_storage: ResidentStorage::Host(HostBlocks::new(host)),
            stream_slots: Vec::new(),
            host_slots: None,
            offloaded_pinned: None,
            offloaded_blobs: CountedBlobs::default(),
            parked_mirror: None,
            dma_done,
            compute_done,
            graph_buckets: Vec::new(),
            graph_tick: 0,
            residency_epoch: 0,
            skip_next_entry_govern: false,
            arena_epoch: 0,
            _cached_checkpoint: None,
            stem: None,
        })
    }

    /// Builds the streamer on a `WeightArena` when the device can map pages into a reserved
    /// range. Returns `None`, having packed nothing, when it cannot or when a model that does
    /// not fit has no room for a host copy of every block.
    /// Packs blocks into a weight arena on the host only and takes no device memory, nor
    /// asks any other holder for it: the caller places them when they are first read. For
    /// weights that join a model already on the device, such as adapters, which must not
    /// push the model's own weights off it by being loaded. `None` on a device whose memory
    /// a weight arena cannot page.
    pub fn build_parked_with_caps<Spec, PackPinned>(
        backend: &Arc<CudaBackend>,
        block_caps_bytes: &[usize],
        pack_into_pinned: PackPinned,
    ) -> Result<Option<(Vec<Spec>, Self)>>
    where
        Spec: Send,
        PackPinned: Fn(usize, &mut SliceBlobWriter<'_>) -> Result<Spec> + Sync,
    {
        let gran = backend.vmm_granularity();
        let aligned_caps: Vec<usize> = block_caps_bytes
            .iter()
            .map(|&c| c.max(256).div_ceil(gran) * gran)
            .collect();
        Self::build_paged(backend, block_caps_bytes, &aligned_caps, 0, true, &pack_into_pinned)
    }

    fn build_paged<Spec, PackPinned>(
        backend: &Arc<CudaBackend>,
        block_caps_bytes: &[usize],
        aligned_caps: &[usize],
        avail: usize,
        host_only: bool,
        pack_into_pinned: &PackPinned,
    ) -> Result<Option<(Vec<Spec>, Self)>>
    where
        Spec: Send,
        PackPinned: Fn(usize, &mut SliceBlobWriter<'_>) -> Result<Spec> + Sync,
    {
        if let Some((specs, streamer, _, _)) = Self::build_paged_inner(
            backend,
            block_caps_bytes,
            aligned_caps,
            avail,
            host_only,
            None,
            pack_into_pinned,
        )? {
            Ok(Some((specs, streamer)))
        } else {
            Ok(None)
        }
    }

    fn build_paged_inner<Spec, PackPinned>(
        backend: &Arc<CudaBackend>,
        block_caps_bytes: &[usize],
        aligned_caps: &[usize],
        avail: usize,
        host_only: bool,
        // The checkpoint of a load whose host memory is admitted (`requires_host_grants`),
        // and the device memory the load leaves free.
        managed: Option<(&SafetensorsFile, usize)>,
        pack_into_pinned: &PackPinned,
    ) -> Result<
        Option<(
            Vec<Spec>,
            Self,
            Vec<Vec<(usize, usize, bool)>>,
            Vec<(u32, u32, u8)>,
        )>,
    >
    where
        Spec: Send,
        PackPinned: Fn(usize, &mut SliceBlobWriter<'_>) -> Result<Spec> + Sync,
    {
        // A device that maps pages has no other way to hold weights: from here on a failure
        // is an error, never a fall back to the staging-slot streamer.
        if !Self::uses_weight_arena(backend) {
            return Ok(None);
        }
        let mut arena = WeightArena::reserve(backend, aligned_caps, block_caps_bytes)
            .context("reserving the weight arena's address range")?;
        let num_blocks = block_caps_bytes.len();
        // Managed loads already reserve their staging space. Clear any load announcement
        // without asking idle models to make room for optional checkpoint copies.
        let pool = dinkster_hal::HostRamPool::global();
        let source = managed;
        let managed = source.is_some();
        let _load = pool.begin_load(if managed { 0 } else { block_caps_bytes.iter().sum() });
        // `DK_LOAD_TRACE=1` prints where a load's time went.
        let trace = (std::env::var("DK_LOAD_TRACE").as_deref() == Ok("1"))
            .then(std::time::Instant::now);
        let mut traced = String::new();
        let mut last = 0.0f64;
        let direct_before = dinkster_safetensors::direct_read_bytes();
        let mut note = |what: &str| {
            if let Some(t) = trace {
                let now = t.elapsed().as_secs_f64();
                traced.push_str(&format!(" {what} {:.2} s,", now - last));
                last = now;
            }
        };
        // What each block's operations and linear shapes cover, as its pack call reports it.
        let block_ops: Mutex<Vec<Vec<(usize, usize, bool)>>> =
            Mutex::new(vec![Vec::new(); num_blocks]);
        let linear_shapes: Mutex<Vec<(u32, u32, u8)>> = Mutex::new(Vec::new());
        let merge_linear_shapes = |shapes: Vec<(u32, u32, u8)>| {
            if shapes.is_empty() {
                return;
            }
            let mut dst = linear_shapes.lock().unwrap();
            for s in shapes {
                if !dst.contains(&s) {
                    dst.push(s);
                }
            }
        };
        // A managed load first lays its blocks out and reads nothing: the pass that first
        // reads the weights places them and reads each from the checkpoint once, whatever
        // took the device in between. Weights put on the device here are read a second
        // time when another stage takes the device before they are used.
        //
        // That holds for a pack function that produces nothing it is not asked for. One
        // that does has produced a block by the time this is known, so its blocks are
        // loaded now, as they always were: the block is completed from what the layout
        // left and is the first that the load below puts on the device.
        let mut laid_out: Option<Vec<Spec>> = None;
        let mut packed_first: Option<(usize, Spec, AccountedHostBuffer, usize, PackTrace)> = None;
        if let Some((st, headroom_bytes)) = source {
            let mut specs = Vec::with_capacity(num_blocks);
            let mut spare: Option<AccountedHostBuffer> = None;
            for i in 0..num_blocks {
                backend.check_cancelled()?;
                let cap = block_caps_bytes[i];
                let mut buf = match spare.take() {
                    Some(buf) if buf.as_slice().len() == cap.max(4096) => buf,
                    _ => AccountedHostBuffer::for_repack(cap)?,
                };
                let mut sw = SliceBlobWriter::for_layout(&mut buf.as_mut_slice()[..cap]);
                let spec = pack_into_pinned(i, &mut sw)?;
                block_ops.lock().unwrap()[i] = sw.take_ops();
                merge_linear_shapes(sw.take_linear_shapes());
                let part = sw.finish_part();
                if part.unasked >= crate::shared_host::RANGE_BLIND_BYTES {
                    let len = part.len;
                    let trace = complete_laid_out(st, &mut buf.as_mut_slice()[..cap], part, |sw| {
                        pack_into_pinned(i, sw).map(drop)
                    })
                    .with_context(|| format!("completing weight block {i}"))?;
                    packed_first = Some((i, spec, buf, len, trace));
                    break;
                }
                arena.set_known_packed_len(i, part.len);
                arena.shared_host().note_pack(i, &part.trace);
                specs.push(spec);
                spare = Some(buf);
            }
            if packed_first.is_none() {
                arena.defer_placement(headroom_bytes);
                laid_out = Some(specs);
            }
        }
        let deferred = laid_out.is_some();
        // Weights about to run come before weights that are not running: other holders in
        // this process give way before this model is planned into what is left.
        let mut avail = avail;
        if !host_only && !deferred && arena.total_bytes() > avail {
            avail += backend.reclaim_vram(arena.total_bytes() - avail, true);
            avail = avail.min(backend.free_device_bytes());
        }
        note("making room on the device");
        let is_wddm = backend.pool().is_wddm(backend);
        // The checkpoint repacker is installed only after this load succeeds. A managed
        // load packs a block at a time and keeps each as a host copy only when the pool
        // admits it, a checkpoint held as one block included.
        let bounded = managed;
        let placed = if deferred {
            vec![(0, true); num_blocks]
        } else {
            arena.begin_load(if host_only { 0 } else { avail }, bounded)?
        };
        let parked = arena.is_parked();
        let fits = !parked && placed.iter().all(|&(_, tail)| !tail);
        let whole_on_host = |i: usize| placed[i] == (0, true);
        if !managed {
            let tails = (0..num_blocks)
                .filter(|&i| placed[i].1)
                .map(|i| block_caps_bytes[i].saturating_sub(placed[i].0))
                .sum();
            pool.ensure_host_ram_budget(tails, arena.shared_host().id());
        }
        note("mapping device memory and making room on the host");

        // Whether the blocks `indices`, which the device holds some or all of, also keep host
        // copies from this load on: only while those fit beside every model that is loading,
        // this one included, which reads its file while the copies are made. A WDDM device
        // page-locks host memory under a quota of its own and keeps to staging buffers.
        let keep_host_copies_of = |indices: &[usize]| -> bool {
            let bytes: usize = indices.iter().map(|&i| block_caps_bytes[i]).sum();
            !is_wddm
                && pool.compute_tier2_shortfall(bytes.saturating_add(pool.expected_load_bytes())) == 0
        };

        // A load that reads nothing starts no read-ahead: the tensors it lays out count as
        // handed to a reader, and the read-ahead would read the file to follow them.
        let _read_ahead = (!deferred).then(dinkster_safetensors::OpenFileReadAhead::start);
        // File pages of weights already packed are dropped as the load goes, so the process
        // does not hold the checkpoint file beside its packed copy.
        let packed_since_release = std::sync::atomic::AtomicUsize::new(0);
        let note_packed = |bytes: usize| {
            use std::sync::atomic::Ordering::Relaxed;
            if packed_since_release.fetch_add(bytes, Relaxed) + bytes >= (1 << 30) {
                packed_since_release.store(0, Relaxed);
                dinkster_safetensors::release_open_file_pages();
            }
        };

        // Blocks with nothing resident are packed into their host buffers on the thread pool
        // while this thread packs the others through two pinned buffers onto the device.
        let streamed_idx: Vec<usize> = (0..num_blocks).filter(|&i| !bounded && whole_on_host(i)).collect();
        // Every buffer a block is packed in is counted by the pool from the moment it is
        // made, and once: one that stays as the block's host copy is handed over as it is.
        let pack_streamed = || -> Result<Vec<(usize, Spec, AccountedHostBuffer, usize)>> {
            streamed_idx
                .par_iter()
                .map(|&idx| {
                    // Allocation captures the worker thread's driver for later pin and unpin.
                    backend.bind_thread();
                    let mut buf = AccountedHostBuffer::owned(PinnedHostBuffer::alloc_huge_unpinned(
                        block_caps_bytes[idx].max(4096),
                    )?);
                    let (sp, len, shapes) = {
                        let mut sw =
                            SliceBlobWriter::new(&mut buf.as_mut_slice()[..block_caps_bytes[idx]]);
                        let sp = pack_into_pinned(idx, &mut sw)?;
                        block_ops.lock().unwrap()[idx] = sw.take_ops();
                        let shapes = sw.take_linear_shapes();
                        (sp, sw.len(), shapes)
                    };
                    merge_linear_shapes(shapes);
                    note_packed(len);
                    Ok((idx, sp, buf, len))
                })
                .collect()
        };
        // Resident blocks are packed across multiple CPU cores into a bounded pool of page-locked
        // staging buffers while this thread (which owns the CUDA context) drains completed slots
        // onto `dma_stream` with 2-deep PCIe H2D pipelining.
        //
        // With host memory to spare, each block is instead packed into a buffer of its own
        // that stays as the block's host copy. The buffers are made while the disk is read,
        // so the model later leaves the device without a copy: making page-locked buffers for
        // a model as it parks took 1.8 s of the 2.3 s a 13 GiB text encoder needed to leave.
        // A copy that duplicates what the device holds is the first thing `HostRamPool` drops
        // when memory runs short.
        type HostPart = Option<(AccountedHostBuffer, Option<usize>)>;
        let mut pack_resident = || -> Result<Vec<(usize, Spec, HostPart)>> {
            if bounded {
                if let Some(specs) = laid_out.take() {
                    return Ok(specs.into_iter().enumerate().map(|(i, spec)| (i, spec, None)).collect());
                }
                let mut packed = Vec::with_capacity(num_blocks);
                // Streamed blocks need RAM on this pass. Use only the remaining
                // grant for device weights that a later stage may displace.
                let (streamed, resident): (Vec<_>, Vec<_>) =
                    (0..num_blocks).partition(|&i| placed[i].1);
                let mut order: Vec<usize> = streamed.into_iter().chain(resident).collect();
                // The block the layout packed comes first, in the buffer it was packed in.
                let mut packed_first = packed_first.take();
                if let Some((first, ..)) = &packed_first {
                    order.retain(|i| i != first);
                    order.insert(0, *first);
                }
                // The buffer the next block is packed in, once it has been made so that
                // the block before it could keep its own.
                let mut next_buf: Option<AccountedHostBuffer> = None;
                for (at, &i) in order.iter().enumerate() {
                    let cap = block_caps_bytes[i];
                    backend.check_cancelled()?;
                    let (spec, buf, len, trace) = match packed_first.take() {
                        Some((_, spec, buf, len, trace)) => (spec, buf, len, trace),
                        None => {
                            let mut buf = match next_buf.take() {
                                Some(buf) => buf,
                                None => AccountedHostBuffer::for_repack(cap)?,
                            };
                            let mut sw = SliceBlobWriter::new(&mut buf.as_mut_slice()[..cap]);
                            let spec = pack_into_pinned(i, &mut sw)?;
                            block_ops.lock().unwrap()[i] = sw.take_ops();
                            merge_linear_shapes(sw.take_linear_shapes());
                            let trace = sw.take_trace();
                            let len = sw.len();
                            drop(sw);
                            (spec, buf, len, trace)
                        }
                    };
                    if parked {
                        arena.set_known_packed_len(i, len);
                    } else {
                        arena.copy_block_in(i, &buf.as_slice()[..len], backend.dma_stream(), false)?;
                    }
                    // The buffer a block was packed in stays as its host copy while the
                    // pool has room, so the block comes back from the host once it has
                    // left the device. Keep room for the next pack even if other
                    // processes or mapped checkpoint pages consumed RAM since the grant
                    // was issued.
                    //
                    // A block the device holds whole that was packed with bytes straight
                    // from a checkpoint that is read again comes back from there: no copy
                    // is made of what the file holds, and only what the pack produced
                    // stays. A block that is streamed keeps its copy like any other.
                    if arena.shared_host().note_pack(i, &trace) && placed[i].0 >= len {
                        arena.shared_host().keep_produced(i, &buf.as_slice()[..len], &trace);
                    } else if arena.shared_host().try_charge_retention() {
                        // Packing the next block is required work and this copy is not:
                        // the buffer is handed over only once the next block has its own.
                        let spare = match order.get(at + 1) {
                            Some(&next) => {
                                AccountedHostBuffer::for_repack(block_caps_bytes[next]).map(Some)
                            }
                            None => Ok(None),
                        };
                        if let Ok(spare) = spare {
                            next_buf = spare;
                            if placed[i].0 < len {
                                arena.shared_host().try_register_with_tier1(buf.inner());
                            }
                            arena.shared_host().set_accounted_block(i, len, buf);
                        }
                    }
                    packed.push((i, spec, None));
                    note_packed(len);
                }
                backend.sync_dma()?;
                return Ok(packed);
            }
            let res_indices: Vec<usize> = (0..num_blocks).filter(|&i| !whole_on_host(i)).collect();
            if res_indices.is_empty() {
                return Ok(Vec::new());
            }
            let keeps_host_copies = backend.requires_host_grants() || keep_host_copies_of(&res_indices);
            let max_raw_cap = res_indices
                .iter()
                .map(|&i| block_caps_bytes[i])
                .max()
                .unwrap_or(4096)
                .max(4096);
            let staging = if keeps_host_copies {
                Vec::new()
            } else {
                Self::alloc_pack_staging_buffers(arena.shared_host(), res_indices.len(), max_raw_cap)?
            };
            let n_pp = if keeps_host_copies {
                res_indices.len().min(6)
            } else {
                staging.len()
            };
            let mut done = Vec::with_capacity(staging.len());
            for _ in 0..staging.len() {
                done.push(GpuEvent::new_on(backend)?);
            }
            // Buffers to pack into: staging buffers with their slot, handed back once the
            // device has their bytes, or a block's own buffer with the block's place in
            // `res_indices`.
            let (free_tx, free_rx) =
                std::sync::mpsc::sync_channel::<(usize, AccountedHostBuffer)>(n_pp);
            for (slot_id, buf) in staging.into_iter().enumerate() {
                let _ = free_tx.send((slot_id, buf));
            }
            let free_rx = Mutex::new(free_rx);
            let shared_host = Arc::clone(arena.shared_host());
            let stop_making = std::sync::atomic::AtomicBool::new(false);
            let make_err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
            type PackedSlot<S> = Result<(
                usize,
                AccountedHostBuffer,
                usize,
                S,
                usize,
                Vec<(usize, usize, bool)>,
                Vec<(u32, u32, u8)>,
            )>;
            let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<PackedSlot<Spec>>(n_pp);

            let total_res = res_indices.len();
            let next_res = std::sync::atomic::AtomicUsize::new(0);
            std::thread::scope(|inner| {
                // One plain thread per staging buffer, not rayon workers: a packer waits for a
                // free buffer while packing itself runs rayon jobs. A rayon worker waiting on
                // those jobs steals another block, blocks on the buffer channel with its own
                // buffer still unsent, and once every buffer is held that way the load hangs.
                let packers: Vec<_> = (0..n_pp)
                    .map(|_| {
                        let ready_tx = ready_tx.clone();
                        let (free_rx, next_res, res_indices) = (&free_rx, &next_res, &res_indices);
                        let pack_into_pinned = &pack_into_pinned;
                        inner.spawn(move || loop {
                            let (slot_id, idx, mut buf) = if keeps_host_copies {
                                let Ok((n, buf)) = free_rx.lock().unwrap().recv() else {
                                    return;
                                };
                                (0, res_indices[n], buf)
                            } else {
                                let n = next_res.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some(&idx) = res_indices.get(n) else {
                                    return;
                                };
                                let Ok((slot_id, buf)) = free_rx.lock().unwrap().recv() else {
                                    return;
                                };
                                (slot_id, idx, buf)
                            };
                            let cap_i = block_caps_bytes[idx];
                            let item = (|| -> PackedSlot<Spec> {
                                let mut sw = SliceBlobWriter::new(&mut buf.as_mut_slice()[..cap_i]);
                                let sp = pack_into_pinned(idx, &mut sw)?;
                                let ops = sw.take_ops();
                                let shapes = sw.take_linear_shapes();
                                let wlen = sw.len();
                                drop(sw);
                                Ok((slot_id, buf, idx, sp, wlen, ops, shapes))
                            })();
                            if ready_tx.send(item).is_err() {
                                return;
                            }
                        })
                    })
                    .collect();
                drop(ready_tx);
                // Host buffers are made side by side, each a block's own, in the order the
                // blocks are packed.
                let makers: Vec<_> = (0..if keeps_host_copies { 4 } else { 0 })
                    .map(|_| {
                        let free_tx = free_tx.clone();
                        let (next_res, res_indices, shared_host, stop_making, make_err) =
                            (&next_res, &res_indices, &shared_host, &stop_making, &make_err);
                        inner.spawn(move || {
                            use std::sync::atomic::Ordering::Relaxed;
                            use std::sync::mpsc::TrySendError;
                            backend.bind_thread();
                            while !stop_making.load(Relaxed) {
                                let n = next_res.fetch_add(1, Relaxed);
                                let Some(&idx) = res_indices.get(n) else {
                                    return;
                                };
                                let buf = match WeightArena::host_buffer(
                                    shared_host,
                                    block_caps_bytes[idx],
                                ) {
                                    Ok(buf) => buf,
                                    Err(e) => {
                                        make_err.lock().unwrap().get_or_insert(e);
                                        stop_making.store(true, Relaxed);
                                        return;
                                    }
                                };
                                let mut item = (n, buf);
                                loop {
                                    match free_tx.try_send(item) {
                                        Ok(()) => break,
                                        Err(TrySendError::Disconnected(_)) => return,
                                        Err(TrySendError::Full(back)) => {
                                            if stop_making.load(Relaxed) {
                                                return;
                                            }
                                            item = back;
                                            std::thread::sleep(std::time::Duration::from_millis(1));
                                        }
                                    }
                                }
                            }
                        })
                    })
                    .collect();
                // The packers of blocks with buffers of their own end when the makers do.
                let free_tx = (!keeps_host_copies).then_some(free_tx);

                let dma_stream = backend.dma_stream();
                let mut in_flight: std::collections::VecDeque<(usize, AccountedHostBuffer)> =
                    std::collections::VecDeque::with_capacity(n_pp);
                // Staging buffers still in use. All but one are there to pack blocks side by
                // side, and are given up when the pool has no room left for them.
                let mut live_staging = n_pp;
                let mut packed_since_asked = 0usize;
                let mut out = Vec::with_capacity(total_res);
                let mut consumer_err: Option<anyhow::Error> = None;

                for _ in 0..total_res {
                    let msg = match ready_rx.recv() {
                        Ok(m) => m,
                        Err(_) => {
                            consumer_err =
                                Some(anyhow::anyhow!("resident block packer exited early"));
                            break;
                        }
                    };
                    let (slot_id, buf, idx, sp, written_len, ops, shapes) = match msg {
                        Ok(v) => v,
                        Err(e) => {
                            consumer_err = Some(e);
                            break;
                        }
                    };
                    block_ops.lock().unwrap()[idx] = ops;
                    merge_linear_shapes(shapes);
                    let is_reg = buf.is_registered();
                    let (resident, has_tail) = placed[idx];
                    let tail = if !keeps_host_copies && has_tail && written_len > resident {
                        match PinnedHostBuffer::alloc_huge_unpinned(written_len - resident)
                            .map(AccountedHostBuffer::owned)
                        {
                            Ok(mut t) => {
                                par_copy_bytes(
                                    &mut t.as_mut_slice()[..written_len - resident],
                                    &buf.as_slice()[resident..written_len],
                                );
                                Some((t, None))
                            }
                            Err(e) => {
                                consumer_err = Some(e);
                                break;
                            }
                        }
                    } else {
                        None
                    };
                    if let Err(e) = arena.copy_block_in(
                        idx,
                        &buf.as_slice()[..written_len],
                        dma_stream,
                        is_reg,
                    ) {
                        consumer_err = Some(e);
                        break;
                    }
                    note_packed(written_len);
                    let Some(free_tx) = &free_tx else {
                        // The device reads the buffer until `sync_dma` below; it is kept past
                        // that as the block's host copy.
                        out.push((idx, sp, Some((buf, Some(written_len)))));
                        continue;
                    };
                    if let Err(e) = done[slot_id].record(dma_stream) {
                        consumer_err = Some(e);
                        break;
                    }
                    out.push((idx, sp, tail));
                    in_flight.push_back((slot_id, buf));
                    packed_since_asked += written_len;
                    // With three buffers or more one copy stays under way while the next
                    // is queued; with fewer, a buffer goes back as soon as it is read.
                    while in_flight.len() >= if live_staging >= 3 { 2 } else { 1 } {
                        let (recycle_id, recycle_buf) = in_flight.pop_front().unwrap();
                        if let Err(e) = done[recycle_id].synchronize() {
                            consumer_err = Some(e);
                            break;
                        }
                        // The device has read the buffer, so it can go. The pool is asked
                        // once for every buffer's worth of blocks packed.
                        if live_staging > 1 && packed_since_asked >= max_raw_cap {
                            packed_since_asked = 0;
                            if dinkster_hal::HostRamPool::global().optional_room_bytes() == 0 {
                                live_staging -= 1;
                                continue;
                            }
                        }
                        let _ = free_tx.send((recycle_id, recycle_buf));
                    }
                    if consumer_err.is_some() {
                        break;
                    }
                }
                // Wait for any remaining in-flight DMA copies before dropping staging buffers, and
                // close `free_tx` so any remaining packer threads unblock immediately on error.
                let sync_res = backend.sync_dma();
                drop(in_flight);
                stop_making.store(true, std::sync::atomic::Ordering::Relaxed);
                drop(free_tx);
                // A packer with a block still to hand over must not wait on this thread.
                for _ in ready_rx.iter() {}
                for maker in makers {
                    let _ = maker.join();
                }
                for packer in packers {
                    let _ = packer.join();
                }
                if let Some(e) = make_err.lock().unwrap().take() {
                    return Err(e.context("making a host buffer for a weight block"));
                }
                if let Some(e) = consumer_err {
                    return Err(e);
                }
                sync_res?;
                Ok(out)
            })
        };
        // The resident copies need this thread's device context, so only the host-side packing
        // leaves it.
        let (res_packed, str_packed) = std::thread::scope(|scope| {
            let streamed = scope.spawn(pack_streamed);
            let res = pack_resident();
            (res, streamed.join())
        });
        let res_packed = res_packed?;
        let str_packed = str_packed
            .map_err(|_| anyhow::anyhow!("packing streamed weight blocks panicked"))??;
        note("reading and packing");
        let mut slots: Vec<Option<Spec>> = (0..num_blocks).map(|_| None).collect();
        // Page-locking a buffer takes from tens of milliseconds to over a second, so the
        // buffers are locked side by side, each thread bound to the device context.
        let mut host_bufs: Vec<(usize, AccountedHostBuffer, Option<usize>)> = Vec::new();
        let mut kept_host_bytes = 0usize;
        for (idx, sp, host_part) in res_packed {
            slots[idx] = Some(sp);
            if let Some((buf, whole_len)) = host_part {
                kept_host_bytes += whole_len.unwrap_or(0);
                host_bufs.push((idx, buf, whole_len));
            }
        }
        for (idx, sp, buf, len) in str_packed {
            slots[idx] = Some(sp);
            host_bufs.push((idx, buf, Some(len)));
        }
        let shared_host_for_reg = Arc::clone(arena.shared_host());
        host_bufs.par_iter().for_each(|(_, buf, _)| {
            backend.bind_thread();
            shared_host_for_reg.try_register_with_tier1(buf.inner());
        });
        note("page-locking host copies");
        for (idx, buf, whole_len) in host_bufs {
            match whole_len {
                Some(len) => arena.set_host_block(idx, buf, len),
                None => arena.set_host_tail(idx, buf),
            }
        }
        let ops_vec = block_ops.into_inner().unwrap();
        let shapes_vec = linear_shapes.into_inner().unwrap();
        for (idx, ops) in ops_vec.iter().enumerate() {
            arena.set_block_ops(idx, ops.clone());
        }
        arena.set_linear_scratch_shapes(shapes_vec.clone());
        dinkster_safetensors::release_open_file_pages();
        if !fits && !parked {
            arena.finish_load();
            if bounded || kept_host_bytes > 0 {
                arena.publish_gpu_resident_prefixes();
            }
        } else if fits {
            arena.publish_gpu_resident_prefixes();
        }
        note("finishing");
        if trace.is_some() {
            use dinkster_hal::HostRamReclaimer;
            eprintln!(
                "weight load of {} MiB ({} MiB on the host, {} MiB read past the file cache):{} total {:.2} s",
                block_caps_bytes.iter().sum::<usize>() >> 20,
                arena.shared_host().held_host_bytes() >> 20,
                (dinkster_safetensors::direct_read_bytes() - direct_before) >> 20,
                traced,
                last
            );
        }
        let specs: Vec<Spec> = slots.into_iter().map(|s| s.unwrap()).collect();
        let num_resident = arena.resident_prefix();
        let arena_epoch = arena.epoch();
        let arena = Arc::new(SharedArena(Mutex::new(arena)));
        let as_reclaimer: Arc<dyn dinkster_hal::VramReclaimer> = arena.clone();
        backend.register_reclaimer(Arc::downgrade(&as_reclaimer));
        Ok(Some((
            specs,
            Self {
                backend: Arc::clone(backend),
                num_blocks,
                num_resident,
                resident_storage: ResidentStorage::Paged(arena),
                stream_slots: Vec::new(),
                host_slots: None,
                offloaded_pinned: None,
                offloaded_blobs: CountedBlobs::default(),
                parked_mirror: None,
                dma_done: [
                    GpuEvent::new_on(backend)?,
                    GpuEvent::new_on(backend)?,
                    GpuEvent::new_on(backend)?,
                ],
                compute_done: [
                    GpuEvent::new_on(backend)?,
                    GpuEvent::new_on(backend)?,
                    GpuEvent::new_on(backend)?,
                ],
                graph_buckets: Vec::new(),
                graph_tick: 0,
                residency_epoch: 0,
                skip_next_entry_govern: false,
                arena_epoch,
                _cached_checkpoint: None,
                stem: None,
            },
            ops_vec,
            shapes_vec,
        )))
    }

    /// Allocates resident chunks for `count` uniform blocks of size `blk_aligned`, honoring the
    /// backend's `max_single_alloc_bytes()` ceiling (`<= 4 GiB` on Vulkan / Arc XPU, `<= 2 GiB`
    /// on unified-memory devices, single allocation on discrete CUDA/ROCm).
    pub fn alloc_chunked_uniform_arena(
        backend: &Arc<CudaBackend>,
        count: usize,
        blk_aligned: usize,
    ) -> Result<(Vec<VmmAllocation>, Vec<(usize, usize)>)> {
        let caps = vec![blk_aligned; count];
        alloc_var_arena(backend, &caps)
    }

    /// Builds `BlockStreamer` from chunked resident `arenas` + `locs` (populated GPU-to-GPU) plus
    /// `tail_blobs`.
    pub fn from_var_arena_and_tail(
        backend: &Arc<CudaBackend>,
        mut arenas: Vec<VmmAllocation>,
        mut locs: Vec<(usize, usize)>,
        mut tail_blobs: Vec<Vec<u8>>,
        max_block_raw_len: usize,
        headroom_bytes: usize,
    ) -> Result<Self> {
        let arena_count = locs.len();
        let num_blocks = arena_count + tail_blobs.len();
        let gran = backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
        let max_block_aligned = align_vmm(max_block_raw_len);

        let dma_done = [
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
        ];
        let compute_done = [
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
        ];

        if tail_blobs.is_empty() {
            return Ok(Self {
                backend: Arc::clone(backend),
                num_blocks,
                num_resident: num_blocks,
                resident_storage: ResidentStorage::VarArena { arenas, locs },
                stream_slots: Vec::new(),
                host_slots: None,
                offloaded_pinned: None,
                offloaded_blobs: CountedBlobs::default(),
                parked_mirror: None,
                dma_done,
                compute_done,
                graph_buckets: Vec::new(),
                graph_tick: 0,
                residency_epoch: 0,
                skip_next_entry_govern: false,
                arena_epoch: 0,
                _cached_checkpoint: None,
                stem: None,
            });
        }

        let stream_slots = vec![
            VmmAllocation::alloc(backend, max_block_aligned)?,
            VmmAllocation::alloc(backend, max_block_aligned)?,
        ];
        let mut ping_pong = [
            AccountedHostBuffer::pinned(max_block_raw_len)?,
            AccountedHostBuffer::pinned(max_block_raw_len)?,
        ];

        let used_now = backend.allocated_vram_bytes();
        let budget = backend.vram_budget_bytes();
        let mut rem = budget
            .saturating_sub(used_now)
            .saturating_sub(headroom_bytes);
        let mut promote_caps = Vec::new();
        for b in &tail_blobs {
            let sz = align_vmm(b.len());
            if sz <= rem {
                rem -= sz;
                promote_caps.push(sz);
            } else {
                break;
            }
        }
        let promote_cnt = promote_caps.len();
        if promote_cnt > 0 {
            let base_chunk = arenas.len();
            let (extra_arenas, extra_locs) = alloc_var_arena(backend, &promote_caps)?;
            arenas.extend(extra_arenas);
            let dma_stream = backend.dma_stream();
            for (idx, blob) in tail_blobs.drain(0..promote_cnt).enumerate() {
                let p = idx % 2;
                if idx >= 2 {
                    dma_done[p].synchronize()?;
                }
                par_copy_bytes(&mut ping_pong[p].as_mut_slice()[..blob.len()], &blob);
                let (rel_c, off) = extra_locs[idx];
                let chunk_idx = base_chunk + rel_c;
                arenas[chunk_idx].copy_from_host_async(
                    off,
                    &ping_pong[p].as_slice()[..blob.len()],
                    dma_stream,
                )?;
                dma_done[p].record(dma_stream)?;
                locs.push((chunk_idx, off));
            }
            backend.sync_dma()?;
        }

        let num_resident = locs.len();
        let (final_stream_slots, final_host_slots) = if tail_blobs.is_empty() {
            (Vec::new(), None)
        } else {
            (stream_slots, Some(ping_pong))
        };

        Ok(Self {
            backend: Arc::clone(backend),
            num_blocks,
            num_resident,
            resident_storage: ResidentStorage::VarArena { arenas, locs },
            stream_slots: final_stream_slots,
            host_slots: final_host_slots,
            offloaded_pinned: None,
            offloaded_blobs: CountedBlobs::new(tail_blobs),
            parked_mirror: None,
            dma_done,
            compute_done,
            graph_buckets: Vec::new(),
            graph_tick: 0,
            residency_epoch: 0,
            skip_next_entry_govern: false,
            arena_epoch: 0,
            _cached_checkpoint: None,
            stem: None,
        })
    }

    /// Builds `BlockStreamer` from a single contiguous `resident_arena` (populated GPU-to-GPU) plus `tail_blobs`.
    pub fn from_arena_and_tail(
        backend: &Arc<CudaBackend>,
        arena: Option<VmmAllocation>,
        arena_count: usize,
        arena_stride: usize,
        mut tail_blobs: Vec<Vec<u8>>,
        max_block_raw_len: usize,
        headroom_bytes: usize,
    ) -> Result<Self> {
        let num_blocks = arena_count + tail_blobs.len();
        let gran = backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
        let max_block_aligned = align_vmm(max_block_raw_len);

        let dma_done = [
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
        ];
        let compute_done = [
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
        ];

        if tail_blobs.is_empty() {
            return Ok(Self {
                backend: Arc::clone(backend),
                num_blocks,
                num_resident: num_blocks,
                resident_storage: ResidentStorage::Arena {
                    arena,
                    arena_count,
                    stride: arena_stride,
                    extra: Vec::new(),
                },
                stream_slots: Vec::new(),
                host_slots: None,
                offloaded_pinned: None,
                offloaded_blobs: CountedBlobs::default(),
                parked_mirror: None,
                dma_done,
                compute_done,
                graph_buckets: Vec::new(),
                graph_tick: 0,
                residency_epoch: 0,
                skip_next_entry_govern: false,
                arena_epoch: 0,
                _cached_checkpoint: None,
                stem: None,
            });
        }

        let stream_slots = vec![
            VmmAllocation::alloc(backend, max_block_aligned)?,
            VmmAllocation::alloc(backend, max_block_aligned)?,
        ];
        let mut ping_pong = [
            AccountedHostBuffer::pinned(max_block_raw_len)?,
            AccountedHostBuffer::pinned(max_block_raw_len)?,
        ];

        let used_now = backend.allocated_vram_bytes();
        let budget = backend.vram_budget_bytes();
        let mut rem = budget
            .saturating_sub(used_now)
            .saturating_sub(headroom_bytes);
        let mut promote_cnt = 0usize;
        for b in &tail_blobs {
            let sz = align_vmm(b.len());
            if sz <= rem {
                rem -= sz;
                promote_cnt += 1;
            } else {
                break;
            }
        }

        let dma_stream = backend.dma_stream();
        let mut extra = Vec::with_capacity(promote_cnt);
        for (idx, blob) in tail_blobs.drain(0..promote_cnt).enumerate() {
            let p = idx % 2;
            if idx >= 2 {
                dma_done[p].synchronize()?;
            }
            par_copy_bytes(&mut ping_pong[p].as_mut_slice()[..blob.len()], &blob);
            let vmm = VmmAllocation::alloc(backend, blob.len())?;
            vmm.copy_from_host_async(0, &ping_pong[p].as_slice()[..blob.len()], dma_stream)?;
            dma_done[p].record(dma_stream)?;
            extra.push(vmm);
        }
        backend.sync_dma()?;

        let num_resident = arena_count + extra.len();
        let (final_stream_slots, final_host_slots) = if tail_blobs.is_empty() {
            (Vec::new(), None)
        } else {
            (stream_slots, Some(ping_pong))
        };

        Ok(Self {
            backend: Arc::clone(backend),
            num_blocks,
            num_resident,
            resident_storage: ResidentStorage::Arena {
                arena,
                arena_count,
                stride: arena_stride,
                extra,
            },
            stream_slots: final_stream_slots,
            host_slots: final_host_slots,
            offloaded_pinned: None,
            offloaded_blobs: CountedBlobs::new(tail_blobs),
            parked_mirror: None,
            dma_done,
            compute_done,
            graph_buckets: Vec::new(),
            graph_tick: 0,
            residency_epoch: 0,
            skip_next_entry_govern: false,
            arena_epoch: 0,
            _cached_checkpoint: None,
            stem: None,
        })
    }

    /// Plans optimal VMM residency vs double-buffered streaming within `backend.vram_budget_bytes()`,
    /// reserving `headroom_bytes` for activations/scratch that are allocated alongside or after the streamer.
    pub fn build(
        backend: &Arc<CudaBackend>,
        mut host_blobs: Vec<Vec<u8>>,
        headroom_bytes: usize,
    ) -> Result<Self> {
        let num_blocks = host_blobs.len();
        let gran = backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;

        let max_raw_len = host_blobs.iter().map(|b| b.len()).max().unwrap_or(256);
        let max_block_aligned = host_blobs
            .iter()
            .map(|b| align_vmm(b.len()))
            .max()
            .unwrap_or(gran);
        let total_all_aligned: usize = host_blobs.iter().map(|b| align_vmm(b.len())).sum();

        let used_now = backend.allocated_vram_bytes();
        let budget = backend.vram_budget_bytes();
        let budget_avail = budget
            .saturating_sub(used_now)
            .saturating_sub(headroom_bytes);
        let hw_avail = backend
            .free_hardware_vram_bytes()
            .saturating_sub(headroom_bytes);
        let avail = budget_avail.min(hw_avail);

        let (num_resident, need_slots) = if total_all_aligned <= avail {
            (num_blocks, false)
        } else {
            let two_slots = 2 * max_block_aligned;
            if avail < two_slots {
                bail!(
                    "VRAM budget too tight even for 2 block staging slots: avail={:.2} MiB, need={:.2} MiB",
                    avail as f64 / 1048576.0,
                    two_slots as f64 / 1048576.0
                );
            }
            let mut rem = avail - two_slots;
            let mut res_cnt = 0usize;
            for b in &host_blobs {
                let sz = align_vmm(b.len());
                if sz <= rem {
                    rem -= sz;
                    res_cnt += 1;
                } else {
                    break;
                }
            }
            (res_cnt, true)
        };

        let stream_slots = if need_slots {
            vec![
                VmmAllocation::alloc(backend, max_block_aligned)?,
                VmmAllocation::alloc(backend, max_block_aligned)?,
            ]
        } else {
            Vec::new()
        };

        let dma_done = [
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
        ];
        let compute_done = [
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
            GpuEvent::new_on(backend)?,
        ];

        let mut ping_pong = [
            AccountedHostBuffer::pinned(max_raw_len)?,
            AccountedHostBuffer::pinned(max_raw_len)?,
        ];

        let dma_stream = backend.dma_stream();
        let mut resident_vmm = Vec::with_capacity(num_resident);
        for (idx, blob) in host_blobs.drain(0..num_resident).enumerate() {
            let p = idx % 2;
            if idx >= 2 {
                dma_done[p].synchronize()?;
            }
            par_copy_bytes(&mut ping_pong[p].as_mut_slice()[..blob.len()], &blob);
            let vmm = VmmAllocation::alloc(backend, blob.len())?;
            vmm.copy_from_host_async(0, &ping_pong[p].as_slice()[..blob.len()], dma_stream)?;
            dma_done[p].record(dma_stream)?;
            resident_vmm.push(vmm);
        }
        backend.sync_dma()?;

        let host_slots = if need_slots {
            Some(ping_pong)
        } else {
            drop(ping_pong);
            None
        };

        Ok(Self {
            backend: Arc::clone(backend),
            num_blocks,
            num_resident,
            resident_storage: ResidentStorage::Blocks(resident_vmm),
            stream_slots,
            host_slots,
            offloaded_pinned: None,
            offloaded_blobs: CountedBlobs::new(host_blobs),
            parked_mirror: None,
            dma_done,
            compute_done,
            graph_buckets: Vec::new(),
            graph_tick: 0,
            residency_epoch: 0,
            skip_next_entry_govern: false,
            arena_epoch: 0,
            _cached_checkpoint: None,
            stem: None,
        })
    }

    pub fn num_resident(&self) -> usize {
        match &self.resident_storage {
            ResidentStorage::Paged(a) => a.0.lock().unwrap().num_resident(),
            _ => self.num_resident,
        }
    }

    /// Takes up what another user of the device changed in the arena since the last look.
    /// Captured graphs stay: a block keeps its address whatever part of it is resident.
    /// Tells the arena the shape of the passes to come, before it is asked what it wants
    /// changed for them. The shape is what the backend holds besides the weights, to 64 MiB:
    /// the model's workspace, which follows the token counts. A graph signature would not
    /// do, as a model gives none for the first passes of a shape.
    fn note_pass_shape(&self) {
        if let ResidentStorage::Paged(a) = &self.resident_storage {
            let mut a = a.0.lock().unwrap();
            let beside = self
                .backend
                .pool()
                .held_beside(&self.backend, a.held_bytes());
            a.note_pass_footprint(beside);
        }
    }

    /// Puts weights that gave all their device memory to another user back on the device
    /// before a pass that asks the arena for every block it reads, so the arena may leave
    /// each block to be read when the pass asks for it. A streamer outside the weight arena
    /// is resumed by its owner.
    fn place_if_parked(&mut self) -> Result<()> {
        if matches!(self.resident_storage, ResidentStorage::Paged(_)) && self.is_parked() {
            self.place_parked(0, true)?;
        }
        if self.is_parked() {
            bail!("BlockStreamer is currently parked on host; call resume_from_pinned_host before a pass");
        }
        Ok(())
    }

    /// Bytes copied so far for operations that had been announced already, when blocks
    /// stream by operation: copies that the pass waited for.
    #[cfg(test)]
    fn bytes_copied_late(&self) -> usize {
        match &self.resident_storage {
            ResidentStorage::Paged(a) => a.0.lock().unwrap().bytes_copied_late(),
            _ => 0,
        }
    }

    /// Whether every block is on the device now.
    pub fn is_all_resident(&mut self) -> bool {
        self.sync_arena_view();
        !self.is_parked() && self.num_resident == self.num_blocks
    }

    /// Whether the blocks could all be put on the device without any other holder giving
    /// memory up.
    pub fn fits_in_free_memory(&self) -> bool {
        let ResidentStorage::Paged(a) = &self.resident_storage else {
            return false;
        };
        let a = a.0.lock().unwrap();
        a.total_bytes() <= a.held_bytes() + self.backend.free_device_bytes()
    }

    /// Puts the blocks on the device to be streamed by operation through a ring of
    /// `ring_ops` times their largest operation, giving back what they hold beyond that.
    /// For weights read during another model's pass, which leave the device memory to that
    /// model's own weights. Other holders are asked only for what the ring lacks.
    pub fn place_for_op_ring(&mut self, ring_ops: usize) -> Result<()> {
        let ResidentStorage::Paged(a) = &self.resident_storage else {
            bail!("only blocks in a weight arena stream by operation");
        };
        {
            let mut a = a.0.lock().unwrap();
            let Some(want) = a.bytes_for_op_ring(ring_ops) else {
                bail!("these blocks were not packed as operations and cannot stream by operation");
            };
            let want = want.min(a.total_bytes());
            self.backend.sync_all()?;
            if a.is_parked() {
                // `want` is fixed by the ring size; `VmmRing::alloc` and `VmmSpanRange::map`
                // ask the pool's other holders once for only what is short, while `a`'s lock
                // keeps this arena out of the holders asked.
                a.resume(want)?;
            } else if a.held_bytes() > want {
                let over = a.held_bytes() - want;
                a.shrink(over)?;
            }
        }
        self.graph_buckets.clear();
        self.sync_arena_view();
        Ok(())
    }

    /// Limits the blocks this streamer places and runs to `window`, for a model whose other
    /// blocks run on another device, or lifts the limit with `None`. The window's blocks are
    /// resident whole in every pass: a pass on a device that cannot hold them fails with
    /// `BlockWindowDoesNotFit`, which a caller answers by lifting the window and running the
    /// model on one device. Only blocks in a weight arena can be limited.
    pub fn set_block_window(&mut self, window: Option<std::ops::Range<usize>>) -> Result<()> {
        let ResidentStorage::Paged(a) = &self.resident_storage else {
            if window.is_none() {
                return Ok(());
            }
            bail!("only blocks in a weight arena can be limited to a block window");
        };
        self.backend.bind_thread();
        self.backend.sync_all()?;
        a.0.lock().unwrap().set_window(window.map(|w| (w.start, w.end)))?;
        self.sync_arena_view();
        Ok(())
    }

    /// Device memory each block takes when it is resident whole, for choosing which blocks
    /// a device's memory can hold. Empty for blocks outside a weight arena.
    pub fn block_device_bytes(&self) -> Vec<usize> {
        match &self.resident_storage {
            ResidentStorage::Paged(a) => a.0.lock().unwrap().block_caps().to_vec(),
            _ => Vec::new(),
        }
    }

    /// Device memory this streamer's blocks can take on its device as the device is now:
    /// what they hold and what is free, less what the arena leaves free at the start of a
    /// stage. A pass's working memory beside the blocks is not known before one has run,
    /// so a block window chosen by this can still be refused memory in its first pass.
    /// Zero for blocks outside a weight arena.
    pub fn block_room_bytes(&self) -> usize {
        match &self.resident_storage {
            ResidentStorage::Paged(a) => {
                let a = a.0.lock().unwrap();
                (a.held_bytes() + self.backend.free_device_bytes()).saturating_sub(a.stage_floor(0))
            }
            _ => 0,
        }
    }

    /// The blocks this streamer is limited to, when it is.
    pub fn block_window(&self) -> Option<std::ops::Range<usize>> {
        match &self.resident_storage {
            ResidentStorage::Paged(a) => a.0.lock().unwrap().window().map(|(s, e)| s..e),
            _ => None,
        }
    }

    fn block_window_scope(&self) -> crate::runtime_ext::BlockWindowScope {
        crate::runtime_ext::BlockWindowScope::enter(self.block_window().map(|w| (w.start, w.end)))
    }

    /// Whether the blocks are in a weight arena.
    pub fn in_weight_arena(&self) -> bool {
        matches!(self.resident_storage, ResidentStorage::Paged(_))
    }

    /// Attaches auxiliary non-block stem/embed/final-head weights to this `BlockStreamer` so the
    /// model owns a single streamer handle that keeps stem weights resident across passes, parks
    /// them automatically with `park_to_pinned_host`, and accounts for them in `mapped_vmm_bytes`
    /// and `stem_caps_bytes`.
    pub fn attach_stem(&mut self, stem: BlockStreamer) {
        self.stem = Some(Box::new(stem));
    }

    #[inline]
    pub fn has_stem(&self) -> bool {
        self.stem.is_some()
    }

    pub fn stem_caps_bytes(&self) -> usize {
        self.stem
            .as_ref()
            .map(|s| s.block_caps_bytes().into_iter().sum())
            .unwrap_or(0)
    }

    /// Holds any attached stem weights resident on the device (supporting both `WeightArena`-backed
    /// and legacy resident-slot streamers).
    pub fn hold_stem(&self) -> Result<Option<ResidentPtrs>> {
        let Some(stem) = &self.stem else {
            return Ok(None);
        };
        stem.hold_all().map(Some)
    }

    /// Puts every block where the backend reads it and keeps it there until the returned
    /// value is dropped, whichever way this streamer holds its blocks. For a model that
    /// reads all of its weights in one pass of its own, such as a small text encoder held
    /// as one block.
    pub fn hold_all(&self) -> Result<ResidentPtrs> {
        if self.in_weight_arena() {
            self.hold_resident()
        } else {
            self.try_resident_ptrs()?.ok_or_else(|| {
                anyhow::anyhow!("the weights are not all where the backend reads them")
            })
        }
    }

    fn ensure_arena_linear_scratch_unlocked(&self, be: &CudaBackend) -> Result<()> {
        if let Some(stem) = &self.stem {
            stem.ensure_arena_linear_scratch_unlocked(be)?;
        }
        let ResidentStorage::Paged(a) = &self.resident_storage else {
            return Ok(());
        };
        let shapes = a.0.lock().unwrap().take_unprobed_linear_shapes(be);
        if let Some(shapes) = shapes {
            crate::linear_exec::ensure_packed_linear_scratch(be, &shapes)?;
        }
        Ok(())
    }

    /// Puts every block on the device, asking other holders for the memory they need, and
    /// keeps them there until the returned value is dropped. For weights read outside a pass
    /// over the blocks, such as a model's first and last layers held as one block. Only for
    /// blocks in a weight arena.
    pub fn hold_resident(&self) -> Result<ResidentPtrs> {
        self.ensure_arena_linear_scratch_unlocked(&self.backend)?;
        self.ensure_on_arrival_scratch_unlocked()?;
        let ResidentStorage::Paged(a) = &self.resident_storage else {
            bail!("hold_resident needs blocks in the weight arena");
        };
        let mut a = a.0.lock().unwrap();
        if a.window().is_some() {
            bail!("blocks limited to a block window cannot all be held on the device");
        }
        if a.num_resident() < self.num_blocks {
            self.backend.sync_all()?;
            let total = a.total_bytes();
            let mut prev_freed = 0usize;
            for iter in 0..8 {
                let have = a.held_bytes().saturating_add(self.backend.free_device_bytes());
                if have >= total {
                    break;
                }
                let base_short = total - have;
                let ask = if iter == 0 {
                    base_short
                } else {
                    base_short.saturating_add(prev_freed.max(base_short.saturating_mul(2)))
                };
                let freed = self.backend.reclaim_vram(ask, false);
                if freed == 0 {
                    break;
                }
                prev_freed = freed;
            }
            a.hold_whole()?;
        }
        let lease = a.lease_addresses();
        Ok(ResidentPtrs {
            ptrs: (0..self.num_blocks).map(|i| a.block_ptr(i)).collect(),
            _lease: Some(lease),
            _host: None,
        })
    }

    fn ensure_on_arrival_scratch_unlocked(&self) -> Result<bool> {
        let ResidentStorage::Paged(a) = &self.resident_storage else {
            return Ok(false);
        };
        let (ws_need, df_need, prev_uploaded, mut ws, mut df) = {
            let mut guard = a.0.lock().unwrap();
            let Some((ws_need, df_need)) = guard.prepare_on_arrival_scratch() else {
                return Ok(false);
            };
            let ctrl = guard.static_lora.as_mut().unwrap();
            let prev_up = if let Some((_, _, _, oa)) = ctrl.on_arrival_plan_mut() {
                let p = oa.dev_factors_uploaded;
                // Mark false while `ws` and `dev_factors` are checked out so any re-entrant
                // `SharedArena::reclaim -> shrink -> sync_on_arrival_resident` during `fit`
                // skips merging until `ws` and `dev_factors` are returned below.
                oa.dev_factors_uploaded = false;
                p
            } else {
                false
            };
            let ws = std::mem::replace(
                &mut ctrl.ws,
                dinkster_hal::ManagedWorkspace::new(&self.backend),
            );
            let df = std::mem::replace(
                &mut ctrl.dev_factors,
                dinkster_hal::ManagedWorkspace::new(&self.backend),
            );
            (ws_need, df_need, prev_up, ws, df)
        };
        let _ = ws.take_active();
        let ws_res = if ws_need > 0 { ws.fit(ws_need) } else { Ok(false) };
        let df_was_active = df.take_active();
        let df_res = if ws_res.is_ok() && df_need > 0 {
            df.fit(df_need)
        } else {
            Ok(false)
        };
        let upload_res = {
            let mut guard = a.0.lock().unwrap();
            let mut up = Ok(());
            let mut need_sync = false;
            if let Some(ctrl) = guard.static_lora.as_mut() {
                ctrl.ws = ws;
                ctrl.dev_factors = df;
                if let (Ok(ws_m), Ok(df_m)) = (&ws_res, &df_res) {
                    if let Some((be, _, df_ref, oa)) = ctrl.on_arrival_plan_mut() {
                        if (!df_was_active || *df_m || !prev_uploaded) && df_need > 0 {
                            up = oa.upload_factors(be, df_ref);
                        } else {
                            oa.dev_factors_uploaded = prev_uploaded || df_need == 0;
                        }
                    }
                    need_sync = (*ws_m || *df_m) && up.is_ok();
                }
            }
            if need_sync {
                up = guard.refresh_on_arrival(false);
            }
            up
        };
        let ws_moved = ws_res?;
        let df_moved = df_res?;
        upload_res?;
        Ok(ws_moved || df_moved)
    }

    pub fn register_static_lora_sites(
        &mut self,
        sites: Vec<crate::static_lora::StaticLoraLayerSite>,
    ) {
        if let ResidentStorage::Paged(a) = &self.resident_storage {
            a.0.lock().unwrap().register_static_lora_sites(sites);
        }
    }

    pub fn apply_static_lora_merge(
        &mut self,
        mode: Option<crate::static_lora::StaticLoraStorageMode>,
        hooks: &[crate::adapter_hooks::AdapterHookSpec],
        ckpt_path: Option<&std::path::Path>,
    ) -> Result<usize> {
        let ResidentStorage::Paged(a) = &self.resident_storage else {
            bail!("static LoRA arena merge requires WeightArena storage");
        };
        if mode.is_some() && self.block_window().is_some() {
            bail!("adapters cannot be merged into weights limited to a block window");
        }
        let arc_a = Arc::clone(a);
        let merge_host = |hooks: &[crate::adapter_hooks::AdapterHookSpec]| -> Result<usize> {
            let (mut ctrl, source) = {
                let mut guard = arc_a.0.lock().unwrap();
                if hooks.is_empty() && !guard.static_lora.as_ref().is_some_and(|c| c.has_merged_host_dirty()) {
                    return Ok(0);
                }
                let ckpt = ckpt_path.context("checkpoint path required for MergedHost LoRA merge")?;
                let source = crate::static_lora::MergedHostSource::capture(ckpt, hooks)?;
                let ctrl = guard.static_lora.take().context("static LoRA sites were not registered")?;
                (ctrl, source)
            };
            // The GPU pool can reclaim resident weights while the merge allocates scratch.
            let mut active = None;
            let result = ctrl.write_merged_host(source, None, |updates, dirty| {
                arc_a.0.lock().unwrap().apply_block_byte_updates(&mut active, updates, dirty)
            });
            let mut guard = arc_a.0.lock().unwrap();
            guard.static_lora = Some(ctrl);
            let matched = result?;
            guard.finish_host_merge();
            Ok(matched)
        };

        let matched = match mode {
            None => {
                arc_a.0.lock().unwrap().remove_on_arrival()?;
                merge_host(&[])?;
                0
            }
            Some(crate::static_lora::StaticLoraStorageMode::OnArrival) => {
                merge_host(&[])?;
                let (plan_opt, matched) = {
                    let guard = arc_a.0.lock().unwrap();
                    let Some(ctrl) = guard.static_lora.as_ref() else {
                        bail!("static LoRA sites were not registered on this BlockStreamer");
                    };
                    ctrl.compile_on_arrival(hooks)?
                };
                if let Some(plan) = plan_opt {
                    {
                        let mut guard = arc_a.0.lock().unwrap();
                        let had_oa = guard
                            .static_lora
                            .as_ref()
                            .is_some_and(|c| c.has_on_arrival());
                        if !had_oa {
                            guard.ensure_full_host_backing()?;
                        }
                        guard.remove_on_arrival()?;
                        guard
                            .static_lora
                            .as_mut()
                            .unwrap()
                            .install_on_arrival(Some(plan));
                    }
                    self.ensure_on_arrival_scratch_unlocked()?;
                    if !self.is_parked() {
                        arc_a.0.lock().unwrap().refresh_on_arrival(true)?;
                    }
                } else {
                    arc_a.0.lock().unwrap().remove_on_arrival()?;
                }
                matched
            }
            Some(crate::static_lora::StaticLoraStorageMode::MergedHost) => {
                arc_a.0.lock().unwrap().remove_on_arrival()?;
                merge_host(hooks)?
            }
        };
        self.graph_buckets.clear();
        self.sync_arena_view();
        Ok(matched)
    }

    fn begin_arena_pass(&mut self) -> Result<Option<ArenaPass>> {
        self.ensure_arena_linear_scratch_unlocked(&self.backend)?;
        self.sync_arena_view();
        let ResidentStorage::Paged(a) = &self.resident_storage else {
            return Ok(None);
        };
        // A layer read in row tiles stages its output in the kernel workspace. That is
        // mapped now, while the weights can still give way for it.
        let wanted = self.backend.row_tile_scratch();
        let tiles = wanted > 0 && a.0.lock().unwrap().reads_row_tiles();
        if tiles {
            self.backend.kernel_workspace(wanted)?;
            // The weights may have given everything to that request; they take what is
            // left now.
            if self.is_parked() {
                self.resume_from_pinned_host(0)?;
                self.sync_arena_view();
            }
        }
        if self.ensure_on_arrival_scratch_unlocked()? {
            if self.is_parked() {
                self.resume_from_pinned_host(self.backend.pool().driver_headroom(&self.backend))?;
            } else {
                let became_parked = {
                    let ResidentStorage::Paged(a) = &self.resident_storage else {
                        unreachable!()
                    };
                    let mut guard = a.0.lock().unwrap();
                    let driver_def = guard.driver_deficit();
                    if driver_def > 0 {
                        self.backend.sync_all()?;
                        guard.shrink_of_own_accord(driver_def)?;
                    }
                    guard.is_parked()
                };
                if became_parked {
                    self.resume_from_pinned_host(self.backend.pool().driver_headroom(&self.backend))?;
                }
            }
            self.sync_arena_view();
        }
        if self.is_parked() {
            self.resume_from_pinned_host(0)?;
            self.sync_arena_view();
        }
        let ResidentStorage::Paged(a) = &self.resident_storage else {
            unreachable!()
        };
        let pass = ArenaPass(Arc::clone(a));
        a.0.lock().unwrap().begin_pass()?;
        Ok(Some(pass))
    }

    /// How many blocks from the first on the pass that has begun reads where they are. It
    /// asks the arena for the others, among them every block from the first one a
    /// placement left to the pass to read.
    fn blocks_read_in_place(&self) -> usize {
        match &self.resident_storage {
            ResidentStorage::Paged(a) => a.0.lock().unwrap().ready_prefix(),
            _ => self.num_resident,
        }
    }

    fn sync_arena_view(&mut self) {
        if let ResidentStorage::Paged(a) = &self.resident_storage {
            let a = a.0.lock().unwrap();
            if a.epoch() != self.arena_epoch {
                self.arena_epoch = a.epoch();
                self.residency_epoch = self.residency_epoch.wrapping_add(1);
                self.graph_buckets.clear();
                self.graph_tick = 0;
            }
            self.num_resident = a.resident_prefix();
        }
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Whether some weights are off the device, so that memory left unused is weights not
    /// resident.
    pub fn streams_weights(&self) -> bool {
        self.num_resident < self.num_blocks
    }

    /// Where the blocks are now. A model's output does not depend on it.
    pub fn placement(&self) -> WeightPlacement {
        // The arena's lock is not reentrant, and the backend takes it when an allocation is
        // refused. It is held here for two reads that allocate nothing, and released before
        // `mapped_vmm_bytes` takes it again.
        let (resident_blocks, by_operation) = match &self.resident_storage {
            ResidentStorage::Paged(a) => {
                let arena = a.0.lock().unwrap();
                (arena.num_resident(), arena.pages_by_op())
            }
            _ => (self.num_resident, false),
        };
        WeightPlacement {
            blocks: self.num_blocks,
            resident_blocks,
            by_operation,
            device_bytes: self.mapped_vmm_bytes(),
        }
    }

    /// Whether a model whose workspace has `mapped` bytes should plan it again for a shape
    /// that needs `needed`. A workspace that only grows keeps weights off the device: the
    /// second stage of a two-stage workflow needs several GiB more than the first, and the
    /// next prompt starts at the first again. Below two pages of the weight arena no further
    /// weight would become resident, so a smaller difference is left alone.
    pub fn workspace_is_oversized(&self, needed: usize, mapped: usize) -> bool {
        self.streams_weights() && needed + (64 << 20) <= mapped
    }

    /// Replaces `ws` by an allocation of `bytes`. The old one is unmapped first, and when
    /// the new one still does not fit beside the weights they come off the device, the
    /// workspace is mapped, and as many weights as fit beside it are mapped again.
    pub fn remap_workspace(&mut self, ws: &mut VmmAllocation, bytes: usize) -> Result<()> {
        let _ = ws.unmap();
        let free = self
            .backend
            .vram_budget_bytes()
            .saturating_sub(self.backend.allocated_vram_bytes())
            .min(self.backend.free_hardware_vram_bytes());
        if bytes > free && !self.is_parked() {
            self.park_to_pinned_host()?;
            *ws = VmmAllocation::alloc(&self.backend, bytes)?;
            self.resume_from_pinned_host(256 << 20)?;
        } else {
            *ws = VmmAllocation::alloc(&self.backend, bytes)?;
        }
        Ok(())
    }

    #[inline]
    pub fn is_parked(&self) -> bool {
        if let ResidentStorage::Paged(a) = &self.resident_storage {
            return a.0.lock().unwrap().is_parked();
        }
        self.parked_mirror.as_ref().map(|m| m.2).unwrap_or(false)
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        let res_bytes = match &self.resident_storage {
            ResidentStorage::Arena { arena, extra, .. } => {
                arena.as_ref().map(|a| a.mapped_bytes()).unwrap_or(0)
                    + extra.iter().map(|v| v.mapped_bytes()).sum::<usize>()
            }
            ResidentStorage::VarArena { arenas, .. } => {
                arenas.iter().map(|a| a.mapped_bytes()).sum()
            }
            ResidentStorage::Blocks(v) => v.iter().map(|b| b.mapped_bytes()).sum(),
            ResidentStorage::Paged(a) => a.0.lock().unwrap().held_bytes(),
            // Nothing is mapped on a device: the blocks are host buffers `HostRamPool` counts.
            ResidentStorage::Host(_) => 0,
        };
        let slot_bytes: usize = self.stream_slots.iter().map(|s| s.mapped_bytes()).sum();
        let stem_bytes = self.stem.as_ref().map_or(0, |s| s.mapped_vmm_bytes());
        res_bytes + slot_bytes + stem_bytes
    }

    #[inline]
    fn pinned_tail(&self) -> Option<(&AccountedHostBuffer, &[(usize, usize)])> {
        if let Some((pbuf, spans)) = &self.offloaded_pinned {
            if pbuf.is_registered() {
                return Some((pbuf, spans.as_slice()));
            }
            None
        } else if let Some((pbuf, all_spans, is_parked)) = &self.parked_mirror {
            if !*is_parked && pbuf.is_registered() && self.num_resident < all_spans.len() {
                Some((pbuf, &all_spans[self.num_resident..]))
            } else {
                None
            }
        } else {
            None
        }
    }

    #[inline]
    fn unpinned_tail_ptr_len(&self, s_idx: usize) -> (*const u8, usize) {
        if let Some((pbuf, spans)) = &self.offloaded_pinned {
            let (off, len) = spans[s_idx];
            (unsafe { pbuf.as_slice().as_ptr().add(off) }, len)
        } else if let Some((pbuf, all_spans, is_parked)) = &self.parked_mirror {
            if !*is_parked && self.num_resident + s_idx < all_spans.len() {
                let (off, len) = all_spans[self.num_resident + s_idx];
                return (unsafe { pbuf.as_slice().as_ptr().add(off) }, len);
            }
            let src = &self.offloaded_blobs[s_idx];
            (src.as_ptr(), src.len())
        } else {
            let src = &self.offloaded_blobs[s_idx];
            (src.as_ptr(), src.len())
        }
    }

    pub fn block_caps_bytes(&self) -> Vec<usize> {
        if let ResidentStorage::Paged(a) = &self.resident_storage {
            return a.0.lock().unwrap().block_lens();
        }
        if let ResidentStorage::Host(h) = &self.resident_storage {
            return (0..self.num_blocks).map(|i| h.host.packed_len(i)).collect();
        }
        if let Some((_, all_spans, _)) = &self.parked_mirror {
            return all_spans.iter().map(|&(_, l)| l).collect();
        }
        let mut lens = Vec::with_capacity(self.num_blocks);
        for i in 0..self.num_resident {
            let l = match &self.resident_storage {
                ResidentStorage::Blocks(v) => v[i].len_bytes(),
                ResidentStorage::Paged(_) | ResidentStorage::Host(_) => unreachable!(),
                ResidentStorage::Arena {
                    arena_count,
                    stride,
                    extra,
                    ..
                } => {
                    if i < *arena_count {
                        *stride
                    } else {
                        extra[i - *arena_count].len_bytes()
                    }
                }
                ResidentStorage::VarArena { arenas, locs } => {
                    let (c, off) = locs[i];
                    let end = match locs.get(i + 1) {
                        Some(&(next_c, next_off)) if next_c == c => next_off,
                        _ => arenas[c].len_bytes(),
                    };
                    end.saturating_sub(off)
                }
            };
            lens.push(l);
        }
        for s_idx in 0..(self.num_blocks - self.num_resident) {
            let l = if let Some((_, spans)) = &self.offloaded_pinned {
                spans[s_idx].1
            } else {
                self.offloaded_blobs[s_idx].len()
            };
            lens.push(l);
        }
        lens
    }

    /// What `park_to_pinned_host` would have to copy to the host now, for the blocks and
    /// their stem: the bytes of a weight arena that the checkpoint cannot give back, and
    /// the mirror the first park makes of blocks held outside an arena.
    fn park_copy_bytes(&self) -> usize {
        let stem = self.stem.as_ref().map_or(0, |stem| stem.park_copy_bytes());
        let own = match &self.resident_storage {
            ResidentStorage::Host(_) => 0,
            ResidentStorage::Paged(arena) => arena.0.lock().unwrap().park_copy_bytes(),
            _ if self.parked_mirror.is_some() => 0,
            _ => self.block_caps_bytes().iter().map(|len| (len + 255) & !255).sum(),
        };
        stem + own
    }

    /// Parks 100% of GPU VMM blocks & staging slots (`cuMemUnmap` + `cuMemRelease` -> `0` bytes fragmentation)
    /// into a persistent 2 MiB `MADV_HUGEPAGE` + `cudaHostRegister` host mirror.
    /// Subsequent calls after the first park require `0` D2H PCIe copies (`< 0.2 ms` pure VMM unmap).
    ///
    /// Beside an open managed call, blocks loaded without a grant leave only where the
    /// host needs no copy of them (`UncountedHostCopy`). Otherwise they and their stem
    /// stay on the device as they are, and this returns `0`: an engine that parks several
    /// stores one after another is then never left with an error and part of it gone.
    pub fn park_to_pinned_host(&mut self) -> Result<usize> {
        if host_copy_is_uncounted(&self.backend) && self.park_copy_bytes() > 0 {
            return Ok(0);
        }
        let stem_freed = match &mut self.stem {
            Some(s) => s.park_to_pinned_host()?,
            None => 0,
        };
        if self.is_parked() {
            return Ok(stem_freed);
        }
        // Blocks read in place hold no device memory, and host memory only during a pass.
        if matches!(self.resident_storage, ResidentStorage::Host(_)) {
            return Ok(stem_freed);
        }
        if let ResidentStorage::Paged(a) = &self.resident_storage {
            let mut a = a.0.lock().unwrap();
            self.backend.sync_all()?;
            let freed = a.park()?;
            self.num_resident = 0;
            self.graph_buckets.clear();
            self.graph_tick = 0;
            self.residency_epoch = self.residency_epoch.wrapping_add(1);
            self.skip_next_entry_govern = false;
            return Ok(freed + stem_freed);
        }
        let freed_bytes = self.mapped_vmm_bytes();
        self.backend.sync_all()?;
        self.invalidate_graphs();
        self.residency_epoch = self.residency_epoch.wrapping_add(1);
        self.skip_next_entry_govern = false;

        if let Some((_, _, is_p)) = &mut self.parked_mirror {
            self.resident_storage = ResidentStorage::Blocks(Vec::new());
            self.num_resident = 0;
            self.stream_slots.clear();
            self.host_slots = None;
            self.offloaded_pinned = None;
            self.offloaded_blobs = CountedBlobs::default();
            *is_p = true;
            return Ok(freed_bytes + stem_freed);
        }

        let lens = self.block_caps_bytes();

        let mut all_spans = Vec::with_capacity(self.num_blocks);
        let mut total_cap = 0usize;
        for &l in &lens {
            all_spans.push((total_cap, l));
            total_cap += (l + 255) & !255;
        }

        // Once the device memory goes the mirror is the only copy of the blocks, so idle
        // copies give way to it.
        let admitted =
            dinkster_hal::HostRamPool::global().admit_required(host_mapping_bytes(total_cap));
        let mut pbuf = PinnedHostBuffer::alloc_huge_unpinned(total_cap.max(4096))
            .map(AccountedHostBuffer::owned)?;
        admitted.note_allocated(pbuf.accounted_bytes());
        drop(admitted);
        let base_addr = pbuf.as_mut_ptr() as usize;

        // Fault 2 MiB hugepages in parallel across all CPU cores (and copy any host tail blocks at the same time).
        let num_res = self.num_resident;
        let res_byte_end = if num_res < all_spans.len() {
            all_spans[num_res].0
        } else {
            total_cap
        };
        if res_byte_end > 0 {
            let page_step = 4096usize;
            let n_pages = (res_byte_end + page_step - 1) / page_step;
            (0..n_pages).into_par_iter().for_each(|pi| {
                let off = pi * page_step;
                unsafe { std::ptr::write_volatile((base_addr + off) as *mut u8, 0) };
            });
        }
        if num_res < self.num_blocks {
            if let Some((old_pbuf, old_spans)) = &self.offloaded_pinned {
                let src_base = old_pbuf.as_slice().as_ptr() as usize;
                (0..(self.num_blocks - num_res))
                    .into_par_iter()
                    .for_each(|s_idx| {
                        let (dst_off, len) = all_spans[num_res + s_idx];
                        let (src_off, _) = old_spans[s_idx];
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                (src_base + src_off) as *const u8,
                                (base_addr + dst_off) as *mut u8,
                                len,
                            );
                        }
                    });
            } else {
                let blobs = &self.offloaded_blobs;
                (0..(self.num_blocks - num_res))
                    .into_par_iter()
                    .for_each(|s_idx| {
                        let (dst_off, len) = all_spans[num_res + s_idx];
                        let src = &blobs[s_idx];
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr(),
                                (base_addr + dst_off) as *mut u8,
                                len,
                            );
                        }
                    });
            }
        }
        // Release old offloaded tail buffers BEFORE registering `pbuf` so `g_pinned_host_bytes`
        // never temporarily double-counts both mirrors against the 35% WDDM/WSL2 pinned quota.
        self.offloaded_pinned = None;
        self.offloaded_blobs = CountedBlobs::default();
        self.host_slots = None;
        let is_uma = self.backend.memory_telemetry().is_integrated;
        if !is_uma {
            let _ = pbuf.try_register_cuda();
        } else {
            self.stream_slots.clear();
        }

        let dma_stream = self.backend.dma_stream();
        // Kept until the queued copies below have finished: freeing a block's device memory
        // while its copy is still on the DMA stream makes the copy read unmapped addresses.
        let mut old_storage = std::mem::replace(
            &mut self.resident_storage,
            ResidentStorage::Blocks(Vec::new()),
        );
        match &mut old_storage {
            ResidentStorage::Paged(_) | ResidentStorage::Host(_) => unreachable!(),
            ResidentStorage::Blocks(v) => {
                for (i, blk) in v.iter_mut().take(num_res).enumerate() {
                    let (dst_off, len) = all_spans[i];
                    pbuf.copy_from_vmm(dst_off, len, blk, 0, dma_stream)?;
                    if is_uma {
                        self.backend.sync_dma()?;
                        let _ = blk.unmap();
                    }
                }
            }
            ResidentStorage::Arena {
                arena,
                arena_count,
                stride,
                extra,
            } => {
                let (arena_count, stride) = (*arena_count, *stride);
                let in_arena = num_res.min(arena_count);
                if in_arena > 0 {
                    let ar = arena.as_ref().unwrap();
                    for i in 0..in_arena {
                        let (dst_off, len) = all_spans[i];
                        pbuf.copy_from_vmm(dst_off, len, ar, i * stride, dma_stream)?;
                    }
                    if is_uma {
                        self.backend.sync_dma()?;
                        if let Some(mut ar) = arena.take() {
                            let _ = ar.unmap();
                        }
                    }
                }
                for (ei, blk) in extra.iter_mut().enumerate() {
                    let i = arena_count + ei;
                    if i >= num_res {
                        break;
                    }
                    let (dst_off, len) = all_spans[i];
                    pbuf.copy_from_vmm(dst_off, len, blk, 0, dma_stream)?;
                    if is_uma {
                        self.backend.sync_dma()?;
                        let _ = blk.unmap();
                    }
                }
            }
            ResidentStorage::VarArena { arenas, locs } => {
                let mut cur_chunk: Option<usize> = None;
                for i in 0..num_res {
                    let (dst_off, len) = all_spans[i];
                    let (c, off) = locs[i];
                    if is_uma {
                        if let Some(prev_c) = cur_chunk {
                            if prev_c != c {
                                self.backend.sync_dma()?;
                                let _ = arenas[prev_c].unmap();
                            }
                        }
                        cur_chunk = Some(c);
                    }
                    pbuf.copy_from_vmm(dst_off, len, &arenas[c], off, dma_stream)?;
                }
                if is_uma {
                    if let Some(last_c) = cur_chunk {
                        self.backend.sync_dma()?;
                        let _ = arenas[last_c].unmap();
                    }
                }
            }
        }
        if !is_uma {
            self.backend.sync_dma()?;
        }
        drop(old_storage);

        self.num_resident = 0;
        self.stream_slots.clear();
        self.host_slots = None;
        self.offloaded_pinned = None;
        self.offloaded_blobs = CountedBlobs::default();
        self.parked_mirror = Some((pbuf, all_spans, true));
        Ok(freed_bytes + stem_freed)
    }

    /// The buffers a load packs blocks in on their way to the device when the blocks keep
    /// no host copy: up to six of `max_cap` bytes, each counted by the pool while it lives.
    /// One serves the load, so it is made whatever the host has, with idle copies giving
    /// way to it. The others only let blocks be packed side by side: each is made while
    /// the pool has room for it with nothing giving way, since an idle copy saves another
    /// model more than a buffer saves this load, and the load goes on without the ones it
    /// does not get. Page-locking is a separate matter with a quota of its own: a buffer
    /// that is not page-locked reaches the device through the device's transfer buffers.
    fn alloc_pack_staging_buffers(
        shared_host: &crate::shared_host::SharedHostWeights,
        block_count: usize,
        max_cap: usize,
    ) -> Result<Vec<AccountedHostBuffer>> {
        let pool = dinkster_hal::HostRamPool::global();
        let cap = max_cap.max(4096);
        let mut out = Vec::with_capacity(block_count.min(6));
        for n in 0..block_count.min(6) {
            if n == 0 {
                pool.ensure_host_ram_budget(cap, shared_host.id());
            } else if pool.optional_room_bytes() < cap {
                break;
            }
            let buf = match AccountedHostBuffer::for_repack(cap) {
                Ok(buf) => buf,
                Err(e) if n == 0 => return Err(e),
                Err(_) => break,
            };
            shared_host.try_register_with_tier1(buf.inner());
            out.push(buf);
        }
        Ok(out)
    }

    #[inline]
    fn post_reclaim_unused(be: &CudaBackend, pre_unused: usize, freed: usize) -> usize {
        be.pool().free_bytes_after_reclaim(be, pre_unused, freed)
    }

    #[inline]
    fn choose_resume_avail_on(
        a: &WeightArena,
        unused: usize,
        headroom_bytes: usize,
    ) -> usize {
        let mut avail = unused.saturating_sub(headroom_bytes);
        if !a.can_run_in(avail) {
            avail = unused;
        }
        avail
    }

    /// Asks other holders for what `a` lacks of `unused` free bytes to come back whole,
    /// and returns the memory to place `a` in and whether the last reading of free memory
    /// showed less than the holders gave (`grow_after_short_reclaim`).
    fn reclaim_until_runnable_on(
        be: &CudaBackend,
        a: &WeightArena,
        mut unused: usize,
        headroom_bytes: usize,
    ) -> (usize, bool) {
        let wanted = a.total_bytes().saturating_add(headroom_bytes);
        let is_wddm = be.pool().is_wddm(be);
        let mut prev_freed = 0usize;
        let (first_unused, mut freed_in_all) = (unused, 0usize);
        for iter in 0..8 {
            if unused >= wanted {
                break;
            }
            let base_short = wanted - unused;
            // On Windows WDDM, an active external consumer whose pages were temporarily evicted
            // by an earlier larger stage can absorb the first incremental shrink without raising
            // `free_device_bytes()`. Escalate subsequent iterations so idle holders retire the
            // remaining overcommit debt before `a` plans its residency.
            let ask = if iter == 0 || !is_wddm {
                base_short
            } else {
                base_short.saturating_add(prev_freed.max(1 << 30))
            };
            let freed = be.reclaim_vram_to_run(ask);
            unused = Self::post_reclaim_unused(be, unused, freed);
            freed_in_all = freed_in_all.saturating_add(freed);
            if freed == 0 || !is_wddm {
                break;
            }
            prev_freed = freed;
        }
        let fell_short = Self::reclaim_fell_short(be, first_unused, freed_in_all, unused);
        (
            Self::choose_resume_avail_on(a, unused, headroom_bytes),
            fell_short,
        )
    }

    /// Whether `now_unused`, read on a discrete Windows (WDDM) device after other holders
    /// gave back `freed` bytes while `pre_unused` were free, shows less than they gave.
    /// There the reading is the system's, and the system's budget for the process can stay
    /// lowered for a moment after memory is released. Another process can also have taken
    /// the memory, and the reading cannot tell the two apart: it stands, and the placement
    /// sized by it is followed by `grow_after_short_reclaim`. On other devices the reading
    /// already counts what was given back.
    fn reclaim_fell_short(
        be: &CudaBackend,
        pre_unused: usize,
        freed: usize,
        now_unused: usize,
    ) -> bool {
        let budget_left = be
            .vram_budget_bytes()
            .saturating_sub(be.allocated_vram_bytes());
        crate::weight_arena::reading_short_of_release(pre_unused, freed, budget_left, now_unused)
            && be.pool().is_wddm(be)
    }

    /// Lets `a` take the device memory other holders gave back for it that its placement
    /// could not count on, because the reading it was sized by showed less than they gave
    /// (`reclaim_fell_short`). The placement has taken its time since, so free memory is
    /// read once more here, before the model runs, and the model grows into what the
    /// device reports, leaving `keep_free`. Nothing is assumed of the release: memory
    /// another process took is not free in the new reading either, and the model stays as
    /// it was placed. A model that runs one pass a stage has no later pass to grow before.
    fn grow_after_short_reclaim(
        &self,
        be: &CudaBackend,
        a: &mut WeightArena,
        keep_free: usize,
    ) -> Result<()> {
        let unused = be.free_device_bytes();
        if let Some(target) = a.growth_target_after_short_reclaim(unused, keep_free) {
            self.backend.sync_all()?;
            if !std::ptr::eq(Arc::as_ptr(&self.backend), be) {
                be.sync_all()?;
            }
            a.grow_to(target)?;
        }
        Ok(())
    }

    /// Records `arena` as the stage that runs on the device, and returns whether another
    /// stage has run there since its last pass. The arena is told of a new turn here,
    /// whichever caller's claim finds it: a pass may claim more than once, and only its
    /// first claim reads the change.
    fn claim_stage_turn(backend: &CudaBackend, arena: &Arc<SharedArena>) -> bool {
        let switched = backend.pool().claim_stage_turn(Arc::as_ptr(arena) as usize);
        if switched {
            arena.0.lock().unwrap().begin_stage_turn();
        }
        switched
    }

    /// Resumes a `park_to_pinned_host` streamer back onto GPU VMM at full PCIe DMA bandwidth (`0` disk I/O),
    /// dynamically adapting `num_resident` and 2/3-slot lookahead to current available VRAM!
    pub fn resume_from_pinned_host(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.place_parked(headroom_bytes, false)
    }

    /// `resume_from_pinned_host`. `for_pass` says that a pass which asks the arena for
    /// every block it reads is about to run (`WeightArena::resume_for_pass`).
    fn place_parked(&mut self, headroom_bytes: usize, for_pass: bool) -> Result<usize> {
        if matches!(self.resident_storage, ResidentStorage::Host(_)) {
            return Ok(0);
        }
        if matches!(self.resident_storage, ResidentStorage::Paged(_)) {
            let _ = self.ensure_on_arrival_scratch_unlocked()?;
        }
        if let ResidentStorage::Paged(a) = &self.resident_storage {
            Self::claim_stage_turn(&self.backend, a);
            let mut a = a.0.lock().unwrap();
            if !a.is_parked() {
                return Ok(0);
            }
            // The lock is held, so this arena is not among the holders asked. What they
            // free is this process's to map again even while the device is below the
            // driver's reserve, where it does not show as free.
            let unused = self.backend.free_device_bytes();
            // Weights whose load left placing them to their first pass keep the device
            // memory that load was to leave free.
            let deferred = a.take_deferred_headroom();
            let headroom_bytes = headroom_bytes.max(deferred);
            let (avail, fell_short) =
                Self::reclaim_until_runnable_on(&self.backend, &a, unused, headroom_bytes);
            let placed = if for_pass { a.resume_for_pass(avail) } else { a.resume(avail) };
            if let Err(error) = placed {
                if a.is_parked() {
                    a.defer_placement(deferred);
                }
                return Err(error);
            }
            if fell_short {
                let keep_free = a.stage_floor(headroom_bytes);
                self.grow_after_short_reclaim(&self.backend, &mut a, keep_free)?;
            }
            self.num_resident = a.resident_prefix();
            return Ok(a.held_bytes());
        }
        self.resume_staging_slots(headroom_bytes)
    }

    /// `resume_from_pinned_host` for blocks outside a weight arena.
    fn resume_staging_slots(&mut self, headroom_bytes: usize) -> Result<usize> {
        let Some((pbuf, all_spans, is_parked)) = &mut self.parked_mirror else {
            return Ok(0);
        };
        if !*is_parked {
            return Ok(0);
        }

        let gran = self.backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
        let aligned_caps: Vec<usize> = all_spans.iter().map(|&(_, l)| align_vmm(l)).collect();
        let total_all_aligned: usize = aligned_caps.iter().sum();

        let used_now = self.backend.allocated_vram_bytes();
        let budget = self.backend.vram_budget_bytes();
        let budget_avail = budget
            .saturating_sub(used_now)
            .saturating_sub(headroom_bytes);
        let hw_avail = self
            .backend
            .free_hardware_vram_bytes()
            .saturating_sub(headroom_bytes);
        let mut avail = budget_avail.min(hw_avail);
        // The headroom is a cushion for later allocations. When the two staging slots only fit
        // without it, streaming every block with no cushion is better than refusing to run.
        let two_slots = 2 * aligned_caps.iter().copied().max().unwrap_or(gran);
        if total_all_aligned > avail && avail < two_slots {
            let floor = 32usize << 20;
            avail = budget
                .saturating_sub(used_now)
                .min(self.backend.free_hardware_vram_bytes())
                .saturating_sub(floor);
        }

        let (new_res, num_slots, slot_aligned) = if total_all_aligned <= avail {
            (self.num_blocks, 0usize, 0usize)
        } else {
            let mut suffix_max = vec![gran; self.num_blocks + 1];
            for i in (0..self.num_blocks).rev() {
                suffix_max[i] = aligned_caps[i].max(suffix_max[i + 1]);
            }
            if avail < 2 * suffix_max[0] {
                bail!(
                    "resume_from_pinned_host: VRAM budget too tight for 2 staging slots (avail={:.2} MiB, need={:.2} MiB)",
                    avail as f64 / 1048576.0,
                    (2 * suffix_max[0]) as f64 / 1048576.0
                );
            }
            let mut prefix_sum = 0usize;
            let mut best_res = 0usize;
            let mut best_res_prefix = 0usize;
            for r in 0..self.num_blocks {
                prefix_sum += aligned_caps[r];
                let tail_slot = suffix_max[r + 1];
                if r + 1 < self.num_blocks && prefix_sum + 2 * tail_slot <= avail {
                    best_res = r + 1;
                    best_res_prefix = prefix_sum;
                }
            }
            let s_align = suffix_max[best_res];
            let rem_after_res = avail.saturating_sub(best_res_prefix);
            let k_slots = if self.num_blocks - best_res >= 3 && rem_after_res >= 3 * s_align {
                3usize
            } else {
                2usize
            };
            (best_res, k_slots, s_align)
        };

        let mut stream_slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            stream_slots.push(VmmAllocation::alloc(&self.backend, slot_aligned)?);
        }

        let is_uma = self.backend.memory_telemetry().is_integrated;
        let dma_stream = self.backend.dma_stream();
        let (arenas, locs) = if is_uma && new_res > 0 {
            let (chunks, locs) =
                plan_arena_chunks(&aligned_caps[..new_res], arena_chunk_limit(&self.backend));
            let mut arenas = Vec::with_capacity(chunks.len());
            let mut blk_idx = 0usize;
            for (c_idx, &chunk_bytes) in chunks.iter().enumerate() {
                let ar = VmmAllocation::alloc(&self.backend, chunk_bytes)?;
                while blk_idx < new_res && locs[blk_idx].0 == c_idx {
                    let (off_i, len_i) = all_spans[blk_idx];
                    let (_, dst_off) = locs[blk_idx];
                    pbuf.copy_to_vmm(off_i, len_i, &ar, dst_off, dma_stream)?;
                    blk_idx += 1;
                }
                self.backend.sync_dma()?;
                arenas.push(ar);
            }
            (arenas, locs)
        } else {
            let (arenas, locs) = alloc_var_arena(&self.backend, &aligned_caps[..new_res])?;
            if !arenas.is_empty() {
                for i in 0..new_res {
                    let (off_i, len_i) = all_spans[i];
                    let (c, off) = locs[i];
                    pbuf.copy_to_vmm(off_i, len_i, &arenas[c], off, dma_stream)?;
                }
                self.backend.sync_dma()?;
            }
            (arenas, locs)
        };

        let need_host_slots = new_res < self.num_blocks && !pbuf.is_registered();
        let max_tail_raw = if need_host_slots {
            all_spans[new_res..]
                .iter()
                .map(|&(_, l)| l)
                .max()
                .unwrap_or(4096)
                .max(4096)
        } else {
            0
        };

        *is_parked = false;
        self.residency_epoch = self.residency_epoch.wrapping_add(1);
        self.num_resident = new_res;
        self.resident_storage = ResidentStorage::VarArena { arenas, locs };
        self.stream_slots = stream_slots;
        self.host_slots = if need_host_slots {
            Some([
                AccountedHostBuffer::pinned(max_tail_raw)?,
                AccountedHostBuffer::pinned(max_tail_raw)?,
            ])
        } else {
            None
        };
        if is_uma {
            if new_res < self.num_blocks {
                // Keep only the unpromoted tail in host DRAM and drop the full parked mirror so
                // unified physical DRAM never retains duplicate copies of resident blocks 0..new_res.
                let mut tail_spans = Vec::with_capacity(self.num_blocks - new_res);
                let mut tail_cap = 0usize;
                for &(_, len_i) in &all_spans[new_res..] {
                    tail_spans.push((tail_cap, len_i));
                    tail_cap += (len_i + 255) & !255;
                }
                let mut tail_pbuf = PinnedHostBuffer::alloc_huge_unpinned(tail_cap.max(4096))
                    .map(AccountedHostBuffer::owned)?;
                let src_base = pbuf.as_slice().as_ptr();
                let dst_base = tail_pbuf.as_mut_ptr();
                for (ti, &(src_off, len_i)) in all_spans[new_res..].iter().enumerate() {
                    let (dst_off, _) = tail_spans[ti];
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_base.add(src_off),
                            dst_base.add(dst_off),
                            len_i,
                        );
                    }
                }
                self.offloaded_pinned = Some((tail_pbuf, tail_spans));
            }
            self.parked_mirror = None;
        }
        Ok(self.mapped_vmm_bytes())
    }

    /// When all `num_blocks` reside in VMM (`num_resident == num_blocks`), returns their fixed VMM
    /// device pointers so whole-model execution (e.g. 36-layer autoregressive LLM decode) can be
    /// captured into ONE single `CudaGraph`.
    ///
    /// The model stays fully resident for as long as the returned value lives: an allocation
    /// that would otherwise take weights off the device is answered by other holders or
    /// refused. Drop it before allocating a workspace that the weights should make room for.
    pub fn all_resident_ptrs(&self) -> Option<ResidentPtrs> {
        // A failed probe falls back to a pass, which reports the reload error.
        self.try_resident_ptrs().ok().flatten()
    }

    /// Distinguishes a streamed pass from a failed reload on a host-memory backend.
    pub fn try_resident_ptrs(&self) -> Result<Option<ResidentPtrs>> {
        // The lease is taken first, so the arena cannot shrink between the check and it.
        let lease = self.hold_addresses();
        let host = self.hold_host_blocks()?;
        // Under a block window the other blocks have addresses and no memory.
        if self.block_window().is_none() && self.num_resident() == self.num_blocks {
            Ok(Some(ResidentPtrs {
                ptrs: (0..self.num_blocks)
                    .map(|i| self.resident_storage.block_ptr(i))
                    .collect(),
                _lease: lease,
                _host: host,
            }))
        } else {
            Ok(None)
        }
    }

    /// Keeps the weights where they are until the returned value is dropped, for code that
    /// reads `resident_block_ptr` and uses the addresses outside `run_all`.
    pub fn hold_addresses(&self) -> Option<AddressLease> {
        match &self.resident_storage {
            ResidentStorage::Paged(a) => Some(a.0.lock().unwrap().lease_addresses()),
            _ => None,
        }
    }

    /// Returns block `block_idx`'s fixed VMM device pointer if it resides in `0..num_resident`.
    #[inline]
    pub fn resident_block_ptr(&self, block_idx: usize) -> Option<*const c_void> {
        let resident = match &self.resident_storage {
            ResidentStorage::Paged(a) => a.0.lock().unwrap().is_resident(block_idx),
            // A block read in place has an address only inside a pass.
            ResidentStorage::Host(_) => false,
            _ => block_idx < self.num_resident,
        };
        if resident {
            Some(self.resident_storage.block_ptr(block_idx))
        } else {
            None
        }
    }

    /// Returns any mapped GPU block/slot pointer (`>= max_block_aligned` bytes) for prewarming kernels.
    pub fn any_block_or_slot_ptr(&self) -> Option<*const c_void> {
        if let ResidentStorage::Paged(a) = &self.resident_storage {
            // Asked of the arena itself: it may have given its memory away since this
            // streamer last looked.
            return a.0.lock().unwrap().any_resident_ptr();
        }
        if matches!(self.resident_storage, ResidentStorage::Host(_)) {
            return None;
        }
        if self.num_resident > 0 {
            Some(self.resident_storage.block_ptr(0))
        } else {
            self.stream_slots.first().map(|s| s.as_ptr())
        }
    }

    /// Live Zero-Spill Governor (Native Windows WDDM `D3DKMT`, WSL2 `/dev/dxg`, and Unified-RAM Linux):
    /// Whenever an external process, Remote Desktop (`RDP`) display/NVENC stream, or runtime budget
    /// reduction shrinks available physical VRAM mid-session, mirrors blocks to host (`0` D2H copies
    /// on repeat adjustments) and re-maps the exact maximum `new_res < prev_res` + 2/3 streaming slots
    /// that fit inside the live physical headroom with `0` Shared GPU Memory (`NonLocal`) spill!
    #[inline]
    pub fn residency_epoch(&self) -> u64 {
        self.residency_epoch
    }

    /// Runs `govern_wddm_spillover` up front for callers (`NextDiT`, `Qwen3LlmModel`) that inspect
    /// `resident_block_ptr` / `all_resident_ptrs` before entering `run_all`, ensuring `run_all` will
    /// not remap `resident_storage` mid-step while caller block-pointer snapshots are live on stack.
    pub fn govern_before_pointer_snapshot(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.note_pass_shape();
        let demoted = self.govern_wddm_spillover(headroom_bytes)?;
        self.skip_next_entry_govern = true;
        Ok(demoted)
    }

    pub fn govern_for_pass(&mut self) -> Result<()> {
        self.govern_wddm_spillover(self.backend.pool().driver_headroom(&self.backend))?;
        Ok(())
    }

    pub fn govern_wddm_spillover(&mut self, headroom_bytes: usize) -> Result<usize> {
        let _stem_held = self.hold_stem()?;
        if matches!(self.resident_storage, ResidentStorage::Host(_)) {
            return Ok(0);
        }
        if let ResidentStorage::Paged(a_arc) = &self.resident_storage {
            let pool = self.backend.pool();
            {
                let _self_lease = a_arc.0.lock().unwrap().lease_addresses();
                if pool.is_wddm_vram_clamped(&self.backend) {
                    pool.drain_wddm_spilled_idle_holders(&self.backend);
                }
                let pre_def = pool.pressure_deficit(&self.backend, headroom_bytes);
                let pre_drv = a_arc.0.lock().unwrap().driver_deficit();
                let need_idle = pre_def.max(pre_drv);
                if need_idle > 0 && pool.reclaimable_idle_bytes(&self.backend) > 0 {
                    self.backend.sync_all()?;
                    let _ = self.backend.reclaim_vram_to_run(need_idle);
                }
            }
            let deficit = pool.pressure_deficit(&self.backend, headroom_bytes);
            let stage_switched = Self::claim_stage_turn(&self.backend, a_arc);
            let mut a = a_arc.0.lock().unwrap();
            if stage_switched {
                a.reset_stage_ceiling();
            }
            if !a.is_parked() && pool.is_wddm_vram_clamped(&self.backend) {
                self.backend.sync_all()?;
                let clamp_cap = a.held_bytes().saturating_sub(deficit);
                // The model gives back what is owed, held over the WDDM budget or moved to
                // shared memory, and keeps the rest of its blocks where they are. It leaves
                // the device whole, and comes back into what the device then has, only
                // when memory is still owed after that.
                if !a.give_back_spill(deficit)? {
                    let _ = a.park()?;
                    let unused = self.backend.free_device_bytes();
                    let (mut avail, _) =
                        Self::reclaim_until_runnable_on(&self.backend, &a, unused, headroom_bytes);
                    if a.can_run_in(avail.min(clamp_cap)) {
                        avail = avail.min(clamp_cap);
                    }
                    a.resume(avail)?;
                }
                a.latch_stage_ceiling();
                let prev_res = self.num_resident;
                self.num_resident = a.resident_prefix();
                self.graph_buckets.clear();
                self.graph_tick = 0;
                self.residency_epoch = self.residency_epoch.wrapping_add(1);
                return Ok(prev_res.abs_diff(self.num_resident));
            }
            if a.is_parked() {
                return Ok(0);
            }
            let prev_res = self.num_resident;
            a.note_between_passes();
            let driver_deficit = a.driver_deficit();
            if deficit == 0 && driver_deficit == 0 {
                if stage_switched {
                    if let Some((short, keep_free)) =
                        a.stage_turn_shortfall_and_floor(headroom_bytes)
                    {
                        let mut unused = self.backend.free_device_bytes();
                        let mut fell_short = false;
                        if short > 0
                            && self.backend.pool().reclaimable_idle_bytes(&self.backend) > 0
                        {
                            self.backend.sync_all()?;
                            let freed = self.backend.reclaim_vram_to_run(short);
                            let before = unused;
                            unused = Self::post_reclaim_unused(&self.backend, before, freed);
                            fell_short =
                                Self::reclaim_fell_short(&self.backend, before, freed, unused);
                        }
                        if let Some(target) = a.growth_target_with_unused(unused, keep_free) {
                            self.backend.sync_all()?;
                            a.grow_to(target)?;
                            if fell_short {
                                self.grow_after_short_reclaim(&self.backend, &mut a, keep_free)?;
                            }
                            self.num_resident = a.resident_prefix();
                            if self.num_resident != prev_res {
                                self.residency_epoch = self.residency_epoch.wrapping_add(1);
                            }
                            return Ok(prev_res.abs_diff(self.num_resident));
                        }
                    }
                }
                if a.wanted_lookahead_pending() {
                    self.backend.sync_all()?;
                    a.retune()?;
                    self.num_resident = a.resident_prefix();
                }
                let Some(target) = a.growth_target() else {
                    return Ok(prev_res.abs_diff(self.num_resident));
                };
                self.backend.sync_all()?;
                a.grow_to(target)?;
                self.num_resident = a.resident_prefix();
                if self.num_resident != prev_res {
                    self.residency_epoch = self.residency_epoch.wrapping_add(1);
                }
                return Ok(prev_res.abs_diff(self.num_resident));
            }
            self.backend.sync_all()?;
            let freed = a.shrink_for_pass(deficit, driver_deficit)?;
            if a.is_parked() {
                let unused = self.backend.free_device_bytes();
                let (avail, _) =
                    Self::reclaim_until_runnable_on(&self.backend, &a, unused, headroom_bytes);
                a.resume(avail)?;
                a.latch_stage_ceiling();
            }
            self.num_resident = a.resident_prefix();
            if freed > 0 || self.num_resident != prev_res {
                self.graph_buckets.clear();
                self.graph_tick = 0;
                self.residency_epoch = self.residency_epoch.wrapping_add(1);
            }
            return Ok(prev_res.abs_diff(self.num_resident));
        }
        let deficit = self
            .backend
            .pool()
            .pressure_deficit(&self.backend, headroom_bytes);
        self.govern_staging_slots(headroom_bytes, deficit)
    }

    /// `govern_wddm_spillover` for blocks outside a weight arena.
    fn govern_staging_slots(&mut self, headroom_bytes: usize, deficit: usize) -> Result<usize> {
        if deficit > 0 {
            if self.num_resident == 0 {
                return Ok(0);
            }
            let prev_res = self.num_resident;
            self.park_to_pinned_host()?;
            self.resume_from_pinned_host(headroom_bytes)?;
            return Ok(prev_res.abs_diff(self.num_resident));
        }

        // Elastic scale-back-up: if an earlier VRAM pressure spike demoted `num_resident < num_blocks`
        // (leaving a complete zero-disk-I/O `parked_mirror` in host RAM) and physical VRAM has since
        // recovered with at least 512 MiB of hysteresis headroom, re-promote residency automatically.
        if self.num_resident < self.num_blocks {
            if let Some((_, ref all_spans, is_parked)) = self.parked_mirror {
                if !is_parked && all_spans.len() == self.num_blocks {
                    let gran = self.backend.vmm_granularity();
                    let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
                    let aligned_caps: Vec<usize> =
                        all_spans.iter().map(|&(_, l)| align_vmm(l)).collect();
                    let total_all_aligned: usize = aligned_caps.iter().sum();

                    let cur_mapped = self.mapped_vmm_bytes();
                    let promote_headroom = headroom_bytes.saturating_add(512 << 20);
                    let other_used = self
                        .backend
                        .allocated_vram_bytes()
                        .saturating_sub(cur_mapped);
                    let budget_avail = self
                        .backend
                        .vram_budget_bytes()
                        .saturating_sub(other_used)
                        .saturating_sub(promote_headroom);
                    let hw_avail = self
                        .backend
                        .free_hardware_vram_bytes()
                        .saturating_add(cur_mapped)
                        .saturating_sub(promote_headroom);
                    let avail = budget_avail.min(hw_avail);

                    let should_promote = if total_all_aligned <= avail {
                        true
                    } else {
                        let mut suffix_max = vec![gran; self.num_blocks + 1];
                        for i in (0..self.num_blocks).rev() {
                            suffix_max[i] = aligned_caps[i].max(suffix_max[i + 1]);
                        }
                        let mut prefix_sum = 0usize;
                        let mut best_res = 0usize;
                        for r in 0..self.num_blocks {
                            prefix_sum += aligned_caps[r];
                            let tail_slot = suffix_max[r + 1];
                            if r + 1 < self.num_blocks && prefix_sum + 2 * tail_slot <= avail {
                                best_res = r + 1;
                            }
                        }
                        best_res >= self.num_resident.saturating_add(6)
                    };

                    if should_promote {
                        let prev_res = self.num_resident;
                        self.park_to_pinned_host()?;
                        self.resume_from_pinned_host(headroom_bytes)?;
                        return Ok(prev_res.abs_diff(self.num_resident));
                    }
                }
            }
        }
        Ok(0)
    }

    pub fn invalidate_graphs(&mut self) {
        self.graph_buckets.clear();
        self.graph_tick = 0;
    }

    pub fn cached_graph_bucket_count(&self) -> usize {
        self.graph_buckets.len()
    }

    fn ensure_graph_bucket(&mut self, sig: u64) -> usize {
        ensure_graph_bucket_in(
            &mut self.graph_buckets,
            &mut self.graph_tick,
            sig,
            self.num_blocks,
        )
    }

    /// Sizes `ctx.ws` to `ws_bytes` and prepares a pass over `&self` on `ctx`:
    /// - When all blocks are resident in `WeightArena` and `ws_bytes` fits without evicting
    ///   weights, acquires a lock-free `AddressLease` so multiple workflows on the same GPU
    ///   execute simultaneously on independent CUDA streams with `1.0x` resident `weights_bytes`.
    /// - When weights are parked, streaming, or under tight VRAM (`8 GiB`), acquires the GPU
    ///   pool's `lock_streaming_pass()` so concurrent workflows interleave step-by-step with `0`
    ///   ring collisions and `0` pool refusals.
    pub fn enter_context_pass<'a>(
        &'a self,
        ctx: &mut crate::ExecutionContext,
        ws_bytes: usize,
    ) -> Result<ContextPassGuard<'a>> {
        ctx.backend().bind_thread();
        ctx.check_cancelled()?;
        self.ensure_arena_linear_scratch_unlocked(ctx.backend())?;
        if matches!(self.resident_storage, ResidentStorage::Host(_)) {
            // Nothing is placed: the blocks are read where they were packed, and the pass
            // keeps them in host memory.
            let stem_ptrs = self.hold_stem()?;
            let blocks = self.all_resident_ptrs().ok_or_else(|| {
                anyhow::anyhow!("the weights could not all be brought into host memory for a pass")
            })?;
            let ws_ptr = ctx.fit_workspace(ws_bytes)?;
            return Ok(ContextPassGuard {
                kind: ContextPassKind::HostInPlace { ws_ptr, blocks },
                stem_ptrs,
            });
        }
        let ResidentStorage::Paged(a_arc) = &self.resident_storage else {
            bail!("enter_context_pass requires blocks in a weight arena or read in place in host memory");
        };

        // 1. Try lock-free ParallelResident fast path when all blocks (and any attached stem)
        //    are resident, no sibling streaming pass is queued on this GPU, and `ws_bytes` fits
        //    comfortably alongside them.
        let headroom_bytes = ctx.backend().pool().driver_headroom(ctx.backend());
        let fast_stem = match &self.stem {
            Some(s) => match s.all_resident_ptrs() {
                Some(sp) => Some(Some(sp)),
                None => None,
            },
            None => Some(None),
        };
        let fast_candidate = if fast_stem.is_some() && ctx.backend().pool().active_streaming_passes() == 0 {
            let a = a_arc.0.lock().unwrap();
            let cur_ws = ctx.ws.mapped_bytes();
            let extra_ws = ws_bytes.saturating_sub(cur_ws);
            let deficit = ctx
                .backend()
                .pool()
                .pressure_deficit(ctx.backend(), headroom_bytes);
            let has_oa = a
                .static_lora
                .as_ref()
                .is_some_and(|c| c.has_on_arrival());
            if !a.is_parked()
                && a.ready_prefix() == self.num_blocks
                && !a.pages_by_op()
                && !has_oa
                && deficit == 0
                && a.driver_deficit() == 0
                && (extra_ws == 0
                    || ctx.backend().free_device_bytes() >= extra_ws.saturating_add(headroom_bytes))
            {
                let lease = a.lease_addresses();
                let ptrs: Vec<*const c_void> =
                    (0..self.num_blocks).map(|i| a.block_ptr(i)).collect();
                Some((a.arena_id(), a.epoch(), ptrs, lease))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((arena_id, arena_epoch, block_ptrs, lease)) = fast_candidate {
            if let Ok(ws_ptr) = ctx.fit_workspace(ws_bytes) {
                Self::claim_stage_turn(&self.backend, a_arc);
                ctx.note_arena_workspace_use(arena_id);
                return Ok(ContextPassGuard {
                    kind: ContextPassKind::ParallelResident {
                        arena_id,
                        arena_epoch,
                        ws_ptr,
                        block_ptrs,
                        _lease: lease,
                    },
                    stem_ptrs: fast_stem.unwrap(),
                });
            }
            drop(lease);
        }
        drop(fast_stem);

        // 2. Serialized streaming / parked / tight-VRAM pass path.
        let gpu_lock = self.backend.pool().lock_streaming_pass();
        // Record stage turn BEFORE `ctx.fit_workspace` so any reclaim triggered by `fit_workspace`
        // on the active stage latches `stage_ceiling` without being reset afterward.
        let stage_switched = Self::claim_stage_turn(&self.backend, a_arc);
        if stage_switched {
            a_arc.0.lock().unwrap().reset_stage_ceiling();
        }
        // Hold any attached stem resident BEFORE fitting workspace or governing `self`, so stem
        // weights never fight `self` mid-pass.
        let stem_ptrs = self.hold_stem()?;
        {
            let _self_lease = a_arc.0.lock().unwrap().lease_addresses();
            let pool = ctx.backend().pool();
            if pool.is_wddm_vram_clamped(ctx.backend()) {
                pool.drain_wddm_spilled_idle_holders(ctx.backend());
            }
            let pre_def = pool.pressure_deficit(ctx.backend(), headroom_bytes);
            let pre_drv = a_arc.0.lock().unwrap().driver_deficit();
            let need_idle = pre_def.max(pre_drv);
            if need_idle > 0 && pool.reclaimable_idle_bytes(ctx.backend()) > 0 {
                self.backend.sync_all()?;
                ctx.backend().sync_all()?;
                let _ = ctx.backend().reclaim_vram_to_run(need_idle);
            }
        }
        let ws_ptr = ctx.fit_workspace(ws_bytes)?;
        let _ = self.ensure_on_arrival_scratch_unlocked()?;

        let deficit = ctx
            .backend()
            .pool()
            .pressure_deficit(ctx.backend(), headroom_bytes);

        let (arena_id, mut arena_epoch, needs_row_tiles) = {
            let mut a = a_arc.0.lock().unwrap();
            let mut clamp_cap: Option<usize> = None;
            let was_parked = a.is_parked();
            // As in `govern_wddm_spillover`: what is owed goes first, and the model leaves
            // the device whole only when memory is still owed after that.
            let mut gave_back_spill = false;
            if !a.is_parked() && ctx.backend().pool().is_wddm_vram_clamped(ctx.backend()) {
                self.backend.sync_all()?;
                ctx.backend().sync_all()?;
                let cap = a.held_bytes().saturating_sub(deficit);
                gave_back_spill = a.give_back_spill(deficit)?;
                if gave_back_spill {
                    a.latch_stage_ceiling();
                } else {
                    clamp_cap = Some(cap);
                    let _ = a.park()?;
                }
            }
            if !a.is_parked() && !gave_back_spill {
                let beside = ctx.backend().pool().held_beside(ctx.backend(), a.held_bytes());
                a.note_pass_footprint(beside);
                a.note_between_passes();
                let driver_deficit = a.driver_deficit();
                if deficit == 0 && driver_deficit == 0 {
                    let mut grew_on_turn = false;
                    if stage_switched {
                        if let Some((short, keep_free)) =
                            a.stage_turn_shortfall_and_floor(headroom_bytes)
                        {
                            let mut unused = ctx.backend().free_device_bytes();
                            let mut fell_short = false;
                            if short > 0
                                && ctx.backend().pool().reclaimable_idle_bytes(ctx.backend()) > 0
                            {
                                self.backend.sync_all()?;
                                ctx.backend().sync_all()?;
                                let freed = ctx.backend().reclaim_vram_to_run(short);
                                let before = unused;
                                unused = Self::post_reclaim_unused(ctx.backend(), before, freed);
                                fell_short =
                                    Self::reclaim_fell_short(ctx.backend(), before, freed, unused);
                            }
                            if let Some(target) = a.growth_target_with_unused(unused, keep_free) {
                                self.backend.sync_all()?;
                                ctx.backend().sync_all()?;
                                a.grow_to(target)?;
                                if fell_short {
                                    self.grow_after_short_reclaim(
                                        ctx.backend(),
                                        &mut a,
                                        keep_free,
                                    )?;
                                }
                                grew_on_turn = true;
                            }
                        }
                    }
                    if !grew_on_turn {
                        if a.wanted_lookahead_pending() {
                            self.backend.sync_all()?;
                            ctx.backend().sync_all()?;
                            a.retune()?;
                        }
                        if let Some(target) = a.growth_target() {
                            self.backend.sync_all()?;
                            ctx.backend().sync_all()?;
                            a.grow_to(target)?;
                        }
                    }
                } else {
                    self.backend.sync_all()?;
                    ctx.backend().sync_all()?;
                    a.shrink_for_pass(deficit, driver_deficit)?;
                }
            }
            if a.is_parked() {
                self.backend.sync_all()?;
                ctx.backend().sync_all()?;
                let unused = ctx.backend().free_device_bytes();
                let (mut avail, fell_short) =
                    Self::reclaim_until_runnable_on(ctx.backend(), &a, unused, headroom_bytes);
                if let Some(cap) = clamp_cap {
                    if a.can_run_in(avail.min(cap)) {
                        avail = avail.min(cap);
                    }
                }
                a.resume_for_pass(avail)?;
                if !was_parked {
                    a.latch_stage_ceiling();
                } else if fell_short {
                    // The model was off the device when its stage began, so no memory
                    // was owed and nothing bounds it but what the device has free.
                    let keep_free = a.stage_floor(headroom_bytes);
                    self.grow_after_short_reclaim(ctx.backend(), &mut a, keep_free)?;
                }
            }
            (a.arena_id(), a.epoch(), a.reads_row_tiles())
        };

        let wanted_tile = self
            .backend
            .row_tile_scratch()
            .max(ctx.backend().row_tile_scratch());
        if wanted_tile > 0 && needs_row_tiles {
            ctx.backend().kernel_workspace(wanted_tile)?;
            let mut a = a_arc.0.lock().unwrap();
            if a.is_parked() {
                self.backend.sync_all()?;
                ctx.backend().sync_all()?;
                let unused = ctx.backend().free_device_bytes();
                let (avail, _) = Self::reclaim_until_runnable_on(ctx.backend(), &a, unused, 0);
                a.resume_for_pass(avail)?;
                arena_epoch = a.epoch();
            }
        }

        ctx.note_arena_workspace_use(arena_id);
        Ok(ContextPassGuard {
            kind: ContextPassKind::SerializedPaged {
                _gpu_lock: gpu_lock,
                arena: Arc::clone(a_arc),
                arena_id,
                arena_epoch,
                ws_ptr,
            },
            stem_ptrs,
        })
    }

    /// Runs all `0..num_blocks` on `ctx` inside an already-entered `ContextPassGuard`.
    pub fn run_all_in_context_pass<F>(
        &self,
        guard: &ContextPassGuard<'_>,
        ctx: &mut crate::ExecutionContext,
        graph_sig: Option<u64>,
        mut run_block: F,
    ) -> Result<()>
    where
        F: FnMut(usize, *const c_void, &CudaBackend) -> Result<()>,
    {
        let be = Arc::clone(ctx.backend());
        be.bind_thread();
        be.check_cancelled()?;
        let _block_window = self.block_window_scope();
        let (ws_ptr, ws_cap) = be.workspace_ptr_and_cap();
        unsafe {
            dk_set_attention_workspace(ws_ptr, ws_cap);
        }
        prewarm_attention_kernels();

        if let ContextPassKind::HostInPlace { blocks, .. } = &guard.kind {
            for i in 0..self.num_blocks {
                be.check_cancelled()?;
                if crate::runtime_ext::is_block_skipped(i) {
                    continue;
                }
                let _blk_guard = crate::AttentionBlockGuard::new(i);
                let ptr = blocks.get(i).copied().ok_or_else(|| {
                    anyhow::anyhow!("weight block {i} is not held for the pass")
                })?;
                run_block(i, ptr, &be)?;
            }
            return Ok(());
        }
        let (arena_id, mut arena_epoch, ctx_ws_ptr, mut num_resident, arena_opt, res_ptrs_opt) =
            match &guard.kind {
                ContextPassKind::ParallelResident {
                    arena_id,
                    arena_epoch,
                    ws_ptr,
                    block_ptrs,
                    ..
                } => (
                    *arena_id,
                    *arena_epoch,
                    *ws_ptr,
                    self.num_blocks,
                    None,
                    Some(block_ptrs.as_slice()),
                ),
                ContextPassKind::SerializedPaged {
                    arena,
                    arena_id,
                    arena_epoch,
                    ws_ptr,
                    ..
                } => (*arena_id, *arena_epoch, *ws_ptr, 0, Some(arena), None),
                ContextPassKind::HostInPlace { .. } => unreachable!("returned above"),
            };

        let (_arena_pass, _paged_lease) = if let Some(a) = arena_opt {
            let pass = ArenaPass(Arc::clone(a));
            let mut ag = a.0.lock().unwrap();
            if ag.is_parked() {
                // An inner auxiliary arena (e.g., AdaLN or patch embed) may have borrowed memory
                // and parked `a` under tight WDDM contraction between `enter_context_pass` and
                // `run_all_in_context_pass`; reclaim those now-idle arenas and resume `a`.
                self.backend.sync_all()?;
                be.sync_all()?;
                let headroom_bytes = be.pool().driver_headroom(&be);
                let unused = be.free_device_bytes();
                let (avail, _) = Self::reclaim_until_runnable_on(&be, &ag, unused, headroom_bytes);
                ag.resume_for_pass(avail)?;
            }
            ag.begin_pass_on(&be)?;
            arena_epoch = ag.epoch();
            num_resident = ag.ready_prefix();
            let lease = ag.lease_addresses();
            (Some(pass), Some(lease))
        } else {
            (None, None)
        };

        let attn_tag = current_effective_attention_graph_tag();
        let guid_tag = crate::runtime_ext::current_guidance_graph_tag();
        let graphs = block_graphs_enabled() && be.supports_command_graph();
        let mixed_sig = graph_sig.filter(|_| graphs).map(|sig| {
            sig ^ attn_tag.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(17)
                ^ guid_tag.wrapping_mul(0xbf58476d1ce4e5b9).rotate_left(31)
        });
        let may_cudnn = current_step_may_use_cudnn();
        let (graph_buckets, graph_tick) = ctx.graph_cache_mut(arena_id, arena_epoch, ctx_ws_ptr);
        let bucket_idx = mixed_sig.and_then(|sig| {
            let b_idx = ensure_graph_bucket_in(graph_buckets, graph_tick, sig, self.num_blocks);
            if may_cudnn && graph_buckets[b_idx].unwarmed_cudnn {
                graph_buckets[b_idx].unwarmed_cudnn = false;
                None
            } else {
                Some(b_idx)
            }
        });

        let block_ptr_at = |i: usize| -> *const c_void {
            if let Some(ptrs) = res_ptrs_opt {
                ptrs[i]
            } else {
                self.resident_storage.block_ptr(i)
            }
        };

        if num_resident > 0 {
            let mut ran_whole_prefix = false;
            if let Some(b_idx) = bucket_idx {
                if let Some((cap_n, ref chunks)) = graph_buckets[b_idx].resident_prefix_chunks {
                    if cap_n == num_resident {
                        for cg in chunks {
                            be.launch_graph(cg)?;
                        }
                        ran_whole_prefix = true;
                    } else {
                        graph_buckets[b_idx].resident_prefix_chunks = None;
                    }
                }
                if !ran_whole_prefix && !graph_buckets[b_idx].resident_prefix_failed {
                    let n_chunks = num_resident.div_ceil(PREFIX_GRAPH_CHUNK_BLOCKS);
                    let mut captured_chunks = Vec::with_capacity(n_chunks);
                    let mut chunk_failed_at: Option<usize> = None;
                    for ci in 0..n_chunks {
                        let c0 = ci * PREFIX_GRAPH_CHUNK_BLOCKS;
                        let c1 = (c0 + PREFIX_GRAPH_CHUNK_BLOCKS).min(num_resident);
                        // Nothing to capture where the pass leaves every block out.
                        if (c0..c1).all(crate::runtime_ext::is_block_skipped) {
                            continue;
                        }
                        be.begin_graph_capture()?;
                        let mut run_res = Ok(());
                        for i in c0..c1 {
                            if crate::runtime_ext::is_block_skipped(i) {
                                continue;
                            }
                            let _blk_guard = crate::AttentionBlockGuard::new(i);
                            let ptr = block_ptr_at(i);
                            if let Err(e) = run_block(i, ptr, &be) {
                                run_res = Err(e);
                                break;
                            }
                        }
                        let cap_res = be.end_graph_capture();
                        run_res?;
                        match cap_res {
                            Ok(g) => {
                                be.launch_new_block_graph(&g)?;
                                captured_chunks.push(g);
                            }
                            Err(_) => {
                                chunk_failed_at = Some(c0);
                                break;
                            }
                        }
                    }
                    if let Some(rem_start) = chunk_failed_at {
                        graph_buckets[b_idx].resident_prefix_failed = true;
                        for i in rem_start..num_resident {
                            let ptr = block_ptr_at(i);
                            Self::exec_block_maybe_graphed(
                                &be,
                                graph_buckets,
                                bucket_idx,
                                i,
                                ptr,
                                &mut run_block,
                            )?;
                        }
                        ran_whole_prefix = true;
                    } else {
                        graph_buckets[b_idx].resident_prefix_chunks =
                            Some((num_resident, captured_chunks));
                        ran_whole_prefix = true;
                    }
                }
            }
            if !ran_whole_prefix {
                for i in 0..num_resident {
                    let ptr = block_ptr_at(i);
                    Self::exec_block_maybe_graphed(
                        &be,
                        graph_buckets,
                        bucket_idx,
                        i,
                        ptr,
                        &mut run_block,
                    )?;
                }
            }
        }

        if let Some(a) = arena_opt {
            let compute_stream = be.compute_stream();
            let by_op = a.0.lock().unwrap().pages_by_op();
            let _paging = by_op.then(|| PagingScope::enter(a));
            let eff_bucket = if by_op { None } else { bucket_idx };
            for i in num_resident..self.num_blocks {
                let (ptr, read_now) = a.0.lock().unwrap().acquire_for_pass(i, compute_stream)?;
                // A block read as this pass asks for it is resident from the next pass on,
                // which runs it in the graph of the resident blocks: none is captured of
                // it alone.
                Self::exec_block_maybe_graphed(
                    &be,
                    graph_buckets,
                    if read_now { None } else { eff_bucket },
                    i,
                    ptr,
                    &mut run_block,
                )?;
                a.0.lock().unwrap().done(i, compute_stream)?;
            }
        }

        Ok(())
    }

    /// Convenience helper when `ctx.ws` is already sized via `enter_context_pass` or needs no
    /// additional workspace bytes.
    pub fn run_all_with_context<F>(
        &self,
        ctx: &mut crate::ExecutionContext,
        graph_sig: Option<u64>,
        run_block: F,
    ) -> Result<()>
    where
        F: FnMut(usize, *const c_void, &CudaBackend) -> Result<()>,
    {
        let cur_ws = ctx.ws.mapped_bytes();
        let guard = self.enter_context_pass(ctx, cur_ws)?;
        self.run_all_in_context_pass(&guard, ctx, graph_sig, run_block)?;
        guard.finish_pass(ctx)
    }

    #[inline]
    fn exec_block_maybe_graphed<F>(
        backend: &CudaBackend,
        graph_buckets: &mut [GraphBucket],
        bucket_idx: Option<usize>,
        block_idx: usize,
        ptr: *const c_void,
        run_block: &mut F,
    ) -> Result<()>
    where
        F: FnMut(usize, *const c_void, &CudaBackend) -> Result<()>,
    {
        backend.check_cancelled()?;
        if crate::runtime_ext::is_block_skipped(block_idx) {
            return Ok(());
        }
        let _blk_guard = crate::AttentionBlockGuard::new(block_idx);
        if let Some(b_idx) = bucket_idx {
            if let Some(g) = &graph_buckets[b_idx].graphs[block_idx] {
                backend.launch_graph(g)?;
            } else {
                backend.begin_graph_capture()?;
                let run_res = run_block(block_idx, ptr, backend);
                let cap_res = backend.end_graph_capture();
                run_res?;
                match cap_res {
                    Ok(g) => {
                        backend.launch_new_block_graph(&g)?;
                        graph_buckets[b_idx].graphs[block_idx] = Some(g);
                    }
                    Err(_) => {
                        backend.check_cancelled()?;
                        run_block(block_idx, ptr, backend)?;
                    }
                }
            }
        } else {
            run_block(block_idx, ptr, backend)?;
        }
        Ok(())
    }

    /// Starts a pass in which the caller asks for each block in turn, where `run_all` calls
    /// the caller back for each. Weights off the device are streamed as in `run_all`; no
    /// graphs are captured. Only a model whose weights are in the weight arena has such a
    /// pass.
    pub fn begin_pass(&mut self) -> Result<BlockPass> {
        if self.block_window().is_some() {
            bail!("a pass that asks for its blocks one by one does not support a block window");
        }
        let stem_held = self.hold_stem()?;
        self.place_if_parked()?;
        self.backend.check_cancelled()?;
        self.note_pass_shape();
        if !self.backend.is_capturing_graph() {
            self.govern_for_pass()?;
        }
        let ResidentStorage::Paged(arena) = &self.resident_storage else {
            bail!("this model's weights do not all fit on the device and are not in the weight arena, which a pass that asks for its blocks needs");
        };
        let arena = Arc::clone(arena);
        let Some(pass) = self.begin_arena_pass()? else {
            unreachable!()
        };
        let (ws_ptr, ws_cap) = self.backend.workspace_ptr_and_cap();
        unsafe {
            dk_set_attention_workspace(ws_ptr, ws_cap);
        }
        prewarm_attention_kernels();
        let by_op = arena.0.lock().unwrap().pages_by_op();
        Ok(BlockPass {
            _stem: stem_held,
            _paging: by_op.then(|| PagingScope::enter(&arena)),
            arena,
            _pass: pass,
            compute_stream: self.backend.compute_stream(),
            open: None,
        })
    }

    /// Executes all `0..num_blocks` in order, overlapping `dma_stream` lookahead into `slot[0..1]`
    /// with resident block execution `0..num_resident` AND replaying multi-bucket `CudaGraph`s!
    pub fn run_all<F>(&mut self, graph_sig: Option<u64>, mut run_block: F) -> Result<()>
    where
        F: FnMut(usize, *const c_void, &CudaBackend) -> Result<()>,
    {
        let _stem_held = self.hold_stem()?;
        self.place_if_parked()?;
        let _host_blocks = self.hold_host_blocks()?;
        self.backend.check_cancelled()?;
        let _block_window = self.block_window_scope();
        self.note_pass_shape();
        if !self.backend.is_capturing_graph() {
            if self.skip_next_entry_govern {
                self.skip_next_entry_govern = false;
            } else {
                self.govern_for_pass()?;
            }
        }
        let _pass = self.begin_arena_pass()?;
        let num_resident = self.blocks_read_in_place();
        let (ws_ptr, ws_cap) = self.backend.workspace_ptr_and_cap();
        unsafe {
            dk_set_attention_workspace(ws_ptr, ws_cap);
        }
        prewarm_attention_kernels();
        let attn_tag = current_effective_attention_graph_tag();
        let guid_tag = crate::runtime_ext::current_guidance_graph_tag();
        let graphs = block_graphs_enabled() && self.backend.supports_command_graph();
        let mixed_sig = graph_sig.filter(|_| graphs).map(|sig| {
            sig ^ attn_tag.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(17)
                ^ guid_tag.wrapping_mul(0xbf58476d1ce4e5b9).rotate_left(31)
        });
        let may_cudnn = current_step_may_use_cudnn();
        let bucket_idx = mixed_sig.and_then(|sig| {
            let b_idx = self.ensure_graph_bucket(sig);
            if may_cudnn && self.graph_buckets[b_idx].unwarmed_cudnn {
                self.graph_buckets[b_idx].unwarmed_cudnn = false;
                None
            } else {
                Some(b_idx)
            }
        });

        let dma_stream = self.backend.dma_stream();
        let compute_stream = self.backend.compute_stream();
        let num_streamed = self.num_blocks - num_resident;
        let k_slots = self.stream_slots.len();

        // Kick off async H2D prefetch for first `k_slots` (2 or 3) streamed blocks IMMEDIATELY so they transfer
        // concurrently while blocks `0..num_resident` compute on Tensor Cores!
        if k_slots > 0 && num_streamed > 0 {
            if let Some((pbuf, spans)) = self.pinned_tail() {
                for prefetch_idx in 0..num_streamed.min(k_slots) {
                    let (off, len) = spans[prefetch_idx];
                    self.stream_slots[prefetch_idx].copy_from_host_async(
                        0,
                        &pbuf.as_slice()[off..off + len],
                        dma_stream,
                    )?;
                    self.dma_done[prefetch_idx].record(dma_stream)?;
                }
            } else if self.host_slots.is_some() {
                for prefetch_idx in 0..num_streamed.min(2) {
                    let (src_ptr, src_len) = self.unpinned_tail_ptr_len(prefetch_idx);
                    let src = unsafe { std::slice::from_raw_parts(src_ptr, src_len) };
                    let h_slots = self.host_slots.as_mut().unwrap();
                    par_copy_bytes(&mut h_slots[prefetch_idx].as_mut_slice()[..src_len], src);
                    self.stream_slots[prefetch_idx].copy_from_host_async(
                        0,
                        &h_slots[prefetch_idx].as_slice()[..src_len],
                        dma_stream,
                    )?;
                    self.dma_done[prefetch_idx].record(dma_stream)?;
                }
            }
        }

        // 1. Resident blocks `0..num_resident`: capture & replay as chunked 8-block `CudaGraph`s
        //    so cross-block SM tail warps overlap continuously with `< 15 us` total launch overhead,
        //    staying well within CUDA 12.9 TMA descriptor limits on 48-layer dual-stream AV models
        //    while enabling sub-step `check_cancelled()` responsiveness every 8 blocks!
        if num_resident > 0 {
            let mut ran_whole_prefix = false;
            if let Some(b_idx) = bucket_idx {
                if let Some((cap_n, ref chunks)) = self.graph_buckets[b_idx].resident_prefix_chunks
                {
                    if cap_n == num_resident {
                        for cg in chunks {
                            self.backend.launch_graph(cg)?;
                        }
                        ran_whole_prefix = true;
                    } else {
                        self.graph_buckets[b_idx].resident_prefix_chunks = None;
                    }
                }
                if !ran_whole_prefix && !self.graph_buckets[b_idx].resident_prefix_failed {
                    let n_chunks = num_resident.div_ceil(PREFIX_GRAPH_CHUNK_BLOCKS);
                    let mut captured_chunks = Vec::with_capacity(n_chunks);
                    let mut chunk_failed_at: Option<usize> = None;
                    for ci in 0..n_chunks {
                        let c0 = ci * PREFIX_GRAPH_CHUNK_BLOCKS;
                        let c1 = (c0 + PREFIX_GRAPH_CHUNK_BLOCKS).min(num_resident);
                        // Nothing to capture where the pass leaves every block out.
                        if (c0..c1).all(crate::runtime_ext::is_block_skipped) {
                            continue;
                        }
                        self.backend.begin_graph_capture()?;
                        let mut run_res = Ok(());
                        for i in c0..c1 {
                            if crate::runtime_ext::is_block_skipped(i) {
                                continue;
                            }
                            let _blk_guard = crate::AttentionBlockGuard::new(i);
                            let ptr = self.resident_storage.block_ptr(i);
                            if let Err(e) = run_block(i, ptr, &self.backend) {
                                run_res = Err(e);
                                break;
                            }
                        }
                        let cap_res = self.backend.end_graph_capture();
                        run_res?;
                        match cap_res {
                            Ok(g) => {
                                self.backend.launch_new_block_graph(&g)?;
                                captured_chunks.push(g);
                            }
                            Err(_) => {
                                chunk_failed_at = Some(c0);
                                break;
                            }
                        }
                    }
                    if let Some(rem_start) = chunk_failed_at {
                        self.graph_buckets[b_idx].resident_prefix_failed = true;
                        for i in rem_start..num_resident {
                            let ptr = self.resident_storage.block_ptr(i);
                            Self::exec_block_maybe_graphed(
                                &self.backend,
                                &mut self.graph_buckets,
                                bucket_idx,
                                i,
                                ptr,
                                &mut run_block,
                            )?;
                        }
                        ran_whole_prefix = true;
                    } else {
                        self.graph_buckets[b_idx].resident_prefix_chunks =
                            Some((num_resident, captured_chunks));
                        ran_whole_prefix = true;
                    }
                }
            }
            if !ran_whole_prefix {
                for i in 0..num_resident {
                    let ptr = self.resident_storage.block_ptr(i);
                    Self::exec_block_maybe_graphed(
                        &self.backend,
                        &mut self.graph_buckets,
                        bucket_idx,
                        i,
                        ptr,
                        &mut run_block,
                    )?;
                }
            }
        }

        if let ResidentStorage::Paged(a) = &self.resident_storage {
            // A block streamed by operation is run as written: each operation announces its
            // weights as it is queued, which a replayed graph would not do. The arena is
            // locked only for each call so that the announcements can lock it.
            let by_op = a.0.lock().unwrap().pages_by_op();
            let _paging = by_op.then(|| PagingScope::enter(a));
            let bucket_idx = if by_op { None } else { bucket_idx };
            for i in num_resident..self.num_blocks {
                let (ptr, read_now) = a.0.lock().unwrap().acquire_for_pass(i, compute_stream)?;
                // A block read as this pass asks for it is resident from the next pass on,
                // which runs it in the graph of the resident blocks: none is captured of
                // it alone.
                Self::exec_block_maybe_graphed(
                    &self.backend,
                    &mut self.graph_buckets,
                    if read_now { None } else { bucket_idx },
                    i,
                    ptr,
                    &mut run_block,
                )?;
                a.0.lock().unwrap().done(i, compute_stream)?;
            }
            return Ok(());
        }

        // 2. Multi-slot async DMA streamed blocks `num_resident..num_blocks`
        if k_slots > 0 && num_streamed > 0 {
            let pinned_tail_spans: Option<(*const u8, usize, Vec<(usize, usize)>)> =
                self.pinned_tail().map(|(pbuf, spans)| {
                    (
                        pbuf.as_slice().as_ptr(),
                        pbuf.as_slice().len(),
                        spans.to_vec(),
                    )
                });
            if let Some((p_ptr, p_len, spans)) = pinned_tail_spans {
                // Zero-CPU-copy & zero-CPU-sync hardware PCIe DMA fast path!
                let p_slice = unsafe { std::slice::from_raw_parts(p_ptr, p_len) };
                for s_idx in 0..num_streamed {
                    let i = num_resident + s_idx;
                    let slot_i = s_idx % k_slots;
                    let ptr = self.stream_slots[slot_i].as_ptr();

                    self.dma_done[slot_i].wait_on(compute_stream)?;
                    Self::exec_block_maybe_graphed(
                        &self.backend,
                        &mut self.graph_buckets,
                        bucket_idx,
                        i,
                        ptr,
                        &mut run_block,
                    )?;
                    self.compute_done[slot_i].record(compute_stream)?;

                    if s_idx + k_slots < num_streamed {
                        let (off, len) = spans[s_idx + k_slots];
                        self.compute_done[slot_i].wait_on(dma_stream)?;
                        self.stream_slots[slot_i].copy_from_host_async(
                            0,
                            &p_slice[off..off + len],
                            dma_stream,
                        )?;
                        self.dma_done[slot_i].record(dma_stream)?;
                    }
                }
            } else if self.host_slots.is_some() {
                for s_idx in 0..num_streamed {
                    let i = num_resident + s_idx;
                    let parity = s_idx % 2;
                    let ptr = self.stream_slots[parity].as_ptr();

                    self.dma_done[parity].wait_on(compute_stream)?;
                    Self::exec_block_maybe_graphed(
                        &self.backend,
                        &mut self.graph_buckets,
                        bucket_idx,
                        i,
                        ptr,
                        &mut run_block,
                    )?;
                    self.compute_done[parity].record(compute_stream)?;

                    if s_idx + 2 < num_streamed {
                        self.dma_done[parity].synchronize()?;
                        let (src_ptr, src_len) = self.unpinned_tail_ptr_len(s_idx + 2);
                        let next_src = unsafe { std::slice::from_raw_parts(src_ptr, src_len) };
                        let h_slots = self.host_slots.as_mut().unwrap();
                        par_copy_bytes(&mut h_slots[parity].as_mut_slice()[..src_len], next_src);

                        self.compute_done[parity].wait_on(dma_stream)?;
                        self.stream_slots[parity].copy_from_host_async(
                            0,
                            &h_slots[parity].as_slice()[..src_len],
                            dma_stream,
                        )?;
                        self.dma_done[parity].record(dma_stream)?;
                    }
                }
            }
        }

        Ok(())
    }

    /// Evaluate every window before advancing to the next block so the windows
    /// can share a transfer when the entire block fits on the device.
    pub fn run_windows<F>(
        &mut self,
        window_sigs: &[Option<u64>],
        mut run_block_for_window: F,
    ) -> Result<()>
    where
        F: FnMut(usize, usize, *const c_void, &CudaBackend) -> Result<()>,
    {
        let _stem_held = self.hold_stem()?;
        self.place_if_parked()?;
        let _host_blocks = self.hold_host_blocks()?;
        self.backend.check_cancelled()?;
        let _block_window = self.block_window_scope();
        if window_sigs.is_empty() {
            return Ok(());
        }
        if window_sigs.len() == 1 {
            return self.run_all(window_sigs[0], |bi, ptr, be| {
                run_block_for_window(0, bi, ptr, be)
            });
        }

        self.note_pass_shape();
        if !self.backend.is_capturing_graph() {
            if self.skip_next_entry_govern {
                self.skip_next_entry_govern = false;
            } else {
                self.govern_for_pass()?;
            }
        }
        let _pass = self.begin_arena_pass()?;
        let num_resident = self.blocks_read_in_place();
        let (ws_ptr, ws_cap) = self.backend.workspace_ptr_and_cap();
        unsafe {
            dk_set_attention_workspace(ws_ptr, ws_cap);
        }
        prewarm_attention_kernels();
        let attn_tag = current_effective_attention_graph_tag();
        let guid_tag = crate::runtime_ext::current_guidance_graph_tag();
        let may_cudnn = current_step_may_use_cudnn();

        // A later lookup must not evict a bucket whose index this pass still
        // holds. Run windows beyond the cache capacity without graph replay.
        let graphs = block_graphs_enabled() && self.backend.supports_command_graph();
        let bucket_indices: Vec<Option<usize>> = window_sigs
            .iter()
            .enumerate()
            .map(|(wi, opt)| {
                if !graphs || wi >= MAX_GRAPH_BUCKETS {
                    return None;
                }
                opt.and_then(|sig| {
                    let msig = sig
                        ^ attn_tag.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(17)
                        ^ guid_tag.wrapping_mul(0xbf58476d1ce4e5b9).rotate_left(31);
                    let b_idx = self.ensure_graph_bucket(msig);
                    if may_cudnn && self.graph_buckets[b_idx].unwarmed_cudnn {
                        self.graph_buckets[b_idx].unwarmed_cudnn = false;
                        None
                    } else {
                        Some(b_idx)
                    }
                })
            })
            .collect();

        let dma_stream = self.backend.dma_stream();
        let compute_stream = self.backend.compute_stream();
        let num_streamed = self.num_blocks - num_resident;
        let k_slots = self.stream_slots.len();

        if k_slots > 0 && num_streamed > 0 {
            if let Some((pbuf, spans)) = self.pinned_tail() {
                for prefetch_idx in 0..num_streamed.min(k_slots) {
                    let (off, len) = spans[prefetch_idx];
                    self.stream_slots[prefetch_idx].copy_from_host_async(
                        0,
                        &pbuf.as_slice()[off..off + len],
                        dma_stream,
                    )?;
                    self.dma_done[prefetch_idx].record(dma_stream)?;
                }
            } else if self.host_slots.is_some() {
                for prefetch_idx in 0..num_streamed.min(2) {
                    let (src_ptr, src_len) = self.unpinned_tail_ptr_len(prefetch_idx);
                    let src = unsafe { std::slice::from_raw_parts(src_ptr, src_len) };
                    let h_slots = self.host_slots.as_mut().unwrap();
                    par_copy_bytes(&mut h_slots[prefetch_idx].as_mut_slice()[..src_len], src);
                    self.stream_slots[prefetch_idx].copy_from_host_async(
                        0,
                        &h_slots[prefetch_idx].as_slice()[..src_len],
                        dma_stream,
                    )?;
                    self.dma_done[prefetch_idx].record(dma_stream)?;
                }
            }
        }

        // 1. Resident blocks `0..num_resident` across all `K` windows
        for i in 0..num_resident {
            let ptr = self.resident_storage.block_ptr(i);
            for (w, &b_idx) in bucket_indices.iter().enumerate() {
                let mut cb = |bi: usize, p: *const c_void, be: &CudaBackend| {
                    run_block_for_window(w, bi, p, be)
                };
                Self::exec_block_maybe_graphed(
                    &self.backend,
                    &mut self.graph_buckets,
                    b_idx,
                    i,
                    ptr,
                    &mut cb,
                )?;
            }
        }

        if let ResidentStorage::Paged(a) = &self.resident_storage {
            // As in `run_all`. Streamed by operation, a block's weights pass through the
            // ring once for each window, where a whole tail serves every window.
            let by_op = a.0.lock().unwrap().pages_by_op();
            let _paging = by_op.then(|| PagingScope::enter(a));
            for i in num_resident..self.num_blocks {
                let (ptr, read_now) = a.0.lock().unwrap().acquire_for_pass(i, compute_stream)?;
                for (w, &b_idx) in bucket_indices.iter().enumerate() {
                    let mut cb = |bi: usize, p: *const c_void, be: &CudaBackend| {
                        run_block_for_window(w, bi, p, be)
                    };
                    // As in `run_all` for a block read as this pass asks for it.
                    Self::exec_block_maybe_graphed(
                        &self.backend,
                        &mut self.graph_buckets,
                        if by_op || read_now { None } else { b_idx },
                        i,
                        ptr,
                        &mut cb,
                    )?;
                }
                a.0.lock().unwrap().done(i, compute_stream)?;
            }
            return Ok(());
        }

        // 2. Streamed blocks `num_resident..num_blocks`: 1 PCIe transfer -> `K` window evaluations!
        if k_slots > 0 && num_streamed > 0 {
            let pinned_tail_spans: Option<(*const u8, usize, Vec<(usize, usize)>)> =
                self.pinned_tail().map(|(pbuf, spans)| {
                    (
                        pbuf.as_slice().as_ptr(),
                        pbuf.as_slice().len(),
                        spans.to_vec(),
                    )
                });
            if let Some((p_ptr, p_len, spans)) = pinned_tail_spans {
                let p_slice = unsafe { std::slice::from_raw_parts(p_ptr, p_len) };
                for s_idx in 0..num_streamed {
                    let i = num_resident + s_idx;
                    let slot_i = s_idx % k_slots;
                    let ptr = self.stream_slots[slot_i].as_ptr();

                    self.dma_done[slot_i].wait_on(compute_stream)?;
                    for (w, &b_idx) in bucket_indices.iter().enumerate() {
                        let mut cb = |bi: usize, p: *const c_void, be: &CudaBackend| {
                            run_block_for_window(w, bi, p, be)
                        };
                        Self::exec_block_maybe_graphed(
                            &self.backend,
                            &mut self.graph_buckets,
                            b_idx,
                            i,
                            ptr,
                            &mut cb,
                        )?;
                    }
                    self.compute_done[slot_i].record(compute_stream)?;

                    if s_idx + k_slots < num_streamed {
                        let (off, len) = spans[s_idx + k_slots];
                        self.compute_done[slot_i].wait_on(dma_stream)?;
                        self.stream_slots[slot_i].copy_from_host_async(
                            0,
                            &p_slice[off..off + len],
                            dma_stream,
                        )?;
                        self.dma_done[slot_i].record(dma_stream)?;
                    }
                }
            } else if self.host_slots.is_some() {
                for s_idx in 0..num_streamed {
                    let i = num_resident + s_idx;
                    let parity = s_idx % 2;
                    let ptr = self.stream_slots[parity].as_ptr();

                    self.dma_done[parity].wait_on(compute_stream)?;
                    for (w, &b_idx) in bucket_indices.iter().enumerate() {
                        let mut cb = |bi: usize, p: *const c_void, be: &CudaBackend| {
                            run_block_for_window(w, bi, p, be)
                        };
                        Self::exec_block_maybe_graphed(
                            &self.backend,
                            &mut self.graph_buckets,
                            b_idx,
                            i,
                            ptr,
                            &mut cb,
                        )?;
                    }
                    self.compute_done[parity].record(compute_stream)?;

                    if s_idx + 2 < num_streamed {
                        self.dma_done[parity].synchronize()?;
                        let (src_ptr, src_len) = self.unpinned_tail_ptr_len(s_idx + 2);
                        let next_src = unsafe { std::slice::from_raw_parts(src_ptr, src_len) };
                        let h_slots = self.host_slots.as_mut().unwrap();
                        par_copy_bytes(&mut h_slots[parity].as_mut_slice()[..src_len], next_src);

                        self.compute_done[parity].wait_on(dma_stream)?;
                        self.stream_slots[parity].copy_from_host_async(
                            0,
                            &h_slots[parity].as_slice()[..src_len],
                            dma_stream,
                        )?;
                        self.dma_done[parity].record(dma_stream)?;
                    }
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::plan_arena_chunks;
    use super::*;

    /// Has a device that maps pages treated as one that does not, so that its blocks are
    /// held outside a weight arena. Set only with the device test guard held.
    pub(super) static NO_WEIGHT_ARENA: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    fn block_pattern(i: usize, len: usize) -> Vec<u8> {
        (0..len)
            .map(|j| ((i * 131 + j * 7 + j / 4099) % 251) as u8)
            .collect()
    }

    /// A model held outside a weight arena, as on a device that does not map pages, keeps
    /// on the host the blocks the device has no room for and two buffers they pass
    /// through, and a mirror of every block while it is parked. The pool counts each of
    /// these for as long as it is held, and nothing stays admitted once they are made.
    /// The blocks are page-locked in one buffer where the pool has room beside its floor,
    /// and held on the heap where it has none.
    #[test]
    fn a_model_outside_a_weight_arena_has_its_host_memory_counted_by_the_pool() {
        use std::sync::atomic::Ordering;
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                NO_WEIGHT_ARENA.store(false, Ordering::Relaxed);
                dinkster_hal::HostRamPool::global().set_explicit_cap_bytes(None);
            }
        }
        let _restore = Restore;
        NO_WEIGHT_ARENA.store(true, Ordering::Relaxed);

        let mib = 1usize << 20;
        // Blocks that do not fill whole pages, so that a buffer maps more than they hold.
        let (blocks, block) = (8usize, 16 * mib + 4096);
        let lens = vec![block; blocks];
        let build = |be: &Arc<CudaBackend>| {
            BlockStreamer::build_streaming_with_caps(
                be,
                &lens,
                0,
                |i, w: &mut SliceBlobWriter<'_>| {
                    w.push_aligned(&block_pattern(i, block));
                    Ok(())
                },
                |i| Ok(((), block_pattern(i, block))),
            )
            .unwrap()
            .1
        };
        let pool = dinkster_hal::HostRamPool::global();
        let (held, admitted) = (pool.held_bytes(), pool.required_bytes());
        // Mappings are made of whole pages, of up to 2 MiB.
        let counts = |bytes: usize| {
            let counted = pool.held_bytes() - held;
            assert!(counted >= bytes && counted <= bytes + 3 * 2 * mib, "{counted} for {bytes}");
        };
        // Room on the device for three blocks and the two a block passes through.
        let base = be.allocated_vram_bytes();
        let on_device = block.next_multiple_of(be.vmm_granularity());
        be.set_budget_bytes(base + 5 * on_device);

        let mut s = build(&be);
        assert!(matches!(s.resident_storage, ResidentStorage::VarArena { .. }));
        assert_eq!(s.num_resident(), 3);
        let off_device = (blocks - 3) * block;
        assert!(s.offloaded_pinned.is_some() && s.offloaded_blobs.is_empty());
        let slots = if s.host_slots.is_some() { 2 * block } else { 0 };
        counts(off_device + slots);
        assert_eq!(pool.required_bytes(), admitted);
        assert_pass_reads_every_block(&mut s, &lens);
        s.park_to_pinned_host().unwrap();
        // The mirror holds the blocks that were on the device at the size they had there.
        counts(3 * on_device + off_device);
        assert_eq!(pool.required_bytes(), admitted);
        s.resume_from_pinned_host(0).unwrap();
        assert_pass_reads_every_block(&mut s, &lens);
        drop(s);
        assert_eq!(pool.held_bytes(), held);

        // With no room to page-lock them, the blocks are held on the heap.
        pool.set_explicit_cap_bytes(Some(held + 4096));
        let mut s = build(&be);
        assert_eq!(s.num_resident(), 3);
        assert!(s.offloaded_pinned.is_none() && s.offloaded_blobs.len() == blocks - 3);
        counts(off_device + 2 * block);
        assert_eq!(pool.required_bytes(), admitted);
        assert_pass_reads_every_block(&mut s, &lens);
        drop(s);
        assert_eq!(pool.held_bytes(), held);

        // The blocks are page-locked exactly when the pages their buffer maps fit beside
        // the two buffers a block passes through and what other running work was admitted
        // to allocate.
        let slot = AccountedHostBuffer::pinned(block).unwrap().accounted_bytes();
        let mapping = off_device.next_multiple_of(2 * mib);
        assert!(mapping > off_device);
        let fits = held + 2 * slot + admitted + pool.expected_load_bytes() + mapping;
        let locks = |cap: usize| {
            pool.set_explicit_cap_bytes(Some(cap));
            let before = pool.required_bytes();
            let s = build(&be);
            assert_eq!(pool.required_bytes(), before);
            s.offloaded_pinned.is_some()
        };
        assert!(locks(fits));
        assert!(!locks(fits - 1));
        let other = pool.admit_required(4096);
        assert!(!locks(fits));
        assert!(locks(fits + 4096));
        drop(other);
        assert_eq!((pool.held_bytes(), pool.required_bytes()), (held, admitted));
    }

    /// Writes four square weights of `values` to `dir` and returns the checkpoint with
    /// the bytes one of them packs to.
    fn write_four_blocks(dir: &std::path::Path, values: [f32; 4]) -> (std::path::PathBuf, usize) {
        const SIDE: usize = 1024;
        let path = dir.join("base.safetensors");
        let data: Vec<Vec<f32>> = values.iter().map(|&v| vec![v; SIDE * SIDE]).collect();
        let tensors: Vec<(&str, &[usize], &[f32])> = ["a.weight", "b.weight", "c.weight", "d.weight"]
            .into_iter()
            .zip(&data)
            .map(|(name, data)| (name, &[SIDE, SIDE][..], &data[..]))
            .collect();
        dinkster_safetensors::write_f32_safetensors(&path, &tensors).unwrap();
        (path, SIDE * SIDE * 2)
    }

    fn load_four_blocks(
        be: &Arc<CudaBackend>,
        path: &std::path::Path,
        block: usize,
    ) -> Result<(Vec<crate::static_lora::StaticLoraLayerSite>, BlockStreamer)> {
        BlockStreamer::build_streaming_from_checkpoint(
            be,
            path,
            "four-blocks",
            &[block + 4096; 4],
            0,
            |st, i, out| {
                let name = ["a", "b", "c", "d"][i];
                Ok(crate::static_lora::StaticLoraLayerSite {
                    block_idx: i,
                    checkpoint_prefix: name.into(),
                    spec: pack_linear(st, name, DType::BF16, None, out)?,
                })
            },
        )
    }

    /// Checks in one pass that each of the four blocks holds its value in every weight
    /// of its first page.
    fn check_four_blocks(model: &mut BlockStreamer, values: [f32; 4]) -> Result<()> {
        model.run_all(None, |i, ptr, be| {
            let mut bytes = vec![0; 4096];
            unsafe { be.d2h_copy_sync(&mut bytes, ptr)? };
            let expected = half::bf16::from_f32(values[i]).to_le_bytes();
            assert!(bytes.chunks_exact(2).all(|x| x == expected), "block {i}");
            Ok(())
        })
    }

    #[test]
    fn a_mixed_adapter_bypasses_only_the_site_not_merged_on_arrival() -> Result<()> {
        use crate::adapter_hooks::{AdapterFactorLayout, AdapterHookRuntime, AdapterHookSpec, LayerTargetDesc};
        use crate::static_lora::StaticLoraStorageMode;

        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(2 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        let dir = std::env::temp_dir().join(format!("dk_mixed_adapter_{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let (base, block) = write_four_blocks(&dir, [1., 2., 3., 4.]);
        let adapter = dir.join("adapter.safetensors");
        dinkster_safetensors::write_f32_safetensors(&adapter, &[
            ("a.lora_A.weight", &[1, 1024], &[1.; 1024]),
            ("a.lora_B.weight", &[1024, 1], &[3.; 1024]),
            ("b.lora_A.weight", &[1, 1024], &[2.; 1024]),
            ("b.lora_B.weight", &[1024, 1], &[5.; 1024]),
        ])?;
        let (mut sites, mut model) = load_four_blocks(&be, &base, block)?;
        sites.truncate(1);
        model.register_static_lora_sites(sites);
        let hooks = vec![AdapterHookSpec::new_bypass(&adapter, 1.)];
        model.apply_static_lora_merge(Some(StaticLoraStorageMode::OnArrival), &hooks, Some(&base))?;
        let targets = ["a", "b"].map(|name| LayerTargetDesc::single(name, name, 1024, 1024, false));
        let bypass = AdapterHookRuntime::compile_unmerged(&be, hooks, &targets, &model)?.unwrap();
        assert!(!bypass.has_active_site_idx(0));
        assert!(bypass.has_active_site_idx(1));
        check_four_blocks(&mut model, [4., 2., 3., 4.])?;
        let mut layout = AdapterFactorLayout::default();
        assert_eq!(layout.mapped_bytes(), 0);
        layout.add_site(1024, 1024, &[1], true);
        let merged = model.factor_owner().unwrap().held_host_bytes();
        assert_eq!(layout.mapped_bytes(), merged);
        layout.add_site(1024, 1024, &[1], false);
        assert_eq!(layout.mapped_bytes(), merged + bypass.factor_owner().unwrap().held_host_bytes());
        drop(bypass);
        // At rank 511 the matrices alone fit in 2 MiB, but IDs and the blob allowance do not.
        let second = dir.join("second.safetensors");
        for rank in [509, 510] {
            let data = vec![1.; rank * 1024];
            dinkster_safetensors::write_f32_safetensors(&second, &[
                ("b.lora_A.weight", &[rank, 1024], &data),
                ("b.lora_B.weight", &[1024, rank], &data),
            ])?;
            let hooks = vec![AdapterHookSpec::new_bypass(&adapter, 1.), AdapterHookSpec::new_bypass(&second, 1.)];
            let runtime = AdapterHookRuntime::compile_paged(&be, hooks, &targets[1..])?.unwrap();
            let mut paged = AdapterFactorLayout::default();
            paged.add_site(1024, 1024, &[1, rank], false);
            assert_eq!(paged.mapped_bytes(), runtime.factor_owner().unwrap().held_host_bytes());
        }
        drop(model);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// A managed model gives its device memory back with no grant live, parked by its
    /// caller or asked for room by the pool, and the host holds nothing more for it
    /// afterwards and held nothing more on the way: what left is in the checkpoint, and
    /// the next call's pass reads it from there. Blocks an adapter is merged into as
    /// they arrive leave the same way. Nothing comes back to the device until a grant is
    /// live.
    #[test]
    fn a_managed_model_leaves_the_device_without_a_grant_and_without_host_memory() -> Result<()> {
        use crate::adapter_hooks::AdapterHookSpec;
        use crate::static_lora::StaticLoraStorageMode;
        use dinkster_hal::pool::ManagedGrantRequired;
        use dinkster_hal::HostRamReclaimer;

        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(2 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        let dir = std::env::temp_dir().join(format!("dk_managed_park_{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let (base, block) = write_four_blocks(&dir, [1.0, 2.0, 3.0, 4.0]);
        // Change both the first block (retained) and the last (reloaded).
        let adapter = dir.join("adapter.safetensors");
        dinkster_safetensors::write_f32_safetensors(&adapter, &[
            ("a.lora_A.weight", &[1, 1024], &[1.0; 1024]),
            ("a.lora_B.weight", &[1024, 1], &[3.0; 1024]),
            ("d.lora_A.weight", &[1, 1024], &[1.0; 1024]),
            ("d.lora_B.weight", &[1024, 1], &[5.0; 1024]),
        ])?;

        be.require_host_grants();
        assert!(be.open_managed_grant());
        // Allow a page per block so a streaming ring fits beside retained weights.
        let (sites, mut model) = load_four_blocks(&be, &base, (32 << 20) - 4096)?;
        be.close_managed_grant();
        let pool = dinkster_hal::HostRamPool::global();
        // Runs a call's pass under a grant and leaves the model as the call leaves it
        // when the host kept no copy of its blocks: all of it on the device and nowhere
        // else in memory. Returns what the pool holds then.
        let call = |model: &mut BlockStreamer, values: [f32; 4]| -> Result<usize> {
            assert!(be.open_managed_grant());
            if !model.is_parked() && model.num_resident() < 4 {
                drop(model.hold_resident()?);
            }
            check_four_blocks(model, values)?;
            let host = model.shared_host_weights().unwrap();
            host.evict_host_to_disk(usize::MAX);
            be.close_managed_grant();
            assert_eq!(host.held_host_bytes(), 0);
            assert!(model.mapped_vmm_bytes() >= 4 * block);
            pool.reset_stats();
            Ok(pool.held_bytes())
        };
        #[track_caller]
        fn left_without_host_memory(model: &BlockStreamer, held: usize) {
            assert_eq!(model.mapped_vmm_bytes(), 0);
            let stats = dinkster_hal::HostRamPool::global().stats();
            assert!(stats.held_host_bytes <= held, "the host holds more for a model that left");
            assert_eq!(stats.peak_held_host_bytes, held, "the model was copied on its way out");
        }

        let held = call(&mut model, [1.0, 2.0, 3.0, 4.0])?;
        assert!(model.park_to_pinned_host()? >= 4 * block);
        left_without_host_memory(&model, held);
        let refused = check_four_blocks(&mut model, [1.0, 2.0, 3.0, 4.0]).unwrap_err();
        assert!(
            refused.chain().any(|cause| cause.downcast_ref::<ManagedGrantRequired>().is_some()),
            "{refused:#}"
        );
        left_without_host_memory(&model, held);

        let held = call(&mut model, [1.0, 2.0, 3.0, 4.0])?;
        assert!(be.reclaim_vram(usize::MAX, true) >= 4 * block);
        left_without_host_memory(&model, held);

        assert!(be.open_managed_grant());
        model.register_static_lora_sites(sites);
        be.close_managed_grant();
        let partial = |model: &BlockStreamer| {
            let before = model.mapped_vmm_bytes();
            assert!(be.reclaim_vram(block, true) >= block);
            assert!(model.mapped_vmm_bytes() <= before - block);
            assert!((1..4).contains(&model.num_resident()));
            assert!(model.resident_block_ptr(0).is_some());
            assert!(model.resident_block_ptr(3).is_none());
            assert_eq!(pool.stats().tier2_reload_events, 0);
        };
        call(&mut model, [1.0, 2.0, 3.0, 4.0])?;
        partial(&model);
        call(&mut model, [1.0, 2.0, 3.0, 4.0])?;

        for (mode, strength, expected) in [
            (StaticLoraStorageMode::OnArrival, 1.0, [4., 2., 3., 9.]),
            (StaticLoraStorageMode::OnArrival, -1.0, [-2., 2., 3., -1.]),
            (StaticLoraStorageMode::MergedHost, 2.0, [7., 2., 3., 14.]),
        ] {
            assert!(be.open_managed_grant());
            let hook = AdapterHookSpec::new_bypass(&adapter, strength);
            let matched = model.apply_static_lora_merge(Some(mode), &[hook], Some(&base))?;
            assert_eq!(matched, 2);
            be.close_managed_grant();
            let held = call(&mut model, expected)?;
            if matches!(mode, StaticLoraStorageMode::OnArrival) {
                assert!(model.park_to_pinned_host()? >= 4 * block);
                left_without_host_memory(&model, held);
                call(&mut model, expected)?;
            }
            assert!(be.open_managed_grant());
            partial(&model);
            check_four_blocks(&mut model, expected)?;
            be.close_managed_grant();
            call(&mut model, expected)?;
            partial(&model);
            if strength != 1.0 {
                assert!(be.open_managed_grant());
                model.apply_static_lora_merge(None, &[], Some(&base))?;
                be.close_managed_grant();
                call(&mut model, [1., 2., 3., 4.])?;
            }
        }

        drop(model);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// A model with sites for adapters and no adapter is read as its pass asks for each
    /// block, like a model without sites. An adapter added while blocks are still to be
    /// read, merged on the device as blocks arrive or on the host, is in the block it
    /// changes in every pass after that, whether the pass that stopped had read that
    /// block or not, and is gone from it once it is removed.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn an_adapter_added_while_blocks_are_still_to_be_read_is_merged_into_them() -> Result<()> {
        use crate::adapter_hooks::AdapterHookSpec;
        use crate::static_lora::StaticLoraStorageMode;

        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(2 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        let dir = std::env::temp_dir().join(format!("dk_adapter_awaited_{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let (base, block) = write_four_blocks(&dir, [1.0, 2.0, 3.0, 4.0]);
        // An adapter that adds three to every weight of the third block.
        let adapter = dir.join("adapter.safetensors");
        dinkster_safetensors::write_f32_safetensors(&adapter, &[
            ("c.lora_A.weight", &[1, 1024], &[1.0; 1024]),
            ("c.lora_B.weight", &[1024, 1], &[3.0; 1024]),
        ])?;

        be.require_host_grants();
        assert!(be.open_managed_grant());
        let (sites, mut model) = load_four_blocks(&be, &base, block)?;
        model.register_static_lora_sites(sites);
        check_four_blocks(&mut model, [1.0, 2.0, 3.0, 4.0])?;
        assert_eq!(model.num_resident(), 4);

        for mode in [StaticLoraStorageMode::OnArrival, StaticLoraStorageMode::MergedHost] {
            for stop_at in [1, 2] {
                // The model leaves the device, and the pass that brings it back stops as
                // the work of block `stop_at` is queued. The blocks after it are still to
                // be read, so none counts as resident.
                assert!(model.park_to_pinned_host()? > 0);
                let stopped = model.run_all(None, |i, _, be| {
                    if i == stop_at {
                        be.trip_cancel();
                    }
                    Ok(())
                });
                be.clear_cancel();
                assert!(stopped.is_err());
                be.sync_all()?;
                assert_eq!((model.num_resident(), model.is_parked()), (0, false));

                let hook = AdapterHookSpec::new_bypass(&adapter, 1.0);
                assert_eq!(model.apply_static_lora_merge(Some(mode), &[hook], Some(&base))?, 1);
                check_four_blocks(&mut model, [1.0, 2.0, 6.0, 4.0])?;
                check_four_blocks(&mut model, [1.0, 2.0, 6.0, 4.0])?;

                // With the adapter in its weights the model is read whole before a pass
                // that brings it back queues any work.
                assert!(model.park_to_pinned_host()? > 0);
                let stopped = model.run_all(None, |_, _, be| {
                    be.trip_cancel();
                    Ok(())
                });
                be.clear_cancel();
                assert!(stopped.is_err());
                be.sync_all()?;
                assert_eq!((model.num_resident(), model.is_parked()), (4, false));
                check_four_blocks(&mut model, [1.0, 2.0, 6.0, 4.0])?;
                model.apply_static_lora_merge(None, &[], Some(&base))?;
                check_four_blocks(&mut model, [1.0, 2.0, 3.0, 4.0])?;
            }
        }
        be.close_managed_grant();
        drop(model);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// A device that does not map pages holds a model outside a weight arena, where its
    /// device memory states no use and the mirror it leaves on the host when it is
    /// parked is in no call's layout. A backend under managed execution loads no model
    /// that way: the load is refused before its checkpoint is opened, whether its blocks
    /// would all fit or not, and holds nothing on the device or the host on the way. A
    /// backend of the same device that no grant was given loads and runs the model as
    /// before.
    #[test]
    fn a_managed_load_outside_a_weight_arena_is_refused_before_its_checkpoint_is_read() -> Result<()> {
        use std::sync::atomic::Ordering;

        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(2 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                NO_WEIGHT_ARENA.store(false, Ordering::Relaxed);
            }
        }
        let _restore = Restore;
        NO_WEIGHT_ARENA.store(true, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("dk_managed_unpaged_{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let (base, block) = write_four_blocks(&dir, [1.0, 2.0, 3.0, 4.0]);

        be.require_host_grants();
        assert!(be.open_managed_grant());
        let pool = dinkster_hal::HostRamPool::global();
        let unloaded = be.allocated_vram_bytes();
        let on_device = (block + 4096).next_multiple_of(be.vmm_granularity());
        let refused = |path: &std::path::Path| {
            pool.reset_stats();
            let held = (pool.held_bytes(), be.allocated_vram_bytes());
            let refused = load_four_blocks(&be, path, block).map(drop).unwrap_err();
            assert!(refused.downcast_ref::<ManagedBackingUnavailable>().is_some(), "{refused:#}");
            assert_eq!((pool.held_bytes(), be.allocated_vram_bytes()), held);
            assert_eq!(pool.stats().peak_held_host_bytes, held.0, "a refused load took host memory");
        };
        // Room for every block, and room for one beside the two the others pass through.
        for budget in [2 << 30, unloaded + 3 * on_device] {
            be.set_budget_bytes(budget);
            refused(&base);
        }
        // The refusal comes before the file is looked at.
        refused(&dir.join("missing.safetensors"));
        be.close_managed_grant();

        let direct = CudaBackend::new(2 << 30)?;
        let (_, mut model) = load_four_blocks(&direct, &base, block)?;
        check_four_blocks(&mut model, [1.0, 2.0, 3.0, 4.0])?;
        drop(model);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// A model loaded without a grant that is taken off its device while a managed call
    /// is open in the process takes no host memory, at the end or on the way: no
    /// admission would count it. Blocks only the device holds are copied to the host by
    /// a park between calls; beside an open call they are left to the checkpoint, parked
    /// by the caller or asked for room by the pool, and the next pass reads them again.
    /// Blocks held outside a weight arena have no checkpoint to go back to: their first
    /// park, which makes a host mirror of them, gives nothing back and leaves them on
    /// the device as they were, and goes through once the call has closed.
    #[test]
    fn a_model_loaded_without_a_grant_leaves_its_device_beside_a_managed_call_at_no_host_cost(
    ) -> Result<()> {
        use dinkster_hal::HostRamReclaimer;
        use std::sync::atomic::Ordering;

        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(2 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        let dir = std::env::temp_dir().join(format!("dk_direct_park_{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let values = [1.0, 2.0, 3.0, 4.0];
        let (base, block) = write_four_blocks(&dir, values);
        let pool = dinkster_hal::HostRamPool::global();
        let (_, mut model) = load_four_blocks(&be, &base, block)?;
        let host = model.shared_host_weights().unwrap();
        // Runs a pass and leaves the model on the device and nowhere else in memory.
        // Returns what the pool holds then.
        let on_device_alone = |model: &mut BlockStreamer| -> Result<usize> {
            check_four_blocks(model, values)?;
            host.evict_host_to_disk(usize::MAX);
            assert_eq!(host.held_host_bytes(), 0);
            assert!(model.mapped_vmm_bytes() >= 4 * block);
            pool.reset_stats();
            Ok(pool.held_bytes())
        };

        let held = on_device_alone(&mut model)?;
        assert!(model.park_to_pinned_host()? >= 4 * block);
        assert!(pool.held_bytes() > held, "a park between calls copies what the host lacks");

        let held = on_device_alone(&mut model)?;
        let call = dinkster_hal::ManagedCall::open();
        assert!(model.park_to_pinned_host()? >= 4 * block);
        let left_at_no_host_cost = |model: &BlockStreamer| {
            assert_eq!(model.mapped_vmm_bytes(), 0);
            let stats = pool.stats();
            assert!(stats.held_host_bytes <= held, "the host holds more for a model that left");
            assert_eq!(stats.peak_held_host_bytes, held, "the model was copied on its way out");
        };
        left_at_no_host_cost(&model);
        drop(call);

        assert_eq!(on_device_alone(&mut model)?, held);
        let call = dinkster_hal::ManagedCall::open();
        assert!(be.reclaim_vram(usize::MAX, true) >= 4 * block);
        left_at_no_host_cost(&model);
        drop(call);
        check_four_blocks(&mut model, values)?;
        drop(model);

        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                NO_WEIGHT_ARENA.store(false, Ordering::Relaxed);
            }
        }
        let _restore = Restore;
        NO_WEIGHT_ARENA.store(true, Ordering::Relaxed);
        let (_, mut model) = load_four_blocks(&be, &base, block)?;
        check_four_blocks(&mut model, values)?;
        pool.reset_stats();
        let held = (pool.held_bytes(), be.allocated_vram_bytes());
        let call = dinkster_hal::ManagedCall::open();
        assert_eq!(model.park_to_pinned_host()?, 0);
        assert!(!model.is_parked());
        assert_eq!((pool.held_bytes(), be.allocated_vram_bytes()), held);
        assert_eq!(pool.stats().peak_held_host_bytes, held.0, "a park took host memory");
        drop(call);
        assert!(model.park_to_pinned_host()? >= 4 * block);
        assert!(pool.held_bytes() > held.0);
        model.resume_from_pinned_host(0)?;
        check_four_blocks(&mut model, values)?;

        drop(model);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// The stores of a stage shaped as the engines are: scratch memory and two stores of
    /// weights, the stem and the blocks.
    struct TwoStores {
        scratch: dinkster_hal::ManagedWorkspace,
        stem: BlockStreamer,
        blocks: BlockStreamer,
        parked: bool,
    }

    impl TwoStores {
        /// What the scratch, the stem and the blocks each hold on the device.
        fn on_device(&self) -> [usize; 3] {
            [self.scratch.mapped_bytes(), self.stem.mapped_vmm_bytes(), self.blocks.mapped_vmm_bytes()]
        }

        /// Runs the stage as an engine's pass does, resuming it first when it is parked,
        /// and checks that every block of both stores holds its weights.
        fn run(&mut self, stem: [f32; 4], blocks: [f32; 4]) -> Result<()> {
            if self.parked {
                self.stem.resume_from_pinned_host(0)?;
                self.blocks.resume_from_pinned_host(0)?;
                self.parked = false;
            }
            check_four_blocks(&mut self.stem, stem)?;
            check_four_blocks(&mut self.blocks, blocks)
        }
    }

    /// The stage itself, parked as the engines park: scratch first, then each store, and
    /// one flag for the whole stage.
    struct Stage(Arc<Mutex<TwoStores>>);

    impl crate::orchestrator::ParkableStage for Stage {
        fn stage_name(&self) -> &str {
            "two-stores"
        }

        fn is_parked(&self) -> bool {
            self.0.lock().unwrap().parked
        }

        fn park_to_host(&mut self) -> Result<usize> {
            let mut stage = self.0.lock().unwrap();
            let mut freed = stage.scratch.release()?;
            freed += stage.stem.park_to_pinned_host()?;
            freed += stage.blocks.park_to_pinned_host()?;
            stage.parked = true;
            Ok(freed)
        }

        fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
            let mut stage = self.0.lock().unwrap();
            if !stage.parked {
                return Ok(stage.on_device().iter().sum());
            }
            let mapped = stage.stem.resume_from_pinned_host(0)?
                + stage.blocks.resume_from_pinned_host(headroom_bytes)?;
            stage.parked = false;
            Ok(mapped)
        }
    }

    /// A stage loaded without a grant is parked beside an open managed call, and one of
    /// its stores can leave its device for nothing while the other could leave only by a
    /// copy to the host: the first leaves and the second stays, whole. The park returns
    /// exactly what left and takes no host memory. The stage is then used as it is,
    /// which resumes the store that left and reads both. Parked the same way again, it
    /// is parked once more after the call has closed, with no resume in between, and
    /// that park takes off exactly what stayed. A park that finds nothing left frees
    /// nothing. The stages are parked through `VramOrchestrator`, which asks a parked
    /// stage too.
    #[test]
    fn a_park_that_left_a_store_on_its_device_is_finished_by_the_next_park() -> Result<()> {
        use crate::orchestrator::VramOrchestrator;
        use std::sync::atomic::Ordering;

        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(2 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                NO_WEIGHT_ARENA.store(false, Ordering::Relaxed);
            }
        }
        let _restore = Restore;
        NO_WEIGHT_ARENA.store(true, Ordering::Relaxed);

        let dir = std::env::temp_dir().join(format!("dk_partial_park_{}", std::process::id()));
        let (stem_dir, blocks_dir) = (dir.join("stem"), dir.join("blocks"));
        std::fs::create_dir_all(&stem_dir)?;
        std::fs::create_dir_all(&blocks_dir)?;
        let (stem_values, block_values) = ([5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0]);
        let (stem_path, block) = write_four_blocks(&stem_dir, stem_values);
        let (blocks_path, _) = write_four_blocks(&blocks_dir, block_values);
        let stores = Arc::new(Mutex::new(TwoStores {
            scratch: dinkster_hal::ManagedWorkspace::new(&be),
            stem: load_four_blocks(&be, &stem_path, block)?.1,
            blocks: load_four_blocks(&be, &blocks_path, block)?.1,
            parked: false,
        }));
        let stage = |act: &mut dyn FnMut(&mut TwoStores) -> Result<()>| act(&mut stores.lock().unwrap());
        let on_device = || stores.lock().unwrap().on_device();
        let mut stages = VramOrchestrator::new(be.clone());
        stages.register_stage("two-stores", Box::new(Stage(Arc::clone(&stores))));
        let pool = dinkster_hal::HostRamPool::global();

        // The stem has been parked before, between calls, so the host holds its mirror
        // and it leaves for nothing. The blocks have never left.
        stage(&mut |stage| {
            stage.run(stem_values, block_values)?;
            assert!(stage.stem.park_to_pinned_host()? > 0);
            stage.stem.resume_from_pinned_host(0)?;
            stage.run(stem_values, block_values)
        })?;

        // Parks the stage beside an open managed call: the scratch and the stem leave,
        // the blocks stay, and the host holds what it held.
        let park_beside_a_call = |stages: &mut VramOrchestrator| -> Result<[usize; 3]> {
            stage(&mut |stage| {
                stage.scratch.fit(4 << 20)?;
                Ok(())
            })?;
            let [scratch, stem, blocks] = on_device();
            assert!(scratch > 0 && stem > 0 && blocks > 0);
            pool.reset_stats();
            let held = pool.held_bytes();
            let call = dinkster_hal::ManagedCall::open();
            assert_eq!(stages.park_all()?, scratch + stem, "what the park says it freed");
            assert_eq!(on_device(), [0, 0, blocks], "what the park left on the device");
            assert_eq!((pool.held_bytes(), pool.stats().peak_held_host_bytes), (held, held), "a park took host memory");
            // Asked again beside the call, it finds nothing it can take.
            assert_eq!(stages.park_all()?, 0);
            assert_eq!(on_device(), [0, 0, blocks]);
            drop(call);
            Ok([scratch, stem, blocks])
        };

        // Used as the park left it: the stem is resumed and the blocks were never gone.
        let [_, _, blocks] = park_beside_a_call(&mut stages)?;
        stage(&mut |stage| {
            assert!(stage.parked && stage.stem.is_parked() && !stage.blocks.is_parked());
            stage.run(stem_values, block_values)?;
            let [scratch, stem, still] = stage.on_device();
            assert!(stem > 0, "the stem was not resumed");
            assert_eq!((scratch, still), (0, blocks));
            Ok(())
        })?;

        // Parked again once the call has closed, with no resume in between: the blocks
        // leave, and nothing else is counted as freed.
        let [_, _, blocks] = park_beside_a_call(&mut stages)?;
        assert_eq!(stages.park_all()?, blocks, "what the park after the call says it freed");
        assert_eq!(on_device(), [0, 0, 0]);
        assert_eq!(stages.park_all()?, 0, "a park of a stage that is off its device");
        stage(&mut |stage| {
            assert!(stage.parked && stage.stem.is_parked() && stage.blocks.is_parked());
            stage.run(stem_values, block_values)?;
            let [_, stem, blocks] = stage.on_device();
            assert!(stem > 0 && blocks > 0, "the stage was not resumed");
            Ok(())
        })?;

        drop(stages);
        drop(stores);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// Runs one pass and checks that every block, read at the address its run is given, holds
    /// the bytes it was packed with.
    #[track_caller]
    fn assert_pass_reads_every_block(streamer: &mut BlockStreamer, lens: &[usize]) {
        let mut seen = 0usize;
        streamer
            .run_all(None, |i, ptr, be| {
                let mut back = vec![0u8; lens[i]];
                unsafe { be.d2h_copy_sync(&mut back, ptr)? };
                assert!(
                    back == block_pattern(i, lens[i]),
                    "block {i} read back wrong"
                );
                seen += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, lens.len());
    }

    #[test]
    fn interrupted_merge_restores_the_previous_adapter_and_leaves_the_shared_base_alone() -> Result<()> {
        use crate::adapter_hooks::AdapterHookSpec;
        use crate::static_lora::{StaticLoraLayerSite, StaticLoraStorageMode};
        use dinkster_safetensors::write_f32_safetensors;

        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(2 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        let dir = std::env::temp_dir().join(format!("dk_merge_{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let base = dir.join("base.safetensors");
        let partial = dir.join("partial.safetensors");
        let adapter = dir.join("adapter.safetensors");
        let weights = [
            ("a.weight", &[16, 16][..], &[1.0; 256][..]),
            ("b.weight", &[16, 16][..], &[2.0; 256][..]),
        ];
        write_f32_safetensors(&base, &weights)?;
        write_f32_safetensors(&partial, &weights[..1])?;
        write_f32_safetensors(&adapter, &[
            ("a.lora_A.weight", &[1, 16], &[1.0; 16]),
            ("a.lora_B.weight", &[16, 1], &[3.0; 16]),
            ("b.lora_A.weight", &[1, 16], &[1.0; 16]),
            ("b.lora_B.weight", &[16, 1], &[5.0; 16]),
        ])?;
        let load = || BlockStreamer::build_streaming_from_checkpoint(
            &be, &base, "adapter", &[4096; 2], 0, |st, i, out| {
                let name = ["a", "b"][i];
                Ok(StaticLoraLayerSite {
                    block_idx: i,
                    checkpoint_prefix: name.into(),
                    spec: pack_linear(st, name, DType::BF16, None, out)?,
                })
            },
        );
        let (sites, mut model) = load()?;
        let (_, mut peer) = load()?;
        assert!(Arc::ptr_eq(
            &model.shared_host_weights().unwrap(),
            &peer.shared_host_weights().unwrap(),
        ));
        peer.park_to_pinned_host()?;
        model.register_static_lora_sites(sites.clone());
        let check = |s: &mut BlockStreamer, values: [f32; 2]| {
            s.run_all(None, |i, ptr, be| {
                let mut bytes = [0; 512];
                unsafe { be.d2h_copy_sync(&mut bytes, ptr)? };
                let expected = half::bf16::from_f32(values[i]).to_le_bytes();
                assert!(bytes.chunks_exact(2).all(|x| x == expected));
                Ok(())
            })
        };
        let mode = Some(StaticLoraStorageMode::MergedHost);
        let hook = AdapterHookSpec::new_bypass(&adapter, 1.0);
        assert_eq!(model.apply_static_lora_merge(mode, &[hook], Some(&base))?, 2);
        check(&mut model, [4.0, 7.0])?;
        assert!(model.try_resident_ptrs()?.is_some());
        // Restoring a succeeds before reading b fails. No caller may see [1, 7].
        assert!(model.apply_static_lora_merge(None, &[], Some(&partial)).is_err());
        assert!(model.try_resident_ptrs()?.is_none());
        check(&mut model, [4.0, 7.0])?;
        check(&mut peer, [1.0, 2.0])?;
        model.apply_static_lora_merge(None, &[], Some(&base))?;
        check(&mut model, [1.0, 2.0])?;
        drop(model);

        // Changing device placement must not publish adapted pages as the base.
        use dinkster_hal::HostRamReclaimer;
        be.require_host_grants();
        let host = peer.shared_host_weights().unwrap();
        host.evict_host_to_disk(usize::MAX);
        assert_eq!(host.held_host_bytes(), 0);
        peer.register_static_lora_sites(sites);
        let hook = AdapterHookSpec::new_bypass(&adapter, 1.0);
        peer.apply_static_lora_merge(Some(StaticLoraStorageMode::OnArrival), &[hook], Some(&base))?;
        check(&mut peer, [4.0, 7.0])?;
        // What the host holds is the base it read on the way to the device.
        let held = host.held_host_bytes();
        peer.park_to_pinned_host()?;
        assert_eq!(host.held_host_bytes(), held);
        check(&mut peer, [4.0, 7.0])?;
        // With no copy of the base on the host, taking the adapter off reads the file.
        host.evict_host_to_disk(usize::MAX);
        let missing = dir.join("missing.safetensors");
        std::fs::rename(&base, &missing)?;
        assert!(peer.apply_static_lora_merge(None, &[], Some(&base)).is_err());
        assert!(peer.try_resident_ptrs()?.is_none());
        std::fs::rename(&missing, &base)?;
        check(&mut peer, [4.0, 7.0])?;
        peer.apply_static_lora_merge(None, &[], Some(&base))?;
        check(&mut peer, [1.0, 2.0])?;
        drop(peer);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn each_window_writes_its_own_output_beyond_the_graph_cache_limit() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(1 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let n = MAX_GRAPH_BUCKETS + 1;
        let mut output = PinnedHostBuffer::alloc(n).unwrap();
        let (_, mut streamer) = BlockStreamer::build_streaming_with_caps(
            &be,
            &[4096],
            0,
            |_, w: &mut SliceBlobWriter<'_>| {
                w.push_aligned(&block_pattern(1, 4096));
                Ok(())
            },
            |_| Ok(((), block_pattern(1, 4096))),
        )
        .unwrap();
        let sigs: Vec<_> = (0..n).map(|i| Some(i as u64)).collect();
        for count in [n - 1, n, n - 1] {
            output.as_mut_slice().fill(0);
            let dst = output.as_mut_slice().as_mut_ptr();
            streamer
                .run_windows(&sigs[..count], |wi, _, ptr, be| {
                    let rc = unsafe {
                        (be.hal_vtable().memcpy_d2h_async)(
                            dst.add(wi).cast(),
                            ptr.cast::<u8>().add(wi).cast(),
                            1,
                            be.compute_stream(),
                        )
                    };
                    assert_eq!(rc, 0);
                    Ok(())
                })
                .unwrap();
            be.sync_all().unwrap();
            assert_eq!(&output.as_slice()[..count], block_pattern(1, count));
        }
    }

    /// A model's blocks read back as packed whether it was loaded into less memory than it
    /// needs, grew into memory that freed up, gave memory back to another allocation, was
    /// parked and resumed into more, made room for a workspace while fully resident and took
    /// back what the workspace returned, squeezed by a budget cut
    /// between passes, loaded whole and resumed into less, or loaded with no room to run and
    /// resumed into some; it never holds more than the budget, and a park returns everything.
    #[test]
    fn blocks_read_back_as_packed_however_much_of_the_model_is_on_the_device() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let mib = 1usize << 20;
        let caps: Vec<usize> = [40usize, 70, 33, 90, 20, 64, 5, 47, 80, 31, 66, 12]
            .iter()
            .map(|m| m * mib + 4096)
            .collect();
        let lens: Vec<usize> = caps.iter().enumerate().map(|(i, c)| c - i * 1024).collect();
        let total: usize = caps.iter().sum();
        let build = |be: &Arc<CudaBackend>| {
            BlockStreamer::build_streaming_with_caps(
                be,
                &caps,
                0,
                |i, w: &mut SliceBlobWriter<'_>| {
                    w.push_aligned(&block_pattern(i, lens[i]));
                    Ok(())
                },
                |i| Ok(((), block_pattern(i, lens[i]))),
            )
            .unwrap()
            .1
        };
        let be = CudaBackend::new(8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let base = be.allocated_vram_bytes();
        let initial_growth = be.context_growth_bytes();
        let initial_pool = be.pool().stats().held_bytes();
        let assert_released = || {
            // Loading CUDA modules can grow the context independently of model pages.
            assert_eq!(be.pool().stats().held_bytes(), initial_pool);
            assert_eq!(be.allocated_vram_bytes() + initial_growth, base + be.context_growth_bytes());
        };

        be.set_budget_bytes(base + 320 * mib);
        let mut s = build(&be);
        assert!(s.num_resident() < caps.len());
        assert_pass_reads_every_block(&mut s, &lens);
        assert_pass_reads_every_block(&mut s, &lens);
        assert!(be.allocated_vram_bytes() <= base + 320 * mib);

        // Memory that frees up is taken at the next pass, and given back when an allocation
        // elsewhere on the backend would otherwise be refused.
        let tight = s.mapped_vmm_bytes();
        be.set_budget_bytes(base + 520 * mib);
        assert_pass_reads_every_block(&mut s, &lens);
        assert!(s.mapped_vmm_bytes() > tight);
        // With nothing changed, the next pass leaves block addresses alone.
        let settled = s.residency_epoch();
        assert_pass_reads_every_block(&mut s, &lens);
        assert_eq!(s.residency_epoch(), settled);
        let unused = base + 520 * mib - be.allocated_vram_bytes();
        let other = VmmAllocation::alloc(&be, unused + 64 * mib).unwrap();
        assert!(be.allocated_vram_bytes() <= base + 520 * mib);
        assert_pass_reads_every_block(&mut s, &lens);
        drop(other);

        s.park_to_pinned_host().unwrap();
        assert_released();
        be.set_budget_bytes(base + total + 128 * mib);
        s.resume_from_pinned_host(0).unwrap();
        assert_eq!(s.num_resident(), caps.len());
        assert_pass_reads_every_block(&mut s, &lens);

        // A fully resident model keeps its memory while its block addresses are held, and
        // starts streaming to make room for an allocation once they are not.
        let held = s.all_resident_ptrs().unwrap();
        assert!(VmmAllocation::alloc(&be, 256 * mib).is_err());
        drop(held);
        let mut workspace = dinkster_hal::ManagedWorkspace::new(&be);
        assert!(workspace.fit(256 * mib).unwrap());
        assert_pass_reads_every_block(&mut s, &lens);
        assert!(s.num_resident() < caps.len());
        // A workspace keeps its address for work that needs a little less, gives memory
        // back for work that needs much less while weights wait for it, and is refused
        // only when the weights can give no more.
        let streaming = s.mapped_vmm_bytes();
        assert!(!workspace.fit(250 * mib).unwrap());
        assert!(workspace.fit(64 * mib).unwrap());
        assert_pass_reads_every_block(&mut s, &lens);
        assert!(s.mapped_vmm_bytes() > streaming);
        assert!(workspace.fit(4 << 30).is_err());
        assert_pass_reads_every_block(&mut s, &lens);
        drop(workspace);

        be.set_budget_bytes(base + 400 * mib);
        assert_pass_reads_every_block(&mut s, &lens);
        assert!(s.num_resident() < caps.len());
        assert!(be.allocated_vram_bytes() <= base + 400 * mib);
        assert_pass_reads_every_block(&mut s, &lens);
        drop(s);
        assert_released();

        be.set_budget_bytes(8 << 30);
        let mut s = build(&be);
        assert_eq!(s.num_resident(), caps.len());
        assert_pass_reads_every_block(&mut s, &lens);
        s.park_to_pinned_host().unwrap();
        be.set_budget_bytes(base + 320 * mib);
        s.resume_from_pinned_host(0).unwrap();
        assert!(s.num_resident() < caps.len());
        assert_pass_reads_every_block(&mut s, &lens);
        assert_pass_reads_every_block(&mut s, &lens);
        drop(s);

        // With no room to run it, a model loads holding no device memory and is placed
        // when it is resumed into room.
        be.set_budget_bytes(base + 16 * mib);
        let mut s = build(&be);
        assert!(s.is_parked());
        assert_released();
        be.set_budget_bytes(base + 320 * mib);
        s.resume_from_pinned_host(0).unwrap();
        assert_pass_reads_every_block(&mut s, &lens);

        // A worker may keep running the same model across successive host grants.
        be.require_host_grants();
        be.set_budget_bytes(base + total + 128 * mib);
        assert_pass_reads_every_block(&mut s, &lens);
        assert_eq!(s.num_resident(), caps.len());
        be.set_budget_bytes(base + 400 * mib);
        assert_pass_reads_every_block(&mut s, &lens);
        assert!(s.num_resident() < caps.len());
        be.set_budget_bytes(base + total + 128 * mib);
        assert_pass_reads_every_block(&mut s, &lens);
        assert_eq!(s.num_resident(), caps.len());
    }

    /// A model whose largest block does not fit the memory left runs with its blocks streamed
    /// by operation. Every operation's bytes, read by work queued without waiting, and the
    /// bytes no operation covers are what was packed: in the first pass, in the passes that
    /// copy ahead from the order the pass before recorded, and when that order changes. The
    /// weights give up no more than leaves a ring for the largest operation, and when memory
    /// frees up whole blocks are read again. Weights that give memory up more than once
    /// between passes map their blocks' pages onto the ring once, at the next pass.
    #[test]
    fn a_block_larger_than_the_memory_left_is_read_one_operation_at_a_time() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let mib = 1usize << 20;
        let head = 4096usize;
        let op_mib = [24usize, 10, 40, 16];
        let blocks = 6usize;
        let len = head + op_mib.iter().sum::<usize>() * mib;
        let caps = vec![len; blocks];
        let ops: Vec<(usize, usize)> = op_mib
            .iter()
            .scan(head, |at, m| {
                let start = *at;
                *at += m * mib;
                Some((start, m * mib))
            })
            .collect();
        let be = CudaBackend::new(8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let base = be.allocated_vram_bytes();
        let initial_growth = be.context_growth_bytes();
        let initial_pool = be.pool().stats().held_bytes();
        be.set_budget_bytes(base + 16 * mib);
        let mut s = BlockStreamer::build_streaming_with_caps(
            &be,
            &caps,
            0,
            |i, w: &mut SliceBlobWriter<'_>| {
                let bytes = block_pattern(i, len);
                w.push_aligned(&bytes[..head]);
                for &(start, n) in &ops {
                    let at = w.push_aligned(&bytes[start..start + n]);
                    w.note_row_tiled_op(at, at + n);
                }
                Ok(())
            },
            |i| Ok(((), block_pattern(i, len))),
        )
        .unwrap()
        .1;
        assert!(s.is_parked());

        let mut host: Vec<PinnedHostBuffer> = (0..blocks)
            .map(|_| PinnedHostBuffer::alloc(len).unwrap())
            .collect();
        // Reads the head and each operation of every block with copies queued behind the
        // announcements, in the given order of operations, and compares once all have run.
        // An operation larger than the ring is read in the runs `weights_at_once` allows.
        let runs = std::cell::Cell::new(0usize);
        let mut pass = |s: &mut BlockStreamer, order: &[usize]| {
            for h in host.iter_mut() {
                h.as_mut_slice().fill(0);
            }
            let dst: Vec<usize> = host
                .iter_mut()
                .map(|h| h.as_mut_slice().as_mut_ptr() as usize)
                .collect();
            s.run_all(None, |i, ptr, be| {
                let stream = be.compute_stream();
                let copy = |at: usize, n: usize| unsafe {
                    (be.hal_vtable().memcpy_d2h_async)(
                        (dst[i] + at) as *mut c_void,
                        (ptr as *const u8).add(at) as *const c_void,
                        n,
                        stream,
                    )
                };
                assert_eq!(copy(0, head), 0);
                for &k in order {
                    let (start, n) = ops[k];
                    let at = unsafe { (ptr as *const u8).add(start) };
                    match crate::weights_at_once(at as *const c_void) {
                        None => {
                            crate::weights_in_use(at as *const c_void, stream)?;
                            assert_eq!(copy(start, n), 0);
                        }
                        Some(limit) => {
                            let mut done = 0usize;
                            while done < n {
                                let len = (n - done).min(limit);
                                crate::weight_bytes_in_use(
                                    unsafe { at.add(done) } as *const c_void,
                                    len,
                                    stream,
                                )?;
                                assert_eq!(copy(start + done, len), 0);
                                done += len;
                                runs.set(runs.get() + 1);
                            }
                        }
                    }
                }
                Ok(())
            })
            .unwrap();
            be.sync_all().unwrap();
            for (i, h) in host.iter().enumerate() {
                assert!(
                    h.as_slice()[..len] == block_pattern(i, len)[..],
                    "block {i} read back wrong"
                );
            }
        };

        // Room for the heads and a ring of 60 MiB: less than a block, more than an operation.
        be.set_budget_bytes(base + 60 * mib + blocks * be.vmm_granularity());
        s.resume_from_pinned_host(0).unwrap();
        assert_eq!(s.num_resident(), 0);
        assert!(be.allocated_vram_bytes() <= base + 60 * mib + blocks * be.vmm_granularity());
        let in_order = [0usize, 1, 2, 3];
        pass(&mut s, &in_order);
        pass(&mut s, &in_order);
        pass(&mut s, &in_order);
        pass(&mut s, &[2, 0, 3, 1]);
        pass(&mut s, &[2, 0, 3, 1]);
        pass(&mut s, &in_order);

        // Two operations read in turn several times, as a layer pair run a tile of rows at a
        // time reads its weights, stay in the ring until their last read: once the order is
        // known nothing is copied after the operation that reads it was announced.
        let in_turn = [0usize, 1, 2, 3, 2, 3, 2, 3];
        pass(&mut s, &in_turn);
        pass(&mut s, &in_turn);
        let late = s.bytes_copied_late();
        pass(&mut s, &in_turn);
        assert_eq!(s.bytes_copied_late(), late);
        pass(&mut s, &in_order);

        // Another allocation gets what leaves a ring for the 40 MiB operation. A further one
        // takes the weights off the device whole, and the next pass puts them back.
        let other = VmmAllocation::alloc(&be, 16 * mib).unwrap();
        assert!(!s.is_parked());
        pass(&mut s, &in_order);
        let further = VmmAllocation::alloc(&be, 16 * mib).unwrap();
        assert!(s.is_parked());
        drop(further);
        pass(&mut s, &in_order);
        pass(&mut s, &in_order);
        drop(other);
        assert_eq!(runs.get(), 0);

        // Weights that give memory to others twice before their next pass are placed each
        // time with no page of a block mapped onto the ring. The pass maps them once, onto
        // the ring it reads through, and reads what was packed.
        let mapped = || crate::weight_arena::ring_pages_mapped_in_tests();
        s.park_to_pinned_host().unwrap();
        let before = mapped();
        s.resume_from_pinned_host(0).unwrap();
        let through_ring = mapped() - before;
        assert!(through_ring > 0);
        let held = s.mapped_vmm_bytes();
        let first = VmmAllocation::alloc(&be, 4 * mib).unwrap();
        assert!(!s.is_parked() && s.mapped_vmm_bytes() < held);
        let held = s.mapped_vmm_bytes();
        let second = VmmAllocation::alloc(&be, 8 * mib).unwrap();
        assert!(!s.is_parked() && s.mapped_vmm_bytes() < held);
        assert_eq!(mapped() - before, through_ring);
        pass(&mut s, &in_order);
        assert_eq!(mapped() - before, 2 * through_ring);
        pass(&mut s, &[2, 0, 3, 1]);
        drop((first, second));
        assert_eq!(runs.get(), 0);

        // With less left than the 40 MiB operation, that one is read in runs of rows.
        s.park_to_pinned_host().unwrap();
        be.set_budget_bytes(base + 36 * mib + blocks * be.vmm_granularity());
        pass(&mut s, &in_order);
        pass(&mut s, &in_order);
        pass(&mut s, &[2, 0, 3, 1]);
        assert!(runs.get() > 0);

        be.set_budget_bytes(base + blocks * len + 256 * mib);
        pass(&mut s, &in_order);
        pass(&mut s, &in_order);
        assert_eq!(s.num_resident(), blocks);
        assert_pass_reads_every_block(&mut s, &caps);
        drop(s);
        // The driver keeps loaded modules after the weight arena releases its pages.
        assert_eq!(be.pool().stats().held_bytes(), initial_pool);
        assert_eq!(be.allocated_vram_bytes() + initial_growth, base + be.context_growth_bytes());
    }

    /// A backend that maps at most 6 bytes at once gets several chunks of whole blocks, packed in
    /// order without overlap, and the same resident total as one unlimited arena; a block larger
    /// than the limit gets a chunk of its own.
    /// A linear layer gives the same output whether its weight matrix is on the device
    /// whole or is larger than the memory left and read a run of rows at a time, for a dense
    /// layer and for an int8 one.
    #[test]
    fn a_matrix_larger_than_the_memory_left_is_multiplied_in_row_tiles() {
        check_row_tiles(8192, [4096, 8192]);
        // Qwen3-VL's down projection exceeds the fused input quantizer's width.
        check_row_tiles(25600, [1280, 2560]);
    }

    fn check_row_tiles(k: usize, rows: [usize; 2]) {
        use crate::{exec_linear, EpilogueMode, InputAct, LinearEncoding, LinearScratch, LinearSpec};
        use half::bf16;
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda || !dinkster_kernels::has_cutlass_int8() {
            return;
        }
        let mib = 1usize << 20;
        let m = 16usize;
        let cap = 64 * mib + mib;
        let pack = |i: usize, w: &mut SliceBlobWriter<'_>| -> Result<LinearSpec> {
            let n = rows[i];
            let start = w.next_offset();
            let bias: Vec<bf16> = (0..n).map(|r| bf16::from_f32((r % 7) as f32 / 8.0)).collect();
            let encoding = if i == 0 {
                let weight: Vec<bf16> = (0..n * k)
                    .map(|j| bf16::from_f32((((j / k) * 31 + (j % k) * 17) % 13) as f32 / 64.0 - 0.09))
                    .collect();
                LinearEncoding::Dense {
                    dtype: DType::BF16,
                    w_off: w.push_aligned(bytemuck::cast_slice(&weight)),
                    bias_off: Some(w.push_aligned(bytemuck::cast_slice(&bias))),
                }
            } else {
                let weight: Vec<u8> = (0..n * k)
                    .map(|j| ((((j / k) * 29 + (j % k) * 11) % 255) as i32 - 127) as i8 as u8)
                    .collect();
                let scale: Vec<f32> = (0..n).map(|r| 0.001 + (r % 5) as f32 * 0.0005).collect();
                let bias_f32: Vec<f32> = bias.iter().map(|b| b.to_f32()).collect();
                LinearEncoding::Int8ConvRot {
                    group_size: 256,
                    w_off: w.push_aligned(&weight),
                    scale_off: w.push_aligned(bytemuck::cast_slice(&scale)),
                    scale_is_scalar: false,
                    bias_f32_off: Some(w.push_aligned(bytemuck::cast_slice(&bias_f32))),
                    bias_out_off: Some(w.push_aligned(bytemuck::cast_slice(&bias))),
                }
            };
            w.note_row_tiled_op(start, w.next_offset());
            Ok(LinearSpec {
                out_features: n,
                in_features: k,
                encoding,
            })
        };
        let base = be.allocated_vram_bytes();
        be.set_budget_bytes(base + 16 * mib);
        let (specs, mut s) = BlockStreamer::build_streaming_with_caps(
            &be,
            &[cap, cap],
            0,
            pack,
            |_| unreachable!("blocks of a weight arena are packed into host buffers"),
        )
        .unwrap();
        assert!(s.is_parked());

        be.set_budget_bytes(8 << 30);
        let max_n = rows[1];
        let align = |b: usize| (b + 4095) & !4095;
        let off_out = align(m * k * 2);
        let off_q = off_out + align(m * max_n * 2);
        let off_rs = off_q + align(m * k);
        let off_c = off_rs + align(m * 4);
        let off_act = off_c + (m * max_n * 4).max(32 * mib);
        let ws = dinkster_hal::ManagedWorkspace::with_bytes(&be, off_act + align(m * k * 4)).unwrap();
        let x: Vec<bf16> = (0..m * k)
            .map(|j| bf16::from_f32((((j / k) * 7 + (j % k) * 3) % 5) as f32 / 4.0 - 0.5))
            .collect();
        ws.upload_slice(0, &x, be.compute_stream()).unwrap();
        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(off_q) as *mut i8,
            row_scales: ws.ptr_offset(off_rs) as *mut f32,
            c_i32: ws.ptr_offset(off_c) as *mut i32,
            act_buf: ws.ptr_offset(off_act),
        };
        let run = |s: &mut BlockStreamer| -> Vec<Vec<bf16>> {
            let mut outs = Vec::new();
            s.run_all(None, |i, ptr, be| {
                unsafe {
                    exec_linear(
                        be,
                        &specs[i],
                        ptr,
                        ws.ptr_offset(0),
                        m,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(off_out),
                        &scratch,
                    )?;
                }
                outs.push(ws.download_vec::<bf16>(off_out, m * rows[i])?);
                Ok(())
            })
            .unwrap();
            outs
        };

        // The kernels' own scratch, and what row tiles stage in it, is mapped up front, so
        // that everything beside the weights is held by now and the weights get exactly
        // what the budget adds.
        be.kernel_workspace(128 * mib).unwrap();
        let beside = be.allocated_vram_bytes();
        be.set_budget_bytes(beside + 2 * cap + 256 * mib);
        let whole = run(&mut s);
        assert_eq!(s.num_resident(), 2);
        // A ring of 40 MiB: less than either matrix.
        s.park_to_pinned_host().unwrap();
        be.set_budget_bytes(beside + 40 * mib + 2 * be.vmm_granularity());
        let tiled = run(&mut s);
        assert_eq!(s.num_resident(), 0);
        for (i, (a, b)) in whole.iter().zip(&tiled).enumerate() {
            assert!(a.iter().any(|v| v.to_f32() != 0.0), "layer {i} gave no output");
            let worst = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a.to_f32() - b.to_f32()).abs() / a.to_f32().abs().max(1.0))
                .fold(0.0f32, f32::max);
            assert!(worst <= 0.02, "layer {i} differs by {worst} in row tiles");
        }
    }

    /// A model with many more resident blocks than staging buffers loads to the end when
    /// packing a block makes copies large enough to run as rayon jobs, and every block reads
    /// back as packed. A packer that waits for such a copy must not start a second block
    /// while it holds a staging buffer, or the load stops once every buffer is held that way.
    #[test]
    fn many_resident_blocks_packed_with_parallel_copies_load_to_the_end() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        const BLOCKS: usize = 96;
        const PIECES: usize = 4;
        const PIECE: usize = 4 << 20;
        let (loaded_tx, loaded_rx) = std::sync::mpsc::channel::<Option<usize>>();
        // The load runs on its own thread so that one that never returns fails the test
        // instead of stopping the test run.
        let loader = std::thread::spawn(move || {
            let be = CudaBackend::new(8 << 30).unwrap();
            if be.kind() != dinkster_hal::BackendKind::Cuda {
                let _ = loaded_tx.send(None);
                return;
            }
            let src = block_pattern(0, PIECE + BLOCKS);
            let caps = vec![PIECES * PIECE + 4096; BLOCKS];
            let (_, mut s) = BlockStreamer::build_streaming_with_caps(
                &be,
                &caps,
                0,
                |i, w: &mut SliceBlobWriter<'_>| {
                    for _ in 0..PIECES {
                        w.push_aligned(&src[i..i + PIECE]);
                    }
                    Ok(())
                },
                |i| Ok(((), src[i..i + PIECE].repeat(PIECES))),
            )
            .unwrap();
            let resident = s.num_resident();
            s.run_all(None, |i, ptr, be| {
                let mut back = vec![0u8; PIECES * PIECE];
                unsafe { be.d2h_copy_sync(&mut back, ptr)? };
                assert!(
                    back.chunks(PIECE).all(|piece| piece == &src[i..i + PIECE]),
                    "block {i} read back wrong"
                );
                Ok(())
            })
            .unwrap();
            let _ = loaded_tx.send(Some(resident));
        });
        let resident = loaded_rx.recv_timeout(std::time::Duration::from_secs(120)).expect("the load did not finish");
        // Finish dropping the streamer's CUDA resources before the test process exits.
        loader.join().unwrap();
        if let Some(resident) = resident {
            assert_eq!(resident, BLOCKS);
        }
    }

    #[test]
    fn resident_arena_splits_into_whole_block_chunks_under_the_backend_limit() {
        let caps = [3usize, 2, 4, 1, 5, 8, 1];
        let (chunks, locs) = plan_arena_chunks(&caps, 6);
        assert_eq!(chunks, vec![5, 5, 5, 8, 1]);
        assert_eq!(
            locs,
            vec![(0, 0), (0, 3), (1, 0), (1, 4), (2, 0), (3, 0), (4, 0)]
        );
        assert_eq!(chunks.iter().sum::<usize>(), caps.iter().sum::<usize>());
        for (i, &(c, off)) in locs.iter().enumerate() {
            assert!(off + caps[i] <= chunks[c], "block {i} overruns chunk {c}");
        }

        let (one, one_locs) = plan_arena_chunks(&caps, usize::MAX);
        assert_eq!(one, vec![caps.iter().sum::<usize>()]);
        assert_eq!(one_locs[4], (0, 10));
    }
}
