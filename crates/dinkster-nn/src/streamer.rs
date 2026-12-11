//! GPU VMM Block Residency, Hugepage Pinned Parking, and Chunked CUDA Graph Replay (`dinkster-nn::streamer`).

use super::*;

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

/// Device memory left free beside the blocks once a step has shown how much working memory
/// the model uses.
const STEP_SLACK_BYTES: usize = 384 << 20;

/// Which blocks of a partly resident streamer are copied to the device on every step, and the
/// staging slots they share. `streamed` is ascending; every other block is resident.
struct ResidencyPlan {
    streamed: Vec<usize>,
    num_slots: usize,
    slot_bytes: usize,
}

impl ResidencyPlan {
    fn streamed_bytes(&self, aligned_caps: &[usize]) -> usize {
        self.streamed.iter().map(|&i| aligned_caps[i]).sum()
    }
}

/// Keeps the longest run of leading blocks resident that leaves room for two staging slots, and
/// streams the rest. `None` when even two slots for the largest block do not fit in `avail`.
fn plan_tail_streaming(aligned_caps: &[usize], avail: usize, gran: usize) -> Option<ResidencyPlan> {
    let n = aligned_caps.len();
    let mut suffix_max = vec![gran; n + 1];
    for i in (0..n).rev() {
        suffix_max[i] = aligned_caps[i].max(suffix_max[i + 1]);
    }
    if avail < 2 * suffix_max[0] {
        return None;
    }
    let mut prefix_sum = 0usize;
    let mut best_res = 0usize;
    let mut best_res_prefix = 0usize;
    for r in 0..n {
        prefix_sum += aligned_caps[r];
        if r + 1 < n && prefix_sum + 2 * suffix_max[r + 1] <= avail {
            best_res = r + 1;
            best_res_prefix = prefix_sum;
        }
    }
    let slot_bytes = suffix_max[best_res];
    let num_slots = if n - best_res >= 3 && avail.saturating_sub(best_res_prefix) >= 3 * slot_bytes {
        3
    } else {
        2
    };
    Some(ResidencyPlan {
        streamed: (best_res..n).collect(),
        num_slots,
        slot_bytes,
    })
}

/// Streams the fewest bytes that fit `avail`, from blocks spaced evenly through the sequence
/// instead of a run at the end. A streamed block's copy then overlaps the resident blocks that
/// run before it, so a step waits on the copies only once they outlast that work. `None` when
/// nothing fits.
fn plan_spread_streaming(aligned_caps: &[usize], avail: usize) -> Option<ResidencyPlan> {
    let total: usize = aligned_caps.iter().sum();
    let mut slot_sizes: Vec<usize> = aligned_caps.to_vec();
    slot_sizes.sort_unstable();
    slot_sizes.dedup();
    let mut best: Option<(usize, ResidencyPlan)> = None;
    for &slot_bytes in &slot_sizes {
        // Only blocks that fit a slot of this size can stream.
        let eligible: Vec<usize> = (0..aligned_caps.len()).filter(|&i| aligned_caps[i] <= slot_bytes).collect();
        let m = eligible.len();
        let need = (total + 2 * slot_bytes).saturating_sub(avail);
        for count in 1..=m {
            let streamed: Vec<usize> = (0..count).map(|j| eligible[(2 * j + 1) * m / (2 * count)]).collect();
            let bytes: usize = streamed.iter().map(|&i| aligned_caps[i]).sum();
            if bytes < need {
                continue;
            }
            if best.as_ref().map_or(true, |(b, _)| bytes < *b) {
                let num_slots = if count >= 3 && total - bytes + 3 * slot_bytes <= avail { 3 } else { 2 };
                best = Some((bytes, ResidencyPlan { streamed, num_slots, slot_bytes }));
            }
            break;
        }
    }
    best.map(|(_, plan)| plan)
}

/// The plan a partly resident streamer resumes with: spread when the host copy can feed device
/// copies directly and spreading streams no more bytes than a tail would.
fn plan_partial_residency(
    aligned_caps: &[usize],
    avail: usize,
    gran: usize,
    can_spread: bool,
) -> Option<(ResidencyPlan, bool)> {
    let tail = plan_tail_streaming(aligned_caps, avail, gran);
    let spread = if can_spread { plan_spread_streaming(aligned_caps, avail) } else { None };
    match (tail, spread) {
        (Some(t), Some(s)) if s.streamed_bytes(aligned_caps) <= t.streamed_bytes(aligned_caps) => Some((s, true)),
        (Some(t), _) => Some((t, false)),
        (None, Some(s)) => Some((s, true)),
        (None, None) => None,
    }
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
        }
    }
}

const MAX_GRAPH_BUCKETS: usize = 8;
const PREFIX_GRAPH_CHUNK_BLOCKS: usize = 8;

struct GraphBucket {
    sig: u64,
    last_used: u64,
    unwarmed_cudnn: bool,
    resident_prefix_chunks: Option<(usize, Vec<CudaGraph>)>,
    resident_prefix_failed: bool,
    graphs: Vec<Option<CudaGraph>>,
}

impl GraphBucket {
    fn new(sig: u64, tick: u64, num_blocks: usize) -> Self {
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

fn available_host_ram_bytes() -> usize {
    if std::env::var("DK_DISABLE_PINNED_OFFLOAD").as_deref() == Ok("1") {
        return 0;
    }
    dinkster_hal::query_host_ram_info().avail_bytes
}

/// Hybrid VMM-Resident + Multi-Slot Async DMA Block Streamer with Zero-Copy Pinned Offload Arena,
/// Multi-Bucket `CUgraph` Replay, and Window-Fused Multimodal Context Window Streaming (`run_windows`).
/// Writes block `i` of a model into the given buffer, exactly as it was packed at load.
pub type BlockPacker<'a> = dyn Fn(usize, &mut SliceBlobWriter<'_>) -> Result<()> + Sync + 'a;

/// Where a streamer's blocks came from, for streamers whose blocks are unmodified packings of
/// checkpoint tensors. With a source, a parked streamer needs no host copy of its blocks: they
/// are packed again from the file when it resumes.
pub trait BlockSource: Send + Sync {
    /// Fails when a checkpoint file is no longer the one the blocks were packed from.
    fn verify_unchanged(&self) -> Result<()>;
    /// Opens the checkpoint files and calls `run` once with a packer that reads from them. The
    /// files are closed again when this returns.
    fn with_packer(&self, run: &mut dyn FnMut(&BlockPacker<'_>) -> Result<()>) -> Result<()>;
}

thread_local! {
    static PARK_FOR_RECLAIM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static RESUME_ASKS_FOR_MEMORY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static RESUME_BLOCK_BYTES_CAP: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// Marks the resumes this thread makes from now on as an engine waking to run (`true`): when the
/// card lacks room for all of its blocks, it first asks the idle holders in this process and in
/// the other processes on the memory ledger for the difference. Resumes that follow a park made
/// to give memory away leave this `false`.
pub fn set_resume_asks_for_memory(on: bool) {
    RESUME_ASKS_FOR_MEMORY.with(|c| c.set(on));
}

/// Marks the parks this thread makes from now on as answers to a memory request (`true`) or as
/// ordinary stage switches (`false`). A park for a request frees device memory at once: a
/// streamer that has a block source and no host mirror yet skips the device-to-host copy and
/// packs its blocks again from the checkpoint when it resumes.
pub fn set_park_for_reclaim(on: bool) {
    PARK_FOR_RECLAIM.with(|c| c.set(on));
}

/// Limits the block and slot bytes the resumes on this thread map from now on (`usize::MAX` for
/// no limit). A holder that gives part of its memory away resumes under the bytes it may keep,
/// because the card's free memory moves while the asker takes what was freed.
pub fn set_resume_block_bytes_cap(cap: usize) {
    RESUME_BLOCK_BYTES_CAP.with(|c| c.set(cap));
}

/// Free host RAM a park leaves untouched: a sixteenth of total RAM, at least 4 GiB and at most
/// 8 GiB, or `DK_HOST_RAM_HEADROOM_MIB`.
pub fn host_ram_safety_floor_bytes(total_ram: usize) -> usize {
    if let Some(mib) = std::env::var("DK_HOST_RAM_HEADROOM_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        return mib << 20;
    }
    (total_ram / 16).clamp(4 << 30, 8 << 30)
}

pub struct BlockStreamer {
    backend: Arc<CudaBackend>,
    num_blocks: usize,
    num_resident: usize,
    resident_storage: ResidentStorage,
    stream_slots: Vec<VmmAllocation>,
    /// Ascending indices of the streamed blocks when they are spread through the sequence;
    /// empty when the streamed blocks are the tail `num_resident..num_blocks`. Resident storage
    /// then holds the remaining blocks in order.
    spread_streamed: Vec<usize>,
    host_slots: Option<[PinnedHostBuffer; 2]>,
    offloaded_pinned: Option<(PinnedHostBuffer, Vec<(usize, usize)>)>,
    offloaded_blobs: Vec<Vec<u8>>, // fallback when host RAM is too tight for `offloaded_pinned`
    /// Full `0..num_blocks` 2 MiB hugepage pinned host mirror populated on first `park_to_pinned_host()`,
    /// enabling `< 0.2 ms` subsequent `cuMemUnmap` parks and zero-disk PCIe DMA `resume_from_pinned_host()`.
    parked_mirror: Option<(PinnedHostBuffer, Vec<(usize, usize)>, bool)>,
    block_source: Option<Arc<dyn BlockSource>>,
    /// Block spans of a parked streamer that holds no host copy; `block_source` restores them.
    evicted_spans: Option<Vec<(usize, usize)>>,
    dma_done: [GpuEvent; 3],
    compute_done: [GpuEvent; 3],
    graph_buckets: Vec<GraphBucket>,
    graph_tick: u64,
    residency_epoch: u64,
    skip_next_entry_govern: bool,
    /// When the previous step entered, the shortest time between steps with every block
    /// resident, and the time lost since to running partly resident without another process
    /// starting work in between.
    last_step_at: Option<std::time::Instant>,
    full_step_time: Option<std::time::Duration>,
    slow_time: std::time::Duration,
    seen_busy_starts: u64,
    last_resume_time: std::time::Duration,
    /// Steps since another process last started work, and the count of the run before that.
    steps_this_run: u32,
    steps_last_run: Option<u32>,
}

impl BlockStreamer {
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
        let num_blocks = block_caps_bytes.len();
        let gran = backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
        let aligned_caps: Vec<usize> = block_caps_bytes.iter().map(|&c| align_vmm(c)).collect();
        let total_all_aligned: usize = aligned_caps.iter().sum();

        let used_now = backend.allocated_vram_bytes();
        let budget = backend.vram_budget_bytes();
        let budget_avail = budget.saturating_sub(used_now).saturating_sub(headroom_bytes);
        let hw_avail = backend.free_hardware_vram_bytes().saturating_sub(headroom_bytes);
        let avail = budget_avail.min(hw_avail);

        let is_uma = backend.memory_telemetry().is_integrated;
        let too_tight = || {
            let largest = aligned_caps.iter().copied().max().unwrap_or(gran);
            anyhow::anyhow!(
                "VRAM budget too tight even for 2 block staging slots: avail={:.2} MiB, need={:.2} MiB",
                avail as f64 / 1048576.0,
                (2 * largest) as f64 / 1048576.0
            )
        };
        let (mut plan, mut spread) = if total_all_aligned <= avail {
            (ResidencyPlan { streamed: Vec::new(), num_slots: 0, slot_bytes: 0 }, false)
        } else {
            plan_partial_residency(&aligned_caps, avail, gran, !is_uma).ok_or_else(too_tight)?
        };
        // The streamed blocks are packed into one host buffer when host RAM permits; each block's
        // `(offset, capacity)` in it is disjoint and 256-byte aligned.
        let host_avail = available_host_ram_bytes();
        let alloc_host_copy = |plan: &ResidencyPlan| {
            let cap: usize = plan.streamed.iter().map(|&i| (block_caps_bytes[i] + 255) & !255).sum();
            if cap > 0 && host_avail >= cap + (8 << 30) {
                PinnedHostBuffer::alloc_huge_unpinned(cap).ok()
            } else {
                None
            }
        };
        let mut huge_opt = alloc_host_copy(&plan);
        if spread && huge_opt.is_none() {
            // Spread blocks are copied straight from that buffer; without it the tail streams.
            plan = plan_tail_streaming(&aligned_caps, avail, gran).ok_or_else(too_tight)?;
            spread = false;
            huge_opt = alloc_host_copy(&plan);
        }
        let (num_slots, slot_aligned) = (plan.num_slots, plan.slot_bytes);
        let resident_blocks: Vec<usize> =
            (0..num_blocks).filter(|i| plan.streamed.binary_search(i).is_err()).collect();
        let num_resident = resident_blocks.len();
        let resident_caps: Vec<usize> = resident_blocks.iter().map(|&i| aligned_caps[i]).collect();

        let mut stream_slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            stream_slots.push(VmmAllocation::alloc(backend, slot_aligned)?);
        }

        let max_raw_cap = block_caps_bytes.iter().copied().max().unwrap_or(4096).max(4096);
        let dma_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];
        let compute_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];
        let mut ping_pong = [
            PinnedHostBuffer::alloc(max_raw_cap)?,
            PinnedHostBuffer::alloc(max_raw_cap)?,
        ];

        let dma_stream = backend.dma_stream();
        // Filled in upload order, which is not block order when the streamed blocks are spread.
        let mut specs: Vec<Option<Spec>> = (0..num_blocks).map(|_| None).collect();
        // Resident blocks share as few VMM allocations as the backend allows (one on CUDA: 1
        // cuMemCreate/cuMemMap/cuMemUnmap instead of 56).
        let (arenas, locs) = alloc_var_arena(backend, &resident_caps)?;

        for (r, &idx) in resident_blocks.iter().enumerate() {
            let p = r % 2;
            if r >= 2 {
                dma_done[p].synchronize()?;
            }
            let cap_i = block_caps_bytes[idx];
            let (sp, written_len) = {
                let mut sw = SliceBlobWriter::new(&mut ping_pong[p].as_mut_slice()[..cap_i]);
                let sp = pack_into_pinned(idx, &mut sw)?;
                (sp, sw.len())
            };
            let (c, off) = locs[r];
            arenas[c].copy_from_host_async(off, &ping_pong[p].as_slice()[..written_len], dma_stream)?;
            dma_done[p].record(dma_stream)?;
            specs[idx] = Some(sp);
        }
        let in_block_order = |specs: Vec<Option<Spec>>| -> Vec<Spec> {
            specs.into_iter().map(|sp| sp.expect("every block is packed once")).collect()
        };

        let mut offloaded_pinned = None;
        let mut offloaded_blobs = Vec::new();
        let mut need_host_slots = false;

        if num_resident < num_blocks {
            // All Rayon worker threads fault 2 MiB HugePages and pack weights concurrently
            // while `dma_stream` finishes transferring the last resident blocks.
            let mut slice_layout = Vec::with_capacity(plan.streamed.len());
            let mut total_offload_cap = 0usize;
            for &i in &plan.streamed {
                let cap_i = (block_caps_bytes[i] + 255) & !255;
                slice_layout.push((total_offload_cap, cap_i));
                total_offload_cap += cap_i;
            }

            if let Some(mut pbuf) = huge_opt {
                let base_addr = pbuf.as_mut_ptr() as usize;
                let packed_tail: Vec<(Spec, usize, usize)> = slice_layout
                    .into_par_iter()
                    .enumerate()
                    .map(|(rel_i, (off_i, cap_i))| {
                        let idx = plan.streamed[rel_i];
                        let dst = unsafe { std::slice::from_raw_parts_mut((base_addr + off_i) as *mut u8, cap_i) };
                        let mut sw = SliceBlobWriter::new(dst);
                        let sp = pack_into_pinned(idx, &mut sw)?;
                        Ok((sp, off_i, sw.len()))
                    })
                    .collect::<Result<Vec<_>>>()?;

                let registered = if is_uma { false } else { pbuf.try_register_cuda() };
                backend.sync_dma()?;
                let mut spans = Vec::with_capacity(packed_tail.len());
                for (&idx, (sp, off_i, wlen)) in plan.streamed.iter().zip(packed_tail) {
                    specs[idx] = Some(sp);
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
                let mut streamer = Self {
                        backend: Arc::clone(backend),
                        num_blocks,
                        num_resident,
                        resident_storage: ResidentStorage::VarArena { arenas, locs },
                        stream_slots,
                        spread_streamed: if spread { plan.streamed } else { Vec::new() },
                        host_slots,
                        offloaded_pinned,
                        offloaded_blobs,
                        parked_mirror: None,
            block_source: None,
            evicted_spans: None,
                        dma_done,
                        compute_done,
                        graph_buckets: Vec::new(),
                        graph_tick: 0,
                        residency_epoch: 0,
                        skip_next_entry_govern: false,
                        last_step_at: None,
                        full_step_time: None,
                        slow_time: std::time::Duration::ZERO,
                        seen_busy_starts: 0,
                        last_resume_time: std::time::Duration::ZERO,
                        steps_this_run: 0,
                        steps_last_run: None,
                };
                if spread && !registered {
                    // Spread blocks cannot stream from a host buffer the device cannot read
                    // directly, so the blocks are laid out again with the tail streaming.
                    streamer.park_to_pinned_host()?;
                    streamer.resume_from_pinned_host(headroom_bytes)?;
                }
                return Ok((in_block_order(specs), streamer));
            } else {
                need_host_slots = true;
                let tail: Vec<(Spec, Vec<u8>)> = (num_resident..num_blocks)
                    .into_par_iter()
                    .map(&pack_offloaded_vec)
                    .collect::<Result<Vec<_>>>()?;
                offloaded_blobs.reserve(tail.len());
                for (idx, (sp, bl)) in (num_resident..num_blocks).zip(tail) {
                    specs[idx] = Some(sp);
                    offloaded_blobs.push(bl);
                }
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
            in_block_order(specs),
            Self {
                backend: Arc::clone(backend),
                num_blocks,
                num_resident,
                resident_storage: ResidentStorage::VarArena { arenas, locs },
                stream_slots,
                spread_streamed: Vec::new(),
                host_slots,
                offloaded_pinned,
                offloaded_blobs,
                parked_mirror: None,
            block_source: None,
            evicted_spans: None,
                dma_done,
                compute_done,
                graph_buckets: Vec::new(),
                graph_tick: 0,
                residency_epoch: 0,
                skip_next_entry_govern: false,
                last_step_at: None,
                full_step_time: None,
                slow_time: std::time::Duration::ZERO,
                seen_busy_starts: 0,
                last_resume_time: std::time::Duration::ZERO,
                steps_this_run: 0,
                steps_last_run: None,
            },
        ))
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

        let dma_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];
        let compute_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];

        if tail_blobs.is_empty() {
            return Ok(Self {
                backend: Arc::clone(backend),
                num_blocks,
                num_resident: num_blocks,
                resident_storage: ResidentStorage::VarArena { arenas, locs },
                stream_slots: Vec::new(),
                spread_streamed: Vec::new(),
                host_slots: None,
                offloaded_pinned: None,
                offloaded_blobs: Vec::new(),
                parked_mirror: None,
            block_source: None,
            evicted_spans: None,
                dma_done,
                compute_done,
                graph_buckets: Vec::new(),
                graph_tick: 0,
                residency_epoch: 0,
                skip_next_entry_govern: false,
                last_step_at: None,
                full_step_time: None,
                slow_time: std::time::Duration::ZERO,
                seen_busy_starts: 0,
                last_resume_time: std::time::Duration::ZERO,
                steps_this_run: 0,
                steps_last_run: None,
            });
        }

        let stream_slots = vec![
            VmmAllocation::alloc(backend, max_block_aligned)?,
            VmmAllocation::alloc(backend, max_block_aligned)?,
        ];
        let mut ping_pong = [
            PinnedHostBuffer::alloc(max_block_raw_len)?,
            PinnedHostBuffer::alloc(max_block_raw_len)?,
        ];

        let used_now = backend.allocated_vram_bytes();
        let budget = backend.vram_budget_bytes();
        let mut rem = budget.saturating_sub(used_now).saturating_sub(headroom_bytes);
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
            spread_streamed: Vec::new(),
            host_slots: final_host_slots,
            offloaded_pinned: None,
            offloaded_blobs: tail_blobs,
            parked_mirror: None,
            block_source: None,
            evicted_spans: None,
            dma_done,
            compute_done,
            graph_buckets: Vec::new(),
            graph_tick: 0,
            residency_epoch: 0,
            skip_next_entry_govern: false,
            last_step_at: None,
            full_step_time: None,
            slow_time: std::time::Duration::ZERO,
            seen_busy_starts: 0,
            last_resume_time: std::time::Duration::ZERO,
            steps_this_run: 0,
            steps_last_run: None,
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

        let dma_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];
        let compute_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];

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
                spread_streamed: Vec::new(),
                host_slots: None,
                offloaded_pinned: None,
                offloaded_blobs: Vec::new(),
                parked_mirror: None,
            block_source: None,
            evicted_spans: None,
                dma_done,
                compute_done,
                graph_buckets: Vec::new(),
                graph_tick: 0,
                residency_epoch: 0,
                skip_next_entry_govern: false,
                last_step_at: None,
                full_step_time: None,
                slow_time: std::time::Duration::ZERO,
                seen_busy_starts: 0,
                last_resume_time: std::time::Duration::ZERO,
                steps_this_run: 0,
                steps_last_run: None,
            });
        }

        let stream_slots = vec![
            VmmAllocation::alloc(backend, max_block_aligned)?,
            VmmAllocation::alloc(backend, max_block_aligned)?,
        ];
        let mut ping_pong = [
            PinnedHostBuffer::alloc(max_block_raw_len)?,
            PinnedHostBuffer::alloc(max_block_raw_len)?,
        ];

        let used_now = backend.allocated_vram_bytes();
        let budget = backend.vram_budget_bytes();
        let mut rem = budget.saturating_sub(used_now).saturating_sub(headroom_bytes);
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
            spread_streamed: Vec::new(),
            host_slots: final_host_slots,
            offloaded_pinned: None,
            offloaded_blobs: tail_blobs,
            parked_mirror: None,
            block_source: None,
            evicted_spans: None,
            dma_done,
            compute_done,
            graph_buckets: Vec::new(),
            graph_tick: 0,
            residency_epoch: 0,
            skip_next_entry_govern: false,
            last_step_at: None,
            full_step_time: None,
            slow_time: std::time::Duration::ZERO,
            seen_busy_starts: 0,
            last_resume_time: std::time::Duration::ZERO,
            steps_this_run: 0,
            steps_last_run: None,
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
        let max_block_aligned = host_blobs.iter().map(|b| align_vmm(b.len())).max().unwrap_or(gran);
        let total_all_aligned: usize = host_blobs.iter().map(|b| align_vmm(b.len())).sum();

        let used_now = backend.allocated_vram_bytes();
        let budget = backend.vram_budget_bytes();
        let budget_avail = budget.saturating_sub(used_now).saturating_sub(headroom_bytes);
        let hw_avail = backend.free_hardware_vram_bytes().saturating_sub(headroom_bytes);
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

        let dma_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];
        let compute_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];

        let mut ping_pong = [
            PinnedHostBuffer::alloc(max_raw_len)?,
            PinnedHostBuffer::alloc(max_raw_len)?,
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
            spread_streamed: Vec::new(),
            host_slots,
            offloaded_pinned: None,
            offloaded_blobs: host_blobs,
            parked_mirror: None,
            block_source: None,
            evicted_spans: None,
            dma_done,
            compute_done,
            graph_buckets: Vec::new(),
            graph_tick: 0,
            residency_epoch: 0,
            skip_next_entry_govern: false,
            last_step_at: None,
            full_step_time: None,
            slow_time: std::time::Duration::ZERO,
            seen_busy_starts: 0,
            last_resume_time: std::time::Duration::ZERO,
            steps_this_run: 0,
            steps_last_run: None,
        })
    }

    pub fn num_resident(&self) -> usize {
        self.num_resident
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    #[inline]
    pub fn is_parked(&self) -> bool {
        self.evicted_spans.is_some() || self.parked_mirror.as_ref().map(|m| m.2).unwrap_or(false)
    }

    /// Declares that every block is an unmodified packing that `source` can produce again.
    pub fn set_block_source(&mut self, source: Arc<dyn BlockSource>) {
        self.block_source = Some(source);
    }

    /// True while this streamer is parked with no copy of its blocks in host RAM.
    pub fn is_evicted_to_disk(&self) -> bool {
        self.evicted_spans.is_some()
    }

    /// Host RAM held by the parked mirror.
    pub fn host_mirror_bytes(&self) -> usize {
        self.parked_mirror.as_ref().map(|m| m.0.as_slice().len()).unwrap_or(0)
    }

    /// Drops the host copy of a parked streamer that can pack its blocks again from the
    /// checkpoint, and returns the host bytes released (0 when not parked or without a source).
    pub fn evict_host_mirror(&mut self) -> usize {
        if self.block_source.is_none() || !self.parked_mirror.as_ref().map(|m| m.2).unwrap_or(false) {
            return 0;
        }
        let Some((pbuf, spans, _)) = self.parked_mirror.take() else {
            return 0;
        };
        let freed = pbuf.as_slice().len();
        self.evicted_spans = Some(spans);
        freed
    }

    /// Whether a first park should skip building the host mirror: `DK_PARK_HOST_MIRROR=never`
    /// always skips and `always` never does. Otherwise the mirror is skipped for a park that
    /// answers a memory request and when it would push free host RAM under the safety floor.
    fn park_skips_host_mirror(&self, mirror_bytes: usize) -> bool {
        if self.block_source.is_none() {
            return false;
        }
        match std::env::var("DK_PARK_HOST_MIRROR").as_deref() {
            Ok("never") => true,
            Ok("always") => false,
            _ if PARK_FOR_RECLAIM.with(|c| c.get()) => true,
            _ => {
                let ram = dinkster_hal::query_host_ram_info();
                ram.avail_bytes < mirror_bytes.saturating_add(host_ram_safety_floor_bytes(ram.total_bytes))
            }
        }
    }

    /// Packs every block again from the checkpoint into a fresh host mirror.
    fn rebuild_mirror_from_source(&self, spans: &[(usize, usize)]) -> Result<PinnedHostBuffer> {
        let Some(source) = self.block_source.as_ref() else {
            bail!("parked streamer has neither a host mirror nor a block source");
        };
        source.verify_unchanged()?;
        let total: usize = spans.last().map(|&(off, len)| off + ((len + 255) & !255)).unwrap_or(0);
        let mut pbuf = PinnedHostBuffer::alloc_huge_unpinned(total.max(4096))?;
        let base_addr = pbuf.as_mut_ptr() as usize;
        source.with_packer(&mut |pack| {
            spans.par_iter().enumerate().try_for_each(|(i, &(off, len))| {
                // SAFETY: spans are disjoint ranges inside `pbuf`.
                let dst = unsafe { std::slice::from_raw_parts_mut((base_addr + off) as *mut u8, len) };
                pack(i, &mut SliceBlobWriter::new(dst))
            })
        })?;
        if !self.backend.memory_telemetry().is_integrated {
            let _ = pbuf.try_register_cuda();
        }
        Ok(pbuf)
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        let res_bytes = match &self.resident_storage {
            ResidentStorage::Arena { arena, extra, .. } => {
                arena.as_ref().map(|a| a.mapped_bytes()).unwrap_or(0)
                    + extra.iter().map(|v| v.mapped_bytes()).sum::<usize>()
            }
            ResidentStorage::VarArena { arenas, .. } => arenas.iter().map(|a| a.mapped_bytes()).sum(),
            ResidentStorage::Blocks(v) => v.iter().map(|b| b.mapped_bytes()).sum(),
        };
        let slot_bytes: usize = self.stream_slots.iter().map(|s| s.mapped_bytes()).sum();
        res_bytes + slot_bytes
    }

    /// The registered host buffer the streamed blocks are copied from, with each streamed
    /// block's `(offset, length)` in execution order.
    #[inline]
    fn pinned_tail(&self) -> Option<(&PinnedHostBuffer, Vec<(usize, usize)>)> {
        if let Some((pbuf, spans)) = &self.offloaded_pinned {
            if pbuf.is_registered() {
                return Some((pbuf, spans.clone()));
            }
            None
        } else if let Some((pbuf, all_spans, is_parked)) = &self.parked_mirror {
            if *is_parked || !pbuf.is_registered() {
                None
            } else if !self.spread_streamed.is_empty() {
                Some((pbuf, self.spread_streamed.iter().map(|&i| all_spans[i]).collect()))
            } else if self.num_resident < all_spans.len() {
                Some((pbuf, all_spans[self.num_resident..].to_vec()))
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

    /// The block held at each position of the resident storage.
    fn resident_block_indices(&self) -> Vec<usize> {
        if self.spread_streamed.is_empty() {
            (0..self.num_resident).collect()
        } else {
            (0..self.num_blocks).filter(|i| self.spread_streamed.binary_search(i).is_err()).collect()
        }
    }

    /// The streamed blocks in the order their host copies are stored.
    fn streamed_block_indices(&self) -> Vec<usize> {
        if self.spread_streamed.is_empty() {
            (self.num_resident..self.num_blocks).collect()
        } else {
            self.spread_streamed.clone()
        }
    }

    pub fn block_caps_bytes(&self) -> Vec<usize> {
        if let Some((_, all_spans, _)) = &self.parked_mirror {
            return all_spans.iter().map(|&(_, l)| l).collect();
        }
        if let Some(all_spans) = &self.evicted_spans {
            return all_spans.iter().map(|&(_, l)| l).collect();
        }
        let mut lens = vec![0usize; self.num_blocks];
        // A block in a chunk ends where the next block in that chunk starts; blocks mapped
        // later sit in later chunks, so storage order is not address order.
        let var_arena_lens: Vec<usize> = match &self.resident_storage {
            ResidentStorage::VarArena { arenas, locs } => {
                let mut by_addr: Vec<usize> = (0..locs.len()).collect();
                by_addr.sort_unstable_by_key(|&i| locs[i]);
                let mut out = vec![0usize; locs.len()];
                for (k, &i) in by_addr.iter().enumerate() {
                    let (c, off) = locs[i];
                    let end = match by_addr.get(k + 1).map(|&n| locs[n]) {
                        Some((next_c, next_off)) if next_c == c => next_off,
                        _ => arenas[c].len_bytes(),
                    };
                    out[i] = end.saturating_sub(off);
                }
                out
            }
            _ => Vec::new(),
        };
        for (i, block) in self.resident_block_indices().into_iter().enumerate() {
            let l = match &self.resident_storage {
                ResidentStorage::Blocks(v) => v[i].len_bytes(),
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
                ResidentStorage::VarArena { .. } => var_arena_lens[i],
            };
            lens[block] = l;
        }
        for (s_idx, block) in self.streamed_block_indices().into_iter().enumerate() {
            let l = if let Some((_, spans)) = &self.offloaded_pinned {
                spans[s_idx].1
            } else {
                self.offloaded_blobs[s_idx].len()
            };
            lens[block] = l;
        }
        lens
    }

    /// Parks 100% of GPU VMM blocks & staging slots (`cuMemUnmap` + `cuMemRelease` -> `0` bytes fragmentation)
    /// into a persistent 2 MiB `MADV_HUGEPAGE` + `cudaHostRegister` host mirror.
    /// Subsequent calls after the first park require `0` D2H PCIe copies (`< 0.2 ms` pure VMM unmap).
    pub fn park_to_pinned_host(&mut self) -> Result<usize> {
        if self.is_parked() {
            return Ok(0);
        }
        let freed_bytes = self.mapped_vmm_bytes();
        self.backend.sync_all()?;
        self.invalidate_graphs();
        self.residency_epoch = self.residency_epoch.wrapping_add(1);
        self.skip_next_entry_govern = false;

        if let Some((_, _, is_p)) = &mut self.parked_mirror {
            self.resident_storage = ResidentStorage::Blocks(Vec::new());
            self.num_resident = 0;
            self.spread_streamed.clear();
            self.stream_slots.clear();
            self.host_slots = None;
            self.offloaded_pinned = None;
            self.offloaded_blobs.clear();
            *is_p = true;
            return Ok(freed_bytes);
        }

        let lens = self.block_caps_bytes();

        let mut all_spans = Vec::with_capacity(self.num_blocks);
        let mut total_cap = 0usize;
        for &l in &lens {
            all_spans.push((total_cap, l));
            total_cap += (l + 255) & !255;
        }

        if self.park_skips_host_mirror(total_cap) {
            // Nothing is queued on the DMA stream here, so the device blocks can go at once.
            self.resident_storage = ResidentStorage::Blocks(Vec::new());
            self.num_resident = 0;
            self.spread_streamed.clear();
            self.stream_slots.clear();
            self.host_slots = None;
            self.offloaded_pinned = None;
            self.offloaded_blobs.clear();
            self.evicted_spans = Some(all_spans);
            return Ok(freed_bytes);
        }

        let mut pbuf = PinnedHostBuffer::alloc_huge_unpinned(total_cap.max(4096))?;
        let base_addr = pbuf.as_mut_ptr() as usize;

        // Fault 2 MiB hugepages in parallel across all CPU cores (and copy any host tail blocks at the same time).
        let num_res = self.num_resident;
        let resident = self.resident_block_indices();
        let streamed = self.streamed_block_indices();
        let res_byte_end = if num_res < all_spans.len() && self.spread_streamed.is_empty() {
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
                (0..streamed.len()).into_par_iter().for_each(|s_idx| {
                    let (dst_off, len) = all_spans[streamed[s_idx]];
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
                (0..streamed.len()).into_par_iter().for_each(|s_idx| {
                    let (dst_off, len) = all_spans[streamed[s_idx]];
                    let src = &blobs[s_idx];
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), (base_addr + dst_off) as *mut u8, len);
                    }
                });
            }
        }
        // Release old offloaded tail buffers BEFORE registering `pbuf` so `g_pinned_host_bytes`
        // never temporarily double-counts both mirrors against the 35% WDDM/WSL2 pinned quota.
        self.offloaded_pinned = None;
        self.offloaded_blobs.clear();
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
            ResidentStorage::Blocks(v) => {
                for (i, blk) in v.iter_mut().take(num_res).enumerate() {
                    let (dst_off, len) = all_spans[resident[i]];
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
                        let (dst_off, len) = all_spans[resident[i]];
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
                    let (dst_off, len) = all_spans[resident[i]];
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
                    let (dst_off, len) = all_spans[resident[i]];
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
        self.spread_streamed.clear();
        self.stream_slots.clear();
        self.host_slots = None;
        self.offloaded_pinned = None;
        self.offloaded_blobs.clear();
        self.parked_mirror = Some((pbuf, all_spans, true));
        Ok(freed_bytes)
    }

    /// Resumes a `park_to_pinned_host` streamer back onto GPU VMM at full PCIe DMA bandwidth (`0` disk I/O),
    /// dynamically adapting `num_resident` and 2/3-slot lookahead to current available VRAM!
    pub fn resume_from_pinned_host(&mut self, headroom_bytes: usize) -> Result<usize> {
        let resume_started = std::time::Instant::now();
        let rebuilt_from_source = self.evicted_spans.is_some();
        if let Some(spans) = self.evicted_spans.take() {
            match self.rebuild_mirror_from_source(&spans) {
                Ok(pbuf) => self.parked_mirror = Some((pbuf, spans, true)),
                Err(e) => {
                    self.evicted_spans = Some(spans);
                    return Err(e);
                }
            }
        }
        let last_run_repaid_a_swap = self.last_run_repaid_a_swap();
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
        let budget_avail = budget.saturating_sub(used_now).saturating_sub(headroom_bytes);
        let mut hw_avail = self.backend.free_hardware_vram_bytes().saturating_sub(headroom_bytes);
        if RESUME_ASKS_FOR_MEMORY.with(|c| c.get()) {
            // An engine whose last run of steps was long enough to repay a swap takes the whole
            // card from idle holders, and so does one that has not run yet. One that ran only
            // briefly before giving its memory away is taking turns with another holder: it asks
            // for no more than it needs to run at all, and asks for the rest once its slow
            // steps have cost more than a swap.
            let wanted = if last_run_repaid_a_swap {
                total_all_aligned
            } else {
                2 * aligned_caps.iter().copied().max().unwrap_or(gran) + (256 << 20)
            }
            .min(budget_avail);
            if hw_avail < wanted {
                self.backend.ask_for_device_memory(wanted - hw_avail);
                hw_avail = self.backend.free_hardware_vram_bytes().saturating_sub(headroom_bytes);
            }
        }
        let avail = budget_avail.min(hw_avail).min(RESUME_BLOCK_BYTES_CAP.with(|c| c.get()));

        let is_uma = self.backend.memory_telemetry().is_integrated;
        let (plan, spread) = if total_all_aligned <= avail {
            (ResidencyPlan { streamed: Vec::new(), num_slots: 0, slot_bytes: 0 }, false)
        } else {
            let can_spread = !is_uma && pbuf.is_registered();
            match plan_partial_residency(&aligned_caps, avail, gran, can_spread) {
                Some(p) => p,
                None => {
                    let largest = aligned_caps.iter().copied().max().unwrap_or(gran);
                    bail!(
                        "resume_from_pinned_host: VRAM budget too tight for 2 staging slots (avail={:.2} MiB, need={:.2} MiB)",
                        avail as f64 / 1048576.0,
                        (2 * largest) as f64 / 1048576.0
                    );
                }
            }
        };
        let (num_slots, slot_aligned) = (plan.num_slots, plan.slot_bytes);
        let new_res = self.num_blocks - plan.streamed.len();
        // Resident blocks in order; `0..new_res` unless the streamed blocks are spread.
        let resident_blocks: Vec<usize> = if spread {
            (0..self.num_blocks).filter(|i| plan.streamed.binary_search(i).is_err()).collect()
        } else {
            (0..new_res).collect()
        };
        let resident_caps: Vec<usize> = resident_blocks.iter().map(|&i| aligned_caps[i]).collect();

        let mut stream_slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            stream_slots.push(VmmAllocation::alloc(&self.backend, slot_aligned)?);
        }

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
            let (arenas, locs) = alloc_var_arena(&self.backend, &resident_caps)?;
            if !arenas.is_empty() {
                for (r, &i) in resident_blocks.iter().enumerate() {
                    let (off_i, len_i) = all_spans[i];
                    let (c, off) = locs[r];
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
        self.spread_streamed = if spread { plan.streamed } else { Vec::new() };
        self.host_slots = if need_host_slots {
            Some([
                PinnedHostBuffer::alloc(max_tail_raw)?,
                PinnedHostBuffer::alloc(max_tail_raw)?,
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
                let mut tail_pbuf = PinnedHostBuffer::alloc_huge_unpinned(tail_cap.max(4096))?;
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
        // A mirror packed from the checkpoint only to resume is not kept once every block is on
        // the device again: the checkpoint remains the host-side copy.
        if rebuilt_from_source && self.num_resident == self.num_blocks {
            self.parked_mirror = None;
        }
        self.last_resume_time = resume_started.elapsed();
        self.slow_time = std::time::Duration::ZERO;
        Ok(self.mapped_vmm_bytes())
    }

    /// When all `num_blocks` reside in VMM (`num_resident == num_blocks`), returns their fixed VMM
    /// device pointers so whole-model execution (e.g. 36-layer autoregressive LLM decode) can be
    /// captured into ONE single `CudaGraph`.
    pub fn all_resident_ptrs(&self) -> Option<Vec<*const c_void>> {
        if self.num_resident == self.num_blocks {
            Some((0..self.num_blocks).map(|i| self.resident_storage.block_ptr(i)).collect())
        } else {
            None
        }
    }

    /// Returns block `block_idx`'s fixed VMM device pointer if it is resident.
    #[inline]
    pub fn resident_block_ptr(&self, block_idx: usize) -> Option<*const c_void> {
        if !self.spread_streamed.is_empty() {
            // Resident storage holds the blocks that do not stream, in order.
            return match self.spread_streamed.binary_search(&block_idx) {
                Ok(_) => None,
                Err(before) if block_idx < self.num_blocks => {
                    Some(self.resident_storage.block_ptr(block_idx - before))
                }
                Err(_) => None,
            };
        }
        if block_idx < self.num_resident {
            Some(self.resident_storage.block_ptr(block_idx))
        } else {
            None
        }
    }

    /// Returns any mapped GPU block/slot pointer (`>= max_block_aligned` bytes) for prewarming kernels.
    pub fn any_block_or_slot_ptr(&self) -> Option<*const c_void> {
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
        let demoted = self.govern_wddm_spillover(headroom_bytes)?;
        self.skip_next_entry_govern = true;
        Ok(demoted)
    }

    pub fn govern_wddm_spillover(&mut self, headroom_bytes: usize) -> Result<usize> {
        let deficit = self.backend.vram_pressure_deficit(headroom_bytes);
        if deficit > 0 {
            if self.num_resident == 0 {
                return Ok(0);
            }
            let prev_res = self.num_resident;
            self.park_to_pinned_host()?;
            self.resume_from_pinned_host(headroom_bytes)?;
            return Ok(prev_res.abs_diff(self.num_resident));
        }

        self.ask_for_memory_once_slow_steps_cost_more();
        let mapped = self.map_blocks_into_memory_the_last_step_left_free()?;
        if mapped > 0 {
            return Ok(mapped);
        }

        // Elastic scale-back-up: if an earlier VRAM pressure spike demoted `num_resident < num_blocks`
        // (leaving a complete zero-disk-I/O `parked_mirror` in host RAM) and physical VRAM has since
        // recovered with at least 512 MiB of hysteresis headroom, re-promote residency automatically.
        if self.num_resident < self.num_blocks {
            if let Some((_, ref all_spans, is_parked)) = self.parked_mirror {
                if !is_parked && all_spans.len() == self.num_blocks {
                    let gran = self.backend.vmm_granularity();
                    let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
                    let aligned_caps: Vec<usize> = all_spans.iter().map(|&(_, l)| align_vmm(l)).collect();
                    let total_all_aligned: usize = aligned_caps.iter().sum();

                    let cur_mapped = self.mapped_vmm_bytes();
                    let promote_headroom = headroom_bytes.saturating_add(512 << 20);
                    let other_used = self.backend.allocated_vram_bytes().saturating_sub(cur_mapped);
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
                        // The same plan `resume_from_pinned_host` would pick.
                        let can_spread = !self.backend.memory_telemetry().is_integrated
                            && self.parked_mirror.as_ref().is_some_and(|m| m.0.is_registered());
                        plan_partial_residency(&aligned_caps, avail, gran, can_spread).is_some_and(|(plan, _)| {
                            self.num_blocks - plan.streamed.len() >= self.num_resident.saturating_add(6)
                        })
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

    /// Maps more of the streamed blocks of a streamer that has not been parked since it
    /// loaded, from the host buffer they stream from, into device memory that stayed free
    /// through the last step. The load left a fixed headroom for working memory before any
    /// step had shown how much the model uses; what a finished step left unused, beyond
    /// `STEP_SLACK_BYTES`, holds blocks instead. Returns the number of blocks mapped.
    fn map_blocks_into_memory_the_last_step_left_free(&mut self) -> Result<usize> {
        if self.num_resident == self.num_blocks || self.parked_mirror.is_some() || self.steps_this_run < 2 {
            return Ok(0);
        }
        let Some((pbuf, spans)) = &self.offloaded_pinned else { return Ok(0) };
        if !pbuf.is_registered() || !matches!(self.resident_storage, ResidentStorage::VarArena { .. }) {
            return Ok(0);
        }
        let gran = self.backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
        let budget_free = self.backend.vram_budget_bytes().saturating_sub(self.backend.allocated_vram_bytes());
        let spare = self.backend.free_hardware_vram_bytes().min(budget_free).saturating_sub(STEP_SLACK_BYTES);
        let streamed = self.streamed_block_indices();
        let m = streamed.len();
        // Copying is what a streamed step waits on, so the most bytes that fit are mapped:
        // largest blocks first. Among blocks of one size the picks start in the middle and halve
        // the sequence again and again (bit-reversed order), which leaves the blocks that still stream apart from
        // each other. One block keeps streaming; mapping the last one would leave the staging
        // slots without a use.
        let bits = usize::BITS - m.leading_zeros();
        let halving_rank = |s: usize| ((s + m / 2) % m).reverse_bits() >> (usize::BITS - bits);
        let mut by_size: Vec<usize> = (0..m).collect();
        by_size.sort_by_key(|&s| (std::cmp::Reverse(spans[s].1), halving_rank(s)));
        let mut left = spare;
        let mut mapped: Vec<usize> = Vec::new();
        for s in by_size {
            let bytes = align_vmm(spans[s].1);
            if bytes <= left && mapped.len() + 1 < m {
                left -= bytes;
                mapped.push(s);
            }
        }
        if mapped.is_empty() {
            return Ok(0);
        }
        mapped.sort_unstable();
        let caps: Vec<usize> = mapped.iter().map(|&s| align_vmm(spans[s].1)).collect();
        let (new_arenas, new_locs) = alloc_var_arena(&self.backend, &caps)?;
        let dma_stream = self.backend.dma_stream();
        for (k, &s) in mapped.iter().enumerate() {
            let (off, len) = spans[s];
            let (c, dst_off) = new_locs[k];
            pbuf.copy_to_vmm(off, len, &new_arenas[c], dst_off, dma_stream)?;
        }
        self.backend.sync_dma()?;

        let mapped_blocks: Vec<usize> = mapped.iter().map(|&s| streamed[s]).collect();
        let was_resident = self.resident_block_indices();
        let kept_spans: Vec<(usize, usize)> =
            (0..m).filter(|s| mapped.binary_search(s).is_err()).map(|s| spans[s]).collect();
        let ResidentStorage::VarArena { arenas, locs } = &mut self.resident_storage else { unreachable!() };
        let first_new = arenas.len();
        let mut placed: Vec<(usize, (usize, usize))> = was_resident.into_iter().zip(locs.drain(..)).collect();
        placed.extend(mapped_blocks.iter().zip(&new_locs).map(|(&b, &(c, off))| (b, (first_new + c, off))));
        placed.sort_unstable_by_key(|&(b, _)| b);
        *locs = placed.into_iter().map(|(_, loc)| loc).collect();
        arenas.extend(new_arenas);
        // Whatever the layout was, the blocks that still stream now sit between resident ones.
        self.spread_streamed = streamed.into_iter().filter(|b| mapped_blocks.binary_search(b).is_err()).collect();
        self.num_resident += mapped_blocks.len();
        if let Some((_, spans)) = &mut self.offloaded_pinned {
            *spans = kept_spans;
        }
        self.invalidate_graphs();
        self.residency_epoch = self.residency_epoch.wrapping_add(1);
        Ok(mapped_blocks.len())
    }

    /// Called once per step. A streamer that keeps running partly resident, with no other
    /// process starting work in between, loses time on every step to copying blocks. Once that
    /// lost time passes what giving memory up and mapping every block again costs (twice the
    /// last resume, or 2 s), it asks idle holders for the memory it lacks; the promotion that
    /// follows maps the blocks (it wants 512 MiB beyond the blocks, so the request adds 768 MiB).
    /// Holders that take turns step by step therefore keep what they
    /// have, and one that runs many steps in a row takes the card.
    fn ask_for_memory_once_slow_steps_cost_more(&mut self) {
        use std::time::Duration;
        let now = std::time::Instant::now();
        let since_last = self.last_step_at.replace(now).map(|prev| now - prev);
        let busy_starts = dinkster_hal::ledger::busy_starts();
        let undisturbed = busy_starts == self.seen_busy_starts;
        self.seen_busy_starts = busy_starts;
        if !undisturbed && self.steps_this_run > 0 {
            self.steps_last_run = Some(std::mem::take(&mut self.steps_this_run));
        }
        self.steps_this_run += 1;
        let Some(since_last) = since_last else { return };
        if self.num_resident == self.num_blocks {
            self.full_step_time = Some(self.full_step_time.map_or(since_last, |t| t.min(since_last)));
            self.slow_time = Duration::ZERO;
            return;
        }
        // Only a streamer with a complete host copy can map more blocks without a reload.
        let Some((_, all_spans, false)) = &self.parked_mirror else { return };
        if all_spans.len() != self.num_blocks {
            return;
        }
        let total: usize = all_spans.iter().map(|&(_, len)| len).sum();
        let missing = total.saturating_sub(self.mapped_vmm_bytes());
        if !undisturbed {
            // A new run of steps. After a run long enough to repay a swap, expect another.
            self.slow_time = Duration::ZERO;
            if self.steps_last_run.is_some() && self.last_run_repaid_a_swap() {
                self.backend.ask_for_device_memory(missing + (768 << 20));
            }
            return;
        }
        let lost = match self.full_step_time {
            Some(full) => since_last.saturating_sub(full),
            None => since_last.mul_f64(missing as f64 / total.max(1) as f64),
        };
        self.slow_time += lost.min(Duration::from_secs(2));
        if self.slow_time < self.swap_cost() {
            return;
        }
        self.slow_time = Duration::ZERO;
        self.backend.ask_for_device_memory(missing + (768 << 20));
    }

    /// What it costs for one holder to give its memory up and another to map every block: twice
    /// the last resume, or 2 s before any resume was timed.
    fn swap_cost(&self) -> std::time::Duration {
        if self.last_resume_time.is_zero() {
            std::time::Duration::from_secs(2)
        } else {
            2 * self.last_resume_time
        }
    }

    /// Whether this streamer's latest run of steps was long enough that mapping every block
    /// first would have paid for itself. True before it has run at all.
    fn last_run_repaid_a_swap(&self) -> bool {
        let busy_since = dinkster_hal::ledger::busy_starts() != self.seen_busy_starts;
        let last_run = if busy_since && self.steps_this_run > 0 {
            Some(self.steps_this_run)
        } else {
            self.steps_last_run
        };
        let Some(steps) = last_run else { return true };
        match self.full_step_time {
            // A partly resident step takes about twice as long again as a fully resident one.
            Some(full) => 2 * steps * full >= self.swap_cost(),
            None => steps >= 4,
        }
    }

    pub fn invalidate_graphs(&mut self) {
        self.graph_buckets.clear();
        self.graph_tick = 0;
    }

    pub fn cached_graph_bucket_count(&self) -> usize {
        self.graph_buckets.len()
    }

    fn ensure_graph_bucket(&mut self, sig: u64) -> usize {
        self.graph_tick = self.graph_tick.wrapping_add(1);
        let tick = self.graph_tick;
        if let Some(pos) = self.graph_buckets.iter().position(|b| b.sig == sig) {
            self.graph_buckets[pos].last_used = tick;
            return pos;
        }
        if self.graph_buckets.len() >= MAX_GRAPH_BUCKETS {
            let lru_pos = self
                .graph_buckets
                .iter()
                .enumerate()
                .min_by_key(|(_, b)| b.last_used)
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            self.graph_buckets[lru_pos] = GraphBucket::new(sig, tick, self.num_blocks);
            return lru_pos;
        }
        let pos = self.graph_buckets.len();
        self.graph_buckets.push(GraphBucket::new(sig, tick, self.num_blocks));
        pos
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
                        graph_buckets[b_idx].graphs[block_idx] = Some(g);
                        let g_ref = graph_buckets[b_idx].graphs[block_idx].as_ref().unwrap();
                        backend.launch_graph(g_ref)?;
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

    /// Executes all `0..num_blocks` in order, overlapping `dma_stream` lookahead into `slot[0..1]`
    /// with resident block execution `0..num_resident` AND replaying multi-bucket `CudaGraph`s!
    pub fn run_all<F>(
        &mut self,
        graph_sig: Option<u64>,
        mut run_block: F,
    ) -> Result<()>
    where
        F: FnMut(usize, *const c_void, &CudaBackend) -> Result<()>,
    {
        if self.is_parked() {
            bail!("BlockStreamer is currently parked on host; call resume_from_pinned_host before run_all");
        }
        self.backend.check_cancelled()?;
        if !self.backend.is_capturing_graph() {
            if self.skip_next_entry_govern {
                self.skip_next_entry_govern = false;
            } else {
                let _ = self.govern_wddm_spillover(64 << 20)?;
            }
        }
        let (ws_ptr, ws_cap) = self.backend.workspace_ptr_and_cap();
        unsafe {
            dk_set_attention_workspace(ws_ptr, ws_cap);
        }
        prewarm_attention_kernels();
        let attn_tag = current_effective_attention_graph_tag();
        let guid_tag = crate::runtime_ext::current_guidance_graph_tag();
        let mixed_sig = graph_sig.map(|sig| {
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

        if !self.spread_streamed.is_empty() {
            return self.run_spread(&[bucket_idx], |_, bi, ptr, be| run_block(bi, ptr, be));
        }

        let dma_stream = self.backend.dma_stream();
        let compute_stream = self.backend.compute_stream();
        let num_streamed = self.num_blocks - self.num_resident;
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
        if self.num_resident > 0 {
            let mut ran_whole_prefix = false;
            if let Some(b_idx) = bucket_idx {
                if let Some((cap_n, ref chunks)) = self.graph_buckets[b_idx].resident_prefix_chunks {
                    if cap_n == self.num_resident {
                        for cg in chunks {
                            self.backend.launch_graph(cg)?;
                        }
                        ran_whole_prefix = true;
                    } else {
                        self.graph_buckets[b_idx].resident_prefix_chunks = None;
                    }
                }
                if !ran_whole_prefix && !self.graph_buckets[b_idx].resident_prefix_failed {
                    let n_chunks = self.num_resident.div_ceil(PREFIX_GRAPH_CHUNK_BLOCKS);
                    let mut captured_chunks = Vec::with_capacity(n_chunks);
                    let mut chunk_failed_at: Option<usize> = None;
                    for ci in 0..n_chunks {
                        let c0 = ci * PREFIX_GRAPH_CHUNK_BLOCKS;
                        let c1 = (c0 + PREFIX_GRAPH_CHUNK_BLOCKS).min(self.num_resident);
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
                                captured_chunks.push(g);
                                let g_ref = captured_chunks.last().unwrap();
                                self.backend.launch_graph(g_ref)?;
                            }
                            Err(_) => {
                                chunk_failed_at = Some(c0);
                                break;
                            }
                        }
                    }
                    if let Some(rem_start) = chunk_failed_at {
                        self.graph_buckets[b_idx].resident_prefix_failed = true;
                        for i in rem_start..self.num_resident {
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
                            Some((self.num_resident, captured_chunks));
                        ran_whole_prefix = true;
                    }
                }
            }
            if !ran_whole_prefix {
                for i in 0..self.num_resident {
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

        // 2. Multi-slot async DMA streamed blocks `num_resident..num_blocks`
        if k_slots > 0 && num_streamed > 0 {
            let pinned_tail_spans: Option<(*const u8, usize, Vec<(usize, usize)>)> =
                self.pinned_tail().map(|(pbuf, spans)| {
                    (pbuf.as_slice().as_ptr(), pbuf.as_slice().len(), spans)
                });
            if let Some((p_ptr, p_len, spans)) = pinned_tail_spans {
                // Zero-CPU-copy & zero-CPU-sync hardware PCIe DMA fast path!
                let p_slice = unsafe { std::slice::from_raw_parts(p_ptr, p_len) };
                for s_idx in 0..num_streamed {
                    let i = self.num_resident + s_idx;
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
                    let i = self.num_resident + s_idx;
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

    /// Runs every block in order for each window when the streamed blocks are spread through
    /// the sequence. A streamed block's copy into its slot is queued as soon as the block that
    /// used the slot before it has run, so it overlaps the resident blocks in between.
    fn run_spread<F>(&mut self, bucket_indices: &[Option<usize>], mut run_block_for_window: F) -> Result<()>
    where
        F: FnMut(usize, usize, *const c_void, &CudaBackend) -> Result<()>,
    {
        let dma_stream = self.backend.dma_stream();
        let compute_stream = self.backend.compute_stream();
        let k_slots = self.stream_slots.len();
        let num_streamed = self.spread_streamed.len();
        let Some((p_ptr, p_len, spans)) = self
            .pinned_tail()
            .map(|(pbuf, spans)| (pbuf.as_slice().as_ptr(), pbuf.as_slice().len(), spans))
        else {
            bail!("BlockStreamer: spread streamed blocks have no registered host copy");
        };
        // SAFETY: the host mirror outlives this call; `&mut self` keeps it from being replaced.
        let p_slice = unsafe { std::slice::from_raw_parts(p_ptr, p_len) };
        for s_idx in 0..num_streamed.min(k_slots) {
            let (off, len) = spans[s_idx];
            self.stream_slots[s_idx].copy_from_host_async(0, &p_slice[off..off + len], dma_stream)?;
            self.dma_done[s_idx].record(dma_stream)?;
        }

        let mut s_idx = 0usize;
        for i in 0..self.num_blocks {
            let streamed = self.spread_streamed.get(s_idx) == Some(&i);
            let slot_i = s_idx % k_slots;
            let ptr = if streamed {
                self.dma_done[slot_i].wait_on(compute_stream)?;
                self.stream_slots[slot_i].as_ptr()
            } else {
                self.resident_storage.block_ptr(i - s_idx)
            };
            for (w, &b_idx) in bucket_indices.iter().enumerate() {
                let mut cb = |bi: usize, p: *const c_void, be: &CudaBackend| run_block_for_window(w, bi, p, be);
                Self::exec_block_maybe_graphed(&self.backend, &mut self.graph_buckets, b_idx, i, ptr, &mut cb)?;
            }
            if streamed {
                self.compute_done[slot_i].record(compute_stream)?;
                if s_idx + k_slots < num_streamed {
                    let (off, len) = spans[s_idx + k_slots];
                    self.compute_done[slot_i].wait_on(dma_stream)?;
                    self.stream_slots[slot_i].copy_from_host_async(0, &p_slice[off..off + len], dma_stream)?;
                    self.dma_done[slot_i].record(dma_stream)?;
                }
                s_idx += 1;
            }
        }
        Ok(())
    }

    /// Window-Fused Multimodal Context Window Execution (`run_windows`):
    /// Evaluates `K = window_sigs.len()` active context windows in a SINGLE `0..num_blocks` pass!
    /// Each offloaded block `num_resident..num_blocks` is DMA-transferred over PCIe ONCE per step
    /// instead of `K` times per step, while multi-bucket `CUgraph`s replay per `(window, shape)`.
    pub fn run_windows<F>(
        &mut self,
        window_sigs: &[Option<u64>],
        mut run_block_for_window: F,
    ) -> Result<()>
    where
        F: FnMut(usize, usize, *const c_void, &CudaBackend) -> Result<()>,
    {
        if self.is_parked() {
            bail!("BlockStreamer is currently parked on host; call resume_from_pinned_host before run_windows");
        }
        self.backend.check_cancelled()?;
        if window_sigs.is_empty() {
            return Ok(());
        }
        if window_sigs.len() == 1 {
            return self.run_all(window_sigs[0], |bi, ptr, be| run_block_for_window(0, bi, ptr, be));
        }

        if !self.backend.is_capturing_graph() {
            if self.skip_next_entry_govern {
                self.skip_next_entry_govern = false;
            } else {
                let _ = self.govern_wddm_spillover(64 << 20)?;
            }
        }
        let (ws_ptr, ws_cap) = self.backend.workspace_ptr_and_cap();
        unsafe {
            dk_set_attention_workspace(ws_ptr, ws_cap);
        }
        prewarm_attention_kernels();
        let attn_tag = current_effective_attention_graph_tag();
        let guid_tag = crate::runtime_ext::current_guidance_graph_tag();
        let may_cudnn = current_step_may_use_cudnn();

        let bucket_indices: Vec<Option<usize>> = window_sigs
            .iter()
            .map(|opt| {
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

        if !self.spread_streamed.is_empty() {
            return self.run_spread(&bucket_indices, run_block_for_window);
        }

        let dma_stream = self.backend.dma_stream();
        let compute_stream = self.backend.compute_stream();
        let num_streamed = self.num_blocks - self.num_resident;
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
        for i in 0..self.num_resident {
            let ptr = self.resident_storage.block_ptr(i);
            for (w, &b_idx) in bucket_indices.iter().enumerate() {
                let mut cb = |bi: usize, p: *const c_void, be: &CudaBackend| run_block_for_window(w, bi, p, be);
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

        // 2. Streamed blocks `num_resident..num_blocks`: 1 PCIe transfer -> `K` window evaluations!
        if k_slots > 0 && num_streamed > 0 {
            let pinned_tail_spans: Option<(*const u8, usize, Vec<(usize, usize)>)> =
                self.pinned_tail().map(|(pbuf, spans)| {
                    (pbuf.as_slice().as_ptr(), pbuf.as_slice().len(), spans)
                });
            if let Some((p_ptr, p_len, spans)) = pinned_tail_spans {
                let p_slice = unsafe { std::slice::from_raw_parts(p_ptr, p_len) };
                for s_idx in 0..num_streamed {
                    let i = self.num_resident + s_idx;
                    let slot_i = s_idx % k_slots;
                    let ptr = self.stream_slots[slot_i].as_ptr();

                    self.dma_done[slot_i].wait_on(compute_stream)?;
                    for (w, &b_idx) in bucket_indices.iter().enumerate() {
                        let mut cb = |bi: usize, p: *const c_void, be: &CudaBackend| run_block_for_window(w, bi, p, be);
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
                    let i = self.num_resident + s_idx;
                    let parity = s_idx % 2;
                    let ptr = self.stream_slots[parity].as_ptr();

                    self.dma_done[parity].wait_on(compute_stream)?;
                    for (w, &b_idx) in bucket_indices.iter().enumerate() {
                        let mut cb = |bi: usize, p: *const c_void, be: &CudaBackend| run_block_for_window(w, bi, p, be);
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
    use super::{plan_arena_chunks, plan_partial_residency};

    /// With 19 large blocks then 38 small ones (the Flux shape) and room for all but a few, the
    /// streamed blocks are small ones spread apart, the resident blocks and the slots fit the
    /// memory given, and no more bytes stream than a tail of small blocks would.
    #[test]
    fn spread_plan_fits_the_memory_given_and_streams_separated_small_blocks() {
        let caps: Vec<usize> = (0..57).map(|i| if i < 19 { 7 } else { 3 }).collect();
        let total: usize = caps.iter().sum();
        let avail = total - 9;
        let (plan, spread) = plan_partial_residency(&caps, avail, 1, true).unwrap();
        assert!(spread);
        let streamed: usize = plan.streamed.iter().map(|&i| caps[i]).sum();
        assert!(total - streamed + plan.num_slots * plan.slot_bytes <= avail);
        assert!(plan.streamed.iter().all(|&i| caps[i] <= plan.slot_bytes));
        assert_eq!(streamed, 15, "9 short plus two 3-byte slots needs five small blocks");
        assert!(plan.streamed.windows(2).all(|w| w[1] - w[0] >= 5), "{:?}", plan.streamed);
        // Without a host copy that feeds device copies directly, the tail keeps streaming.
        let (tail, spread) = plan_partial_residency(&caps, avail, 1, false).unwrap();
        assert!(!spread);
        assert_eq!(tail.streamed, (52..57).collect::<Vec<_>>());
    }

    /// A backend that maps at most 6 bytes at once gets several chunks of whole blocks, packed in
    /// order without overlap, and the same resident total as one unlimited arena; a block larger
    /// than the limit gets a chunk of its own.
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
