//! Universal Multi-GPU Primitives (`dinkster-nn::multigpu_primitives`).
//!
//! Provides model-agnostic multi-GPU building blocks on top of `WeightArena`, `SharedHostWeights`,
//! `ExecutionContext`, and `MultiGpuCommClique` so every model family writes ONE single-GPU
//! forward implementation with zero bespoke `*MultiGpuEngine` forks:
//!
//! 1. **Tensor Parallelism (`TP = 2, 4, 8`) on `WeightArena`**:
//!    - `TpShardConfig`, `LinearShardMode::{Replicated, ColShard, RowShardAllReduce}`,
//!      `estimate_sharded_linear_bytes`, `pack_linear_sharded`, `pack_combined_linears_sharded`,
//!      `allreduce_tp_sum_bf16`, and `exec_linear_row_tp`.
//! 2. **Pipeline / Block-Range Activation Handoff (`PipelineParallel` / `BlockShard`)**:
//!    - `p2p_handoff_bytes_async` and `p2p_handoff_bf16_optional_fp8` transferring hidden states
//!      directly between shard ranks (`0..K -> K..N`) in either lossless raw bytes or `~1.94x`
//!      compressed `FP8 E4M3` (+ per-vector scale).
//! 3. **2D Unified Sequence Parallelism (`2D USP`: `Ulysses` `AllToAll` x Overlapped `LSE Ring`)**:
//!    - `Usp2dConfig`, `Usp2dScratchLayout`, `Usp2dAttentionContext`, and
//!      `exec_usp2d_attention_bf16` supporting arbitrary `(ulysses_degree, ring_degree)` meshes
//!      (`(2, 1)`, `(1, 2)`, `(2, 2)`, etc.) in both lossless `BF16` and `FP8 E4M3` P2P,
//!      overlapping async `dma_stream` Ring KV P2P transfers behind CuTe FlashAttention-2 LSE
//!      compute with exact `skv_valid` tail-padding exclusion for arbitrary sequence lengths.
//! 4. **Universal Parallel Chunk / Tile / Window Workgroup Scatter-Gather**:
//!    - `run_parallel_work_items` scheduling independent chunks/tiles/windows dynamically across
//!      `P` `(ModelRef, &mut ExecutionContext)` GPU workers sharing `1x` `Arc<SharedHostWeights>`.

use crate::{
    estimate_packed_linear_bytes, exec_linear, note_linear_row_tile_scratch,
    pack_combined_linears_col_sharded, pack_linear, pack_linear_row_sharded, BlobSink, DType,
    EpilogueMode, ExecutionContext, InputAct, LinearEncoding, LinearScratch, LinearSpec,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::multigpu::{
    MultiGpuCommClique, PeerRankFailedError, RankPassGuard, RankRendezvous,
};
use dinkster_hal::{d2d_copy_async, CudaBackend, GpuEvent, PinnedHostBuffer};
use dinkster_kernels::{
    dk_copy_2d_strided_bf16, dk_lse_ring_update_bf16_checked, dk_mgpu_allreduce_1cta_bf16,
    dk_mgpu_allreduce_1cta_f32_to_bf16_checked, dk_mgpu_reduce_peers_bf16,
    dk_mgpu_reduce_peers_f32_to_bf16_checked, dk_mgpu_system_barrier,
    dk_p2p_pack_bf16_to_fp8_checked, dk_p2p_unpack_fp8_to_bf16_checked,
    dk_ulysses_scatter_heads_to_seq_p2p_bf16, dk_ulysses_scatter_heads_to_seq_p2p_fp8_checked,
    dk_ulysses_scatter_seq_to_heads_p2p_bf16, dk_ulysses_scatter_seq_to_heads_p2p_fp8_checked,
    exchange_attention, exchange_ck_int8_attn_bf16, flash_attn_bf16_lse_strided_out_checked,
    flash_attn_bf16_strided_out_checked, p2p_fp8_packed_bytes, AttentionSite, ExchangeAttention,
    PassAttention,
};
use dinkster_safetensors::SafetensorsFile;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[inline]
fn align256(x: usize) -> usize {
    (x + 255) & !255
}

// ============================================================================
// 1. Tensor Parallelism (`TP`) Column / Row Weight Sharding & P2P AllReduce
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TpShardConfig {
    pub rank: usize,
    pub world_size: usize,
}

impl TpShardConfig {
    pub fn new(rank: usize, world_size: usize) -> Result<Self> {
        if world_size == 0 || world_size > 8 || rank >= world_size {
            bail!(
                "Invalid TpShardConfig: rank={rank}, world_size={world_size} (expected 0 <= rank < world_size <= 8)"
            );
        }
        Ok(Self { rank, world_size })
    }

    #[inline]
    pub fn is_sharded(&self) -> bool {
        self.world_size > 1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearShardMode {
    Replicated,
    ColShard,
    RowShardAllReduce,
}

/// Projections sharing an input, stored separately or as one matrix in sibling order.
pub struct ProjectionGroup {
    names: Vec<String>,
    widths: Vec<usize>,
}

impl ProjectionGroup {
    /// The following projection consumes the first sibling's width. Remaining
    /// siblings have equal widths (K and V, or the other half of a gated MLP).
    pub fn resolve(
        st: &SafetensorsFile, base: &str, fused: &str, parts: &[&str], output: &str, input: usize,
    ) -> Result<Self> {
        let fused = format!("{base}.{fused}");
        let names: Vec<_> = parts.iter().map(|p| format!("{base}.{p}")).collect();
        let (hidden, first) = st.linear_logical_shape(&format!("{base}.{output}"))?;
        if hidden != input || first == 0 || parts.len() < 2 {
            bail!("Incompatible output projection at {base}");
        }
        let (names, widths) = if st.has_linear(&fused) {
            if names.iter().any(|p| st.has_linear(p)) {
                bail!("Ambiguous fused and separate projections at {base}");
            }
            let (total, k) = st.linear_logical_shape(&fused)?;
            if k != input || total <= first || (total - first) % (parts.len() - 1) != 0 {
                bail!("Incompatible fused shape at {fused}");
            }
            let mut widths = vec![(total - first) / (parts.len() - 1); parts.len()];
            widths[0] = first;
            (vec![fused], widths)
        } else {
            let mut widths = Vec::new();
            for p in &names {
                let (n, k) = st.linear_logical_shape(p)?;
                if k != input || n == 0 {
                    bail!("Incompatible projection at {p}");
                }
                widths.push(n);
            }
            (names, widths)
        };
        if widths[0] != first || widths[1..].iter().any(|&w| w != widths[1])
            || (parts.len() == 2 && widths[1] != first) {
            bail!("Incompatible sibling widths at {base}: {widths:?}");
        }
        Ok(Self { names, widths })
    }

    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    pub fn estimated_bytes(&self, st: &SafetensorsFile, dtype: DType, ranks: usize) -> Result<usize> {
        self.names.iter().try_fold(0, |bytes, p| {
            Ok(bytes + estimate_sharded_linear_bytes(st, p, dtype, LinearShardMode::ColShard, ranks)?)
        })
    }

    pub fn pack(&self, st: &SafetensorsFile, dtype: DType, tp: TpShardConfig, b: &mut impl BlobSink) -> Result<LinearSpec> {
        if !tp.is_sharded() || self.names.len() > 1 {
            let names: Vec<_> = self.names.iter().map(String::as_str).collect();
            return pack_combined_linears_sharded(st, &names, dtype, tp, b);
        }
        let start = b.next_offset();
        let spec = crate::pack_combined_linears_col_sharded_pieces(
            st, &[&self.names[0]], &self.widths, tp.rank, tp.world_size, dtype, b,
        )?;
        crate::note_linear_op(b, start, &spec);
        Ok(spec)
    }
}

/// Estimates packed byte capacity for a sharded linear layer on one `TP` rank.
pub fn estimate_sharded_linear_bytes(
    st: &SafetensorsFile,
    prefix: &str,
    compute_dtype: DType,
    mode: LinearShardMode,
    world_size: usize,
) -> Result<usize> {
    let full = estimate_packed_linear_bytes(st, prefix, compute_dtype)?;
    if world_size <= 1 || mode == LinearShardMode::Replicated {
        return Ok(full);
    }
    let spec = st.module_quant_spec(prefix)?;
    // One correction factor stays whole on every rank. Measure rank zero because
    // it also holds the bias when peers sum input shards.
    if matches!(spec, dinkster_safetensors::QuantSpec::TelaW4A8 { .. }) {
        let mut layout = crate::WindowBlobSink::measure();
        pack_linear_sharded(st, prefix, compute_dtype, mode, TpShardConfig { rank: 0, world_size }, &mut layout)?;
        return Ok(layout.next_offset());
    }
    if let dinkster_safetensors::QuantSpec::AsymW4A8Int8 { bits: bits @ (3 | 5 | 6), group_size, .. } = spec {
        let (mut n, mut k) = st.linear_logical_shape(prefix)?;
        if mode == LinearShardMode::ColShard {
            n /= world_size;
        } else {
            k /= world_size;
        }
        // Input splits replicate the full channel vector and rank zero keeps the bias.
        let bias = if st.contains(&format!("{prefix}.bias")) { align256(n * 4) } else { 0 };
        return Ok(align256(n * (k * bits / 8)) + align256(n * (k / group_size)) + align256(n * 4)
            + bias + if bits == 3 { 256 } else { 0 });
    }
    // Add 64 KiB slack for replicated per-output-channel scales/biases on `RowShardAllReduce`
    // and 256-byte sub-blob alignment.
    Ok((full / world_size) + (64 << 10))
}

/// Packs a single linear layer according to `mode` and `tp` directly into a `WeightArena` blob.
pub fn pack_linear_sharded(
    st: &SafetensorsFile,
    prefix: &str,
    compute_dtype: DType,
    mode: LinearShardMode,
    tp: TpShardConfig,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    if !tp.is_sharded() || mode == LinearShardMode::Replicated {
        return pack_linear(st, prefix, compute_dtype, None, builder);
    }
    match mode {
        LinearShardMode::Replicated => pack_linear(st, prefix, compute_dtype, None, builder),
        LinearShardMode::ColShard => pack_combined_linears_col_sharded(
            st,
            &[prefix],
            tp.rank,
            tp.world_size,
            compute_dtype,
            builder,
        ),
        LinearShardMode::RowShardAllReduce => pack_linear_row_sharded(
            st,
            prefix,
            tp.rank,
            tp.world_size,
            compute_dtype,
            builder,
        ),
    }
}

/// Packs fused sibling column-sharded linears (`[q_proj, k_proj, v_proj]` or `[gate_proj, up_proj]`)
/// slicing each sibling into `tp.rank`'s contiguous `1 / tp.world_size` output slice.
pub fn pack_combined_linears_sharded(
    st: &SafetensorsFile,
    prefixes: &[&str],
    compute_dtype: DType,
    tp: TpShardConfig,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    pack_combined_linears_col_sharded(
        st,
        prefixes,
        tp.rank,
        tp.world_size,
        compute_dtype,
        builder,
    )
}

/// Add each rank's FP32 projection to the replicated hidden state in rank order.
/// All peers must finish reading a tile before any rank can reuse its slot.
pub unsafe fn allreduce_tp_add_f32(
    be: &CudaBackend,
    clique: &MultiGpuCommClique,
    rank: usize,
    partial: *const f32,
    hidden: *mut f32,
    count: usize,
) -> Result<()> {
    let stream = be.compute_stream();
    let (seq, ready) = clique.barrier_ptrs(rank);
    let world = clique.world_size() as i32;
    let cap = clique.large_cap_bytes() / 4;
    for start in (0..count).step_by(cap) {
        let n = cap.min(count - start);
        d2d_copy_async(
            clique.large_rank_ptr(rank),
            partial.add(start).cast(),
            n * 4,
            stream,
        )?;
        dk_mgpu_system_barrier(seq, ready, rank as i32, world, stream);
        for &src in clique.large_ptrs_dev() {
            dinkster_kernels::dk_add_inplace_f32(hidden.add(start), src.cast(), n as i64, stream);
        }
        dk_mgpu_system_barrier(seq, ready, rank as i32, world, stream);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn failed_peer_releases_short_reductions_and_ring_reuse() -> Result<()> {
    use dinkster_hal::{BackendKind, BackendRegistry, PoolUse, VmmAllocation};
    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count() < 2
        || BackendRegistry::resolve_default_kind()? != BackendKind::Cuda
    {
        return Ok(());
    }
    let clique = MultiGpuCommClique::from_visible_devices(2, 2 << 30, 1 << 20)?;
    let be = clique.backend(1);
    be.bind_thread();
    let input = VmmAllocation::alloc_for(be, 4096, PoolUse::Workspace)?;
    let output = VmmAllocation::alloc_for(be, 4096, PoolUse::Workspace)?;
    input.zero_async(be.compute_stream())?;
    for fp32 in [false, true] {
        // Sequence 1 waits for peer data. Sequence 9 must first wait for slot 1's reader.
        for previous in [0_u64, dinkster_hal::multigpu::MGPU_RING_SLOTS as u64] {
            be.bind_thread();
            unsafe {
                let (seq, _, _) = clique.allreduce_1cta_ptrs(1);
                be.h2d_copy_sync(seq.cast(), &previous.to_ne_bytes())?;
                let src = input.as_mut_ptr();
                let dst = output.as_mut_ptr();
                if fp32 {
                    allreduce_tp_sum_f32_to_bf16(be, &clique, 1, src.cast(), std::ptr::null(), dst, 64)?;
                } else {
                    allreduce_tp_sum_bf16(be, &clique, 1, src, std::ptr::null(), dst, 64)?;
                }
            }
            clique.mark_rank_failed(0);
            clique.reset_sequences_sync()?;
            assert!(!clique.any_rank_failed());
        }
    }
    Ok(())
}

#[test]
fn fp32_reduction_keeps_small_partials_and_reuses_tiles() -> Result<()> {
    use dinkster_hal::{BackendKind, BackendRegistry, PoolUse, VmmAllocation};
    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count() < 2
        || BackendRegistry::resolve_default_kind()? != BackendKind::Cuda
    {
        return Ok(());
    }
    let clique = MultiGpuCommClique::from_visible_devices(2, 2 << 30, 1 << 20)?;
    let count = clique.large_cap_bytes() / 4 + 3;
    let mut buffers = Vec::new();
    for (rank, be) in clique.backends().iter().enumerate() {
        be.bind_thread();
        let input = VmmAllocation::alloc_for(be, count * 4, PoolUse::Workspace)?;
        let hidden = VmmAllocation::alloc_for(be, count * 4, PoolUse::Workspace)?;
        let mut values = vec![[1.0_f32 / 1024.0, -0.5][rank]; count];
        values[count - 1] = rank as f32 + 2.0;
        let residual = vec![1.0_f32; count];
        input.copy_from_host_async(0, bytemuck::cast_slice(&values), be.compute_stream())?;
        hidden.copy_from_host_async(0, bytemuck::cast_slice(&residual), be.compute_stream())?;
        be.sync_compute()?;
        buffers.push((input, hidden));
    }
    std::thread::scope(|scope| {
        for (rank, (input, hidden)) in buffers.iter().enumerate() {
            let clique = &clique;
            scope.spawn(move || {
                let be = clique.backend(rank);
                be.bind_thread();
                unsafe {
                    allreduce_tp_add_f32(
                        be,
                        clique,
                        rank,
                        input.as_mut_ptr().cast(),
                        hidden.as_mut_ptr().cast(),
                        count,
                    )
                    .unwrap();
                }
                be.sync_compute().unwrap();
                let result = hidden.download_vec::<f32>(0, count).unwrap();
                assert!(result[..count - 1].iter().all(|&x| x == 0.5 + 1.0 / 1024.0));
                assert_eq!(result[count - 1], 6.0);
            });
        }
    });
    Ok(())
}

/// Universal `CUgraph`-capturable P2P `AllReduce` sum (`+ optional residual_bf16`) across all
/// `clique.world_size()` ranks for arbitrary `count` BF16 elements:
/// - Uses 1-CTA low-latency ring `dk_mgpu_allreduce_1cta_bf16` when `count <= small_ring_stride_elems`.
/// - Uses tiled multi-CTA P2P `dk_mgpu_reduce_peers_bf16` over `clique.large_ptrs_dev()` for larger
///   prefill / prompt-encoding activations.
/// - Note: when `local_src == clique.large_rank_ptr(rank)` and `count * 2 <= clique.large_cap_bytes()`,
///   skips the local D2D staging copy (`0` extra memory traffic!).
pub unsafe fn allreduce_tp_sum_bf16(
    be: &CudaBackend,
    clique: &MultiGpuCommClique,
    rank: usize,
    local_src: *const c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    count: usize,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let world_size = clique.world_size();
    let stream = be.compute_stream();
    if world_size <= 1 {
        if out_bf16 as *const c_void != local_src {
            d2d_copy_async(out_bf16, local_src, count * 2, stream)?;
        }
        if !residual_bf16.is_null() {
            dinkster_kernels::dk_add_inplace_bf16(out_bf16, residual_bf16, count as i64, stream);
        }
        return Ok(());
    }

    if count <= clique.small_ring_stride_elems() {
        let (seq_ptr, ready_ptr, ack_ptr) = clique.allreduce_1cta_ptrs(rank);
        dk_mgpu_allreduce_1cta_bf16(
            local_src,
            residual_bf16,
            out_bf16,
            clique.ring_ptrs_dev().as_ptr(),
            seq_ptr,
            ready_ptr,
            ack_ptr,
            rank as i32,
            world_size as i32,
            clique.small_ring_stride_elems() as i32,
            count as i32,
            stream,
        );
        return Ok(());
    }

    let (bar_seq, bar_ready) = clique.barrier_ptrs(rank);
    if !clique.has_direct_p2p() {
        // Non-P2P host: `clique.large_ptrs_dev()[0..world_size]` are coherent `MappedPortableBuffer`s
        // in system DDR (`100+ GB/s` local host RAM, zero PCIe BAR1 reads). Each rank writes its
        // full `large_cap_bytes()` slot directly and reduces `clique.large_ptrs_dev()` after one
        // system-atomic barrier (`0` duplicate peer staging copies).
        let max_tile_elems = (clique.large_cap_bytes() / 2).max(1024);
        let my_slot = clique.large_rank_ptr(rank);
        let mut done = 0usize;
        while done < count {
            let tile = (count - done).min(max_tile_elems);
            let tile_bytes = tile * 2;
            let src_tile = (local_src as *const u8).add(done * 2) as *const c_void;
            let res_tile = if residual_bf16.is_null() {
                std::ptr::null()
            } else {
                (residual_bf16 as *const u8).add(done * 2) as *const c_void
            };
            let out_tile = (out_bf16 as *mut u8).add(done * 2) as *mut c_void;
            if !(done == 0 && tile == count && src_tile == my_slot as *const c_void) {
                d2d_copy_async(my_slot, src_tile, tile_bytes, stream)?;
            }
            dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, stream);
            dk_mgpu_reduce_peers_bf16(
                clique.large_ptrs_dev().as_ptr(),
                res_tile,
                out_tile,
                world_size as i32,
                tile as i64,
                stream,
            );
            dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, stream);
            done += tile;
        }
        return Ok(());
    }

    let slot_bytes = (clique.large_cap_bytes() / world_size) & !255;
    let max_tile_elems = (slot_bytes / 2).max(1024);
    let my_own_slot =
        (clique.large_rank_ptr(rank) as *mut u8).add(rank * slot_bytes) as *mut c_void;
    let mut local_recv_ptrs: [*mut c_void; 8] = [std::ptr::null_mut(); 8];
    for p in 0..world_size {
        local_recv_ptrs[p] =
            (clique.large_rank_ptr(rank) as *mut u8).add(p * slot_bytes) as *mut c_void;
    }

    let mut done = 0usize;
    while done < count {
        let tile = (count - done).min(max_tile_elems);
        let tile_bytes = tile * 2;
        let src_tile = (local_src as *const u8).add(done * 2) as *const c_void;
        let res_tile = if residual_bf16.is_null() {
            std::ptr::null()
        } else {
            (residual_bf16 as *const u8).add(done * 2) as *const c_void
        };
        let out_tile = (out_bf16 as *mut u8).add(done * 2) as *mut c_void;

        if !(done == 0 && tile == count && src_tile == my_own_slot as *const c_void) {
            d2d_copy_async(my_own_slot, src_tile, tile_bytes, stream)?;
        }
        // Push local partial activation via posted hardware P2P DMA (`cuMemcpyPeerAsync`) into
        // every peer's local HBM receive slot so `dk_mgpu_reduce_peers_bf16` reads 100% from
        // local HBM (`1.8 TB/s` `uint4` loads) instead of non-posted PCIe BAR1 reads!
        for peer_q in 0..world_size {
            if peer_q == rank {
                continue;
            }
            let peer_dst = (clique.large_rank_ptr(peer_q) as *mut u8).add(rank * slot_bytes)
                as *mut c_void;
            p2p_copy_stream_to_peer(
                clique,
                peer_dst,
                clique.backend(peer_q),
                my_own_slot as *const c_void,
                be,
                tile_bytes,
                stream,
                None,
            )?;
        }
        dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, stream);
        dk_mgpu_reduce_peers_bf16(
            local_recv_ptrs.as_ptr(),
            res_tile,
            out_tile,
            world_size as i32,
            tile as i64,
            stream,
        );
        dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, stream);
        done += tile;
    }
    Ok(())
}

/// Exact single-rounding FP32 `AllReduce` sum across `clique.world_size()` ranks: sums `FP32`
/// partial GEMM products + optional `residual_bf16` in `FP32` and rounds to `BF16` once.
pub unsafe fn allreduce_tp_sum_f32_to_bf16(
    be: &CudaBackend,
    clique: &MultiGpuCommClique,
    rank: usize,
    local_src_f32: *const f32,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    count: usize,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let world_size = clique.world_size();
    let stream = be.compute_stream();
    if world_size <= 1 {
        dinkster_kernels::dk_cast_f32_to_bf16(local_src_f32, out_bf16, count as i64, stream);
        if !residual_bf16.is_null() {
            dinkster_kernels::dk_add_inplace_bf16(out_bf16, residual_bf16, count as i64, stream);
        }
        return Ok(());
    }

    let slot_stride_f32 = clique.small_ring_stride_elems() / 2;
    if slot_stride_f32 > 0 && count <= slot_stride_f32 {
        let (seq_ptr, ready_ptr, ack_ptr) = clique.allreduce_1cta_ptrs(rank);
        dk_mgpu_allreduce_1cta_f32_to_bf16_checked(
            local_src_f32,
            residual_bf16,
            out_bf16,
            clique.ring_ptrs_dev().as_ptr(),
            seq_ptr,
            ready_ptr,
            ack_ptr,
            rank as i32,
            world_size as i32,
            slot_stride_f32 as i32,
            count as i32,
            stream,
        );
        return Ok(());
    }

    let (bar_seq, bar_ready) = clique.barrier_ptrs(rank);
    if !clique.has_direct_p2p() {
        let max_tile_elems = (clique.large_cap_bytes() / 4).max(1024);
        let my_slot = clique.large_rank_ptr(rank);
        let mut done = 0usize;
        while done < count {
            let tile = (count - done).min(max_tile_elems);
            let tile_bytes = tile * 4;
            let src_tile = local_src_f32.add(done) as *const c_void;
            let res_tile = if residual_bf16.is_null() {
                std::ptr::null()
            } else {
                (residual_bf16 as *const u8).add(done * 2) as *const c_void
            };
            let out_tile = (out_bf16 as *mut u8).add(done * 2) as *mut c_void;
            if !(done == 0 && tile == count && src_tile == my_slot as *const c_void) {
                d2d_copy_async(my_slot, src_tile, tile_bytes, stream)?;
            }
            dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, stream);
            dk_mgpu_reduce_peers_f32_to_bf16_checked(
                clique.large_ptrs_dev().as_ptr(),
                res_tile,
                out_tile,
                world_size as i32,
                tile as i64,
                stream,
            );
            dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, stream);
            done += tile;
        }
        return Ok(());
    }

    let slot_bytes = (clique.large_cap_bytes() / world_size) & !255;
    let max_tile_elems = (slot_bytes / 4).max(1024);
    let my_own_slot =
        (clique.large_rank_ptr(rank) as *mut u8).add(rank * slot_bytes) as *mut c_void;
    let mut local_recv_ptrs: [*mut c_void; 8] = [std::ptr::null_mut(); 8];
    for p in 0..world_size {
        local_recv_ptrs[p] =
            (clique.large_rank_ptr(rank) as *mut u8).add(p * slot_bytes) as *mut c_void;
    }

    let mut done = 0usize;
    while done < count {
        let tile = (count - done).min(max_tile_elems);
        let tile_bytes = tile * 4;
        let src_tile = local_src_f32.add(done) as *const c_void;
        let res_tile = if residual_bf16.is_null() {
            std::ptr::null()
        } else {
            (residual_bf16 as *const u8).add(done * 2) as *const c_void
        };
        let out_tile = (out_bf16 as *mut u8).add(done * 2) as *mut c_void;
        if !(done == 0 && tile == count && src_tile == my_own_slot as *const c_void) {
            d2d_copy_async(my_own_slot, src_tile, tile_bytes, stream)?;
        }
        for peer_q in 0..world_size {
            if peer_q == rank {
                continue;
            }
            let peer_dst = (clique.large_rank_ptr(peer_q) as *mut u8).add(rank * slot_bytes)
                as *mut c_void;
            p2p_copy_stream_to_peer(
                clique,
                peer_dst,
                clique.backend(peer_q),
                my_own_slot as *const c_void,
                be,
                tile_bytes,
                stream,
                None,
            )?;
        }
        dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, stream);
        dk_mgpu_reduce_peers_f32_to_bf16_checked(
            local_recv_ptrs.as_ptr(),
            res_tile,
            out_tile,
            world_size as i32,
            tile as i64,
            stream,
        );
        dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, stream);
        done += tile;
    }
    Ok(())
}

/// Where a rank's part of a row-sharded linear's output is, before the ranks add theirs up.
enum RowTpPartial {
    F32(*mut f32),
    Bf16(*mut c_void),
}

/// Executes a `RowShardAllReduce` linear layer (`o_proj` or `down_proj`) on `be`, writing the
/// local partial GEMM directly into `clique.large_rank_ptr(rank)` (non-P2P mapped DDR) or
/// `slot_ptr(rank, rank)` (direct P2P HBM) when it fits (zero intermediate D2D copy!) and summing
/// across all `TP` ranks into `dst`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_linear_row_tp(
    be: &CudaBackend,
    clique: &MultiGpuCommClique,
    rank: usize,
    spec: &LinearSpec,
    blob_base: *const c_void,
    x: *const c_void,
    m: usize,
    input_act: InputAct,
    norm_w: *const c_void,
    eps: f32,
    residual_bf16: *const c_void,
    dst: *mut c_void,
    partial_fallback_buf: *mut c_void,
    scratch: &LinearScratch,
) -> Result<()> {
    let count = m * spec.out_features;
    if clique.world_size() <= 1 {
        let epilogue = if residual_bf16.is_null() {
            EpilogueMode::None
        } else {
            EpilogueMode::AddResidual
        };
        return exec_linear(
            be,
            spec,
            blob_base,
            x,
            m,
            DType::BF16,
            input_act,
            norm_w,
            eps,
            epilogue,
            residual_bf16 as *mut c_void,
            std::ptr::null(),
            std::ptr::null(),
            dst,
            scratch,
        );
    }
    let partial = exec_linear_row_tp_partial(
        be,
        clique,
        rank,
        spec,
        blob_base,
        x,
        m,
        input_act,
        norm_w,
        eps,
        partial_fallback_buf,
        scratch,
    )?;
    match partial {
        RowTpPartial::F32(part) => {
            allreduce_tp_sum_f32_to_bf16(be, clique, rank, part, residual_bf16, dst, count)
        }
        RowTpPartial::Bf16(part) => {
            allreduce_tp_sum_bf16(be, clique, rank, part, residual_bf16, dst, count)
        }
    }
}

/// Launches a rank's part of a row-sharded linear once, as `exec_linear_row_tp` launches it,
/// and nothing that waits for another rank. A product's first launch on a device sets up its
/// kernels, and that must not happen while the device's stream waits for another rank whose
/// thread is copying between the devices: the two calls block each other in the driver. A
/// tensor parallel pass therefore launches its products with this, waits for them, and only
/// then meets the other ranks.
#[allow(clippy::too_many_arguments)]
pub unsafe fn prewarm_linear_row_tp(
    be: &CudaBackend,
    clique: &MultiGpuCommClique,
    rank: usize,
    spec: &LinearSpec,
    blob_base: *const c_void,
    x: *const c_void,
    m: usize,
    input_act: InputAct,
    norm_w: *const c_void,
    eps: f32,
    partial_fallback_buf: *mut c_void,
    scratch: &LinearScratch,
) -> Result<()> {
    exec_linear_row_tp_partial(
        be,
        clique,
        rank,
        spec,
        blob_base,
        x,
        m,
        input_act,
        norm_w,
        eps,
        partial_fallback_buf,
        scratch,
    )
    .map(|_| ())
}

/// Queues this rank's part of a row-sharded linear's output for a clique of more than one
/// rank, and returns where it is written.
#[allow(clippy::too_many_arguments)]
unsafe fn exec_linear_row_tp_partial(
    be: &CudaBackend,
    clique: &MultiGpuCommClique,
    rank: usize,
    spec: &LinearSpec,
    blob_base: *const c_void,
    x: *const c_void,
    m: usize,
    input_act: InputAct,
    norm_w: *const c_void,
    eps: f32,
    partial_fallback_buf: *mut c_void,
    scratch: &LinearScratch,
) -> Result<RowTpPartial> {
    let count = m * spec.out_features;
    let world_size = clique.world_size();

    // For Dense BF16 layers (`o_proj`, `down_proj`), always reduce FP32 partials across peers
    // (`allreduce_tp_sum_f32_to_bf16`) before rounding to BF16 ONCE:
    // - When weights fit without row-tile streaming (`weights_at_once(w_ptr).is_none()`), run
    //   `be.gemm_bf16_f32_raw` directly into `FP32` (`0` intermediate BF16 partial rounding loss!).
    // - When a rank is under extreme VRAM pressure (`weights_at_once(w_ptr).is_some()`), run
    //   `exec_linear` row-tiled into `partial_fallback_buf` and upcast to `FP32` so heterogeneous
    //   VRAM GPUs never mismatch collective element types!
    if let LinearEncoding::Dense {
        dtype: DType::BF16,
        w_off,
        bias_off,
    } = &spec.encoding
    {
        let base_u8 = blob_base as *const u8;
        let w_ptr = base_u8.add(*w_off) as *const c_void;
        let stream = be.compute_stream();
        let n = spec.out_features;
        let k = spec.in_features;
        let slot_stride_f32 = clique.small_ring_stride_elems() / 2;
        let f32_ring_or_slot = if !clique.has_direct_p2p() {
            if count > slot_stride_f32 && count * 4 <= clique.large_cap_bytes() {
                Some(clique.large_rank_ptr(rank) as *mut f32)
            } else {
                None
            }
        } else {
            let slot_bytes = (clique.large_cap_bytes() / world_size) & !255;
            if count > slot_stride_f32 && count * 4 <= slot_bytes {
                Some((clique.large_rank_ptr(rank) as *mut u8).add(rank * slot_bytes) as *mut f32)
            } else {
                None
            }
        };

        if crate::weights_at_once(w_ptr).is_none() {
            crate::weights_in_use(w_ptr, stream)?;
            note_linear_row_tile_scratch(be, spec, m);
            let x_eff = match input_act {
                InputAct::None => x,
                InputAct::SwiGlu => {
                    dinkster_kernels::dk_swiglu_bf16(x, scratch.act_buf, m as i64, k as i64, stream);
                    scratch.act_buf as *const c_void
                }
                InputAct::GeluTanh => {
                    dinkster_kernels::dk_gelu_tanh_bf16(
                        x,
                        scratch.act_buf,
                        (m * k) as i64,
                        stream,
                    );
                    scratch.act_buf as *const c_void
                }
                InputAct::RmsNorm => {
                    dinkster_kernels::dk_rms_norm_bf16(
                        x,
                        norm_w,
                        scratch.act_buf,
                        m as i64,
                        k as i64,
                        eps,
                        0,
                        stream,
                    );
                    scratch.act_buf as *const c_void
                }
            };
            let (bias_f32, f32_fallback) = if let Some(b_off) = bias_off {
                let bf = scratch.c_i32 as *mut f32;
                dinkster_kernels::dk_cast_bf16_to_f32(
                    base_u8.add(*b_off) as *const c_void,
                    bf,
                    n as i64,
                    stream,
                );
                let fb_off = align256(n * 4);
                (
                    bf as *const f32,
                    (scratch.c_i32 as *mut u8).add(fb_off) as *mut f32,
                )
            } else {
                (std::ptr::null(), scratch.c_i32 as *mut f32)
            };
            let partial_f32_dst = f32_ring_or_slot.unwrap_or(f32_fallback);
            be.gemm_bf16_f32_raw(x_eff, w_ptr, bias_f32, partial_f32_dst, m, n, k, 1.0, 0.0)?;
            return Ok(RowTpPartial::F32(partial_f32_dst));
        } else {
            exec_linear(
                be,
                spec,
                blob_base,
                x,
                m,
                DType::BF16,
                input_act,
                norm_w,
                eps,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                partial_fallback_buf,
                scratch,
            )?;
            let partial_f32_dst = f32_ring_or_slot.unwrap_or(scratch.c_i32 as *mut f32);
            dinkster_kernels::dk_cast_bf16_to_f32(
                partial_fallback_buf as *const c_void,
                partial_f32_dst,
                count as i64,
                stream,
            );
            return Ok(RowTpPartial::F32(partial_f32_dst));
        }
    }

    let partial_dst = if !clique.has_direct_p2p() {
        if count > clique.small_ring_stride_elems() && count * 2 <= clique.large_cap_bytes() {
            clique.large_rank_ptr(rank)
        } else {
            partial_fallback_buf
        }
    } else {
        let slot_bytes = (clique.large_cap_bytes() / world_size) & !255;
        if count > clique.small_ring_stride_elems() && count * 2 <= slot_bytes {
            (clique.large_rank_ptr(rank) as *mut u8).add(rank * slot_bytes) as *mut c_void
        } else {
            partial_fallback_buf
        }
    };
    exec_linear(
        be,
        spec,
        blob_base,
        x,
        m,
        DType::BF16,
        input_act,
        norm_w,
        eps,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        partial_dst,
        scratch,
    )?;
    Ok(RowTpPartial::Bf16(partial_dst))
}

// ============================================================================
// 2. Pipeline / Block-Range P2P Activation Handoff (`0..K -> K..N`)
// ============================================================================

/// Asynchronously copies `bytes` from `(src_ptr, src_be)` on `src_stream` to `(dst_ptr, dst_be)`
/// using direct peer DMA (`cuMemcpyPeerAsync`) when P2P is active across distinct physical GPUs,
/// intra-device `d2d_copy_async` when two lanes share one GPU, or pinned host bounce otherwise.
#[allow(clippy::too_many_arguments)]
pub unsafe fn p2p_copy_stream_to_peer(
    clique: &MultiGpuCommClique,
    dst_ptr: *mut c_void,
    dst_be: &CudaBackend,
    src_ptr: *const c_void,
    src_be: &CudaBackend,
    bytes: usize,
    transfer_stream: *mut c_void,
    bounce: Option<&mut PinnedHostBuffer>,
) -> Result<()> {
    clique.copy_between_backends_on_stream(
        dst_ptr,
        dst_be,
        src_ptr,
        src_be,
        bytes,
        transfer_stream,
        bounce,
    )
}

/// Synchronous pipeline stage handoff of a `[s_len, hidden_dim]` BF16 activation tensor from
/// `src_ctx` (stage `r`) to `dst_ctx` (stage `r + 1`), optionally compressing P2P bytes `~1.94x`
/// via `FP8 E4M3` (+ per-head scale, `head_dim = 128`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn p2p_handoff_bf16_activation(
    clique: &MultiGpuCommClique,
    src_rank: usize,
    src_ctx: &mut ExecutionContext,
    src_bf16_ptr: *const c_void,
    dst_rank: usize,
    dst_ctx: &mut ExecutionContext,
    dst_bf16_ptr: *mut c_void,
    s_len: usize,
    hidden_dim: usize,
    p2p_fp8: bool,
) -> Result<()> {
    let bytes = s_len * hidden_dim * 2;
    if bytes == 0 {
        return Ok(());
    }
    let src_be = Arc::clone(src_ctx.backend());
    let dst_be = Arc::clone(dst_ctx.backend());
    if p2p_fp8 && hidden_dim % 16 == 0 {
        let group_dim = 16usize;
        let h_chunks = hidden_dim / group_dim;
        let packed_bytes = p2p_fp8_packed_bytes(s_len * h_chunks, group_dim);
        if packed_bytes <= clique.large_cap_bytes() {
            src_be.bind_thread();
            let src_pack = clique.large_rank_ptr(src_rank);
            let dst_pack = clique.large_rank_ptr(dst_rank);
            dk_p2p_pack_bf16_to_fp8_checked(
                src_bf16_ptr,
                s_len * hidden_dim,
                hidden_dim,
                src_pack,
                1,
                s_len,
                h_chunks,
                group_dim,
                src_be.compute_stream(),
            );
            src_be.sync_compute()?;
            let bounce = src_ctx.ensure_pinned_out(packed_bytes)?;
            p2p_copy_stream_to_peer(
                clique,
                dst_pack,
                &dst_be,
                src_pack,
                &src_be,
                packed_bytes,
                src_be.compute_stream(),
                Some(bounce),
            )?;
            src_be.sync_compute()?;
            dst_be.bind_thread();
            dk_p2p_unpack_fp8_to_bf16_checked(
                dst_pack,
                dst_bf16_ptr,
                s_len * hidden_dim,
                hidden_dim,
                1,
                s_len,
                h_chunks,
                group_dim,
                dst_be.compute_stream(),
            );
            return Ok(());
        }
    }

    src_be.bind_thread();
    src_be.sync_compute()?;
    let bounce = src_ctx.ensure_pinned_out(bytes)?;
    p2p_copy_stream_to_peer(
        clique,
        dst_bf16_ptr,
        &dst_be,
        src_bf16_ptr,
        &src_be,
        bytes,
        src_be.compute_stream(),
        Some(bounce),
    )?;
    src_be.sync_compute()?;
    Ok(())
}

/// Copies `bytes` from `src` on stage `from` to `dst` on stage `to`, where the stages run
/// consecutive layers or blocks of one model on their own backends. With `chained` the copy
/// is queued on the source stage's stream behind its work, directly between the two devices,
/// and nothing waits for it; otherwise the source stage's work is finished first. With a
/// `clique`, which is over the stages' backends in stage order, the copy goes between its
/// ranks. Stages without one copy through host memory, which is where a backend that
/// computes in host memory has the bytes already.
///
/// # Safety
///
/// `src` and `dst` are allocations of at least `bytes` bytes that `src_be` and `dst_be`
/// compute on: device memory, or host memory for a backend that computes there. Both stay
/// allocated, and `dst` is neither read nor written by anything else, until the copy has
/// run: when this returns, or with `chained` when the source stage's stream is next
/// synchronized. With `chained` the two devices have direct access to each other.
#[allow(clippy::too_many_arguments)]
pub unsafe fn copy_between_stages(
    clique: Option<&MultiGpuCommClique>,
    chained: bool,
    to: usize,
    dst_be: &CudaBackend,
    dst: *mut c_void,
    from: usize,
    src_be: &CudaBackend,
    src: *const c_void,
    bytes: usize,
) -> Result<()> {
    if chained {
        return dinkster_hal::d2d_peer_copy_async(
            dst,
            dst_be,
            src,
            src_be,
            bytes,
            src_be.compute_stream(),
        );
    }
    if let Some(clique) = clique {
        return clique.copy_between_ranks(dst, to, src, from, bytes, None);
    }
    match (src_be.computes_in_host_memory(), dst_be.computes_in_host_memory()) {
        (true, true) => {
            src_be.sync_compute()?;
            std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
            Ok(())
        }
        (true, false) => {
            src_be.sync_compute()?;
            dst_be.h2d_copy_sync(dst, std::slice::from_raw_parts(src as *const u8, bytes))
        }
        // The copy is queued behind the source stage's work and waited for.
        (false, true) => {
            src_be.d2h_copy_sync(std::slice::from_raw_parts_mut(dst as *mut u8, bytes), src)
        }
        (false, false) => {
            let mut bounce = vec![0u8; bytes];
            src_be.d2h_copy_sync(&mut bounce, src)?;
            dst_be.h2d_copy_sync(dst, &bounce)
        }
    }
}

use std::sync::Arc;

// ============================================================================
// 3. 2D Unified Sequence Parallelism (`Ulysses` x Overlapped `LSE Ring`)
// ============================================================================

/// One rank's share of a sequence of two streams, such as the text and the image tokens
/// a model attends over together: see `Usp2dConfig::stream_share`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamShare {
    /// The tokens of the first stream the rank holds.
    pub first: std::ops::Range<usize>,
    /// The tokens of the second stream the rank holds, by their place in that stream.
    pub second: std::ops::Range<usize>,
    /// Rows after them that fill the share up to the length every rank runs.
    pub padding: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Usp2dConfig {
    pub ulysses_degree: usize,
    pub ring_degree: usize,
    pub p2p_fp8: bool,
    /// Ring among ranks without a direct link: each rank keeps the keys and values it
    /// attends over on its own device and passes them on through host memory, with one
    /// copy out and one in at each ring step. Much slower than a direct link, so it runs
    /// only where it is asked for (`through_host_memory`).
    pub through_host: bool,
}

impl Usp2dConfig {
    pub fn new(ulysses_degree: usize, ring_degree: usize, p2p_fp8: bool) -> Result<Self> {
        let p = ulysses_degree.saturating_mul(ring_degree);
        if ulysses_degree == 0 || ring_degree == 0 || p > 8 {
            bail!(
                "Invalid Usp2dConfig: ulysses_degree={ulysses_degree}, ring_degree={ring_degree} (expected 1 <= U * R <= 8)"
            );
        }
        Ok(Self {
            ulysses_degree,
            ring_degree,
            p2p_fp8,
            through_host: false,
        })
    }

    /// Ring that passes keys and values from one rank to the next through host memory,
    /// for ranks without a direct link. Only Ring alone can: all it needs of a link is
    /// that one rank's keys and values reach the next. A head split writes from a kernel
    /// into every peer's memory.
    pub fn through_host_memory(mut self) -> Result<Self> {
        if self.ring_degree < 2 || self.ulysses_degree != 1 {
            bail!("Only Ring alone passes keys and values through host memory");
        }
        self.through_host = true;
        Ok(self)
    }

    /// Refuses ranks that cannot exchange through `clique` as this configuration says.
    /// Ranks without a direct link run nothing but a Ring that was asked to go through
    /// host memory: their shared buffers lie in host memory, which attention kernels
    /// would read and write across the bus, row by row.
    pub fn ensure_runs_in(&self, clique: &MultiGpuCommClique) -> Result<()> {
        match (clique.has_direct_p2p(), self.through_host) {
            (true, false) | (false, true) => Ok(()),
            (true, true) => bail!(
                "Ring was asked to pass keys and values through host memory, but its GPUs \
                 exchange over direct links"
            ),
            (false, false) if self.ulysses_degree > 1 => bail!(
                "The GPUs of this sequence split have no direct link to each other, and a \
                 head split needs one"
            ),
            (false, false) => bail!(
                "The GPUs of this sequence split have no direct link to each other. Ring \
                 runs without one only when it is asked to pass keys and values through \
                 host memory, which is much slower"
            ),
        }
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.ulysses_degree * self.ring_degree
    }

    fn peer_slots(&self) -> usize {
        if self.ring_degree == 1 && !self.p2p_fp8 {
            4 // Q, K, V and the reverse scatter
        } else {
            8
        }
    }

    /// Computes `(s_padded, s_local, s_ring)` for an arbitrary global sequence length `s_global`.
    #[inline]
    pub fn partition_seq(&self, s_global: usize) -> (usize, usize, usize) {
        let p = self.world_size().max(1);
        let s_padded = s_global.max(1).div_ceil(p) * p;
        let s_local = s_padded / p;
        let s_ring = self.ulysses_degree * s_local;
        (s_padded, s_local, s_ring)
    }

    /// The share of `rank` when a sequence of `first` tokens of one stream and then
    /// `second` tokens of another is divided among the ranks. Every share has the same
    /// length. The first stream is dealt out as evenly as it goes, earlier ranks taking
    /// the tokens left over. The second fills each share up, in order, and what the last
    /// share lacks is padding at its end.
    pub fn stream_share(&self, first: usize, second: usize, rank: usize) -> StreamShare {
        let ranks = self.world_size();
        let local = self.partition_seq(first + second).1;
        let dealt = |rank: usize| rank * (first / ranks) + rank.min(first % ranks);
        let first = dealt(rank)..dealt(rank + 1);
        let room = local.saturating_sub(first.len());
        let start = (rank * local).saturating_sub(first.start).min(second);
        let end = (start + room).min(second);
        StreamShare { first, second: start..end, padding: room - (end - start) }
    }

    /// Minimum `MultiGpuCommClique::large_cap_bytes` needed per rank for `(b, s_global, hq, hkv, head_dim)`.
    pub fn required_large_cap_bytes(
        &self,
        b: usize,
        s_global: usize,
        hq: usize,
        hkv: usize,
        head_dim: usize,
    ) -> usize {
        let (_, s_local, s_ring) = self.partition_seq(s_global);
        let u = self.ulysses_degree.max(1);
        let hq_local = hq.div_ceil(u);
        let hkv_local = hkv.div_ceil(u);
        let slot_bf16 = b * s_ring * hq_local.max(hkv_local) * head_dim * 2;
        let slot_u_out = b * s_local * hq * head_dim * 2;
        // Each FP8 ring slot holds both K and V, including one scale per vector.
        // The receiver rounds the midpoint down to a 256-byte boundary.
        let ring_pair = if self.p2p_fp8 && self.ring_degree > 1 {
            2 * align256(p2p_fp8_packed_bytes(b * s_ring * hkv_local, head_dim))
        } else {
            0
        };
        let slot_need = align256(slot_bf16.max(slot_u_out) + 4096).max(ring_pair);
        (self.peer_slots() * slot_need).max(16 << 20)
    }
}

/// Dividing two streams among ranks gives every rank a share of the same length that
/// holds each token of both once, in order, and leaves padding only at the very end.
#[test]
fn stream_shares_hold_every_token_once_and_pad_only_the_last() {
    for (first, second, ranks) in [(7, 15, 2), (7, 15, 3), (7, 15, 4), (12, 36, 4), (512, 1024, 8)] {
        let config = Usp2dConfig::new(ranks, 1, false).unwrap();
        let local = config.partition_seq(first + second).1;
        let shares: Vec<_> = (0..ranks).map(|rank| config.stream_share(first, second, rank)).collect();
        let (mut at_first, mut at_second) = (0, 0);
        for (rank, share) in shares.iter().enumerate() {
            assert_eq!((share.first.start, share.second.start), (at_first, at_second));
            assert_eq!(share.first.len() + share.second.len() + share.padding, local);
            assert!(share.padding == 0 || rank == ranks - 1, "{first} {second} {ranks}: {share:?}");
            assert!(shares[0].first.len() - share.first.len() <= 1);
            (at_first, at_second) = (share.first.end, share.second.end);
        }
        assert_eq!((at_first, at_second), (first, second));
    }
}

#[test]
fn fp8_ring_fits_both_scaled_payloads_after_partition_padding() {
    for (u, r, batch, seq) in [(1, 2, 1, 499), (2, 2, 3, 1013)] {
        let cfg = Usp2dConfig::new(u, r, true).unwrap();
        let cap = cfg.required_large_cap_bytes(batch, seq, 56, 56, 128);
        let half = (cap / cfg.peer_slots() / 2) & !255;
        let vectors = batch * seq.div_ceil(u * r) * 56;
        assert!(half >= vectors * (128 + 4));
    }
}

/// Byte offsets within a rank's `ManagedWorkspace` for `2D USP` local LSE accumulation and step output.
#[derive(Debug, Clone, Copy)]
pub struct Usp2dScratchLayout {
    pub off_step_o_bf16: usize,
    pub off_step_lse_f32: usize,
    pub off_acc_o_f32: usize,
    pub off_acc_lse_f32: usize,
    pub off_u_attn_bf16: usize,
    /// Where a rank of `Usp2dConfig::through_host` keeps the keys and values it attends
    /// over: four slots of `kv_slot_bytes`.
    pub off_kv_local: usize,
    pub kv_slot_bytes: usize,
    pub total_bytes: usize,
}

impl Usp2dScratchLayout {
    pub fn plan(
        base_offset: usize,
        cfg: Usp2dConfig,
        b: usize,
        s_global: usize,
        hq: usize,
        head_dim: usize,
    ) -> Self {
        let (_, _, s_ring) = cfg.partition_seq(s_global);
        let hq_local = hq.div_ceil(cfg.ulysses_degree.max(1));
        let vecs = b * s_ring * hq_local;
        let elems = vecs * head_dim;

        let off_step_o_bf16 = align256(base_offset);
        if cfg.ring_degree == 1 {
            // Only the attention output is live without ring accumulation.
            return Self {
                off_step_o_bf16: 0,
                off_step_lse_f32: 0,
                off_acc_o_f32: 0,
                off_acc_lse_f32: 0,
                off_u_attn_bf16: off_step_o_bf16,
                off_kv_local: 0,
                kv_slot_bytes: 0,
                total_bytes: align256(elems * 2),
            };
        }
        let off_step_lse_f32 = align256(off_step_o_bf16 + elems * 2);
        let off_acc_o_f32 = align256(off_step_lse_f32 + vecs * 4);
        let off_acc_lse_f32 = align256(off_acc_o_f32 + elems * 4);
        let off_u_attn_bf16 = align256(off_acc_lse_f32 + vecs * 4);
        let off_kv_local = align256(off_u_attn_bf16 + elems * 2);
        // Key heads never outnumber query heads.
        let kv_slot_bytes = if cfg.through_host { align256(elems * 2) } else { 0 };
        let total_bytes = off_kv_local + 4 * kv_slot_bytes - align256(base_offset);
        Self {
            off_step_o_bf16,
            off_step_lse_f32,
            off_acc_o_f32,
            off_acc_lse_f32,
            off_u_attn_bf16,
            off_kv_local,
            kv_slot_bytes,
            total_bytes,
        }
    }
}

/// Per-rank execution state for `2D USP` (`Ulysses` `AllToAll` x Overlapped `LSE Ring Attention`).
///
/// BF16 Ulysses needs four peer slots. Ring and FP8 use eight to accommodate
/// double-buffered keys and values or packed transfers.
pub struct Usp2dAttentionContext<'a> {
    pub clique: &'a MultiGpuCommClique,
    pub lane_backend: &'a Arc<CudaBackend>,
    pub cfg: Usp2dConfig,
    pub rank: usize,
    pub s_global: usize,
    pub slot_cap_bytes: usize,
    pub step_o_bf16: *mut c_void,
    pub step_lse_f32: *mut f32,
    pub acc_o_f32: *mut f32,
    pub acc_lse_f32: *mut f32,
    pub u_attn_bf16: *mut c_void,
    /// The first of the four slots of `Usp2dScratchLayout::off_kv_local`.
    kv_local: Option<(*mut u8, usize)>,
    ring_events: Option<(GpuEvent, GpuEvent)>,
    /// The tokens at the start of each rank's share that are of the first of two
    /// streams, when keys are handed over in the order of the streams.
    prefixes: Option<[usize; dinkster_hal::multigpu::MAX_WORKGROUP_RANKS]>,
}

impl<'a> Usp2dAttentionContext<'a> {
    pub fn new(
        clique: &'a MultiGpuCommClique,
        lane_backend: &'a Arc<CudaBackend>,
        cfg: Usp2dConfig,
        rank: usize,
        s_global: usize,
        ws_base: *mut u8,
        layout: &Usp2dScratchLayout,
    ) -> Result<Self> {
        if clique.world_size() != cfg.world_size() {
            bail!(
                "Usp2dAttentionContext: clique world_size={} != cfg.world_size()={}",
                clique.world_size(),
                cfg.world_size()
            );
        }
        let slot_cap_bytes = (clique.large_cap_bytes() / cfg.peer_slots()) & !255;
        cfg.ensure_runs_in(clique)?;
        if cfg.through_host && layout.kv_slot_bytes == 0 {
            bail!("Ring through host memory was given scratch planned without its key and value slots");
        }
        let ring_events = if cfg.ring_degree > 1 {
            Some((
                GpuEvent::new_on(lane_backend)?,
                GpuEvent::new_on(lane_backend)?,
            ))
        } else {
            None
        };
        unsafe {
            Ok(Self {
                clique,
                lane_backend,
                cfg,
                rank,
                s_global,
                slot_cap_bytes,
                step_o_bf16: ws_base.add(layout.off_step_o_bf16) as *mut c_void,
                step_lse_f32: ws_base.add(layout.off_step_lse_f32) as *mut f32,
                acc_o_f32: ws_base.add(layout.off_acc_o_f32) as *mut f32,
                acc_lse_f32: ws_base.add(layout.off_acc_lse_f32) as *mut f32,
                u_attn_bf16: ws_base.add(layout.off_u_attn_bf16) as *mut c_void,
                kv_local: cfg
                    .through_host
                    .then(|| (ws_base.add(layout.off_kv_local), layout.kv_slot_bytes)),
                ring_events,
                prefixes: None,
            })
        }
    }

    /// Each rank holds `tokens` of one stream and then tokens of another, and the
    /// sequence has no padding. See `with_stream_shares`.
    pub fn with_split_prefix(self, tokens: usize) -> Result<Self> {
        let (padded, local, _) = self.cfg.partition_seq(self.s_global);
        if padded != self.s_global || tokens > local {
            bail!("A split prefix of {tokens} tokens needs a sequence without padding");
        }
        self.with_prefixes(|_| tokens)
    }

    /// Each rank holds its `Usp2dConfig::stream_share` of a sequence that begins with
    /// `first` tokens of one stream. Queries stay in rank order, and every head is handed
    /// its keys and values in the order of the streams, the padding last: the order one
    /// rank holds them in, so its sums are the sums of one rank.
    pub fn with_stream_shares(self, first: usize) -> Result<Self> {
        let (cfg, second) = (self.cfg, self.s_global - first);
        self.with_prefixes(|rank| cfg.stream_share(first, second, rank).first.len())
    }

    fn with_prefixes(mut self, prefix: impl Fn(usize) -> usize) -> Result<Self> {
        if self.cfg.ring_degree != 1 || self.cfg.p2p_fp8 {
            bail!("Keys are handed over in stream order only by BF16 Ulysses attention");
        }
        let mut prefixes = [0; dinkster_hal::multigpu::MAX_WORKGROUP_RANKS];
        for (rank, tokens) in prefixes.iter_mut().enumerate().take(self.cfg.world_size()) {
            *tokens = prefix(rank);
        }
        self.prefixes = Some(prefixes);
        Ok(self)
    }

    #[inline]
    fn peer_region(&self, peer_rank: usize, region_idx: usize) -> *mut c_void {
        debug_assert!(region_idx < self.cfg.peer_slots());
        unsafe {
            (self.clique.large_rank_ptr(peer_rank) as *mut u8).add(region_idx * self.slot_cap_bytes)
                as *mut c_void
        }
    }

    /// Where this rank reads the keys or values of slot region `region_idx` (1 to 4)
    /// from: its region of the group's buffers, or its own device memory when the ranks
    /// pass them through host memory, where that region is only where they arrive.
    #[inline]
    fn kv(&self, region_idx: usize) -> *mut c_void {
        match self.kv_local {
            Some((slots, bytes)) => unsafe { slots.add((region_idx - 1) * bytes).cast() },
            None => self.peer_region(self.rank, region_idx),
        }
    }

    /// Called once this rank has queued a meeting. A rank of a Ring waits here, on the
    /// host, until the meeting has happened, so that it queues nothing and calls nothing in
    /// the driver while a kernel of its own waits for a peer. A rank of a Ring that queued
    /// its pass ahead could stop the group in two ways.
    ///
    /// The driver runs work that waits for another stream's event through a few queues
    /// that every stream of a device shares: four for copies to host memory, four for
    /// copies from it, eight for kernels and copies within the device. Work that waits
    /// in a queue holds back all work behind it, whichever stream that is from
    /// (`benches/streams_behind_event.cu`). Each step of a Ring queues its transfer of
    /// keys and values behind an event. A later step's transfer, queued ahead, would
    /// wait for a meeting, and a peer on the same device or with buffers in host memory
    /// whose transfer for the current step came behind that one could not finish the
    /// step the meeting waits for.
    ///
    /// The first cuBLASLt product on a device, and the plan query of some products,
    /// do not return while a kernel on that device waits for a peer, and until they
    /// return no thread can queue a copy between the two devices
    /// (`benches/plan_query_during_spin.cu`). A rank that had queued its pass ahead and
    /// went on to such a call, as a model's first pass does, would be in the driver
    /// until a meeting whose transfer the peer could no longer queue.
    ///
    /// The ranks of a head split queue ahead: their meetings wait for a peer's kernels
    /// and for no copy between the devices, which is what a waiting driver call keeps out.
    fn met(&self) -> Result<()> {
        if self.cfg.ring_degree > 1 {
            self.lane_backend.sync_compute()?;
        }
        Ok(())
    }
}

/// Universal 2D `(ulysses_degree, ring_degree)` sequence-parallel FlashAttention-2 executor:
/// - `U = 1, R = 1`: zero-overhead pass-through to `flash_attn_bf16_strided_out_checked`.
/// - `U > 1`: exchange sequence slices for heads and back. Queries and keys stay in
///   BF16. Optional FP8 E4M3 compression applies to values and attention outputs.
/// - `R > 1`: online natural-log `LSE` Ring Attention overlapping async `dma_stream` P2P KV
///   transfers (`slot -> (ring_idx + 1) % R`'s `next_slot`) behind Tensor Core FlashAttention-2
///   compute, excluding tail padding via `skv_valid` per ring group.
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_usp2d_attention_bf16_strided_out(
    q: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    k: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    v: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    out: *mut c_void,
    o_stride_b: usize,
    o_stride_s: usize,
    b: usize,
    s_local: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    usp: Option<&Usp2dAttentionContext<'_>>,
) -> Result<()> {
    let Some(uc) = usp.filter(|c| c.cfg.world_size() > 1) else {
        let stream = usp
            .map(|c| c.lane_backend.compute_stream())
            .unwrap_or(std::ptr::null_mut());
        return flash_attn_bf16_strided_out_checked(
            q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out,
            o_stride_b, o_stride_s, b, s_local, s_local, hq, hkv, head_dim, is_causal, stream,
        );
    };

    if is_causal && uc.cfg.ring_degree > 1 {
        bail!("exec_usp2d_attention_bf16: causal masking with ring_degree > 1 is not yet wired");
    }
    if is_causal && uc.prefixes.is_some() {
        bail!("Split prefixes require noncausal attention");
    }

    let u_deg = uc.cfg.ulysses_degree;
    let r_deg = uc.cfg.ring_degree;
    let world_size = uc.cfg.world_size();
    let (_, expected_s_local, s_ring) = uc.cfg.partition_seq(uc.s_global);
    if s_local != expected_s_local {
        bail!(
            "exec_usp2d_attention_bf16: s_local={s_local} != expected {expected_s_local} for s_global={}, U={u_deg}, R={r_deg}",
            uc.s_global
        );
    }
    if hq % u_deg != 0 || hkv % u_deg != 0 {
        bail!(
            "exec_usp2d_attention_bf16: hq={hq} and hkv={hkv} must be divisible by ulysses_degree={u_deg}"
        );
    }

    let hq_local = hq / u_deg;
    let hkv_local = hkv / u_deg;
    let dq_local = hq_local * head_dim;
    let dkv_local = hkv_local * head_dim;
    let d_full = hq * head_dim;
    let need_slot = (b * s_ring * dq_local.max(dkv_local) * 2).max(b * s_local * d_full * 2);
    if need_slot > uc.slot_cap_bytes {
        bail!(
            "Usp2d P2P slot too small: need {:.2} MiB, slot_cap={:.2} MiB",
            need_slot as f64 / 1048576.0,
            uc.slot_cap_bytes as f64 / 1048576.0
        );
    }

    // What the pass was settled to run in this block's exchange.
    let kernel = exchange_attention()?;
    if is_causal && kernel == ExchangeAttention::CkInt8 {
        bail!("A sequence-split pass was settled to run {kernel:?} in a causal exchange");
    }
    // Exact attention the pass settled on holds for a whole-head call as well, which
    // otherwise follows the method the sample names.
    let _exact = (kernel == ExchangeAttention::Exact)
        .then(|| crate::current_attention_step_context().exact().install());

    let ring_idx = uc.rank / u_deg;
    // The rows of this rank's queries that are not padding, which ends the sequence.
    let q_valid = uc.s_global.saturating_sub(ring_idx * s_ring).min(s_ring);
    let u_idx = uc.rank % u_deg;
    let stream = uc.lane_backend.compute_stream();
    let dma_stream = uc.lane_backend.dma_stream();
    let (bar_seq, bar_ready) = uc.clique.barrier_ptrs(uc.rank);

    // Region map inside each rank's `large_ptrs_dev`:
    //   0: u_q_bf16       ([B, s_ring, hq_local, D] BF16)
    //   1: kv_k_slot[0]   ([B, s_ring, hkv_local, D] BF16)
    //   2: kv_v_slot[0]   ([B, s_ring, hkv_local, D] BF16)
    //   3: BF16 Ulysses output or kv_k_slot[1] with Ring
    //   4: kv_v_slot[1]   ([B, s_ring, hkv_local, D] BF16)
    //   5: u_out_buf      ([B, s_local, hq, D] BF16 or FP8 packed)
    //   6: fp8_aux_a      (FP8 scatter/ring staging A)
    //   7: fp8_aux_b      (FP8 scatter/ring staging B)

    let (q_ring_ptr, q_ring_stride_b, q_ring_stride_s) = if u_deg > 1 {
        let mut u_peers_0: [*mut c_void; 8] = [std::ptr::null_mut(); 8];
        let mut u_peers_1: [*mut c_void; 8] = [std::ptr::null_mut(); 8];
        let mut u_peers_2: [*mut c_void; 8] = [std::ptr::null_mut(); 8];
        // Rounding both operands before the dot product can change which tokens dominate softmax.
        let v_slot = if uc.cfg.p2p_fp8 { 7 } else { 2 };
        for u in 0..u_deg {
            let g = ring_idx * u_deg + u;
            u_peers_0[u] = uc.peer_region(g, 0);
            u_peers_1[u] = uc.peer_region(g, 1);
            u_peers_2[u] = uc.peer_region(g, v_slot);
        }
        dk_ulysses_scatter_seq_to_heads_p2p_bf16(
            q,
            q_stride_b as i64,
            q_stride_s as i64,
            u_peers_0.as_ptr(),
            u_idx as i32,
            u_deg as i32,
            b as i32,
            s_local as i32,
            hq_local as i32,
            head_dim as i32,
            stream,
        );
        for (src, sb, ss, peers, compress) in [
            (k, k_stride_b, k_stride_s, u_peers_1, false),
            (v, v_stride_b, v_stride_s, u_peers_2, uc.cfg.p2p_fp8),
        ] {
            if compress {
                dk_ulysses_scatter_seq_to_heads_p2p_fp8_checked(
                    src,
                    sb,
                    ss,
                    peers.as_ptr(),
                    u_idx,
                    u_deg,
                    b,
                    s_local,
                    hkv_local,
                    head_dim,
                    stream,
                );
            } else {
                let scatter = |input, outputs: &[*mut c_void], batch, count| {
                    dk_ulysses_scatter_seq_to_heads_p2p_bf16(
                        input,
                        sb as i64,
                        ss as i64,
                        outputs.as_ptr(),
                        u_idx as i32,
                        u_deg as i32,
                        batch,
                        count,
                        hkv_local as i32,
                        head_dim as i32,
                        stream,
                    );
                };
                let Some(prefixes) = uc.prefixes.as_ref().map(|all| &all[..u_deg]) else {
                    scatter(src, &peers, b as i32, s_local as i32);
                    continue;
                };
                // The first stream's tokens of every rank come first, in rank order,
                // and then the second's.
                let (own, all) = (prefixes[u_idx], prefixes.iter().sum::<usize>());
                let before: usize = prefixes[..u_idx].iter().sum();
                let parts =
                    [(0, own, before), (own, s_local - own, all + u_idx * s_local - before)];
                for bi in 0..b {
                    for (start, count, at) in parts.into_iter().filter(|part| part.1 > 0) {
                        // The kernel writes a rank's tokens from `u_idx * count` on.
                        let tokens = (bi * s_ring + at) as isize - (u_idx * count) as isize;
                        let mut dst = peers;
                        for ptr in &mut dst[..u_deg] {
                            *ptr = ptr.wrapping_byte_offset(tokens * (dkv_local * 2) as isize);
                        }
                        scatter(src.byte_add((bi * sb + start * ss) * 2), &dst, 1, count as i32);
                    }
                }
            }
        }
        dk_mgpu_system_barrier(
            bar_seq,
            bar_ready,
            uc.rank as i32,
            world_size as i32,
            stream,
        );
        uc.met()?;
        if uc.cfg.p2p_fp8 {
            dk_p2p_unpack_fp8_to_bf16_checked(
                uc.peer_region(uc.rank, 7),
                uc.peer_region(uc.rank, 2),
                s_ring * dkv_local,
                dkv_local,
                b,
                s_ring,
                hkv_local,
                head_dim,
                stream,
            );
            // Ring receives reuse region 7 after all ranks unpack their values.
            dk_mgpu_system_barrier(bar_seq, bar_ready, uc.rank as i32, world_size as i32, stream);
            uc.met()?;
        }
        (
            uc.peer_region(uc.rank, 0) as *const c_void,
            s_ring * dq_local,
            dq_local,
        )
    } else {
        // `U == 1` (pure Ring `R > 1`): `Q` stays zero-copy in-place; copy strided `K, V` into
        // contiguous `kv_k_slot[0]` / `kv_v_slot[0]` and barrier so peer recv slots are ready.
        dk_copy_2d_strided_bf16(
            k,
            k_stride_b as i64,
            k_stride_s as i64,
            uc.kv(1),
            (s_ring * dkv_local) as i64,
            dkv_local as i64,
            b as i32,
            s_ring as i32,
            dkv_local as i32,
            stream,
        );
        dk_copy_2d_strided_bf16(
            v,
            v_stride_b as i64,
            v_stride_s as i64,
            uc.kv(2),
            (s_ring * dkv_local) as i64,
            dkv_local as i32 as i64,
            b as i32,
            s_ring as i32,
            dkv_local as i32,
            stream,
        );
        dk_mgpu_system_barrier(bar_seq, bar_ready, uc.rank as i32, world_size as i32, stream);
        uc.met()?;
        (q, q_stride_b, q_stride_s)
    };

    // Destination buffer after Ring finishes (either final `out` when `U == 1`, or `u_attn_bf16`
    // `[B, s_ring, hq_local, D]` before reverse Ulysses `heads -> seq` when `U > 1`).
    let (ring_final_dst, ring_final_stride_b, ring_final_stride_s) = if u_deg > 1 {
        (uc.u_attn_bf16, s_ring * dq_local, dq_local)
    } else {
        (out, o_stride_b, o_stride_s)
    };

    if r_deg == 1 {
        let skv_valid = uc.s_global.min(s_ring).max(1);
        let (keys, values) = (uc.peer_region(uc.rank, 1), uc.peer_region(uc.rank, 2));
        match kernel {
            ExchangeAttention::CkInt8 => {
                exchange_ck_int8_attn_bf16(
                    q_ring_ptr,
                    q_ring_stride_b,
                    q_ring_stride_s,
                    keys,
                    s_ring * dkv_local,
                    dkv_local,
                    values,
                    s_ring * dkv_local,
                    dkv_local,
                    ring_final_dst,
                    ring_final_stride_b,
                    ring_final_stride_s,
                    std::ptr::null_mut(),
                    b,
                    q_valid,
                    q_valid,
                    skv_valid,
                    hq_local,
                    hkv_local,
                    head_dim,
                    stream,
                )?;
                // Padding was left out of the attention; its rows of the output go on
                // through the model and must hold numbers.
                for (bi, row) in (0..b).flat_map(|bi| (q_valid..s_ring).map(move |row| (bi, row))) {
                    let at = (bi * ring_final_stride_b + row * ring_final_stride_s) * 2;
                    dinkster_hal::memset_async(ring_final_dst.byte_add(at), 0, dq_local * 2, stream)?;
                }
            }
            ExchangeAttention::Exact | ExchangeAttention::Unsettled => {
                // The rank runs some of the heads of the attention one device would run.
                let mut whole = dinkster_kernels::current_attention_step_context();
                whole.unsplit = Some((hq, uc.s_global));
                let _whole = whole.install();
                flash_attn_bf16_strided_out_checked(
                    q_ring_ptr,
                    q_ring_stride_b,
                    q_ring_stride_s,
                    keys,
                    s_ring * dkv_local,
                    dkv_local,
                    values,
                    s_ring * dkv_local,
                    dkv_local,
                    ring_final_dst,
                    ring_final_stride_b,
                    ring_final_stride_s,
                    b,
                    s_ring,
                    skv_valid,
                    hq_local,
                    hkv_local,
                    head_dim,
                    is_causal,
                    stream,
                )?
            }
        }
    } else {
        let (dma_ready_ev, dma_done_ev) = uc.ring_events.as_ref().unwrap();
        // Count which ring steps carry valid (non-padded) KV tokens for this rank so the final
        // valid step writes the normalized BF16 output directly in `dk_lse_ring_update_bf16`.
        let mut last_valid_step = 0usize;
        for step in 0..r_deg {
            let src_r = (ring_idx + r_deg - step) % r_deg;
            let skv_valid = uc.s_global.saturating_sub(src_r * s_ring).min(s_ring);
            if skv_valid > 0 {
                last_valid_step = step;
            }
        }

        let next_ring_peer = ((ring_idx + 1) % r_deg) * u_deg + u_idx;
        let dst_peer_be = uc.clique.backend(next_ring_peer);
        let kv_bf16_bytes = b * s_ring * dkv_local * 2;
        let kv_fp8_bytes = p2p_fp8_packed_bytes(b * s_ring * hkv_local, head_dim);
        let mut valid_step_idx = 0usize;

        for step in 0..r_deg {
            let slot = step & 1;
            let next_slot = (step + 1) & 1;
            let cur_k_reg = if slot == 0 { 1 } else { 3 };
            let cur_v_reg = if slot == 0 { 2 } else { 4 };
            let nxt_k_reg = if next_slot == 0 { 1 } else { 3 };
            let nxt_v_reg = if next_slot == 0 { 2 } else { 4 };

            // 1. Launch overlapped outgoing Ring KV P2P DMA on `dma_stream` while `compute_stream`
            //    runs CuTe FlashAttention-2 + online LSE accumulation on `slot`!
            if step + 1 < r_deg {
                if !uc.cfg.p2p_fp8 {
                    dma_ready_ev.record(stream)?;
                    dma_ready_ev.wait_on(dma_stream)?;
                    p2p_copy_stream_to_peer(
                        uc.clique,
                        uc.peer_region(next_ring_peer, nxt_k_reg),
                        dst_peer_be,
                        uc.kv(cur_k_reg),
                        uc.lane_backend,
                        kv_bf16_bytes,
                        dma_stream,
                        None,
                    )?;
                    p2p_copy_stream_to_peer(
                        uc.clique,
                        uc.peer_region(next_ring_peer, nxt_v_reg),
                        dst_peer_be,
                        uc.kv(cur_v_reg),
                        uc.lane_backend,
                        kv_bf16_bytes,
                        dma_stream,
                        None,
                    )?;
                    dma_done_ev.record(dma_stream)?;
                } else {
                    // Pack outgoing K, V into local `fp8_aux_a` (region 6) / `fp8_aux_b` (region 7)
                    // and DMA into `next_ring_peer`'s `nxt_k_reg` / `nxt_v_reg`, then unpack after barrier!
                    let half_aux = (uc.slot_cap_bytes / 2) & !255;
                    if kv_fp8_bytes > half_aux {
                        bail!(
                            "Usp2d FP8 Ring staging too small: need {} B, half_aux={} B",
                            kv_fp8_bytes,
                            half_aux
                        );
                    }
                    let send_k_fp8 = uc.peer_region(uc.rank, 6);
                    let send_v_fp8 =
                        (uc.peer_region(uc.rank, 6) as *mut u8).add(half_aux) as *mut c_void;
                    let recv_k_fp8 = uc.peer_region(next_ring_peer, 7);
                    let recv_v_fp8 =
                        (uc.peer_region(next_ring_peer, 7) as *mut u8).add(half_aux) as *mut c_void;

                    dk_p2p_pack_bf16_to_fp8_checked(
                        uc.kv(cur_k_reg),
                        s_ring * dkv_local,
                        dkv_local,
                        send_k_fp8,
                        b,
                        s_ring,
                        hkv_local,
                        head_dim,
                        stream,
                    );
                    dk_p2p_pack_bf16_to_fp8_checked(
                        uc.kv(cur_v_reg),
                        s_ring * dkv_local,
                        dkv_local,
                        send_v_fp8,
                        b,
                        s_ring,
                        hkv_local,
                        head_dim,
                        stream,
                    );
                    dma_ready_ev.record(stream)?;
                    dma_ready_ev.wait_on(dma_stream)?;
                    p2p_copy_stream_to_peer(
                        uc.clique,
                        recv_k_fp8,
                        dst_peer_be,
                        send_k_fp8,
                        uc.lane_backend,
                        kv_fp8_bytes,
                        dma_stream,
                        None,
                    )?;
                    p2p_copy_stream_to_peer(
                        uc.clique,
                        recv_v_fp8,
                        dst_peer_be,
                        send_v_fp8,
                        uc.lane_backend,
                        kv_fp8_bytes,
                        dma_stream,
                        None,
                    )?;
                    dma_done_ev.record(dma_stream)?;
                }
            }

            // 2. Simultaneously evaluate CuTe FlashAttention-2 + LSE online update on `compute_stream`!
            let src_r = (ring_idx + r_deg - step) % r_deg;
            let skv_valid = uc.s_global.saturating_sub(src_r * s_ring).min(s_ring);
            if skv_valid > 0 {
                let (keys, values) = (uc.kv(cur_k_reg), uc.kv(cur_v_reg));
                match kernel {
                    ExchangeAttention::CkInt8 => exchange_ck_int8_attn_bf16(
                        q_ring_ptr,
                        q_ring_stride_b,
                        q_ring_stride_s,
                        keys,
                        s_ring * dkv_local,
                        dkv_local,
                        values,
                        s_ring * dkv_local,
                        dkv_local,
                        uc.step_o_bf16,
                        s_ring * dq_local,
                        dq_local,
                        uc.step_lse_f32,
                        b,
                        q_valid,
                        s_ring,
                        skv_valid,
                        hq_local,
                        hkv_local,
                        head_dim,
                        stream,
                    )?,
                    ExchangeAttention::Exact | ExchangeAttention::Unsettled => flash_attn_bf16_lse_strided_out_checked(
                        q_ring_ptr,
                        q_ring_stride_b,
                        q_ring_stride_s,
                        keys,
                        s_ring * dkv_local,
                        dkv_local,
                        values,
                        s_ring * dkv_local,
                        dkv_local,
                        uc.step_o_bf16,
                        s_ring * dq_local,
                        dq_local,
                        uc.step_lse_f32,
                        b,
                        s_ring,
                        skv_valid,
                        hq_local,
                        hkv_local,
                        head_dim,
                        false,
                        stream,
                    )?,
                }
                let finalize_ptr = if step == last_valid_step {
                    ring_final_dst
                } else {
                    std::ptr::null_mut()
                };
                dk_lse_ring_update_bf16_checked(
                    uc.acc_o_f32,
                    uc.acc_lse_f32,
                    uc.step_o_bf16,
                    s_ring * dq_local,
                    dq_local,
                    uc.step_lse_f32,
                    finalize_ptr,
                    ring_final_stride_b,
                    ring_final_stride_s,
                    b,
                    s_ring,
                    hq_local,
                    head_dim,
                    valid_step_idx,
                    stream,
                );
                valid_step_idx += 1;
            }

            // 3. Join `dma_stream` and synchronize ring peers before advancing to `step + 1`.
            if step + 1 < r_deg {
                dma_done_ev.wait_on(stream)?;
                dk_mgpu_system_barrier(
                    bar_seq,
                    bar_ready,
                    uc.rank as i32,
                    world_size as i32,
                    stream,
                );
                uc.met()?;
                if uc.kv_local.is_some() && !uc.cfg.p2p_fp8 {
                    // What the rank before sent has arrived in host memory: bring it
                    // onto this device before the next step attends over it.
                    for region in [nxt_k_reg, nxt_v_reg] {
                        p2p_copy_stream_to_peer(
                            uc.clique,
                            uc.kv(region),
                            uc.lane_backend,
                            uc.peer_region(uc.rank, region),
                            uc.lane_backend,
                            kv_bf16_bytes,
                            stream,
                            None,
                        )?;
                    }
                }
                if uc.cfg.p2p_fp8 {
                    let half_aux = (uc.slot_cap_bytes / 2) & !255;
                    let my_recv_k = uc.peer_region(uc.rank, 7);
                    let my_recv_v =
                        (uc.peer_region(uc.rank, 7) as *mut u8).add(half_aux) as *mut c_void;
                    dk_p2p_unpack_fp8_to_bf16_checked(
                        my_recv_k,
                        uc.kv(nxt_k_reg),
                        s_ring * dkv_local,
                        dkv_local,
                        b,
                        s_ring,
                        hkv_local,
                        head_dim,
                        stream,
                    );
                    dk_p2p_unpack_fp8_to_bf16_checked(
                        my_recv_v,
                        uc.kv(nxt_v_reg),
                        s_ring * dkv_local,
                        dkv_local,
                        b,
                        s_ring,
                        hkv_local,
                        head_dim,
                        stream,
                    );
                    // Ensure region 7 is completely consumed before `step + 1` writes into it!
                    if step + 2 < r_deg {
                        dk_mgpu_system_barrier(
                            bar_seq,
                            bar_ready,
                            uc.rank as i32,
                            world_size as i32,
                            stream,
                        );
                        uc.met()?;
                    }
                }
            }
        }
    }

    // Reverse Ulysses `heads -> seq` scatter when `u_deg > 1`.
    if u_deg > 1 {
        let mut u_out_peers = [std::ptr::null_mut(); 8];
        let out_slot = if uc.cfg.peer_slots() == 4 { 3 } else { 5 };
        for u in 0..u_deg {
            let g = ring_idx * u_deg + u;
            u_out_peers[u] = uc.peer_region(g, out_slot);
        }
        if !uc.cfg.p2p_fp8 {
            dk_ulysses_scatter_heads_to_seq_p2p_bf16(
                uc.u_attn_bf16 as *const c_void,
                u_out_peers.as_ptr(),
                (s_local * d_full) as i64,
                d_full as i64,
                u_idx as i32,
                u_deg as i32,
                b as i32,
                s_local as i32,
                hq_local as i32,
                head_dim as i32,
                stream,
            );
            dk_mgpu_system_barrier(bar_seq, bar_ready, uc.rank as i32, world_size as i32, stream);
            uc.met()?;
            let my_out = uc.peer_region(uc.rank, out_slot);
            if out != my_out {
                dk_copy_2d_strided_bf16(
                    my_out as *const c_void,
                    (s_local * d_full) as i64,
                    d_full as i64,
                    out,
                    o_stride_b as i64,
                    o_stride_s as i64,
                    b as i32,
                    s_local as i32,
                    d_full as i32,
                    stream,
                );
            }
        } else {
            dk_ulysses_scatter_heads_to_seq_p2p_fp8_checked(
                uc.u_attn_bf16 as *const c_void,
                u_out_peers.as_ptr(),
                u_idx,
                u_deg,
                b,
                s_local,
                hq_local,
                head_dim,
                stream,
            );
            dk_mgpu_system_barrier(bar_seq, bar_ready, uc.rank as i32, world_size as i32, stream);
            uc.met()?;
            dk_p2p_unpack_fp8_to_bf16_checked(
                uc.peer_region(uc.rank, 5),
                out,
                o_stride_b,
                o_stride_s,
                b,
                s_local,
                hq,
                head_dim,
                stream,
            );
            // Finish reading the output before peers reuse the workspace.
            dk_mgpu_system_barrier(bar_seq, bar_ready, uc.rank as i32, world_size as i32, stream);
            uc.met()?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_usp2d_attention_bf16(
    q: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    k: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    v: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    out: *mut c_void,
    b: usize,
    s_local: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    usp: Option<&Usp2dAttentionContext<'_>>,
) -> Result<()> {
    let o_stride_s = hq * head_dim;
    let o_stride_b = s_local * o_stride_s;
    exec_usp2d_attention_bf16_strided_out(
        q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out,
        o_stride_b, o_stride_s, b, s_local, hq, hkv, head_dim, is_causal, usp,
    )
}

/// One rank's part of a sequence-split pass: the tokens it holds and where it meets the
/// other ranks.
///
/// Dropped before `finish`, by an early return or a panic, it marks the rank failed, which
/// ends the waits of its peers, and drains the rank's device. A rank that holds something
/// its queued work reads, such as a weight lease, moves this into a binding declared after
/// it, so the drain comes first.
pub struct SequenceRank<'a> {
    pub rank: usize,
    pub clique: &'a MultiGpuCommClique,
    pub config: Usp2dConfig,
    /// Tokens of the whole sequence, without the padding that makes every rank's share
    /// the same length.
    pub tokens: usize,
    rendezvous: &'a RankRendezvous,
    pass: RankPassGuard<'a>,
}

impl<'a> SequenceRank<'a> {
    /// Tokens each rank runs, padding included.
    pub fn local(&self) -> usize {
        self.config.partition_seq(self.tokens).1
    }

    /// The first token of the sequence this rank holds.
    pub fn first(&self) -> usize {
        self.rank * self.local()
    }

    /// How many of this rank's tokens are not padding.
    pub fn valid(&self) -> usize {
        self.tokens.saturating_sub(self.first()).min(self.local())
    }

    /// This rank's share of a sequence of `first` tokens of one stream and then tokens
    /// of another. Refuses a sequence that leaves a rank without a token of either.
    pub fn stream_share(&self, first: usize) -> Result<StreamShare> {
        let second = self.tokens.checked_sub(first).context("Invalid stream length")?;
        for rank in 0..self.config.world_size() {
            let share = self.config.stream_share(first, second, rank);
            if share.first.is_empty() || share.second.is_empty() {
                bail!(
                    "{first} and {second} tokens leave one of {} ranks without a token of both",
                    self.config.world_size()
                );
            }
        }
        Ok(self.config.stream_share(first, second, self.rank))
    }

    /// Refuses a sequence so short that a rank would hold padding alone.
    pub fn ensure_every_rank_holds_tokens(&self) -> Result<()> {
        let ranks = self.config.world_size();
        if self.local() * (ranks - 1) >= self.tokens {
            bail!("{} tokens leave one of {ranks} ranks without a token", self.tokens);
        }
        Ok(())
    }

    /// Returns once every rank has called it, or with an error as soon as one has failed.
    /// The ranks meet before any of them waits in a kernel for another.
    pub fn meet(&self) -> Result<()> {
        self.rendezvous.wait()
    }

    /// The state this rank's attention exchanges through. It creates the events Ring
    /// needs, so a rank makes it before it meets the others.
    pub fn attention<'b>(
        &self,
        backend: &'b Arc<CudaBackend>,
        ws_base: *mut u8,
        layout: &Usp2dScratchLayout,
    ) -> Result<Usp2dAttentionContext<'b>>
    where
        'a: 'b,
    {
        Usp2dAttentionContext::new(
            self.clique,
            backend,
            self.config,
            self.rank,
            self.tokens,
            ws_base,
            layout,
        )
    }

    /// `attention` for a rank that holds its `stream_share` of a sequence that begins
    /// with `first` tokens of one stream. BF16 Ulysses hands every head its keys in the
    /// order of the streams, so its sums are the sums of one rank. Ring and FP8 round
    /// differently from one rank whatever the order, and keep the order of the ranks.
    pub fn stream_attention<'b>(
        &self,
        backend: &'b Arc<CudaBackend>,
        ws_base: *mut u8,
        layout: &Usp2dScratchLayout,
        first: usize,
    ) -> Result<Usp2dAttentionContext<'b>>
    where
        'a: 'b,
    {
        let context = self.attention(backend, ws_base, layout)?;
        if self.config.ring_degree != 1 || self.config.p2p_fp8 {
            return Ok(context);
        }
        context.with_stream_shares(first)
    }

    /// Ends the rank's pass without the failure signal.
    pub fn finish(self) {
        self.pass.finish();
    }
}

/// The attention every block of a sequence-split pass runs: the exchange over the whole
/// sequence, and the calls each rank makes by itself with its tokens as queries.
#[derive(Clone, Copy, Debug)]
pub struct SequenceAttention<'a> {
    pub heads: usize,
    pub key_heads: usize,
    pub head_dim: usize,
    /// The site and the number of keys of each call a rank makes by itself, as Wan's
    /// over its text and image.
    pub local: &'a [(AttentionSite, usize)],
}

impl SequenceAttention<'_> {
    /// The calls of one block on every rank of `clique`, for
    /// `AttentionStepContext::for_exchange`.
    fn calls(&self, clique: &MultiGpuCommClique, config: Usp2dConfig, tokens: usize) -> Vec<PassAttention> {
        let (_, local, ring) = config.partition_seq(tokens);
        let heads_of = |all: usize| all / config.ulysses_degree;
        (0..clique.world_size())
            .flat_map(|rank| {
                let scratch = clique.backend(rank).workspace_ptr_and_cap().1;
                let call = PassAttention {
                    site: AttentionSite::Exchange,
                    rank,
                    partial: config.ring_degree > 1,
                    queries: ring,
                    keys: ring,
                    heads: heads_of(self.heads),
                    key_heads: heads_of(self.key_heads),
                    head_dim: self.head_dim,
                    scratch,
                };
                let alone = self.local.iter().map(move |&(site, keys)| PassAttention {
                    site,
                    partial: false,
                    queries: local,
                    keys,
                    heads: self.heads,
                    key_heads: self.key_heads,
                    ..call
                });
                std::iter::once(call).chain(alone)
            })
            .collect()
    }
}

/// Runs one sequence-split pass over `tokens` tokens and the model's `blocks` blocks:
/// `run` once for each rank of `clique`, with that rank's lane, on a thread bound to the
/// rank's device that carries the caller's cancellation probe and attention step. `run`
/// ends with `SequenceRank::finish`.
///
/// The exchange runs attention kernels of its own on shares of the heads and tokens, so
/// of the methods a schedule can ask for it runs only those it has a kernel for. Before
/// any rank starts, `AttentionStepContext::for_exchange` settles the schedule for every
/// block of the pass from `attention`, the calls each block makes on each rank: what
/// every rank runs inside the exchange and what the schedule reports for it, or the
/// refusal of a required method that some rank could not run, in the exchange or in a
/// call the rank makes by itself. Attention a rank runs outside the exchange, as Wan's
/// over its text and image, keeps the schedule.
///
/// Returns what each rank returned, in rank order, for `settle_rank_pass`.
pub fn run_sequence_ranks<L: Send, T: Send>(
    clique: &MultiGpuCommClique,
    config: Usp2dConfig,
    tokens: usize,
    blocks: usize,
    attention: SequenceAttention<'_>,
    lanes: impl IntoIterator<Item = L>,
    run: impl Fn(SequenceRank<'_>, L) -> Result<T> + Sync,
) -> Result<Vec<Result<T>>> {
    config.ensure_runs_in(clique)?;
    let exchange = if config.ring_degree > 1 { "ring" } else { "ulysses" };
    let calls = attention.calls(clique, config, tokens);
    let attention_step =
        crate::current_attention_step_context().for_exchange(blocks, tokens, exchange, &calls)?;
    let rendezvous = RankRendezvous::new(clique.world_size());
    Ok(std::thread::scope(|s| {
        let (rendezvous, run) = (&rendezvous, &run);
        let handles: Vec<_> = lanes
            .into_iter()
            .enumerate()
            .map(|(rank, lane)| {
                let attention_step = attention_step.clone();
                let run_rank = move || {
                    let pass = RankPassGuard::new(clique, rendezvous, rank);
                    let _attention = attention_step.install();
                    clique.backend(rank).bind_thread();
                    run(SequenceRank { rank, clique, config, tokens, rendezvous, pass }, lane)
                };
                s.spawn(dinkster_hal::inherit_cancel_probe(run_rank))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| match handle.join() {
                Ok(result) => result,
                Err(_) => bail!("A rank of a sequence-split pass panicked"),
            })
            .collect()
    }))
}

/// What every rank of a pass returned, in rank order, once the ranks have been joined.
/// When one failed, the group is drained and then `drained` runs, where the caller gives
/// up scratch that queued work could still have read. The error is the original failure
/// rather than a peer's notice that it stopped waiting.
pub fn settle_rank_pass<T>(
    clique: &MultiGpuCommClique,
    results: Vec<Result<T>>,
    drained: impl FnOnce(),
) -> Result<Vec<T>> {
    if results.iter().all(Result::is_ok) {
        return results.into_iter().collect();
    }
    clique.reset_sequences_sync()?;
    drained();
    let cause = results
        .into_iter()
        .filter_map(Result::err)
        .find(|err| !err.is::<PeerRankFailedError>());
    Err(cause.unwrap_or_else(|| PeerRankFailedError.into()))
}

// ============================================================================
// 4. Universal Multi-GPU Chunk / Tile / Window Workgroup Scatter-Gather
// ============================================================================

/// Dynamically schedules `num_items` independent work items (temporal video VAE chunks, spatial
/// tiles, or DiT context windows) across `workers.len()` GPU `(ModelRef, &mut ExecutionContext)`
/// lanes sharing `1x` `Arc<SharedHostWeights>`, returning outputs in deterministic item order
/// `0..num_items` with rank failure propagation.
pub fn run_parallel_work_items<'m, 'c, M, Out, F>(
    workers: &mut [(&'m M, &'c mut ExecutionContext)],
    num_items: usize,
    eval_item: F,
) -> Result<Vec<Out>>
where
    M: Sync,
    Out: Send,
    F: Fn(usize, usize, &M, &mut ExecutionContext) -> Result<Out> + Sync,
{
    if workers.is_empty() {
        bail!("run_parallel_work_items requires at least 1 GPU worker");
    }
    if num_items == 0 {
        return Ok(Vec::new());
    }
    if workers.len() == 1 || num_items == 1 {
        let (m0, ctx0) = &mut workers[0];
        let mut out = Vec::with_capacity(num_items);
        for item_idx in 0..num_items {
            out.push(eval_item(0, item_idx, m0, ctx0)?);
        }
        return Ok(out);
    }

    let next_idx = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let results: Vec<std::sync::Mutex<Option<Out>>> =
        (0..num_items).map(|_| std::sync::Mutex::new(None)).collect();

    let worker_errs: Vec<Result<()>> = std::thread::scope(|s| {
        let next_ref = &next_idx;
        let fail_ref = &failed;
        let res_ref = &results;
        let eval_ref = &eval_item;
        let mut handles = Vec::with_capacity(workers.len());
        for (rank, (model_ref, ctx_ref)) in workers.iter_mut().enumerate() {
            let m = *model_ref;
            let c: &mut ExecutionContext = *ctx_ref;
            handles.push(s.spawn(move || -> Result<()> {
                c.backend().bind_thread();
                loop {
                    if fail_ref.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    let item = next_ref.fetch_add(1, Ordering::Relaxed);
                    if item >= num_items {
                        return Ok(());
                    }
                    match eval_ref(rank, item, m, c) {
                        Ok(val) => {
                            *res_ref[item].lock().unwrap() = Some(val);
                        }
                        Err(e) => {
                            fail_ref.store(true, Ordering::Release);
                            return Err(e);
                        }
                    }
                }
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(r) => r,
                Err(_) => bail!("Multi-GPU parallel workgroup worker panicked"),
            })
            .collect()
    });

    for r in worker_errs {
        r?;
    }

    let mut ordered = Vec::with_capacity(num_items);
    for (idx, slot) in results.into_iter().enumerate() {
        let Some(v) = slot.into_inner().unwrap() else {
            bail!("run_parallel_work_items: missing result for item {idx}");
        };
        ordered.push(v);
    }
    Ok(ordered)
}
