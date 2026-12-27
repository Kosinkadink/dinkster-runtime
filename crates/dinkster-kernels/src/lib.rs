//! Fused Multi-Backend GPU Kernel Bindings (`dinkster-kernels`).
//!
//! Dispatches all kernel entry points at runtime in `O(1)` (`~0.3 ns`) through the active
//! thread's [`KernelVtable`] (`dinkster_hal::active_thread_backend_kind`), allowing `cuda`,
//! `rocm`, `xpu`, `metal`, and `vulkan` backends to compile additively into a single binary.

use anyhow::{bail, Result};
use std::ffi::c_void;

mod attention_schedule;
pub use attention_schedule::{
    exchange_attention, exchange_ck_int8_attn_bf16, AttentionSchedule, AttentionSite,
    ExchangeAttention, ExchangePlan, ExchangeRecord, PassAttention,
};

pub mod dispatch;
pub use dispatch::*;

pub mod cpu;

pub mod trace;

pub mod vtable;
pub use vtable::{active_kernel_vtable, kernel_vtable_for, KernelVtable};

/// Execute a packed Tela projection. All buffers must remain valid through stream completion.
pub unsafe fn dk_tela_w4a8(params: &vtable::TelaW4A8, stream: *mut c_void) -> Result<()> {
    let table = active_kernel_vtable();
    let Some(run) = table.tela_w4a8 else {
        bail!("Tela W4A8 unavailable on {:?}", table.kind);
    };
    trace::note("dk_tela_w4a8");
    let rc = run(params, stream);
    if rc != 0 {
        bail!("Tela W4A8 failed on {:?} with code {rc}", table.kind);
    }
    Ok(())
}

/// Draw from the full vocabulary using the current generation's token history.
/// All pointers must belong to the active backend and remain valid through stream completion.
pub unsafe fn dk_llm_sample_sorted(params: &vtable::TokenSampling, stream: *mut c_void) -> Result<()> {
    let table = active_kernel_vtable();
    let Some(draw) = table.sample_sorted else {
        bail!("Token penalties and minimum probability are unavailable on {:?}", table.kind);
    };
    trace::note("dk_llm_sample_sorted");
    let rc = draw(params, stream);
    if rc != 0 {
        bail!("Token sampling failed on {:?} with code {rc}", table.kind);
    }
    Ok(())
}

#[cfg(dk_has_metal_kernels)]
#[path = "../metal/mod.rs"]
pub mod metal;

#[cfg(feature = "xpu")]
#[path = "../xpu/mod.rs"]
pub mod xpu;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputAct {
    None = 0,
    SwiGlu = 1,
    RmsNorm = 2,
    GeluTanh = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpilogueMode {
    None = 0,
    SegmentedGate = 1,
    ChannelScale = 2,
    AddResidual = 3,
    UniformGateBf16 = 4,
    /// `out = residual + linear`, the linear output kept in FP32 so the sum is rounded to the
    /// output dtype once. An adapter's product placed in `residual` survives this add even
    /// when it is smaller than the output dtype's spacing.
    AddBeforeRound = 5,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn cutlass_int8_selected_config(m: i64, n: i64, k: i64) -> i32 {
    crate::trace::note("cutlass_int8_selected_config");
    (active_kernel_vtable().cutlass_int8_selected_config)(m, n, k)
}

/// Bytes CUTLASS kernels have allocated for themselves since the process started, because
/// the workspace set with `dk_set_cutlass_workspace` was missing or too small. Device
/// memory taken this way does not come from the device's memory pool.
pub fn cutlass_fallback_workspace_bytes() -> u64 {
    unsafe { (kernel_vtable_for(dinkster_hal::BackendKind::Cuda).dk_cutlass_fallback_workspace_bytes)() }
}

/// The largest workspace the CUTLASS launches made by `launches` would ask for, in bytes.
/// Nothing is launched: each call in `launches` returns `true` without queueing work. `0`
/// without CUDA kernels.
pub fn cutlass_workspace_bytes(launches: impl FnOnce()) -> usize {
    let vt = active_kernel_vtable();
    if vt.kind != dinkster_hal::BackendKind::Cuda {
        return 0;
    }
    unsafe {
        (vt.dk_cutlass_workspace_probe_begin)();
        launches();
        (vt.dk_cutlass_workspace_probe_end)()
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_set_cutlass_workspace(ptr: *mut c_void, cap: usize) {
    crate::trace::note("dk_set_cutlass_workspace");
    (active_kernel_vtable().dk_set_cutlass_workspace)(ptr, cap)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn launch_cutlass_int8_dequant(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool {
    crate::trace::note("launch_cutlass_int8_dequant");
    (active_kernel_vtable().launch_cutlass_int8_dequant)(a, b, xs, ws, bias, d, m, n, k, out_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn launch_cutlass_int8_dequant_residual(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, rscale: *const c_void, resid: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool {
    crate::trace::note("launch_cutlass_int8_dequant_residual");
    (active_kernel_vtable().launch_cutlass_int8_dequant_residual)(a, b, xs, ws, bias, rscale, resid, d, m, n, k, out_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn launch_quantize_int8_rowwise_convrot64_kernel(input: *const c_void, output: *mut c_void, scales: *mut c_void, num_rows: i64, num_cols: i64, group_size: i32, input_dtype_code: i32, stochastic: bool, act_code: i32, seed: u64, act_weight: *const c_void, act_eps: f32, stream: *mut c_void) {
    crate::trace::note("launch_quantize_int8_rowwise_convrot64_kernel");
    (active_kernel_vtable().launch_quantize_int8_rowwise_convrot64_kernel)(input, output, scales, num_rows, num_cols, group_size, input_dtype_code, stochastic, act_code, seed, act_weight, act_eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn launch_quant_qk_per_thread_int8(q: *const c_void, q_int8: *mut c_void, q_scale: *mut c_void, k: *const c_void, k_int8: *mut c_void, k_scale: *mut c_void, b: i32, h_q: i32, lq: i32, h_kv: i32, lk: i32, c: i32, blkq: i32, warpq: i32, blkk: i32, warpk: i32, q_stride_b: i64, q_stride_h: i64, q_stride_n: i64, k_stride_b: i64, k_stride_h: i64, k_stride_n: i64, input_dtype_code: i32, anchor_indices: *mut c_void, stream: *mut c_void) {
    crate::trace::note("launch_quant_qk_per_thread_int8");
    (active_kernel_vtable().launch_quant_qk_per_thread_int8)(q, q_int8, q_scale, k, k_int8, k_scale, b, h_q, lq, h_kv, lk, c, blkq, warpq, blkk, warpk, q_stride_b, q_stride_h, q_stride_n, k_stride_b, k_stride_h, k_stride_n, input_dtype_code, anchor_indices, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn launch_quant_v_int8_kernel(v: *const c_void, out: *mut c_void, scale: *mut c_void, b: i32, h: i32, n: i32, d: i32, padded_n: i32, sb: i64, sh: i64, sn: i64, input_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("launch_quant_v_int8_kernel");
    (active_kernel_vtable().launch_quant_v_int8_kernel)(v, out, scale, b, h, n, d, padded_n, sb, sh, sn, input_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn launch_sage_attn_kernel(q: *const c_void, k: *const c_void, v: *const c_void, o: *mut c_void, q_scale: *const c_void, k_scale: *const c_void, v_scale: *const c_void, mask: *const c_void, mask_stride_b: i64, mask_stride_h: i64, mask_stride_q: i64, mask_stride_k: i64, mask_dtype_code: i32, cta_k: i32, b: i32, lq: i32, lk: i32, h_q: i32, h_kv: i32, d: i32, q_st_bz: i64, q_st_n: i32, q_st_h: i64, k_st_bz: i64, k_st_n: i32, k_st_h: i64, v_st_bz: i64, v_st_h: i64, v_st_d: i32, o_st_bz: i64, o_st_n: i32, o_st_h: i64, sm_scale: f32, output_dtype_code: i32, stream: *mut c_void, mask_tile_bias: *const f32) {
    crate::trace::note("launch_sage_attn_kernel");
    (active_kernel_vtable().launch_sage_attn_kernel)(q, k, v, o, q_scale, k_scale, v_scale, mask, mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k, mask_dtype_code, cta_k, b, lq, lk, h_q, h_kv, d, q_st_bz, q_st_n, q_st_h, k_st_bz, k_st_n, k_st_h, v_st_bz, v_st_h, v_st_d, o_st_bz, o_st_n, o_st_h, sm_scale, output_dtype_code, stream, mask_tile_bias)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn sol_attn_plan(batch: i32, seq_len: i32, key_len: i32, num_heads: i32, n_tok: i32, out: *mut i64, cap: i32) -> i32 {
    crate::trace::note("sol_attn_plan");
    (active_kernel_vtable().sol_attn_plan)(batch, seq_len, key_len, num_heads, n_tok, out, cap)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn sol_producer_begin(workspace: *mut c_void, batch: i32, seq_len: i32, num_heads: i32, n_tok: i32, stream: *mut c_void) {
    crate::trace::note("sol_producer_begin");
    (active_kernel_vtable().sol_producer_begin)(workspace, batch, seq_len, num_heads, n_tok, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn sol_producer_chunk(workspace: *mut c_void, qkv: *const c_void, fab: *const c_void, qw: *const c_void, kw: *const c_void, kmean: *const c_void, vscale: *const c_void, blen: *const c_void, rope_eps: f32, rot_dim: i32, split_half: bool, t0: i32, m: i32, batch: i32, seq_len: i32, num_heads: i32, n_tok: i32, stream: *mut c_void, staging: *mut c_void) {
    crate::trace::note("sol_producer_chunk");
    (active_kernel_vtable().sol_producer_chunk)(workspace, qkv, fab, qw, kw, kmean, vscale, blen, rope_eps, rot_dim, split_half, t0, m, batch, seq_len, num_heads, n_tok, stream, staging)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn launch_sol_attn_core(workspace: *mut c_void, out: *mut c_void, vscale: *const c_void, kmean_next: *mut c_void, vamax_out: *mut c_void, blen: *const c_void, tail: i32, batch: i32, seq_len: i32, num_heads: i32, tau: f32, scale: f32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32) {
    crate::trace::note("launch_sol_attn_core");
    (active_kernel_vtable().launch_sol_attn_core)(workspace, out, vscale, kmean_next, vamax_out, blen, tail, batch, seq_len, num_heads, tau, scale, sink_start, sink_end, sink_q_start, sink_q_end, n_tok, stream, order, topk_count)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn launch_sol_attn(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, key_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, key_bias: *const c_void, blen: *const c_void, tail: i32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, q_offset: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32) {
    crate::trace::note("launch_sol_attn");
    (active_kernel_vtable().launch_sol_attn)(q, k, v, out, workspace, batch, seq_len, key_len, num_heads, head_dim, elem, tau, scale, key_bias, blen, tail, sink_start, sink_end, sink_q_start, sink_q_end, q_offset, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h, n_tok, stream, order, topk_count)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn launch_sol_attn_strided(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, key_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, key_bias: *const c_void, blen: *const c_void, tail: i32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, q_offset: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, os_b: i64, os_t: i64, os_h: i64, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32) {
    crate::trace::note("launch_sol_attn_strided");
    (active_kernel_vtable().launch_sol_attn_strided)(q, k, v, out, workspace, batch, seq_len, key_len, num_heads, head_dim, elem, tau, scale, key_bias, blen, tail, sink_start, sink_end, sink_q_start, sink_q_end, q_offset, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h, os_b, os_t, os_h, n_tok, stream, order, topk_count)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn spark_attn_workspace_bytes(batch: i32, seq_len: i32, num_heads: i32) -> usize {
    crate::trace::note("spark_attn_workspace_bytes");
    (active_kernel_vtable().spark_attn_workspace_bytes)(batch, seq_len, num_heads)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn launch_spark_attn_strided(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, sink_blocks: i32, topk_count: i32, enable_reblock: i32, enable_reweight: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, os_b: i64, os_t: i64, os_h: i64, stream: *mut c_void) {
    crate::trace::note("launch_spark_attn_strided");
    (active_kernel_vtable().launch_spark_attn_strided)(q, k, v, out, workspace, batch, seq_len, num_heads, head_dim, elem, tau, scale, sink_blocks, topk_count, enable_reblock, enable_reweight, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h, os_b, os_t, os_h, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_prewarm_ck_int8() {
    crate::trace::note("dk_prewarm_ck_int8");
    (active_kernel_vtable().dk_prewarm_ck_int8)()
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_cast_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_cast_f32_to_bf16");
    (active_kernel_vtable().dk_cast_f32_to_bf16)(src, dst, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_cast_bf16_to_f32");
    (active_kernel_vtable().dk_cast_bf16_to_f32)(src, dst, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_cast_f32_to_f16");
    (active_kernel_vtable().dk_cast_f32_to_f16)(src, dst, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_cast_f16_to_f32");
    (active_kernel_vtable().dk_cast_f16_to_f32)(src, dst, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_cast_f16_to_bf16(src: *const c_void, dst: *mut c_void, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_cast_f16_to_bf16");
    (active_kernel_vtable().dk_cast_f16_to_bf16)(src, dst, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_transpose_to_f32(src: *const c_void, dst: *mut f32, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_transpose_to_f32");
    (active_kernel_vtable().dk_transpose_to_f32)(src, dst, rows, cols, dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_transpose_to_bf16(src: *const c_void, dst: *mut c_void, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_transpose_to_bf16");
    (active_kernel_vtable().dk_transpose_to_bf16)(src, dst, rows, cols, dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_transpose_from_bf16(src_bf16: *const c_void, dst: *mut c_void, rows: i64, cols: i64, out_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_transpose_from_bf16");
    (active_kernel_vtable().dk_transpose_from_bf16)(src_bf16, dst, rows, cols, out_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_strided_rms_split_rope_bf16(src: *const c_void, src_stride: i64, rms_w_bf16: *const c_void, cos_table: *const f32, sin_table: *const f32, dst: *mut c_void, rows: i64, dim: i64, heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_strided_rms_split_rope_bf16");
    (active_kernel_vtable().dk_strided_rms_split_rope_bf16)(src, src_stride, rms_w_bf16, cos_table, sin_table, dst, rows, dim, heads, head_dim, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_uniform_gated_residual_bf16(x: *mut c_void, branch: *const c_void, gate_bf16: *const c_void, rows: i64, dim: i64, stream: *mut c_void) {
    crate::trace::note("dk_uniform_gated_residual_bf16");
    (active_kernel_vtable().dk_uniform_gated_residual_bf16)(x, branch, gate_bf16, rows, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_ltx_audio_patchify_to_bf16(src: *const c_void, dst_bf16: *mut c_void, aud_t: i64, in_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_ltx_audio_patchify_to_bf16");
    (active_kernel_vtable().dk_ltx_audio_patchify_to_bf16)(src, dst_bf16, aud_t, in_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_ltx_audio_unpatchify_from_bf16(src_bf16: *const c_void, dst: *mut c_void, aud_t: i64, out_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_ltx_audio_unpatchify_from_bf16");
    (active_kernel_vtable().dk_ltx_audio_unpatchify_from_bf16)(src_bf16, dst, aud_t, out_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_h3_patchify_video_to_f32(src: *const c_void, dst_f32: *mut f32, vid_t: i32, orig_h: i32, orig_w: i32, in_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_h3_patchify_video_to_f32");
    (active_kernel_vtable().dk_h3_patchify_video_to_f32)(src, dst_f32, vid_t, orig_h, orig_w, in_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_h3_unpatchify_neg_video_from_f32(src_f32: *const f32, dst: *mut c_void, vid_t: i32, orig_h: i32, orig_w: i32, out_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_h3_unpatchify_neg_video_from_f32");
    (active_kernel_vtable().dk_h3_unpatchify_neg_video_from_f32)(src_f32, dst, vid_t, orig_h, orig_w, out_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_h3_pack_audio_to_f32(src: *const c_void, dst_f32: *mut f32, aud_t: i32, in_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_h3_pack_audio_to_f32");
    (active_kernel_vtable().dk_h3_pack_audio_to_f32)(src, dst_f32, aud_t, in_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_h3_unpack_neg_audio_from_f32(src_f32: *const f32, dst: *mut c_void, aud_t: i32, out_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_h3_unpack_neg_audio_from_f32");
    (active_kernel_vtable().dk_h3_unpack_neg_audio_from_f32)(src_f32, dst, aud_t, out_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_silu_f32");
    (active_kernel_vtable().dk_silu_f32)(x, y, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_silu_bf16");
    (active_kernel_vtable().dk_silu_bf16)(x, y, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_gelu_tanh_bf16");
    (active_kernel_vtable().dk_gelu_tanh_bf16)(x, y, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gelu_tanh_f16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_gelu_tanh_f16");
    (active_kernel_vtable().dk_gelu_tanh_f16)(x, y, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_scale_shift_segmented_bf16(x: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, stream: *mut c_void) {
    crate::trace::note("dk_scale_shift_segmented_bf16");
    (active_kernel_vtable().dk_scale_shift_segmented_bf16)(x, shift_table, scale_table, seg_ids, out, rows, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_apply_head_sigmoid_gate_bf16(out: *mut c_void, gate_logits: *const c_void, rows: i64, heads: i32, head_dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_apply_head_sigmoid_gate_bf16");
    (active_kernel_vtable().dk_apply_head_sigmoid_gate_bf16)(out, gate_logits, rows, heads, head_dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_rope_per_head_bf16(x: *mut c_void, cos_table: *const f32, sin_table: *const f32, rows: i64, heads: i32, head_dim: i32, split_pe: i32, stream: *mut c_void) {
    crate::trace::note("dk_rope_per_head_bf16");
    (active_kernel_vtable().dk_rope_per_head_bf16)(x, cos_table, sin_table, rows, heads, head_dim, split_pe, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_swiglu_bf16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void) {
    crate::trace::note("dk_swiglu_bf16");
    (active_kernel_vtable().dk_swiglu_bf16)(x, out, rows, half_dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_swiglu_f16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void) {
    crate::trace::note("dk_swiglu_f16");
    (active_kernel_vtable().dk_swiglu_f16)(x, out, rows, half_dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_add_inplace_bf16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_add_inplace_bf16");
    (active_kernel_vtable().dk_add_inplace_bf16)(dst, src, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_add_inplace_f16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_add_inplace_f16");
    (active_kernel_vtable().dk_add_inplace_f16)(dst, src, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_add_inplace_f32");
    (active_kernel_vtable().dk_add_inplace_f32)(dst, src, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gated_residual_segmented_bf16(x: *mut c_void, branch: *const c_void, gate_table: *const f32, seg_ids: *const i32, rows: i64, dim: i64, stream: *mut c_void) {
    crate::trace::note("dk_gated_residual_segmented_bf16");
    (active_kernel_vtable().dk_gated_residual_segmented_bf16)(x, branch, gate_table, seg_ids, rows, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_scaled_residual_f16(x: *mut c_void, branch: *const c_void, scale: *const f32, rows: i64, dim: i64, stream: *mut c_void) {
    crate::trace::note("dk_scaled_residual_f16");
    (active_kernel_vtable().dk_scaled_residual_f16)(x, branch, scale, rows, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_rms_norm_bf16(x: *const c_void, w_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void) {
    crate::trace::note("dk_rms_norm_bf16");
    (active_kernel_vtable().dk_rms_norm_bf16)(x, w_bf16, out, rows, dim, eps, add_one, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_rms_norm_f16(x: *const c_void, w_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void) {
    crate::trace::note("dk_rms_norm_f16");
    (active_kernel_vtable().dk_rms_norm_f16)(x, w_f16, out, rows, dim, eps, add_one, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_layer_norm_bf16(x: *const c_void, w_bf16: *const c_void, b_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_layer_norm_bf16");
    (active_kernel_vtable().dk_layer_norm_bf16)(x, w_bf16, b_bf16, out, rows, dim, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_layer_norm_f16(x: *const c_void, w_f16: *const c_void, b_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_layer_norm_f16");
    (active_kernel_vtable().dk_layer_norm_f16)(x, w_f16, b_f16, out, rows, dim, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_layer_norm_f32(x: *const f32, w: *const f32, b: *const f32, out: *mut f32, rows: i64, dim: i64, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_layer_norm_f32");
    (active_kernel_vtable().dk_layer_norm_f32)(x, w, b, out, rows, dim, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_rms_adaln_segmented_bf16(x: *const c_void, norm_w_bf16: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, eps: f32, out_is_f32: i32, stream: *mut c_void) {
    crate::trace::note("dk_rms_adaln_segmented_bf16");
    (active_kernel_vtable().dk_rms_adaln_segmented_bf16)(x, norm_w_bf16, shift_table, scale_table, seg_ids, out, rows, dim, eps, out_is_f32, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_qk_rms_rope_split_half_bf16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) {
    crate::trace::note("dk_qk_rms_rope_split_half_bf16");
    (active_kernel_vtable().dk_qk_rms_rope_split_half_bf16)(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_qk_rms_rope_split_half_f16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) {
    crate::trace::note("dk_qk_rms_rope_split_half_f16");
    (active_kernel_vtable().dk_qk_rms_rope_split_half_f16)(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_qk_rms_rope_split_half_f32(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) {
    crate::trace::note("dk_qk_rms_rope_split_half_f32");
    (active_kernel_vtable().dk_qk_rms_rope_split_half_f32)(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_qk_rms_rope_split_half_f32_w16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) {
    crate::trace::note("dk_qk_rms_rope_split_half_f32_w16");
    (active_kernel_vtable().dk_qk_rms_rope_split_half_f32_w16)(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_act_f32_split(x: *const f32, rms_w_bf16: *const c_void, col_scale_bf16: *const c_void, out_f32: *mut f32, hi_bf16: *mut c_void, lo_bf16: *mut c_void, rows: i64, k: i64, act_mode: i32, rms_eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_act_f32_split");
    (active_kernel_vtable().dk_act_f32_split)(x, rms_w_bf16, col_scale_bf16, out_f32, hi_bf16, lo_bf16, rows, k, act_mode, rms_eps, stream)
}

/// The input of a matrix product over FP32 activations as FP16: each row after its prologue
/// and its scale per column, as `dk_act_f32_split` computes them, times a power of two that
/// keeps every value of the row inside FP16. `row_scale[r]` is what the product of row `r`
/// is to be multiplied by.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_act_f32_to_scaled_f16(x: *const f32, rms_w_bf16: *const c_void, col_scale_bf16: *const c_void, out_f16: *mut c_void, row_scale: *mut f32, rows: i64, k: i64, act_mode: i32, rms_eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_act_f32_to_scaled_f16");
    (active_kernel_vtable().dk_act_f32_to_scaled_f16)(x, rms_w_bf16, col_scale_bf16, out_f16, row_scale, rows, k, act_mode, rms_eps, stream)
}

/// `dst[r, j] = row_scale[r] * src[r, j] + beta * dst[r, j] (+ bias[j])` over `m` rows of `n`
/// FP32 values; a row of `dst` starts `dst_stride` values after the one before.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_scale_rows_add_f32(src: *const f32, row_scale: *const f32, bias: *const f32, dst: *mut f32, dst_stride: i64, m: i64, n: i64, beta: f32, stream: *mut c_void) {
    crate::trace::note("dk_scale_rows_add_f32");
    (active_kernel_vtable().dk_scale_rows_add_f32)(src, row_scale, bias, dst, dst_stride, m, n, beta, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_flash_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32 {
    crate::trace::note("dk_flash_attn_bf16");
    (active_kernel_vtable().dk_flash_attn_bf16)(q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b, sq, skv, hq, hkv, head_dim, is_causal, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_flash_attn_f16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32 {
    crate::trace::note("dk_flash_attn_f16");
    (active_kernel_vtable().dk_flash_attn_f16)(q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b, sq, skv, hq, hkv, head_dim, is_causal, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_sdpa_f32(q: *const f32, k: *const f32, v: *const f32, out: *mut f32, b: i32, h: i32, s: i32, dh: i32, is_causal: i32, stream: *mut c_void) {
    crate::trace::note("dk_sdpa_f32");
    (active_kernel_vtable().dk_sdpa_f32)(q, k, v, out, b, h, s, dh, is_causal, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_has_cute_fa2() -> bool {
    crate::trace::note("dk_has_cute_fa2");
    (active_kernel_vtable().dk_has_cute_fa2)()
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_fa2_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_fa2_fwd");
    (active_kernel_vtable().dk_fa2_fwd)(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, b, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_fa2_splitkv_scratch_bytes(b: i32, hq: i32, head_dim: i32, max_splits: i32) -> usize {
    crate::trace::note("dk_fa2_splitkv_scratch_bytes");
    (active_kernel_vtable().dk_fa2_splitkv_scratch_bytes)(b, hq, head_dim, max_splits)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_fa2_splitkv_decode(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, kv_stride_b: i64, kv_stride_s: i64, kv_stride_h: i64, k_new: *const c_void, v_new: *const c_void, knew_stride_b: i64, knew_stride_s: i64, knew_stride_h: i64, cache_pos_dev: *const i32, out: *mut c_void, splitkv_scratch: *mut c_void, b: i32, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, num_splits_override: i32, is_bf16: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_fa2_splitkv_decode");
    (active_kernel_vtable().dk_fa2_splitkv_decode)(q, k_cache, v_cache, kv_stride_b, kv_stride_s, kv_stride_h, k_new, v_new, knew_stride_b, knew_stride_s, knew_stride_h, cache_pos_dev, out, splitkv_scratch, b, max_kv_len, hq, hkv, head_dim, num_splits_override, is_bf16, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_int8_gemv_convrot_fused(input: *const c_void, input_dtype_code: i32, act_code: i32, act_weight: *const c_void, act_eps: f32, weight: *const c_void, weight_scales: *const c_void, bias: *const c_void, has_bias: bool, output: *mut c_void, output_dtype_code: i32, n: i64, k: i64, weight_scale_size: i64, residual: *const c_void, stream: *mut c_void) -> bool {
    crate::trace::note("dk_int8_gemv_convrot_fused");
    (active_kernel_vtable().dk_int8_gemv_convrot_fused)(input, input_dtype_code, act_code, act_weight, act_eps, weight, weight_scales, bias, has_bias, output, output_dtype_code, n, k, weight_scale_size, residual, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_bf16_gemv_fused(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) {
    crate::trace::note("dk_bf16_gemv_fused");
    (active_kernel_vtable().dk_bf16_gemv_fused)(x_bf16, rms_w_bf16, rms_eps, weight_bf16, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gemv_fused_f32(x: *const c_void, x_is_f16: i32, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_f32: *const f32, out_f32: *mut f32, n: i32, k: i32, act_mode: i32, stream: *mut c_void) {
    crate::trace::note("dk_gemv_fused_f32");
    (active_kernel_vtable().dk_gemv_fused_f32)(x, x_is_f16, rms_w_bf16, rms_eps, weight_bf16, bias_bf16, residual_f32, out_f32, n, k, act_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_llm_embed_gather_bf16(weight: *const c_void, w_scales: *const f32, w_scale_is_scalar: i32, is_int8: i32, convrot_group_size: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_llm_embed_gather_bf16");
    (active_kernel_vtable().dk_llm_embed_gather_bf16)(weight, w_scales, w_scale_is_scalar, is_int8, convrot_group_size, token_ids_dev, out_bf16, num_tokens, vocab_size, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_llm_embed_gather_bf16_table_f32(weight_bf16: *const c_void, token_ids_dev: *const i32, out_f32: *mut f32, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_llm_embed_gather_bf16_table_f32");
    (active_kernel_vtable().dk_llm_embed_gather_bf16_table_f32)(weight_bf16, token_ids_dev, out_f32, num_tokens, vocab_size, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_qk_rms_rope_decode_bf16(q_ptr: *mut c_void, k_ptr: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void) {
    crate::trace::note("dk_qk_rms_rope_decode_bf16");
    (active_kernel_vtable().dk_qk_rms_rope_decode_bf16)(q_ptr, k_ptr, q_norm_w, k_norm_w, cos_table, sin_table, cache_pos_dev, h_q, h_k, head_dim, max_seq_len, eps, add_one, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_qkv_rms_rope_decode_f32_to_f16(qkv: *const f32, qkv_f16: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void) {
    crate::trace::note("dk_qkv_rms_rope_decode_f32_to_f16");
    (active_kernel_vtable().dk_qkv_rms_rope_decode_f32_to_f16)(qkv, qkv_f16, q_norm_w, k_norm_w, cos_table, sin_table, cache_pos_dev, h_q, h_k, head_dim, max_seq_len, eps, add_one, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_kv_cache_write_prefill_bf16(k_src: *const c_void, v_src: *const c_void, src_row_stride: i64, k_cache: *mut c_void, v_cache: *mut c_void, start_pos: i32, seq_len: i32, kv_width: i32, stream: *mut c_void) {
    crate::trace::note("dk_kv_cache_write_prefill_bf16");
    (active_kernel_vtable().dk_kv_cache_write_prefill_bf16)(k_src, v_src, src_row_stride, k_cache, v_cache, start_pos, seq_len, kv_width, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gqa_decode_fallback_bf16(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_gqa_decode_fallback_bf16");
    (active_kernel_vtable().dk_gqa_decode_fallback_bf16)(q, k_cache, v_cache, k_new, v_new, cache_pos_dev, out, max_kv_len, hq, hkv, head_dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gqa_decode_fallback_f16(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_gqa_decode_fallback_f16");
    (active_kernel_vtable().dk_gqa_decode_fallback_f16)(q, k_cache, v_cache, k_new, v_new, cache_pos_dev, out, max_kv_len, hq, hkv, head_dim, stream)
}

/// Bytes at the start of `dk_llm_decode_attn_f32`'s scratch that must be zero before its first
/// launch; each launch leaves them zero.
pub const DK_LLM_DECODE_ATTN_COUNTER_BYTES: usize = 4096;

/// A decode step's attention in one launch: the per-head norms and the rotation of the FP32
/// queries and new key at `*cache_pos_dev`, the new key and value appended to the FP16
/// caches, and the queries over the cache, written as FP32. Returns false, having done
/// nothing, where the backend or the kernel does not take the shape; the caller then runs
/// the steps one by one.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_llm_decode_attn_f32(qkv: *const f32, k_cache: *mut c_void, v_cache: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, out: *mut f32, scratch: *mut c_void, scratch_bytes: i64, max_kv_len: i32, h_q: i32, h_k: i32, head_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_llm_decode_attn_f32");
    (active_kernel_vtable().dk_llm_decode_attn_f32)(qkv, k_cache, v_cache, q_norm_w, k_norm_w, cos_table, sin_table, cache_pos_dev, out, scratch, scratch_bytes, max_kv_len, h_q, h_k, head_dim, eps, add_one, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_llm_sample_token_bf16(logits_bf16: *const c_void, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void) {
    crate::trace::note("dk_llm_sample_token_bf16");
    (active_kernel_vtable().dk_llm_sample_token_bf16)(logits_bf16, sampler_scratch_dev, cur_tok_dev, gen_ids_dev, step_idx_dev, cache_pos_dev, rng_state_dev, vocab_size, max_steps, do_sample, temperature, top_k, top_p, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_llm_sample_token_f32(logits: *const f32, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void) {
    crate::trace::note("dk_llm_sample_token_f32");
    (active_kernel_vtable().dk_llm_sample_token_f32)(logits, sampler_scratch_dev, cur_tok_dev, gen_ids_dev, step_idx_dev, cache_pos_dev, rng_state_dev, vocab_size, max_steps, do_sample, temperature, top_k, top_p, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_hadamard_quant_int8_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_hadamard_quant_int8_bf16");
    (active_kernel_vtable().dk_hadamard_quant_int8_bf16)(x_bf16, rms_w_bf16, q_out, row_scales, m, k, group_size, act_mode, rms_eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_hadamard_quant_int8_f16(x_f16: *const c_void, rms_w_f16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_hadamard_quant_int8_f16");
    (active_kernel_vtable().dk_hadamard_quant_int8_f16)(x_f16, rms_w_f16, q_out, row_scales, m, k, group_size, act_mode, rms_eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_int8_dequant_epilogue_bf16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void) {
    crate::trace::note("dk_int8_dequant_epilogue_bf16");
    (active_kernel_vtable().dk_int8_dequant_epilogue_bf16)(c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32, residual, gate_or_scale, seg_ids, out, m, n, epilogue_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_int8_dequant_epilogue_f16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void) {
    crate::trace::note("dk_int8_dequant_epilogue_f16");
    (active_kernel_vtable().dk_int8_dequant_epilogue_f16)(c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32, residual, gate_or_scale, seg_ids, out, m, n, epilogue_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_int8_embedding_gather_bf16(weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids: *const i64, out_bf16: *mut c_void, num_tokens: i64, dim: i64, stream: *mut c_void) {
    crate::trace::note("dk_int8_embedding_gather_bf16");
    (active_kernel_vtable().dk_int8_embedding_gather_bf16)(weight, w_scales, w_scale_is_scalar, token_ids, out_bf16, num_tokens, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_dequant_convrot_i8_to_f32(q_weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, out_f32: *mut f32, n: i64, k: i64, group_size: i32, stream: *mut c_void) {
    crate::trace::note("dk_dequant_convrot_i8_to_f32");
    (active_kernel_vtable().dk_dequant_convrot_i8_to_f32)(q_weight, w_scales, w_scale_is_scalar, out_f32, n, k, group_size, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_rotate_quant_f32_to_i8(w_f32: *const f32, q_out: *mut i8, w_scales: *mut f32, n: i64, k: i64, group_size: i32, sr_seed: u64, stream: *mut c_void) {
    crate::trace::note("dk_rotate_quant_f32_to_i8");
    (active_kernel_vtable().dk_rotate_quant_f32_to_i8)(w_f32, q_out, w_scales, n, k, group_size, sr_seed, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_dequant_convrot_i8_to_bf16(
    q_weight: *const i8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    out_bf16: *mut c_void,
    n: i64,
    k: i64,
    group_size: i32,
    stream: *mut c_void,
) {
    crate::trace::note("dk_dequant_convrot_i8_to_bf16");
    (active_kernel_vtable().dk_dequant_convrot_i8_to_bf16)(
        q_weight,
        w_scales,
        w_scale_is_scalar,
        out_bf16,
        n,
        k,
        group_size,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_rotate_quant_bf16_to_i8(
    w_bf16: *const c_void,
    q_out: *mut i8,
    w_scales: *mut f32,
    n: i64,
    k: i64,
    group_size: i32,
    sr_seed: u64,
    stream: *mut c_void,
) {
    crate::trace::note("dk_rotate_quant_bf16_to_i8");
    (active_kernel_vtable().dk_rotate_quant_bf16_to_i8)(
        w_bf16,
        q_out,
        w_scales,
        n,
        k,
        group_size,
        sr_seed,
        stream,
    );
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VitVaeFrameTask {
    pub fi: i32,
    pub mode: i32,
    pub dst_idx: i32,
    pub prev_idx: i32,
    pub wa: f32,
    pub wb: f32,
    pub pad0: f32,
    pub pad1: f32,
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_vit_vae_post_quant_f16(
    latent: *const f32,
    pq_params: *const f32,
    z_pq_f16: *mut c_void,
    t_lat: i32,
    z_t_padded: i32,
    hw: i32,
    stream: *mut c_void,
) {
    crate::trace::note("dk_vit_vae_post_quant_f16");
    (active_kernel_vtable().dk_vit_vae_post_quant_f16)(
        latent, pq_params, z_pq_f16, t_lat, z_t_padded, hw, stream,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_vit_vae_gather_tiles_f16(
    z_pq_f16: *const c_void,
    tile_coords: *const i32,
    chunk_in_f16: *mut c_void,
    total_tiles: i32,
    ts: i32,
    clip_t: i32,
    tile_h_lat: i32,
    tile_w_lat: i32,
    h_lat: i32,
    w_lat: i32,
    stream: *mut c_void,
) {
    crate::trace::note("dk_vit_vae_gather_tiles_f16");
    (active_kernel_vtable().dk_vit_vae_gather_tiles_f16)(
        z_pq_f16,
        tile_coords,
        chunk_in_f16,
        total_tiles,
        ts,
        clip_t,
        tile_h_lat,
        tile_w_lat,
        h_lat,
        w_lat,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_vit_vae_pack_embed_tokens_f16(
    embed_patches: *const c_void,
    reg_tokens: *const c_void,
    dst_h: *mut c_void,
    b_tiles: i32,
    patches_per_tile: i32,
    num_reg: i32,
    s_tok: i32,
    dim: i32,
    stream: *mut c_void,
) {
    crate::trace::note("dk_vit_vae_pack_embed_tokens_f16");
    (active_kernel_vtable().dk_vit_vae_pack_embed_tokens_f16)(
        embed_patches,
        reg_tokens,
        dst_h,
        b_tiles,
        patches_per_tile,
        num_reg,
        s_tok,
        dim,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_vit_vae_unpatch_blend_tile_f16(
    proj_tile: *const c_void,
    pt_ratio: i32,
    proj_out_d: i32,
    zhl: i32,
    zwl: i32,
    tile_i: i32,
    tile_j: i32,
    n_y: i32,
    n_x: i32,
    x0: i32,
    out_y: i32,
    out_x: i32,
    out_h: i32,
    out_w: i32,
    prev_ov_h: i32,
    next_ov_h: i32,
    prev_ov_w: i32,
    next_ov_w: i32,
    max_th: i32,
    max_y_ov: i32,
    max_x_ov: i32,
    strip_prev: *const f32,
    strip_curr: *mut f32,
    left_prev: *const f32,
    left_curr: *mut f32,
    prev_temporal_ov: *const f32,
    chunk_final_out: *mut f32,
    next_temporal_ov: *mut f32,
    tasks: *const VitVaeFrameTask,
    num_active_frames: i32,
    stream: *mut c_void,
) {
    crate::trace::note("dk_vit_vae_unpatch_blend_tile_f16");
    (active_kernel_vtable().dk_vit_vae_unpatch_blend_tile_f16)(
        proj_tile,
        pt_ratio,
        proj_out_d,
        zhl,
        zwl,
        tile_i,
        tile_j,
        n_y,
        n_x,
        x0,
        out_y,
        out_x,
        out_h,
        out_w,
        prev_ov_h,
        next_ov_h,
        prev_ov_w,
        next_ov_w,
        max_th,
        max_y_ov,
        max_x_ov,
        strip_prev,
        strip_curr,
        left_prev,
        left_curr,
        prev_temporal_ov,
        chunk_final_out,
        next_temporal_ov,
        tasks as *const c_void,
        num_active_frames,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_conv1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad_left: i32, dilation: i32, groups: i32, pad_mode: i32, stream: *mut c_void) {
    crate::trace::note("dk_conv1d_f32");
    (active_kernel_vtable().dk_conv1d_f32)(x, weight, bias, out, b, cin, lin, cout, lout, k, stride, pad_left, dilation, groups, pad_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_conv_transpose1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad: i32, groups: i32, scale_mul: f32, stream: *mut c_void) {
    crate::trace::note("dk_conv_transpose1d_f32");
    (active_kernel_vtable().dk_conv_transpose1d_f32)(x, weight, bias, out, b, cin, lin, cout, lout, k, stride, pad, groups, scale_mul, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_snake_f32(x: *const f32, alpha: *const f32, beta: *const f32, out: *mut f32, b: i32, c: i32, l: i32, is_log: i32, stream: *mut c_void) {
    crate::trace::note("dk_snake_f32");
    (active_kernel_vtable().dk_snake_f32)(x, alpha, beta, out, b, c, l, is_log, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_upsample1d_kaiser2x12_f32(x: *const f32, filter12: *const f32, out: *mut f32, b: i32, c: i32, lin: i32, stream: *mut c_void) {
    crate::trace::note("dk_upsample1d_kaiser2x12_f32");
    (active_kernel_vtable().dk_upsample1d_kaiser2x12_f32)(x, filter12, out, b, c, lin, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_clamp_scale_f32(x: *mut f32, scale: f32, lo: f32, hi: f32, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_clamp_scale_f32");
    (active_kernel_vtable().dk_clamp_scale_f32)(x, scale, lo, hi, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_conv3d_f16(x: *const c_void, weight: *const c_void, bias: *const c_void, out: *mut c_void, b: i32, cin: i32, tin: i32, hin: i32, win: i32, cout: i32, tout: i32, hout: i32, wout: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, front_pad_t: i32, pad_h_top: i32, pad_w_left: i32, reflect_spatial: i32, stream: *mut c_void) {
    crate::trace::note("dk_conv3d_f16");
    (active_kernel_vtable().dk_conv3d_f16)(x, weight, bias, out, b, cin, tin, hin, win, cout, tout, hout, wout, kt, kh, kw, st, sh, sw, front_pad_t, pad_h_top, pad_w_left, reflect_spatial, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_rms_rope_2x2_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, heads: i32, head_dim: i32, norm_mode: i32, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_rms_rope_2x2_strided_bf16");
    (active_kernel_vtable().dk_rms_rope_2x2_strided_bf16)(src_bf16, src_b_stride, src_s_stride, rms_w_bf16, freqs_2x2, freqs_b, rot_pairs, dst_bf16, dst_b_stride, dst_s_stride, b_count, s_count, heads, head_dim, norm_mode, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_layernorm_adaln_bf16(x_bf16: *const c_void, norm_w_bf16: *const c_void, norm_b_bf16: *const c_void, shift_bf16: *const c_void, shift_b_stride: i64, shift_s_stride: i64, scale_bf16: *const c_void, scale_b_stride: i64, scale_s_stride: i64, base_shift_bf16: *const c_void, base_scale_bf16: *const c_void, mod_s: i32, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_layernorm_adaln_bf16");
    (active_kernel_vtable().dk_layernorm_adaln_bf16)(x_bf16, norm_w_bf16, norm_b_bf16, shift_bf16, shift_b_stride, shift_s_stride, scale_bf16, scale_b_stride, scale_s_stride, base_shift_bf16, base_scale_bf16, mod_s, out_bf16, b_count, s_count, dim, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gated_residual_adaln_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, branch_b_stride: i64, branch_s_stride: i64, gate_bf16: *const c_void, gate_b_stride: i64, gate_s_stride: i64, base_gate_bf16: *const c_void, mod_s: i32, b_count: i32, s_count: i32, dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_gated_residual_adaln_bf16");
    (active_kernel_vtable().dk_gated_residual_adaln_bf16)(x_bf16, branch_bf16, branch_b_stride, branch_s_stride, gate_bf16, gate_b_stride, gate_s_stride, base_gate_bf16, mod_s, b_count, s_count, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_flux_mlp_act_strided_bf16(src_bf16: *const c_void, src_row_stride: i64, dst_bf16: *mut c_void, dst_row_stride: i64, rows: i64, mlp_hidden_dim: i32, act_type: i32, stream: *mut c_void) {
    crate::trace::note("dk_flux_mlp_act_strided_bf16");
    (active_kernel_vtable().dk_flux_mlp_act_strided_bf16)(src_bf16, src_row_stride, dst_bf16, dst_row_stride, rows, mlp_hidden_dim, act_type, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_copy_2d_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, cols: i32, stream: *mut c_void) {
    crate::trace::note("dk_copy_2d_strided_bf16");
    (active_kernel_vtable().dk_copy_2d_strided_bf16)(src_bf16, src_b_stride, src_s_stride, dst_bf16, dst_b_stride, dst_s_stride, b_count, s_count, cols, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_nchw_to_nhwc_bf16(src: *const c_void, dst_bf16: *mut c_void, n: i32, c: i32, hw: i32, in_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_nchw_to_nhwc_bf16");
    (active_kernel_vtable().dk_nchw_to_nhwc_bf16)(src, dst_bf16, n, c, hw, in_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_nhwc_bf16_to_nchw(src_bf16: *const c_void, dst: *mut c_void, n: i32, c: i32, hw: i32, out_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_nhwc_bf16_to_nchw");
    (active_kernel_vtable().dk_nhwc_bf16_to_nchw)(src_bf16, dst, n, c, hw, out_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_groupnorm_silu_nhwc_bf16(x_bf16: *const c_void, w_f32: *const f32, b_f32: *const f32, out_bf16: *mut c_void, n: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void) {
    crate::trace::note("dk_groupnorm_silu_nhwc_bf16");
    (active_kernel_vtable().dk_groupnorm_silu_nhwc_bf16)(x_bf16, w_f32, b_f32, out_bf16, n, hw, c, num_groups, eps, apply_silu, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_im2col_2d_slice_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, row_offset: i64, row_count: i64, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) {
    crate::trace::note("dk_im2col_2d_slice_nhwc_bf16");
    (active_kernel_vtable().dk_im2col_2d_slice_nhwc_bf16)(x_bf16, col_bf16, row_offset, row_count, h_in, w_in, c_in, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_im2col_2d_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) {
    crate::trace::note("dk_im2col_2d_nhwc_bf16");
    (active_kernel_vtable().dk_im2col_2d_nhwc_bf16)(x_bf16, col_bf16, n, h_in, w_in, c_in, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_bias_add_residual_bf16(y_bf16: *mut c_void, bias_f32: *const f32, resid_bf16: *const c_void, rows: i64, cols: i32, resid_scale: f32, stream: *mut c_void) {
    crate::trace::note("dk_bias_add_residual_bf16");
    (active_kernel_vtable().dk_bias_add_residual_bf16)(y_bf16, bias_f32, resid_bf16, rows, cols, resid_scale, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_add_emb_nhwc_bf16(h_bf16: *mut c_void, emb_bf16: *const c_void, n: i32, n_emb: i32, hw: i32, c: i32, is_scale_shift: i32, stream: *mut c_void) {
    crate::trace::note("dk_add_emb_nhwc_bf16");
    (active_kernel_vtable().dk_add_emb_nhwc_bf16)(h_bf16, emb_bf16, n, n_emb, hw, c, is_scale_shift, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_upsample2x_nearest_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void) {
    crate::trace::note("dk_upsample2x_nearest_nhwc_bf16");
    (active_kernel_vtable().dk_upsample2x_nearest_nhwc_bf16)(src_bf16, dst_bf16, n, h_in, w_in, c, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_avgpool2x_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void) {
    crate::trace::note("dk_avgpool2x_nhwc_bf16");
    (active_kernel_vtable().dk_avgpool2x_nhwc_bf16)(src_bf16, dst_bf16, n, h_in, w_in, c, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_concat_last_dim_bf16(a_bf16: *const c_void, c_a: i32, b_bf16: *const c_void, c_b: i32, out_bf16: *mut c_void, rows: i64, stream: *mut c_void) {
    crate::trace::note("dk_concat_last_dim_bf16");
    (active_kernel_vtable().dk_concat_last_dim_bf16)(a_bf16, c_a, b_bf16, c_b, out_bf16, rows, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_geglu_bf16(proj_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_geglu_bf16");
    (active_kernel_vtable().dk_geglu_bf16)(proj_bf16, out_bf16, rows, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gelu_exact_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_gelu_exact_bf16");
    (active_kernel_vtable().dk_gelu_exact_bf16)(x_bf16, out_bf16, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_scale_bf16(x_bf16: *mut c_void, scale: f32, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_scale_bf16");
    (active_kernel_vtable().dk_scale_bf16)(x_bf16, scale, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_ad_bfsc_to_bsfc_pe_bf16(src_bf16: *const c_void, pe_f32: *const f32, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, stream: *mut c_void) {
    crate::trace::note("dk_ad_bfsc_to_bsfc_pe_bf16");
    (active_kernel_vtable().dk_ad_bfsc_to_bsfc_pe_bf16)(src_bf16, pe_f32, dst_bf16, b_cond, f, s, c, pe_len, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_ad_bsfc_to_bfsc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void) {
    crate::trace::note("dk_ad_bsfc_to_bfsc_bf16");
    (active_kernel_vtable().dk_ad_bsfc_to_bfsc_bf16)(src_bf16, dst_bf16, b_cond, f, s, c, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_ad_gather_window_bf16(src_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, dst_sub_bf16: *mut c_void, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void) {
    crate::trace::note("dk_ad_gather_window_bf16");
    (active_kernel_vtable().dk_ad_gather_window_bf16)(src_bfsc_bf16, sub_idxs_dev, dst_sub_bf16, b_cond, full_f, sub_f, s_c, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_ad_scatter_add_window_f32(sub_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, weights_f32: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void) {
    crate::trace::note("dk_ad_scatter_add_window_f32");
    (active_kernel_vtable().dk_ad_scatter_add_window_f32)(sub_bfsc_bf16, sub_idxs_dev, weights_f32, acc_val_f32, acc_w_f32, b_cond, full_f, sub_f, s_c, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_ad_finalize_window_bf16(acc_val_f32: *const f32, acc_w_f32: *const f32, dst_bfsc_bf16: *mut c_void, b_cond: i32, full_f: i32, s_c: i64, stream: *mut c_void) {
    crate::trace::note("dk_ad_finalize_window_bf16");
    (active_kernel_vtable().dk_ad_finalize_window_bf16)(acc_val_f32, acc_w_f32, dst_bfsc_bf16, b_cond, full_f, s_c, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_softmax_rows_bf16(x_bf16: *mut c_void, rows: i32, cols: i32, stream: *mut c_void) {
    crate::trace::note("dk_softmax_rows_bf16");
    (active_kernel_vtable().dk_softmax_rows_bf16)(x_bf16, rows, cols, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_patchify_3d_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, in_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_patchify_3d_to_bf16");
    (active_kernel_vtable().dk_patchify_3d_to_bf16)(src, dst_bf16, b_count, c_in, f_in, h_in, w_in, pt, ph, pw, in_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_unpatchify_3d_from_bf16(src_bf16: *const c_void, src_b_stride: i64, dst: *mut c_void, b_count: i32, c_out: i32, f_out: i32, h_out: i32, w_out: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, out_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_unpatchify_3d_from_bf16");
    (active_kernel_vtable().dk_unpatchify_3d_from_bf16)(src_bf16, src_b_stride, dst, b_count, c_out, f_out, h_out, w_out, pt, ph, pw, c_innermost, out_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_scale_bypass_lora_lanes_bf16(mid_bf16: *mut c_void, d_hook_scales: *const f32, adapter_ids: *const i32, spatial_mask: *const f32, b_lanes: i32, s_tokens: i32, rank_sum: i32, num_adapters: i32, mask_has_lane_dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_scale_bypass_lora_lanes_bf16");
    (active_kernel_vtable().dk_scale_bypass_lora_lanes_bf16)(mid_bf16, d_hook_scales, adapter_ids, spatial_mask, b_lanes, s_tokens, rank_sum, num_adapters, mask_has_lane_dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_window_gather_nd(src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_window_gather_nd");
    (active_kernel_vtable().dk_window_gather_nd)(src, t_idxs, h_idxs, w_idxs, dst, outer, full_t, mid_c, full_h, full_w, sub_t, sub_h, sub_w, dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_window_scatter_add_nd_f32(sub_src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, t_weights: *const f32, h_weights: *const f32, w_weights: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_t_raw: i32, t_skip_front: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_window_scatter_add_nd_f32");
    (active_kernel_vtable().dk_window_scatter_add_nd_f32)(sub_src, t_idxs, h_idxs, w_idxs, t_weights, h_weights, w_weights, acc_val_f32, acc_w_f32, outer, full_t, mid_c, full_h, full_w, sub_t, sub_t_raw, t_skip_front, sub_h, sub_w, dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_window_finalize_nd(acc_val_f32: *const f32, acc_w_f32: *const f32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_window_finalize_nd");
    (active_kernel_vtable().dk_window_finalize_nd)(acc_val_f32, acc_w_f32, dst, outer, full_t, mid_c, full_h, full_w, dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_mgpu_allreduce_1cta_bf16(local_src: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, ring_bases_host: *const *mut c_void, local_seq_dev: *mut u64, ready_flags_dev: *mut u64, ack_flags_dev: *mut u64, rank: i32, world_size: i32, slot_stride_elems: i32, count: i32, stream: *mut c_void) {
    crate::trace::note("dk_mgpu_allreduce_1cta_bf16");
    (active_kernel_vtable().dk_mgpu_allreduce_1cta_bf16)(local_src, residual_bf16, out_bf16, ring_bases_host, local_seq_dev, ready_flags_dev, ack_flags_dev, rank, world_size, slot_stride_elems, count, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_mgpu_system_barrier(local_seq_dev: *mut u64, ready_flags_dev: *mut u64, rank: i32, world_size: i32, stream: *mut c_void) {
    crate::trace::note("dk_mgpu_system_barrier");
    (active_kernel_vtable().dk_mgpu_system_barrier)(local_seq_dev, ready_flags_dev, rank, world_size, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_mgpu_reduce_peers_bf16(peer_srcs_host: *const *mut c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, world_size: i32, count: i64, stream: *mut c_void) {
    crate::trace::note("dk_mgpu_reduce_peers_bf16");
    (active_kernel_vtable().dk_mgpu_reduce_peers_bf16)(peer_srcs_host, residual_bf16, out_bf16, world_size, count, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_mgpu_bcast_sampled_token(cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, tok_ring_dev: *mut i32, local_tok_seq_dev: *mut u64, tok_ready_flag_dev: *mut u64, rank: i32, max_steps: i32, stream: *mut c_void) {
    crate::trace::note("dk_mgpu_bcast_sampled_token");
    (active_kernel_vtable().dk_mgpu_bcast_sampled_token)(cur_tok_dev, gen_ids_dev, step_idx_dev, cache_pos_dev, tok_ring_dev, local_tok_seq_dev, tok_ready_flag_dev, rank, max_steps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_ulysses_scatter_seq_to_heads_p2p_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, peer_recv_bufs_host: *const *mut c_void, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_ulysses_scatter_seq_to_heads_p2p_bf16");
    (active_kernel_vtable().dk_ulysses_scatter_seq_to_heads_p2p_bf16)(src_bf16, src_b_stride, src_s_stride, peer_recv_bufs_host, rank, world_size, b_count, s_local, h_local, head_dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_ulysses_scatter_heads_to_seq_p2p_bf16(local_attn_bf16: *const c_void, peer_out_bufs_host: *const *mut c_void, dst_b_stride: i64, dst_s_stride: i64, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_ulysses_scatter_heads_to_seq_p2p_bf16");
    (active_kernel_vtable().dk_ulysses_scatter_heads_to_seq_p2p_bf16)(local_attn_bf16, peer_out_bufs_host, dst_b_stride, dst_s_stride, rank, world_size, b_count, s_local, h_local, head_dim, stream)
}

/// Decodes row `token_ids_dev[t]` of a `[vocab_size, dim]` embedding table of GGUF
/// `ggml_type` blocks into `out_bf16[t, :]`. Returns `false` when the backend or the type
/// does not support it.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_llm_embed_gather_gguf_bf16(raw_blocks: *const u8, ggml_type: u32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_llm_embed_gather_gguf_bf16");
    (active_kernel_vtable().dk_llm_embed_gather_gguf_bf16)(raw_blocks, ggml_type, token_ids_dev, out_bf16, num_tokens, vocab_size, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_llm_embed_gather_gguf_f32(raw_blocks: *const u8, ggml_type: u32, token_ids_dev: *const i32, out_f32: *mut f32, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_llm_embed_gather_gguf_f32");
    (active_kernel_vtable().dk_llm_embed_gather_gguf_f32)(raw_blocks, ggml_type, token_ids_dev, out_f32, num_tokens, vocab_size, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_llm_embed_gather_fp8_bf16(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_llm_embed_gather_fp8_bf16");
    (active_kernel_vtable().dk_llm_embed_gather_fp8_bf16)(w_fp8, w_scales, w_scale_is_scalar, token_ids_dev, out_bf16, num_tokens, vocab_size, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_fp8_dequant_tile(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) {
    crate::trace::note("dk_fp8_dequant_tile");
    (active_kernel_vtable().dk_fp8_dequant_tile)(w_fp8, w_scales, w_scale_is_scalar, out_tile, dtype_code, row_offset, row_count, k, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_nvfp4_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_act_out: *mut c_void, q_fp4_out: *mut u8, sfa_ue4m3_out: *mut u8, act_scale2_out: *mut f32, m_real: i64, m_pad: i64, k: i64, stream: *mut c_void) {
    crate::trace::note("dk_nvfp4_quant_act");
    (active_kernel_vtable().dk_nvfp4_quant_act)(x, dtype_code, act_mode, rms_w, rms_eps, pre_quant_scale, smooth_scale, x_act_out, q_fp4_out, sfa_ue4m3_out, act_scale2_out, m_real, m_pad, k, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_nvfp4_gemm(a_fp4: *const u8, b_fp4: *const u8, sfa_ue4m3: *const u8, sfb_ue4m3: *const u8, act_scale2: *const f32, w_scale2: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m_real: i64, m_pad: i64, n: i64, k: i64, epilogue_mode: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_nvfp4_gemm");
    (active_kernel_vtable().dk_nvfp4_gemm)(a_fp4, b_fp4, sfa_ue4m3, sfb_ue4m3, act_scale2, w_scale2, bias_f32, residual, gate_or_scale, seg_ids, out, dtype_code, m_real, m_pad, n, k, epilogue_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_nvfp4_dequant_tile(w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) {
    crate::trace::note("dk_nvfp4_dequant_tile");
    (active_kernel_vtable().dk_nvfp4_dequant_tile)(w_fp4, sfb_ue4m3, w_scale2, out_tile, dtype_code, row_offset, row_count, k, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_apply_prequant_or_smooth(x_in: *const c_void, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_out: *mut c_void, dtype_code: i32, rows: i64, k: i64, stream: *mut c_void) {
    crate::trace::note("dk_apply_prequant_or_smooth");
    (active_kernel_vtable().dk_apply_prequant_or_smooth)(x_in, pre_quant_scale, smooth_scale, x_out, dtype_code, rows, k, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_nvfp4_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, pre_quant_scale_bf16: *const c_void, smooth_scale_bf16: *const c_void, x_act_out_bf16: *mut c_void, w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) {
    crate::trace::note("dk_nvfp4_gemv_fused_bf16");
    (active_kernel_vtable().dk_nvfp4_gemv_fused_bf16)(x_bf16, rms_w_bf16, rms_eps, pre_quant_scale_bf16, smooth_scale_bf16, x_act_out_bf16, w_fp4, sfb_ue4m3, w_scale2, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_fp8_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, d_static_input_scale: *const f32, act_cache_scratch: *mut c_void, q_fp8_out: *mut u8, d_scale_out: *mut f32, m: i64, k: i64, stream: *mut c_void) {
    crate::trace::note("dk_fp8_quant_act");
    (active_kernel_vtable().dk_fp8_quant_act)(x, dtype_code, act_mode, rms_w, rms_eps, d_static_input_scale, act_cache_scratch, q_fp8_out, d_scale_out, m, k, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_fp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) {
    crate::trace::note("dk_fp8_gemv_fused_bf16");
    (active_kernel_vtable().dk_fp8_gemv_fused_bf16)(x_bf16, rms_w_bf16, rms_eps, w_fp8, w_scales, w_scale_is_scalar, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_w4a8_gemv_i8act_bf16(q_act_i8: *const i8, d_row_scale: *const f32, w_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, group_size: i32, stream: *mut c_void) {
    crate::trace::note("dk_w4a8_gemv_i8act_bf16");
    (active_kernel_vtable().dk_w4a8_gemv_i8act_bf16)(q_act_i8, d_row_scale, w_q4, s_rel_e4m3, s_channel, codebook16, bias_bf16, residual_bf16, out_bf16, n, k, group_size, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_w4a8_unpack_i8_tile(w_q4: *const u8, s_rel_e4m3: *const u8, codebook16: *const f32, out_i8_tile: *mut i8, row_offset: i64, row_count: i64, k: i64, group_size: i32, stream: *mut c_void) {
    crate::trace::note("dk_w4a8_unpack_i8_tile");
    (active_kernel_vtable().dk_w4a8_unpack_i8_tile)(w_q4, s_rel_e4m3, codebook16, out_i8_tile, row_offset, row_count, k, group_size, stream)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_grouped_int8_mma(a: *const i8, rows: *const f32, weight: *const u8, scales: *const u8, channels: *const f32, lut: *const f32, bias: *const f32, residual: *const c_void, gate: *const f32, segments: *const i32, out: *mut c_void, dtype: i32, m: i64, n: i64, k: i64, group_size: i32, bits: i32, epilogue: i32, scratch: *mut i8, available: usize, stream: *mut c_void) -> Result<()> {
    let table = active_kernel_vtable();
    let Some(gemm) = table.grouped_int8_mma else {
        bail!("W{bits}A8 is unavailable on {:?}", table.kind);
    };
    match gemm(a, rows, weight, scales, channels, lut, bias, residual, gate, segments, out, dtype, m, n, k, group_size, bits, epilogue, scratch, available, stream) {
        1 => trace::note("dk_grouped_int8_mma"),
        2 => trace::note("dk_grouped_bf16_tile"),
        _ => bail!("W{bits}A8 launch failed for M={m}, N={n}, K={k}"),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_w4a8_mma_gemm(a_i8: *const i8, row_scales: *const f32, b_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m: i64, n: i64, k: i64, group_size: i32, epilogue_mode: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_w4a8_mma_gemm");
    (active_kernel_vtable().dk_w4a8_mma_gemm)(a_i8, row_scales, b_q4, s_rel_e4m3, s_channel, codebook16, bias_f32, residual, gate_or_scale, seg_ids, out, dtype_code, m, n, k, group_size, epilogue_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_svd_residual_m1_bf16(x_act_bf16: *const c_void, down_bf16: *const c_void, up_bf16: *const c_void, mid_f32_scratch: *mut f32, y_inout_bf16: *mut c_void, n: i32, k: i32, r: i32, stream: *mut c_void) {
    crate::trace::note("dk_svd_residual_m1_bf16");
    (active_kernel_vtable().dk_svd_residual_m1_bf16)(x_act_bf16, down_bf16, up_bf16, mid_f32_scratch, y_inout_bf16, n, k, r, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_fp8_pvskip_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, k_fp8_scratch: *mut c_void, k_fp8_scratch_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, pv_skip_eps: f32, skipped_tiles_out: *mut u64, total_tiles_out: *mut u64, stream: *mut c_void) -> bool {
    crate::trace::note("dk_fp8_pvskip_attn_bf16");
    (active_kernel_vtable().dk_fp8_pvskip_attn_bf16)(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, k_fp8_scratch, k_fp8_scratch_bytes, b, sq, skv, hq, hkv, head_dim, is_causal, pv_skip_eps, skipped_tiles_out, total_tiles_out, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_nvfp4_w4a16_mma_gemm(a: *const c_void, b_fp4: *const u8, sfb: *const u8, w_scale2: *const f32, bias_f32: *const f32, out: *mut c_void, dtype_code: i32, m: i64, n: i64, k: i64, stream: *mut c_void) -> bool {
    crate::trace::note("dk_nvfp4_w4a16_mma_gemm");
    (active_kernel_vtable().dk_nvfp4_w4a16_mma_gemm)(a, b_fp4, sfb, w_scale2, bias_f32, out, dtype_code, m, n, k, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_quantize_f32_to_nvfp4_hi_first(w_f32: *const f32, per_tensor_scale: f32, q_hi_first_out: *mut u8, scale_unsw_out: *mut u8, n: i64, k: i64, stream: *mut c_void) {
    crate::trace::note("dk_quantize_f32_to_nvfp4_hi_first");
    (active_kernel_vtable().dk_quantize_f32_to_nvfp4_hi_first)(w_f32, per_tensor_scale, q_hi_first_out, scale_unsw_out, n, k, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_quantize_f32_to_w4a8_convrot256(w_f32: *const f32, codebook16: *const f32, q_w4_out: *mut u8, s_rel_e4m3_out: *mut u8, s_channel_out: *mut f32, w_rot_scratch: *mut f32, n: i64, k: i64, stream: *mut c_void) {
    crate::trace::note("dk_quantize_f32_to_w4a8_convrot256");
    (active_kernel_vtable().dk_quantize_f32_to_w4a8_convrot256)(w_f32, codebook16, q_w4_out, s_rel_e4m3_out, s_channel_out, w_rot_scratch, n, k, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_pdd_head_combine_f32(raw_pdd: *const f32, out_f32: *mut f32, rows: i64, pdd_steps: i32, patch_dim: i32, host_weights8: *const f32, stream: *mut c_void) {
    crate::trace::note("dk_pdd_head_combine_f32");
    (active_kernel_vtable().dk_pdd_head_combine_f32)(raw_pdd, out_f32, rows, pdd_steps, patch_dim, host_weights8, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_patchify_3d_ex_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, in_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_patchify_3d_ex_to_bf16");
    (active_kernel_vtable().dk_patchify_3d_ex_to_bf16)(src, dst_bf16, b_count, c_in, f_in, h_in, w_in, pt, ph, pw, c_innermost, in_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_negate_inplace_any(dst: *mut c_void, n: i64, dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_negate_inplace_any");
    (active_kernel_vtable().dk_negate_inplace_any)(dst, n, dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_scaled_add_bf16(dst: *mut c_void, src: *const c_void, scale: f32, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_scaled_add_bf16");
    (active_kernel_vtable().dk_scaled_add_bf16)(dst, src, scale, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_rms_modulate_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_rms_modulate_bf16");
    (active_kernel_vtable().dk_rms_modulate_bf16)(x_bf16, rms_w_bf16, scale_bf16, scale_b_stride, out_bf16, b_count, s_count, dim, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_rms_tanh_gated_residual_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_rms_tanh_gated_residual_bf16");
    (active_kernel_vtable().dk_rms_tanh_gated_residual_bf16)(x_bf16, branch_bf16, rms_w_bf16, gate_bf16, gate_b_stride, b_count, s_count, dim, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_wan_rms_norm_nthwc_bf16(x_bf16: *const c_void, gamma_f32: *const f32, out_bf16: *mut c_void, rows: i64, c: i32, apply_silu: i32, stream: *mut c_void) {
    crate::trace::note("dk_wan_rms_norm_nthwc_bf16");
    (active_kernel_vtable().dk_wan_rms_norm_nthwc_bf16)(x_bf16, gamma_f32, out_bf16, rows, c, apply_silu, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_wan_causal_im2col_3d_slice_bf16(x_bf16: *const c_void, t_x: i32, cache_bf16: *const c_void, t_cache: i32, col_bf16: *mut c_void, row_offset: i64, row_count: i64, t_pad_zeros: i32, h_in: i32, w_in: i32, c_in: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void) {
    crate::trace::note("dk_wan_causal_im2col_3d_slice_bf16");
    (active_kernel_vtable().dk_wan_causal_im2col_3d_slice_bf16)(x_bf16, t_x, cache_bf16, t_cache, col_bf16, row_offset, row_count, t_pad_zeros, h_in, w_in, c_in, t_out, h_out, w_out, kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_wan_time_upsample2x_interleave_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, hw: i32, c: i32, stream: *mut c_void) {
    crate::trace::note("dk_wan_time_upsample2x_interleave_bf16");
    (active_kernel_vtable().dk_wan_time_upsample2x_interleave_bf16)(src_bf16, dst_bf16, b_count, t_in, hw, c, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_wan_avg_down_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, add_to_dst: i32, stream: *mut c_void) {
    crate::trace::note("dk_wan_avg_down_3d_bf16");
    (active_kernel_vtable().dk_wan_avg_down_3d_bf16)(src_bf16, dst_bf16, b_count, t_in, h_in, w_in, c_in, c_out, factor_t, factor_s, add_to_dst, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_wan_dup_up_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, first_chunk: i32, add_to_dst: i32, stream: *mut c_void) {
    crate::trace::note("dk_wan_dup_up_3d_bf16");
    (active_kernel_vtable().dk_wan_dup_up_3d_bf16)(src_bf16, dst_bf16, b_count, t_in, h_in, w_in, c_in, c_out, factor_t, factor_s, first_chunk, add_to_dst, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_wan_ncthw_to_nthwc_patchify_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, t_len: i32, h_in: i32, w_in: i32, patch_size: i32, in_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_wan_ncthw_to_nthwc_patchify_bf16");
    (active_kernel_vtable().dk_wan_ncthw_to_nthwc_patchify_bf16)(src, dst_bf16, b_count, c_in, t_len, h_in, w_in, patch_size, in_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_wan_nthwc_unpatchify_to_ncthw(src_bf16: *const c_void, dst: *mut c_void, b_count: i32, c_out: i32, t_len: i32, h_p: i32, w_p: i32, patch_size: i32, out_dtype_code: i32, stream: *mut c_void) {
    crate::trace::note("dk_wan_nthwc_unpatchify_to_ncthw");
    (active_kernel_vtable().dk_wan_nthwc_unpatchify_to_ncthw)(src_bf16, dst, b_count, c_out, t_len, h_p, w_p, patch_size, out_dtype_code, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_quick_gelu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_quick_gelu_bf16");
    (active_kernel_vtable().dk_quick_gelu_bf16)(x_bf16, out_bf16, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_geglu_split_bf16(wi0_wi1_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, ff_dim: i32, act_mode: i32, stream: *mut c_void) {
    crate::trace::note("dk_geglu_split_bf16");
    (active_kernel_vtable().dk_geglu_split_bf16)(wi0_wi1_bf16, out_bf16, rows, ff_dim, act_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_masked_biased_sdpa_bf16(q_bf16: *const c_void, q_s_stride: i64, k_bf16: *const c_void, k_s_stride: i64, v_bf16: *const c_void, v_s_stride: i64, bias_f32: *const f32, bias_heads: i32, valid_lens_dev: *const i32, out_bf16: *mut c_void, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void) {
    crate::trace::note("dk_masked_biased_sdpa_bf16");
    (active_kernel_vtable().dk_masked_biased_sdpa_bf16)(q_bf16, q_s_stride, k_bf16, k_s_stride, v_bf16, v_s_stride, bias_f32, bias_heads, valid_lens_dev, out_bf16, b_count, s_len, heads, head_dim, sm_scale, is_causal, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_t5_rel_pos_bias_f32(rel_table_f32: *const f32, out_bias_f32: *mut f32, s_len: i32, heads: i32, num_buckets: i32, max_distance: i32, stream: *mut c_void) {
    crate::trace::note("dk_t5_rel_pos_bias_f32");
    (active_kernel_vtable().dk_t5_rel_pos_bias_f32)(rel_table_f32, out_bias_f32, s_len, heads, num_buckets, max_distance, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_zero_masked_tail_bf16(x_bf16: *mut c_void, valid_lens_dev: *const i32, b_count: i32, s_len: i32, dim: i32, stream: *mut c_void) {
    crate::trace::note("dk_zero_masked_tail_bf16");
    (active_kernel_vtable().dk_zero_masked_tail_bf16)(x_bf16, valid_lens_dev, b_count, s_len, dim, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_implicit_gemm_conv3d_causal_bf16(x_bf16: *const c_void, b_count: i32, t_x: i32, cache_bf16: *const c_void, t_cache: i32, t_pad_zeros: i32, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, h_in: i32, w_in: i32, c_in: i32, c_out: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_implicit_gemm_conv3d_causal_bf16");
    (active_kernel_vtable().dk_implicit_gemm_conv3d_causal_bf16)(x_bf16, b_count, t_x, cache_bf16, t_cache, t_pad_zeros, w_bf16, bias_f32, resid_bf16, resid_scale, out_bf16, h_in, w_in, c_in, c_out, t_out, h_out, w_out, kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_implicit_gemm_conv2d_nhwc_bf16(x_bf16: *const c_void, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_implicit_gemm_conv2d_nhwc_bf16");
    (active_kernel_vtable().dk_implicit_gemm_conv2d_nhwc_bf16)(x_bf16, w_bf16, bias_f32, resid_bf16, resid_scale, out_bf16, n, h_in, w_in, c_in, c_out, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left, stream)
}

/// `dk_groupnorm_silu_nhwc_bf16` written over its input, value for value the same. Returns
/// whether the backend did it; with a null `x_bf16` it only answers whether it can.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_groupnorm_silu_inplace_nhwc_bf16(
    x_bf16: *mut c_void,
    w_f32: *const f32,
    b_f32: *const f32,
    n: i32,
    hw: i32,
    c: i32,
    num_groups: i32,
    eps: f32,
    apply_silu: i32,
    stream: *mut c_void,
) -> bool {
    crate::trace::note("dk_groupnorm_silu_inplace_nhwc_bf16");
    (active_kernel_vtable().dk_groupnorm_silu_inplace_nhwc_bf16)(
        x_bf16, w_f32, b_f32, n, hw, c, num_groups, eps, apply_silu, stream,
    )
}

/// Whether `dk_implicit_gemm_conv2d_nhwc_bf16` takes a stride 1 convolution of this shape
/// when its buffers are aligned to 16 bytes.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_implicit_gemm_conv2d_takes_nhwc_bf16(
    n: i32,
    h_out: i32,
    w_out: i32,
    c_in: i32,
    c_out: i32,
    kh: i32,
    kw: i32,
) -> bool {
    crate::trace::note("dk_implicit_gemm_conv2d_takes_nhwc_bf16");
    (active_kernel_vtable().dk_implicit_gemm_conv2d_takes_nhwc_bf16)(
        n, h_out, w_out, c_in, c_out, kh, kw,
    )
}

/// The stride 1 convolution of the nearest 2x upsampling of `x_bf16` (`[n, h_out / 2,
/// w_out / 2, c_in]`) without storing the upsampling. Takes what
/// `dk_implicit_gemm_conv2d_nhwc_bf16` takes for the stored upsampling and writes the same
/// values; returns false, having written nothing, otherwise.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_implicit_gemm_conv2d_up2x_nhwc_bf16(
    x_bf16: *const c_void,
    w_bf16: *const c_void,
    bias_f32: *const f32,
    resid_bf16: *const c_void,
    resid_scale: f32,
    out_bf16: *mut c_void,
    n: i32,
    c_in: i32,
    c_out: i32,
    h_out: i32,
    w_out: i32,
    kh: i32,
    kw: i32,
    pad_top: i32,
    pad_left: i32,
    stream: *mut c_void,
) -> bool {
    crate::trace::note("dk_implicit_gemm_conv2d_up2x_nhwc_bf16");
    (active_kernel_vtable().dk_implicit_gemm_conv2d_up2x_nhwc_bf16)(
        x_bf16,
        w_bf16,
        bias_f32,
        resid_bf16,
        resid_scale,
        out_bf16,
        n,
        c_in,
        c_out,
        h_out,
        w_out,
        kh,
        kw,
        pad_top,
        pad_left,
        stream,
    )
}

/// Adds positions `sp_begin` to `sp_begin + sp_count` of one image of `hw` positions, held in
/// `rows_bf16`, to the sums `dk_groupnorm_silu_nhwc_bf16` takes of that image. `sums_f64` has
/// room for `num_groups * 1024` doubles and needs no clearing. Runs are given in order from
/// position 0. Returns false, having done nothing, when the backend does not sum that shape
/// this way; a null `rows_bf16` only asks.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_groupnorm_rows_sums_nhwc_bf16(
    rows_bf16: *const c_void,
    sums_f64: *mut c_void,
    sp_begin: i32,
    sp_count: i32,
    hw: i32,
    c: i32,
    num_groups: i32,
    stream: *mut c_void,
) -> bool {
    crate::trace::note("dk_groupnorm_rows_sums_nhwc_bf16");
    (active_kernel_vtable().dk_groupnorm_rows_sums_nhwc_bf16)(
        rows_bf16, sums_f64, sp_begin, sp_count, hw, c, num_groups, stream,
    )
}

/// Normalizes `sp_count` positions of one image of `hw` positions over themselves, from the
/// sums of the whole image that `dk_groupnorm_rows_sums_nhwc_bf16` took, to the values
/// `dk_groupnorm_silu_nhwc_bf16` writes for them. Returns whether the backend did it.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_groupnorm_silu_rows_nhwc_bf16(
    rows_bf16: *mut c_void,
    sums_f64: *const c_void,
    w_f32: *const f32,
    b_f32: *const f32,
    sp_count: i32,
    hw: i32,
    c: i32,
    num_groups: i32,
    eps: f32,
    apply_silu: i32,
    stream: *mut c_void,
) -> bool {
    crate::trace::note("dk_groupnorm_silu_rows_nhwc_bf16");
    (active_kernel_vtable().dk_groupnorm_silu_rows_nhwc_bf16)(
        rows_bf16, sums_f64, w_f32, b_f32, sp_count, hw, c, num_groups, eps, apply_silu, stream,
    )
}

/// Rows `row_begin` to `row_begin + row_count` of image `image` of the stride 1 convolution
/// that `dk_implicit_gemm_conv2d_nhwc_bf16` computes for `n` images of `h_out x w_out`, or
/// with `up2x` that `dk_implicit_gemm_conv2d_up2x_nhwc_bf16` computes, with the values it
/// writes there. `x_rows_bf16` holds the image's stored input rows from `x_row_begin` on, as
/// far as the rows computed read them; `out_rows_bf16` and `resid_rows_bf16` hold the rows
/// computed. Returns false, having written nothing, when the whole convolution is not taken.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_implicit_gemm_conv2d_rows_nhwc_bf16(
    x_rows_bf16: *const c_void,
    w_bf16: *const c_void,
    bias_f32: *const f32,
    resid_rows_bf16: *const c_void,
    resid_scale: f32,
    out_rows_bf16: *mut c_void,
    n: i32,
    c_in: i32,
    c_out: i32,
    h_out: i32,
    w_out: i32,
    kh: i32,
    kw: i32,
    pad_top: i32,
    pad_left: i32,
    up2x: i32,
    image: i32,
    row_begin: i32,
    row_count: i32,
    x_row_begin: i32,
    stream: *mut c_void,
) -> bool {
    crate::trace::note("dk_implicit_gemm_conv2d_rows_nhwc_bf16");
    (active_kernel_vtable().dk_implicit_gemm_conv2d_rows_nhwc_bf16)(
        x_rows_bf16,
        w_bf16,
        bias_f32,
        resid_rows_bf16,
        resid_scale,
        out_rows_bf16,
        n,
        c_in,
        c_out,
        h_out,
        w_out,
        kh,
        kw,
        pad_top,
        pad_left,
        up2x,
        image,
        row_begin,
        row_count,
        x_row_begin,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_fused_qk_rms_rope_2x2_inplace_bf16(qkv_bf16: *mut c_void, qkv_b_stride: i64, qkv_s_stride: i64, k_elem_offset: i32, k_compact_out_bf16: *mut c_void, q_rms_w_bf16: *const c_void, k_rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, b_count: i32, s_count: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_fused_qk_rms_rope_2x2_inplace_bf16");
    (active_kernel_vtable().dk_fused_qk_rms_rope_2x2_inplace_bf16)(qkv_bf16, qkv_b_stride, qkv_s_stride, k_elem_offset, k_compact_out_bf16, q_rms_w_bf16, k_rms_w_bf16, freqs_2x2, freqs_b, rot_pairs, b_count, s_count, n_q_heads, n_kv_heads, head_dim, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_rms_tanh_resid_rms_modulate_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, res_rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, mod_rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, mod_out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_rms_tanh_resid_rms_modulate_bf16");
    (active_kernel_vtable().dk_rms_tanh_resid_rms_modulate_bf16)(x_bf16, branch_bf16, res_rms_w_bf16, gate_bf16, gate_b_stride, mod_rms_w_bf16, scale_bf16, scale_b_stride, mod_out_bf16, b_count, s_count, dim, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(txt_qkv_bf16: *const c_void, txt_b_stride: i64, txt_s_stride: i64, txt_q_w_bf16: *const c_void, txt_k_w_bf16: *const c_void, pe_txt: *const f32, img_qkv_bf16: *const c_void, img_b_stride: i64, img_s_stride: i64, img_q_w_bf16: *const c_void, img_k_w_bf16: *const c_void, pe_img: *const f32, freqs_b: i32, rot_pairs: i32, joint_q_bf16: *mut c_void, joint_k_bf16: *mut c_void, joint_v_bf16: *mut c_void, joint_b_stride: i64, b_count: i32, s_txt: i32, s_img: i32, num_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16");
    (active_kernel_vtable().dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16)(txt_qkv_bf16, txt_b_stride, txt_s_stride, txt_q_w_bf16, txt_k_w_bf16, pe_txt, img_qkv_bf16, img_b_stride, img_s_stride, img_q_w_bf16, img_k_w_bf16, pe_img, freqs_b, rot_pairs, joint_q_bf16, joint_k_bf16, joint_v_bf16, joint_b_stride, b_count, s_txt, s_img, num_heads, head_dim, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_ad_ln_bfsc_to_bsfc_pe_bf16(src_bfsc_bf16: *const c_void, ln_w_bf16: *const c_void, ln_b_bf16: *const c_void, pe_f32: *const f32, dst_bsfc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_ad_ln_bfsc_to_bsfc_pe_bf16");
    (active_kernel_vtable().dk_ad_ln_bfsc_to_bsfc_pe_bf16)(src_bfsc_bf16, ln_w_bf16, ln_b_bf16, pe_f32, dst_bsfc_bf16, b_cond, f, s, c, pe_len, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_ad_bsfc_to_bfsc_add_bf16(src_bsfc_bf16: *const c_void, dst_bfsc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void) {
    crate::trace::note("dk_ad_bsfc_to_bfsc_add_bf16");
    (active_kernel_vtable().dk_ad_bsfc_to_bfsc_add_bf16)(src_bsfc_bf16, dst_bfsc_bf16, b_cond, f, s, c, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_mxfp8_dequant_tile(w_e4m3: *const u8, scale_e8m0: *const u8, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) {
    crate::trace::note("dk_mxfp8_dequant_tile");
    (active_kernel_vtable().dk_mxfp8_dequant_tile)(w_e4m3, scale_e8m0, out_tile, dtype_code, row_offset, row_count, k, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_mxfp8_quantize_act_swizzled(x_in: *const c_void, dtype_code: i32, act_mode: i32, q_fp8_out: *mut u8, scale_swiz_out: *mut u8, m_rows: i64, k_cols: i64, stream: *mut c_void) {
    crate::trace::note("dk_mxfp8_quantize_act_swizzled");
    (active_kernel_vtable().dk_mxfp8_quantize_act_swizzled)(x_in, dtype_code, act_mode, q_fp8_out, scale_swiz_out, m_rows, k_cols, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_mxfp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_e4m3: *const u8, scale_e8m0: *const u8, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) {
    crate::trace::note("dk_mxfp8_gemv_fused_bf16");
    (active_kernel_vtable().dk_mxfp8_gemv_fused_bf16)(x_bf16, rms_w_bf16, rms_eps, w_e4m3, scale_e8m0, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gguf_dequant_tile(raw_blocks: *const u8, ggml_type: u32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) -> bool {
    crate::trace::note("dk_gguf_dequant_tile");
    (active_kernel_vtable().dk_gguf_dequant_tile)(raw_blocks, ggml_type, out_tile, dtype_code, row_offset, row_count, k, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gguf_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_gguf_gemv_fused_bf16");
    (active_kernel_vtable().dk_gguf_gemv_fused_bf16)(x_bf16, rms_w_bf16, rms_eps, raw_blocks, ggml_type, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gguf_gemv_fused_f32(x: *const c_void, x_is_f16: i32, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_f32: *const f32, out_f32: *mut f32, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_gguf_gemv_fused_f32");
    (active_kernel_vtable().dk_gguf_gemv_fused_f32)(x, x_is_f16, rms_w_bf16, rms_eps, raw_blocks, ggml_type, bias_bf16, residual_f32, out_f32, n, k, act_mode, stream)
}

/// `out[m, n] = x[m, k] @ W[n, k]^T + beta * out (+ bias_f32[n])` over FP32 `x` and `out` with
/// `W` in `ggml_type` blocks, where the backend multiplies weights it decodes on the thread
/// that uses them. The rows of `out` are `out_stride` elements apart. Returns `false`, having
/// written nothing, where the backend has no such product (every GPU), for a type or shape it
/// does not take, and when `out` overlaps `x`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_gguf_gemm_f32(x: *const f32, raw_blocks: *const u8, ggml_type: u32, bias_f32: *const f32, out_f32: *mut f32, out_stride: i64, m: i64, n: i64, k: i64, beta: f32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_gguf_gemm_f32");
    (active_kernel_vtable().dk_gguf_gemm_f32)(x, raw_blocks, ggml_type, bias_f32, out_f32, out_stride, m, n, k, beta, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_relu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) {
    crate::trace::note("dk_relu_bf16");
    (active_kernel_vtable().dk_relu_bf16)(x_bf16, out_bf16, n, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_accum_modulated_control_bf16(src_bf16: *const c_void, src_b_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_tok_offset: i64, d_lane_frame_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, src_b: i32, f: i32, h_dst: i32, w_dst: i32, c: i32, mask_f: i32, h_mask: i32, w_mask: i32, accumulate: i32, stream: *mut c_void) {
    crate::trace::note("dk_accum_modulated_control_bf16");
    (active_kernel_vtable().dk_accum_modulated_control_bf16)(src_bf16, src_b_stride, dst_bf16, dst_b_stride, dst_tok_offset, d_lane_frame_scales, d_block_weights, block_idx, scalar_block_weight, d_mask_f32, b_lanes, src_b, f, h_dst, w_dst, c, mask_f, h_mask, w_mask, accumulate, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_adain_spatial_blend_bf16(x_bf16: *mut c_void, x_b_stride: i64, ref_bf16: *const c_void, ref_b_stride: i64, d_lane_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, ref_b: i32, h_dst: i32, w_dst: i32, s_ref: i32, c: i32, h_mask: i32, w_mask: i32, eps: f32, stream: *mut c_void) {
    crate::trace::note("dk_adain_spatial_blend_bf16");
    (active_kernel_vtable().dk_adain_spatial_blend_bf16)(x_bf16, x_b_stride, ref_bf16, ref_b_stride, d_lane_scales, d_block_weights, block_idx, scalar_block_weight, d_mask_f32, b_lanes, ref_b, h_dst, w_dst, s_ref, c, h_mask, w_mask, eps, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_patchify_2d_nchw_f32(src_nchw: *const f32, dst_patches: *mut f32, b_count: i32, c_in: i32, h_in: i32, w_in: i32, patch_size: i32, stream: *mut c_void) {
    crate::trace::note("dk_patchify_2d_nchw_f32");
    (active_kernel_vtable().dk_patchify_2d_nchw_f32)(src_nchw, dst_patches, b_count, c_in, h_in, w_in, patch_size, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_vision_act_f32(x: *const f32, out: *mut f32, n: i64, act_mode: i32, stream: *mut c_void) {
    crate::trace::note("dk_vision_act_f32");
    (active_kernel_vtable().dk_vision_act_f32)(x, out, n, act_mode, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_strided_sdpa_f32(q: *const f32, q_s_stride: i64, k: *const f32, k_s_stride: i64, v: *const f32, v_s_stride: i64, out: *mut f32, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void) {
    crate::trace::note("dk_strided_sdpa_f32");
    (active_kernel_vtable().dk_strided_sdpa_f32)(q, q_s_stride, k, k_s_stride, v, v_s_stride, out, b_count, s_len, heads, head_dim, sm_scale, is_causal, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_set_attention_workspace(ptr: *mut c_void, cap_bytes: usize) {
    crate::trace::note("dk_set_attention_workspace");
    (active_kernel_vtable().dk_set_attention_workspace)(ptr, cap_bytes)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_get_attention_workspace(out_ptr: *mut *mut c_void, out_cap_bytes: *mut usize) {
    crate::trace::note("dk_get_attention_workspace");
    (active_kernel_vtable().dk_get_attention_workspace)(out_ptr, out_cap_bytes)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_prewarm_cudnn_sdpa() {
    crate::trace::note("dk_prewarm_cudnn_sdpa");
    (active_kernel_vtable().dk_prewarm_cudnn_sdpa)()
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_has_cudnn_sdpa() -> bool {
    crate::trace::note("dk_has_cudnn_sdpa");
    (active_kernel_vtable().dk_has_cudnn_sdpa)()
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_cudnn_version() -> usize {
    crate::trace::note("dk_cudnn_version");
    (active_kernel_vtable().dk_cudnn_version)()
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_cudnn_sdpa_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, explicit_ws: *mut c_void, explicit_ws_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_cudnn_sdpa_fwd");
    (active_kernel_vtable().dk_cudnn_sdpa_fwd)(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, explicit_ws, explicit_ws_bytes, b, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_prewarm_fa_tma_ws() {
    crate::trace::note("dk_prewarm_fa_tma_ws");
    (active_kernel_vtable().dk_prewarm_fa_tma_ws)()
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_fa_tma_ws_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_fa_tma_ws_fwd");
    (active_kernel_vtable().dk_fa_tma_ws_fwd)(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, b, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_prewarm_sage3_nvfp4() {
    crate::trace::note("dk_prewarm_sage3_nvfp4");
    (active_kernel_vtable().dk_prewarm_sage3_nvfp4)()
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_has_sage3_nvfp4() -> bool {
    crate::trace::note("dk_has_sage3_nvfp4");
    (active_kernel_vtable().dk_has_sage3_nvfp4)()
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_sage3_nvfp4_scratch_bytes(b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, per_block_mean: i32) -> usize {
    crate::trace::note("dk_sage3_nvfp4_scratch_bytes");
    (active_kernel_vtable().dk_sage3_nvfp4_scratch_bytes)(b, sq, skv, hq, hkv, head_dim, per_block_mean)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn dk_sage3_nvfp4_attn_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, scratch: *mut c_void, scratch_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, per_block_mean: i32, stream: *mut c_void) -> bool {
    crate::trace::note("dk_sage3_nvfp4_attn_fwd");
    (active_kernel_vtable().dk_sage3_nvfp4_attn_fwd)(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, scratch, scratch_bytes, b, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, per_block_mean, stream)
}

// ============================================================================
// Unified Attention Precision Policy & Per-Step Hybrid Routing
// ============================================================================

/// Selects the attention kernel precision and execution backend across all models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AttentionPrecisionPolicy {
    /// Highest-throughput exact `BF16` / `FP16` kernel available (`cuDNN 9` C-Graph when present at
    /// medium/long sequences, else built-in `sm_90+` TMA + Warp-Specialized FMHA, else `cp.async` FA2).
    AutoExact = 0,
    /// Built-in zero-DLL open-source `sm_90+` TMA + Warp-Specialized `BF16` / `FP16` FMHA.
    BuiltinTmaBf16 = 1,
    /// Built-in `cp.async` FlashAttention-2 `BF16` / `FP16` kernel.
    BuiltinFa2Bf16 = 2,
    /// Dynamic `libcudnn.so.9` / `cudnn64_9.dll` C-Graph SDPA (falls back cleanly if absent).
    CudnnBf16 = 3,
    /// Legacy FP8 QK and FP8 PV with online softmax tile skip, distinct from SageAttention2++.
    Sage2Fp8 = 4,
    /// Blackwell (`sm_120a`) `SageAttention3` Microscaling `NVFP4` (`E2M1` + `UE4M3` two-level block scaling
    /// + read-only `Q/K/V` mean-subtraction & `delta_s` synthesis) on `>= 256` tokens.
    Sage3NvFp4 = 5,
    /// Near-lossless hybrid schedule: exact `BF16`/`FP16` (`AutoExact`) on boundary steps `0` and `N - 1`
    /// (when `N >= 3`), and `Sage3NvFp4` (on `sm_120+`) or `CkInt8` (`62.4 dB` INT8 Tensor Core on `sm_80..sm_90`)
    /// on interior steps `1 .. N - 1`.
    HybridLossless = 6,
    /// `comfy-kitchen` / Sage1-derived pure `INT8` Tensor Core attention (`INT8 QK^T + INT8 PV` with Hadamard
    /// `ConvRot128` rotation, `62.4 dB` PSNR across `sm_80` / `sm_86` / `sm_89` / `sm_90` / `sm_120`).
    CkInt8 = 7,
    /// `Sol-Attn` (`arXiv:2607.24027`) block-routed sparse `INT8` Tensor Core attention with pooled centroid tail.
    SolSparse = 8,
    /// `Spark-Attn` (`arXiv:2611.24256`) `Spark-Reblock` (`INT8` MMA covariance tree token regrouping)
    /// + `Spark-Reweight` (anchor-query softmax mass-calibrated virtual summary keys) sparse `INT8` attention.
    SparkSparse = 9,
    /// SageAttention2++: INT8 QK, E4M3 PV with FP16 partials
    /// and FP32 running sums. No tile skipping. Unsupported calls use exact attention.
    SageInt8Fp8 = 10,
}

impl Default for AttentionPrecisionPolicy {
    fn default() -> Self {
        default_attention_policy()
    }
}

impl AttentionPrecisionPolicy {
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "auto_exact" | "exact" | "bf16" | "fp16" => Ok(Self::AutoExact),
            "tma" | "tma_ws" | "builtin_tma" | "builtin_tma_bf16" => Ok(Self::BuiltinTmaBf16),
            "fa2" | "flash_attn2" | "builtin_fa2" | "builtin_fa2_bf16" => Ok(Self::BuiltinFa2Bf16),
            "cudnn" | "cudnn9" | "cudnn_bf16" | "cudnn_sdpa" => Ok(Self::CudnnBf16),
            "sage2" | "sage2_fp8" | "fp8" | "sage_fp8" => Ok(Self::Sage2Fp8),
            "sage_int8_fp8" | "sage2++" | "sageattention2++" => Ok(Self::SageInt8Fp8),
            "sage3" | "sage3_nvfp4" | "nvfp4" | "fp4" | "sage_nvfp4" => Ok(Self::Sage3NvFp4),
            "hybrid" | "hybrid_lossless" | "sage3_hybrid" | "lossless_hybrid" => {
                Ok(Self::HybridLossless)
            }
            "ck_int8" | "int8" | "comfy_kitchen_int8" | "sage_int8" | "sage1_int8" => {
                Ok(Self::CkInt8)
            }
            "sol" | "sol_sparse" | "sol_attn" | "sol_tau1" | "sol_top50" | "sol_top25"
            | "sol_top12" => Ok(Self::SolSparse),
            "spark" | "spark_sparse" | "spark_attn" | "spark_tau1" | "spark_top50"
            | "spark_top25" | "spark_top12" => Ok(Self::SparkSparse),
            other => bail!(
                "Unknown attention_policy '{other}' (expected auto_exact, builtin_tma_bf16, builtin_fa2_bf16, cudnn_bf16, ck_int8, sage2_fp8, sage_int8_fp8, sage3_nvfp4, hybrid_lossless, sol_sparse, or spark_sparse)"
            ),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AutoExact => "auto_exact",
            Self::BuiltinTmaBf16 => "builtin_tma_bf16",
            Self::BuiltinFa2Bf16 => "builtin_fa2_bf16",
            Self::CudnnBf16 => "cudnn_bf16",
            Self::Sage2Fp8 => "sage2_fp8",
            Self::SageInt8Fp8 => "sage_int8_fp8",
            Self::Sage3NvFp4 => "sage3_nvfp4",
            Self::HybridLossless => "hybrid_lossless",
            Self::CkInt8 => "ck_int8",
            Self::SolSparse => "sol_sparse",
            Self::SparkSparse => "spark_sparse",
        }
    }

    #[inline]
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::BuiltinTmaBf16,
            2 => Self::BuiltinFa2Bf16,
            3 => Self::CudnnBf16,
            4 => Self::Sage2Fp8,
            5 => Self::Sage3NvFp4,
            6 => Self::HybridLossless,
            7 => Self::CkInt8,
            8 => Self::SolSparse,
            9 => Self::SparkSparse,
            10 => Self::SageInt8Fp8,
            _ => Self::AutoExact,
        }
    }
}

/// Per-workflow / per-request customizable attention execution parameters.
/// Compact `Copy` struct propagated across threads (`PersistentDiffusionWorkgroup`, `CFGGuider`)
/// and hashed into `CUgraph` cache keys so multiple workflows with different attention nodes
/// run back-to-back on the exact same hot loaded model with `0 ms` reload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionOptions {
    pub policy: AttentionPrecisionPolicy,
    pub fallback_policy: AttentionPrecisionPolicy,
    /// Active denoising step start in permille `[0, 1000]` (`0` = `0.0%`).
    pub start_permille: u16,
    /// Active denoising step end in permille `[0, 1000]` (`1000` = `100.0%`).
    pub end_permille: u16,
    /// Minimum sequence length to activate quantized or sparse attention (`0` = policy default).
    pub min_tokens: u32,
    /// `SOL` / `Spark` adaptive threshold `tau * 1000` (`1000` = `1.0`).
    pub tau_milli: u16,
    /// Optional `SOL` / `Spark` top-k routed key-block ratio in permille `[0, 1000]` (`0` = use `tau_milli`).
    pub topk_permille: u16,
    /// Explicit leading sink token count (`0` = model conditioning default).
    pub sink_tokens: u32,
    /// Bitmask of transformer block indices `0..63` forced to run `fallback_policy`.
    pub dense_blocks_mask: u64,
    /// Enables `Spark-Reblock` (`INT8` MMA covariance tree token regrouping) in `SparkSparse`.
    pub spark_reblock: bool,
    /// Enables `Spark-Reweight` (anchor-query softmax mass-calibrated virtual summary keys) in `SparkSparse`.
    pub spark_reweight: bool,
}

impl Default for AttentionOptions {
    fn default() -> Self {
        Self::from_policy(default_attention_policy())
    }
}

impl AttentionOptions {
    #[inline]
    pub const fn from_policy(policy: AttentionPrecisionPolicy) -> Self {
        Self {
            policy,
            fallback_policy: AttentionPrecisionPolicy::AutoExact,
            start_permille: 0,
            end_permille: 1000,
            min_tokens: 0,
            tau_milli: 1000,
            topk_permille: 0,
            sink_tokens: 0,
            dense_blocks_mask: 0,
            spark_reblock: true,
            spark_reweight: true,
        }
    }

    /// Parses a policy name or preset shorthand (`"spark_top25"`, `"sol_top50"`, `"ck_int8"`, etc.).
    pub fn from_preset_name(name: &str) -> Result<Self> {
        let lower = name.trim().to_ascii_lowercase();
        let policy = AttentionPrecisionPolicy::from_name(&lower)?;
        let mut opts = Self::from_policy(policy);
        match lower.as_str() {
            "sol_top50" | "spark_top50" => opts.topk_permille = 500,
            "sol_top25" | "spark_top25" => opts.topk_permille = 250,
            "sol_top12" | "spark_top12" => opts.topk_permille = 125,
            _ => {}
        }
        Ok(opts)
    }
}

static DEFAULT_ATTN_POLICY_ATOMIC: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(255);

#[inline]
pub fn default_attention_policy() -> AttentionPrecisionPolicy {
    use std::sync::atomic::Ordering;
    let cur = DEFAULT_ATTN_POLICY_ATOMIC.load(Ordering::Relaxed);
    if cur != 255 {
        return AttentionPrecisionPolicy::from_u8(cur);
    }
    let parsed = std::env::var("DK_ATTN_POLICY")
        .ok()
        .and_then(|s| AttentionPrecisionPolicy::from_name(&s).ok())
        .unwrap_or(AttentionPrecisionPolicy::AutoExact);
    let _ = DEFAULT_ATTN_POLICY_ATOMIC.compare_exchange(
        255,
        parsed as u8,
        Ordering::Relaxed,
        Ordering::Relaxed,
    );
    AttentionPrecisionPolicy::from_u8(DEFAULT_ATTN_POLICY_ATOMIC.load(Ordering::Relaxed))
}

#[inline]
pub fn set_default_attention_policy(policy: AttentionPrecisionPolicy) {
    DEFAULT_ATTN_POLICY_ATOMIC.store(policy as u8, std::sync::atomic::Ordering::Relaxed);
}

/// Thread-propagatable snapshot of the active `(options, step_idx, total_steps)` denoising step context.
#[derive(Debug, Clone)]
pub struct AttentionStepContext {
    pub schedule: Option<std::sync::Arc<AttentionSchedule>>,
    /// Set by `for_exchange` for the ranks of a sequence exchange.
    pub exchange: Option<std::sync::Arc<ExchangePlan>>,
    /// Where sequence exchanges note what they ran for a method named without a
    /// schedule: the method, or exact attention in its place.
    pub exchanged: Option<std::sync::Arc<ExchangeRecord>>,
    /// The heads and query rows of the attention one device would run, set by a rank
    /// of a sequence split around attention that computes a share of it: some of its
    /// heads, or some of its rows. Exact attention chooses its tiles by the size of a
    /// call, and the tilings round differently, so a rank chooses by this size and its
    /// share has the bytes it has on one device.
    pub unsplit: Option<(usize, usize)>,
    pub site: AttentionSite,
    pub active: bool,
    pub policy: AttentionPrecisionPolicy,
    pub options: AttentionOptions,
    pub step_idx: usize,
    pub total_steps: usize,
}

impl Default for AttentionStepContext {
    fn default() -> Self {
        Self {
            schedule: None,
            exchange: None,
            exchanged: None,
            unsplit: None,
            site: AttentionSite::SelfAttention,
            active: false,
            policy: AttentionPrecisionPolicy::AutoExact,
            options: AttentionOptions::from_policy(AttentionPrecisionPolicy::AutoExact),
            step_idx: 0,
            total_steps: 1,
        }
    }
}

impl AttentionStepContext {
    #[inline]
    pub fn new(policy: AttentionPrecisionPolicy, step_idx: usize, total_steps: usize) -> Self {
        Self::with_options(AttentionOptions::from_policy(policy), step_idx, total_steps)
    }

    #[inline]
    pub fn with_options(options: AttentionOptions, step_idx: usize, total_steps: usize) -> Self {
        Self {
            schedule: None,
            exchange: None,
            exchanged: None,
            unsplit: None,
            site: AttentionSite::SelfAttention,
            active: true,
            policy: options.policy,
            options,
            step_idx,
            total_steps: total_steps.max(1),
        }
    }

    #[inline]
    pub fn install(self) -> AttentionStepGuard {
        AttentionStepGuard::from_context(self)
    }

    #[inline]
    pub fn effective_options(&self) -> AttentionOptions {
        if self.active {
            let mut o = self.options;
            o.policy = self.policy;
            o
        } else {
            AttentionOptions::from_policy(default_attention_policy())
        }
    }

    #[inline]
    fn resolve_concrete_policy(&self, raw: AttentionPrecisionPolicy) -> AttentionPrecisionPolicy {
        match raw {
            AttentionPrecisionPolicy::HybridLossless => {
                let is_boundary = if self.total_steps >= 12 {
                    self.step_idx < 2 || self.step_idx + 2 >= self.total_steps
                } else if self.total_steps >= 3 {
                    self.step_idx == 0 || self.step_idx + 1 >= self.total_steps
                } else {
                    false
                };
                if is_boundary {
                    AttentionPrecisionPolicy::AutoExact
                } else if unsafe { dk_has_sage3_nvfp4() } {
                    AttentionPrecisionPolicy::Sage3NvFp4
                } else {
                    AttentionPrecisionPolicy::CkInt8
                }
            }
            other => other,
        }
    }

    #[inline]
    pub fn resolve_fallback_policy(&self) -> AttentionPrecisionPolicy {
        let opts = self.effective_options();
        let fb = match opts.fallback_policy {
            AttentionPrecisionPolicy::SolSparse | AttentionPrecisionPolicy::SparkSparse => {
                AttentionPrecisionPolicy::AutoExact
            }
            other => other,
        };
        self.resolve_concrete_policy(fb)
    }

    #[inline]
    pub fn is_step_in_active_window(&self) -> bool {
        let opts = self.effective_options();
        if opts.start_permille == 0 && opts.end_permille >= 1000 {
            return true;
        }
        let tot = self.total_steps.max(1) as u64;
        let step_pm = ((self.step_idx.min(self.total_steps.saturating_sub(1)) as u64) * 1000) / tot;
        step_pm >= (opts.start_permille as u64) && step_pm < (opts.end_permille as u64)
    }

    #[inline]
    pub fn resolve_effective_policy(&self) -> AttentionPrecisionPolicy {
        let opts = self.effective_options();
        if !self.is_step_in_active_window() {
            return self.resolve_fallback_policy();
        }
        self.resolve_concrete_policy(opts.policy)
    }
}

std::thread_local! {
    static TLS_ATTN_STEP_CTX: std::cell::RefCell<AttentionStepContext> =
        const { std::cell::RefCell::new(AttentionStepContext {
            schedule: None,
            exchange: None,
            exchanged: None,
            unsplit: None,
            site: AttentionSite::SelfAttention,
            active: false,
            policy: AttentionPrecisionPolicy::AutoExact,
            options: AttentionOptions::from_policy(AttentionPrecisionPolicy::AutoExact),
            step_idx: 0,
            total_steps: 1,
        }) };
    static TLS_ATTN_BLOCK_IDX: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
    static TLS_ATTN_SINK_HINT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// RAII scope guard pushing an `AttentionStepContext` onto the current OS thread (restoring previous state on drop).
pub struct AttentionStepGuard {
    prev: AttentionStepContext,
}

impl AttentionStepGuard {
    #[inline]
    pub fn new(policy: AttentionPrecisionPolicy, step_idx: usize, total_steps: usize) -> Self {
        Self::from_context(AttentionStepContext::new(policy, step_idx, total_steps))
    }

    #[inline]
    pub fn with_options(options: AttentionOptions, step_idx: usize, total_steps: usize) -> Self {
        Self::from_context(AttentionStepContext::with_options(
            options,
            step_idx,
            total_steps,
        ))
    }

    #[inline]
    pub fn from_context(ctx: AttentionStepContext) -> Self {
        let prev = TLS_ATTN_STEP_CTX.with(|c| c.replace(ctx));
        Self { prev }
    }
}

impl Drop for AttentionStepGuard {
    #[inline]
    fn drop(&mut self) {
        TLS_ATTN_STEP_CTX.with(|c| std::mem::swap(&mut *c.borrow_mut(), &mut self.prev));
    }
}

/// RAII scope guard recording the active transformer block index `bi` on the current thread
/// so `AttentionOptions::dense_blocks_mask` can keep selected layers dense across any model family.
pub struct AttentionBlockGuard {
    prev: u32,
}

impl AttentionBlockGuard {
    #[inline]
    pub fn new(block_idx: usize) -> Self {
        let val = u32::try_from(block_idx).unwrap_or(u32::MAX - 1);
        let prev = TLS_ATTN_BLOCK_IDX.with(|c| {
            let old = c.get();
            c.set(val);
            old
        });
        Self { prev }
    }
}

impl Drop for AttentionBlockGuard {
    #[inline]
    fn drop(&mut self) {
        let prev = self.prev;
        TLS_ATTN_BLOCK_IDX.with(|c| c.set(prev));
    }
}

#[inline]
pub fn current_attention_block_index() -> Option<usize> {
    let v = TLS_ATTN_BLOCK_IDX.with(|c| c.get());
    if v == u32::MAX {
        None
    } else {
        Some(v as usize)
    }
}

/// RAII scope guard advertising a model's natural conditioning prefix token count (e.g. `s_txt` in
/// joint MMDiTs `Flux`, `Qwen-Image`, `NextDiT`, `MiniMax-H3`) as exact attention sinks for `SOL` / `Spark`.
pub struct AttentionSinkHintGuard {
    prev: u32,
}

impl AttentionSinkHintGuard {
    #[inline]
    pub fn new(sink_tokens: u32) -> Self {
        let prev = TLS_ATTN_SINK_HINT.with(|c| {
            let old = c.get();
            c.set(sink_tokens);
            old
        });
        Self { prev }
    }
}

impl Drop for AttentionSinkHintGuard {
    #[inline]
    fn drop(&mut self) {
        let prev = self.prev;
        TLS_ATTN_SINK_HINT.with(|c| c.set(prev));
    }
}

#[inline]
pub fn current_attention_sink_hint() -> u32 {
    TLS_ATTN_SINK_HINT.with(|c| c.get())
}

#[inline]
pub fn current_attention_step_context() -> AttentionStepContext {
    TLS_ATTN_STEP_CTX.with(|c| c.borrow().clone())
}

#[inline]
pub fn current_effective_attention_policy() -> AttentionPrecisionPolicy {
    current_attention_step_context().resolve_effective_policy()
}

#[inline]
fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Returns a deterministic 64-bit tag identifying the current step's effective attention kernel family
/// and active sparse/quantized customization parameters so `BlockStreamer` separates `CUgraph` buckets cleanly
/// across `HybridLossless` boundary vs interior steps and across interleaved workflows on one hot model.
#[inline]
pub fn current_effective_attention_graph_tag() -> u64 {
    let ctx = current_attention_step_context();
    let eff = ctx.resolve_effective_policy();
    let opts = ctx.effective_options();
    let in_win = ctx.is_step_in_active_window();
    let mask = if in_win { opts.dense_blocks_mask } else { 0 };
    let is_pure_exact = matches!(
        eff,
        AttentionPrecisionPolicy::AutoExact
            | AttentionPrecisionPolicy::BuiltinTmaBf16
            | AttentionPrecisionPolicy::BuiltinFa2Bf16
            | AttentionPrecisionPolicy::CudnnBf16
    ) && mask == 0;
    if is_pure_exact {
        return (eff as u64).wrapping_add(1);
    }
    let fb = ctx.resolve_fallback_policy();
    let mut h = (eff as u64).wrapping_add(1);
    h = splitmix64_mix(h ^ ((fb as u64) << 8) ^ ((opts.min_tokens as u64) << 16));
    h = splitmix64_mix(h ^ mask);
    if matches!(
        eff,
        AttentionPrecisionPolicy::SolSparse | AttentionPrecisionPolicy::SparkSparse
    ) {
        let flags = (u64::from(opts.spark_reblock) << 1) | u64::from(opts.spark_reweight);
        let packed = (opts.tau_milli as u64)
            | ((opts.topk_permille as u64) << 16)
            | ((opts.sink_tokens as u64) << 32)
            | (flags << 60);
        h = splitmix64_mix(h ^ packed);
    }
    h.max(16)
}

/// Returns `true` if the current step's effective (or dense-block fallback) attention policy may dispatch into dynamic `cuDNN 9` SDPA.
#[inline]
pub fn current_step_may_use_cudnn() -> bool {
    let ctx = current_attention_step_context();
    let eff = ctx.resolve_effective_policy();
    let fb = ctx.resolve_fallback_policy();
    let opts = ctx.effective_options();
    let eff_cudnn = matches!(
        eff,
        AttentionPrecisionPolicy::AutoExact
            | AttentionPrecisionPolicy::CudnnBf16
            | AttentionPrecisionPolicy::SageInt8Fp8
    );
    let fb_cudnn = (opts.dense_blocks_mask != 0
        || matches!(
            eff,
            AttentionPrecisionPolicy::SolSparse
                | AttentionPrecisionPolicy::SparkSparse
                | AttentionPrecisionPolicy::CkInt8
                | AttentionPrecisionPolicy::Sage2Fp8
                | AttentionPrecisionPolicy::Sage3NvFp4
        ))
        && matches!(
            fb,
            AttentionPrecisionPolicy::AutoExact
                | AttentionPrecisionPolicy::CudnnBf16
                | AttentionPrecisionPolicy::SageInt8Fp8
        );
    (eff_cudnn || fb_cudnn) && unsafe { dk_has_cudnn_sdpa() }
}

/// Prewarms dynamic shared-memory attributes (`> 48 KB` opt-in SMEM) and optional `cudnnHandle_t`
/// outside CUDA stream capture. Each underlying C++ prewarm routine caches per-device initialization atomically.
#[inline]
pub fn prewarm_attention_kernels() {
    unsafe {
        dk_prewarm_fa_tma_ws();
        dk_prewarm_sage3_nvfp4();
        dk_prewarm_ck_int8();
        if current_step_may_use_cudnn() {
            dk_prewarm_cudnn_sdpa();
        }
    }
}

/// Sequence length threshold at or above which `AutoExact` prefers `cuDNN 9` C-Graph SDPA / TMA WS on GQA (`hq != hkv`).
const AUTO_EXACT_GQA_CUDNN_MIN_SEQ: usize = 2048;
/// Minimum query/KV token length for quantized `SageAttention2++` / `SageAttention3` modes
/// (keeps tiny text cross-attention layers in exact `BF16` / `FP16`).
const LOWBIT_ATTN_MIN_SEQ: usize = 256;

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn run_exact_attn_hierarchy(
    policy: AttentionPrecisionPolicy,
    require: bool,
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
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_bf16: bool,
    is_causal: bool,
    stream: *mut c_void,
) -> Option<&'static str> {
    let dt_flag = i32::from(is_bf16);
    let causal_flag = i32::from(is_causal);
    let hd = head_dim as i64;

    match policy {
        AttentionPrecisionPolicy::BuiltinFa2Bf16 => {
            if dk_fa2_fwd(
                q,
                q_stride_b as i64,
                q_stride_s as i64,
                hd,
                k,
                k_stride_b as i64,
                k_stride_s as i64,
                hd,
                v,
                v_stride_b as i64,
                v_stride_s as i64,
                hd,
                out,
                o_stride_b as i64,
                o_stride_s as i64,
                hd,
                b as i32,
                sq as i32,
                skv as i32,
                hq as i32,
                hkv as i32,
                head_dim as i32,
                dt_flag,
                causal_flag,
                stream,
            ) {
                return Some("builtin_fa2_bf16");
            }
        }
        AttentionPrecisionPolicy::BuiltinTmaBf16 => {
            if dk_fa_tma_ws_fwd(
                q,
                q_stride_b as i64,
                q_stride_s as i64,
                hd,
                k,
                k_stride_b as i64,
                k_stride_s as i64,
                hd,
                v,
                v_stride_b as i64,
                v_stride_s as i64,
                hd,
                out,
                o_stride_b as i64,
                o_stride_s as i64,
                hd,
                b as i32,
                sq as i32,
                skv as i32,
                hq as i32,
                hkv as i32,
                head_dim as i32,
                dt_flag,
                causal_flag,
                stream,
            ) {
                return Some("builtin_tma_bf16");
            }
            if require {
                return None;
            }
            if dk_fa2_fwd(
                q,
                q_stride_b as i64,
                q_stride_s as i64,
                hd,
                k,
                k_stride_b as i64,
                k_stride_s as i64,
                hd,
                v,
                v_stride_b as i64,
                v_stride_s as i64,
                hd,
                out,
                o_stride_b as i64,
                o_stride_s as i64,
                hd,
                b as i32,
                sq as i32,
                skv as i32,
                hq as i32,
                hkv as i32,
                head_dim as i32,
                dt_flag,
                causal_flag,
                stream,
            ) {
                return Some("builtin_fa2_bf16");
            }
        }
        AttentionPrecisionPolicy::CudnnBf16 => {
            if dk_cudnn_sdpa_fwd(
                q,
                q_stride_b as i64,
                q_stride_s as i64,
                hd,
                k,
                k_stride_b as i64,
                k_stride_s as i64,
                hd,
                v,
                v_stride_b as i64,
                v_stride_s as i64,
                hd,
                out,
                o_stride_b as i64,
                o_stride_s as i64,
                hd,
                std::ptr::null_mut(),
                0,
                b as i32,
                sq as i32,
                skv as i32,
                hq as i32,
                hkv as i32,
                head_dim as i32,
                dt_flag,
                causal_flag,
                stream,
            ) {
                return Some("cudnn_bf16");
            }
            if require {
                return None;
            }
            if dk_fa_tma_ws_fwd(
                q,
                q_stride_b as i64,
                q_stride_s as i64,
                hd,
                k,
                k_stride_b as i64,
                k_stride_s as i64,
                hd,
                v,
                v_stride_b as i64,
                v_stride_s as i64,
                hd,
                out,
                o_stride_b as i64,
                o_stride_s as i64,
                hd,
                b as i32,
                sq as i32,
                skv as i32,
                hq as i32,
                hkv as i32,
                head_dim as i32,
                dt_flag,
                causal_flag,
                stream,
            ) {
                return Some("builtin_tma_bf16");
            }
            if dk_fa2_fwd(
                q,
                q_stride_b as i64,
                q_stride_s as i64,
                hd,
                k,
                k_stride_b as i64,
                k_stride_s as i64,
                hd,
                v,
                v_stride_b as i64,
                v_stride_s as i64,
                hd,
                out,
                o_stride_b as i64,
                o_stride_s as i64,
                hd,
                b as i32,
                sq as i32,
                skv as i32,
                hq as i32,
                hkv as i32,
                head_dim as i32,
                dt_flag,
                causal_flag,
                stream,
            ) {
                return Some("builtin_fa2_bf16");
            }
        }
        _ => {
            // `AutoExact` (and fallback from `Sage2Fp8` / `Sage3NvFp4`):
            // On GQA (`hq != hkv`) at medium/long sequences (`>= 2048`), dynamic `cuDNN 9` C-Graph SDPA
            // and built-in `sm_90+` TMA Warp-Specialized FMHA outperform `cp.async` FA2.
            // On MHA (`hq == hkv`), our 8-warp `dk_fa2_fwd` sustains up to 393 TFLOPS on `sm_120`
            // (exceeding both PyTorch `cuDNN 9` SDPA and 12-warp TMA WS where 4 warps are dedicated to TMA).
            if hq != hkv
                && sq >= AUTO_EXACT_GQA_CUDNN_MIN_SEQ
                && skv >= AUTO_EXACT_GQA_CUDNN_MIN_SEQ
            {
                if dk_has_cudnn_sdpa()
                    && dk_cudnn_sdpa_fwd(
                        q,
                        q_stride_b as i64,
                        q_stride_s as i64,
                        hd,
                        k,
                        k_stride_b as i64,
                        k_stride_s as i64,
                        hd,
                        v,
                        v_stride_b as i64,
                        v_stride_s as i64,
                        hd,
                        out,
                        o_stride_b as i64,
                        o_stride_s as i64,
                        hd,
                        std::ptr::null_mut(),
                        0,
                        b as i32,
                        sq as i32,
                        skv as i32,
                        hq as i32,
                        hkv as i32,
                        head_dim as i32,
                        dt_flag,
                        causal_flag,
                        stream,
                    )
                {
                    return Some("cudnn_bf16");
                }
                if dk_fa_tma_ws_fwd(
                    q,
                    q_stride_b as i64,
                    q_stride_s as i64,
                    hd,
                    k,
                    k_stride_b as i64,
                    k_stride_s as i64,
                    hd,
                    v,
                    v_stride_b as i64,
                    v_stride_s as i64,
                    hd,
                    out,
                    o_stride_b as i64,
                    o_stride_s as i64,
                    hd,
                    b as i32,
                    sq as i32,
                    skv as i32,
                    hq as i32,
                    hkv as i32,
                    head_dim as i32,
                    dt_flag,
                    causal_flag,
                    stream,
                ) {
                    return Some("builtin_tma_bf16");
                }
            }
            if dk_fa2_fwd(
                q,
                q_stride_b as i64,
                q_stride_s as i64,
                hd,
                k,
                k_stride_b as i64,
                k_stride_s as i64,
                hd,
                v,
                v_stride_b as i64,
                v_stride_s as i64,
                hd,
                out,
                o_stride_b as i64,
                o_stride_s as i64,
                hd,
                b as i32,
                sq as i32,
                skv as i32,
                hq as i32,
                hkv as i32,
                head_dim as i32,
                dt_flag,
                causal_flag,
                stream,
            ) {
                return Some("builtin_fa2_bf16");
            }
            if dk_fa_tma_ws_fwd(
                q,
                q_stride_b as i64,
                q_stride_s as i64,
                hd,
                k,
                k_stride_b as i64,
                k_stride_s as i64,
                hd,
                v,
                v_stride_b as i64,
                v_stride_s as i64,
                hd,
                out,
                o_stride_b as i64,
                o_stride_s as i64,
                hd,
                b as i32,
                sq as i32,
                skv as i32,
                hq as i32,
                hkv as i32,
                head_dim as i32,
                dt_flag,
                causal_flag,
                stream,
            ) {
                return Some("builtin_tma_bf16");
            }
            if dk_has_cudnn_sdpa()
                && dk_cudnn_sdpa_fwd(
                    q,
                    q_stride_b as i64,
                    q_stride_s as i64,
                    hd,
                    k,
                    k_stride_b as i64,
                    k_stride_s as i64,
                    hd,
                    v,
                    v_stride_b as i64,
                    v_stride_s as i64,
                    hd,
                    out,
                    o_stride_b as i64,
                    o_stride_s as i64,
                    hd,
                    std::ptr::null_mut(),
                    0,
                    b as i32,
                    sq as i32,
                    skv as i32,
                    hq as i32,
                    hkv as i32,
                    head_dim as i32,
                    dt_flag,
                    causal_flag,
                    stream,
                )
            {
                return Some("cudnn_bf16");
            }
        }
    }

    if require && policy != AttentionPrecisionPolicy::AutoExact {
        return None;
    }
    if o_stride_s == hq * head_dim && o_stride_b == sq * hq * head_dim {
        let rc = if is_bf16 {
            dk_flash_attn_bf16(
                q,
                q_stride_b as i64,
                q_stride_s as i64,
                k,
                k_stride_b as i64,
                k_stride_s as i64,
                v,
                v_stride_b as i64,
                v_stride_s as i64,
                out,
                b as i32,
                sq as i32,
                skv as i32,
                hq as i32,
                hkv as i32,
                head_dim as i32,
                causal_flag,
                stream,
            )
        } else {
            dk_flash_attn_f16(
                q,
                q_stride_b as i64,
                q_stride_s as i64,
                k,
                k_stride_b as i64,
                k_stride_s as i64,
                v,
                v_stride_b as i64,
                v_stride_s as i64,
                out,
                b as i32,
                sq as i32,
                skv as i32,
                hq as i32,
                hkv as i32,
                head_dim as i32,
                causal_flag,
                stream,
            )
        };
        if rc == 0 {
            return Some("flash_exact");
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
unsafe fn try_run_ck_int8_chunked(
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
    ws_ptr: *mut c_void,
    ws_cap: usize,
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_bf16: bool,
    stream: *mut c_void,
) -> bool {
    if !active_kernel_vtable().supports_ck_int8_sdpa {
        return false;
    }
    if ws_ptr.is_null()
        || ws_cap == 0
        || b == 0
        || hkv == 0
        || (hq % hkv) != 0
        || !matches!(head_dim, 64 | 128 | 256)
    {
        return false;
    }
    let dtype_code = if is_bf16 { 2 } else { 1 };
    let full_need = ck_int8_sdpa_scratch_bytes(b, hq, sq, hkv, skv, head_dim);
    if full_need <= ws_cap {
        ck_int8_sdpa_strided(
            q,
            q_stride_b,
            q_stride_s,
            head_dim,
            k,
            k_stride_b,
            k_stride_s,
            head_dim,
            v,
            v_stride_b,
            v_stride_s,
            head_dim,
            out,
            o_stride_b,
            o_stride_s,
            head_dim,
            ws_ptr as *mut u8,
            b,
            sq,
            skv,
            hq,
            hkv,
            head_dim,
            dtype_code,
            stream,
        );
        return true;
    }
    let ratio = hq / hkv;
    let mut ch_hkv = hkv;
    while ch_hkv > 0 {
        if ck_int8_sdpa_scratch_bytes(1, ch_hkv * ratio, sq, ch_hkv, skv, head_dim) <= ws_cap {
            break;
        }
        ch_hkv /= 2;
    }
    if ch_hkv == 0 {
        return false;
    }
    for bi in 0..b {
        let mut g0 = 0usize;
        while g0 < hkv {
            let cur_hkv = (hkv - g0).min(ch_hkv);
            let hq0 = g0 * ratio;
            let cur_hq = cur_hkv * ratio;
            let q_sub = (q as *const u8).add((bi * q_stride_b + hq0 * head_dim) * 2) as *const c_void;
            let k_sub = (k as *const u8).add((bi * k_stride_b + g0 * head_dim) * 2) as *const c_void;
            let v_sub = (v as *const u8).add((bi * v_stride_b + g0 * head_dim) * 2) as *const c_void;
            let o_sub = (out as *mut u8).add((bi * o_stride_b + hq0 * head_dim) * 2) as *mut c_void;
            ck_int8_sdpa_strided(
                q_sub,
                q_stride_b,
                q_stride_s,
                head_dim,
                k_sub,
                k_stride_b,
                k_stride_s,
                head_dim,
                v_sub,
                v_stride_b,
                v_stride_s,
                head_dim,
                o_sub,
                o_stride_b,
                o_stride_s,
                head_dim,
                ws_ptr as *mut u8,
                1,
                sq,
                skv,
                cur_hq,
                cur_hkv,
                head_dim,
                dtype_code,
                stream,
            );
            g0 += cur_hkv;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
unsafe fn try_run_sol_or_spark_chunked(
    is_spark: bool,
    opts: AttentionOptions,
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
    ws_ptr: *mut c_void,
    ws_cap: usize,
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_bf16: bool,
    is_causal: bool,
    stream: *mut c_void,
) -> bool {
    if !active_kernel_vtable().supports_sol_spark_sparse {
        return false;
    }
    let sparse_min = if opts.min_tokens > 0 {
        (opts.min_tokens as usize).max(128)
    } else {
        1024
    };
    if ws_ptr.is_null()
        || ws_cap == 0
        || is_causal
        || head_dim != 128
        || hq != hkv
        || sq != skv
        || sq < sparse_min
        || b == 0
        || hq == 0
        || (sq + 63) / 64 > 65535
    {
        return false;
    }

    let sink_tok = if opts.sink_tokens > 0 {
        opts.sink_tokens as usize
    } else {
        current_attention_sink_hint() as usize
    };
    let ntb = (sq + 63) / 64;
    let sink_blocks = ((sink_tok + 63) / 64).min(ntb);
    let topk_count = if opts.topk_permille > 0 {
        let rem = ntb.saturating_sub(sink_blocks);
        if rem == 0 {
            0
        } else {
            (((rem as f32) * (opts.topk_permille as f32) * 0.001f32).round() as i32).max(1)
        }
    } else {
        -1
    };
    let tau = (opts.tau_milli.max(1) as f32) * 0.001f32;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let elem = if is_bf16 { 2 } else { 1 };
    let reblock_i = i32::from(opts.spark_reblock);
    let reweight_i = i32::from(opts.spark_reweight);

    let need_for = |nb: usize, nh: usize| -> usize {
        if nb * nh > 65535 {
            return usize::MAX;
        }
        if is_spark {
            spark_attn_workspace_bytes(nb as i32, sq as i32, nh as i32)
        } else {
            sol_attn_workspace_bytes(nb, sq, skv, nh, 0).0
        }
    };

    if need_for(b, hq) <= ws_cap {
        if is_spark {
            launch_spark_attn_strided(
                q,
                k,
                v,
                out,
                ws_ptr,
                b as i32,
                sq as i32,
                hq as i32,
                head_dim as i32,
                elem,
                tau,
                scale,
                sink_blocks as i32,
                topk_count,
                reblock_i,
                reweight_i,
                q_stride_b as i64,
                q_stride_s as i64,
                head_dim as i64,
                k_stride_b as i64,
                k_stride_s as i64,
                head_dim as i64,
                v_stride_b as i64,
                v_stride_s as i64,
                head_dim as i64,
                o_stride_b as i64,
                o_stride_s as i64,
                head_dim as i64,
                stream,
            );
        } else {
            launch_sol_attn_strided(
                q,
                k,
                v,
                out,
                ws_ptr,
                b as i32,
                sq as i32,
                skv as i32,
                hq as i32,
                head_dim as i32,
                elem,
                tau,
                scale,
                std::ptr::null(),
                std::ptr::null(),
                1,
                0,
                sink_blocks as i32,
                0,
                sink_blocks as i32,
                0,
                q_stride_b as i64,
                q_stride_s as i64,
                head_dim as i64,
                k_stride_b as i64,
                k_stride_s as i64,
                head_dim as i64,
                v_stride_b as i64,
                v_stride_s as i64,
                head_dim as i64,
                o_stride_b as i64,
                o_stride_s as i64,
                head_dim as i64,
                0,
                stream,
                std::ptr::null(),
                topk_count,
            );
        }
        return true;
    }

    let mut ch_h = hq;
    while ch_h > 0 {
        if need_for(1, ch_h) <= ws_cap {
            break;
        }
        ch_h /= 2;
    }
    if ch_h == 0 {
        return false;
    }

    for bi in 0..b {
        let mut h0 = 0usize;
        while h0 < hq {
            let cur_h = (hq - h0).min(ch_h);
            let q_sub = (q as *const u8).add((bi * q_stride_b + h0 * head_dim) * 2) as *const c_void;
            let k_sub = (k as *const u8).add((bi * k_stride_b + h0 * head_dim) * 2) as *const c_void;
            let v_sub = (v as *const u8).add((bi * v_stride_b + h0 * head_dim) * 2) as *const c_void;
            let o_sub = (out as *mut u8).add((bi * o_stride_b + h0 * head_dim) * 2) as *mut c_void;
            if is_spark {
                launch_spark_attn_strided(
                    q_sub,
                    k_sub,
                    v_sub,
                    o_sub,
                    ws_ptr,
                    1,
                    sq as i32,
                    cur_h as i32,
                    head_dim as i32,
                    elem,
                    tau,
                    scale,
                    sink_blocks as i32,
                    topk_count,
                    reblock_i,
                    reweight_i,
                    q_stride_b as i64,
                    q_stride_s as i64,
                    head_dim as i64,
                    k_stride_b as i64,
                    k_stride_s as i64,
                    head_dim as i64,
                    v_stride_b as i64,
                    v_stride_s as i64,
                    head_dim as i64,
                    o_stride_b as i64,
                    o_stride_s as i64,
                    head_dim as i64,
                    stream,
                );
            } else {
                launch_sol_attn_strided(
                    q_sub,
                    k_sub,
                    v_sub,
                    o_sub,
                    ws_ptr,
                    1,
                    sq as i32,
                    skv as i32,
                    cur_h as i32,
                    head_dim as i32,
                    elem,
                    tau,
                    scale,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    0,
                    sink_blocks as i32,
                    0,
                    sink_blocks as i32,
                    0,
                    q_stride_b as i64,
                    q_stride_s as i64,
                    head_dim as i64,
                    k_stride_b as i64,
                    k_stride_s as i64,
                    head_dim as i64,
                    v_stride_b as i64,
                    v_stride_s as i64,
                    head_dim as i64,
                    o_stride_b as i64,
                    o_stride_s as i64,
                    head_dim as i64,
                    0,
                    stream,
                    std::ptr::null(),
                    topk_count,
                );
            }
            h0 += cur_h;
        }
    }
    true
}

/// While it lives, exact attention of this thread chooses its tiles by the heads and
/// rows of the unsplit call. `None` on a backend whose attention has one tiling.
struct TilesAsUnsplit(unsafe extern "C" fn(i32, i32));

impl TilesAsUnsplit {
    fn name(heads: usize, rows: usize) -> Option<Self> {
        let name = active_kernel_vtable().dk_fa2_tiles_as?;
        unsafe { name(heads as i32, rows as i32) };
        Some(Self(name))
    }
}

impl Drop for TilesAsUnsplit {
    fn drop(&mut self) {
        unsafe { (self.0)(0, 0) };
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn flash_attn_strided_out_dispatch(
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
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_bf16: bool,
    is_causal: bool,
    stream: *mut c_void,
) -> Result<()> {
    use AttentionPrecisionPolicy as Method;
    let ctx = current_attention_step_context();
    let _tiles = ctx.unsplit.and_then(|(heads, rows)| TilesAsUnsplit::name(heads, rows));
    let scheduled = ctx
        .schedule
        .as_ref()
        .filter(|_| ctx.site != AttentionSite::Exchange)
        .zip(current_attention_block_index());
    let mut opts = ctx.effective_options();
    let mut eff_policy = ctx.resolve_effective_policy();
    if let Some((plan, block)) = scheduled {
        opts = plan.select(&ctx, block, sq);
        eff_policy = opts.policy;
    }
    let requested = eff_policy;
    let require = scheduled.is_some_and(|(plan, _)| plan.require);
    // Wan image keys explicitly opt out of Sage attention because it can produce NaNs.
    let image_restricted = scheduled.is_some()
        && ctx.site == AttentionSite::ImageCross
        && matches!(
            requested,
            Method::Sage2Fp8 | Method::Sage3NvFp4 | Method::SageInt8Fp8
        );
    if image_restricted {
        if require {
            bail!(
                "Required {} unavailable for Wan image cross-attention at step {}, block {:?}",
                requested.as_str(), ctx.step_idx, current_attention_block_index()
            );
        }
        eff_policy = Method::AutoExact;
    }
    let done = |actual: &'static str| {
        if let Some((plan, block)) = scheduled {
            let reason = if actual == requested.as_str() || requested == Method::AutoExact {
                None
            } else if image_restricted {
                Some("Wan image cross-attention disables Sage attention")
            } else if sq != skv || hq != hkv || is_causal {
                Some("Requested kernel declined this attention layout")
            } else if head_dim != 128 && matches!(requested, Method::SageInt8Fp8 | Method::SolSparse | Method::SparkSparse) {
                Some("Requested kernel needs head width 128")
            } else if sq < LOWBIT_ATTN_MIN_SEQ && matches!(requested, Method::SageInt8Fp8 | Method::Sage2Fp8 | Method::Sage3NvFp4) {
                Some("Sequence is below the quantized attention threshold")
            } else {
                Some("Requested kernel unavailable for this device, shape or managed workspace")
            };
            plan.record(&ctx, block, requested, actual, reason);
        }
        Ok(())
    };
    if opts.dense_blocks_mask != 0 && ctx.is_step_in_active_window() {
        if let Some(bi) = current_attention_block_index() {
            if bi < 64 && ((opts.dense_blocks_mask >> bi) & 1) != 0 {
                eff_policy = ctx.resolve_fallback_policy();
            }
        }
    }
    let hd = head_dim as i64;

    let mut ws_ptr: *mut c_void = std::ptr::null_mut();
    let mut ws_cap: usize = 0;
    if matches!(
        eff_policy,
        AttentionPrecisionPolicy::Sage3NvFp4
            | AttentionPrecisionPolicy::SageInt8Fp8
            | AttentionPrecisionPolicy::Sage2Fp8
            | AttentionPrecisionPolicy::CkInt8
            | AttentionPrecisionPolicy::SolSparse
            | AttentionPrecisionPolicy::SparkSparse
    ) {
        dk_get_attention_workspace(&mut ws_ptr, &mut ws_cap);
    }

    if matches!(
        eff_policy,
        AttentionPrecisionPolicy::SolSparse | AttentionPrecisionPolicy::SparkSparse
    ) {
        let is_spark = eff_policy == AttentionPrecisionPolicy::SparkSparse;
        if try_run_sol_or_spark_chunked(
            is_spark, opts, q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b,
            v_stride_s, out, o_stride_b, o_stride_s, ws_ptr, ws_cap, b, sq, skv, hq, hkv,
            head_dim, is_bf16, is_causal, stream,
        ) {
            return done(eff_policy.as_str());
        }
        if require {
            bail!("Required {} unavailable at step {}, block {:?} for {sq}x{skv}, width {head_dim}, scratch {ws_cap}", requested.as_str(), ctx.step_idx, current_attention_block_index());
        }
        if scheduled.is_some() {
            eff_policy = opts.fallback_policy;
            // A sparse token threshold must never suppress the dense fallback.
            opts = AttentionOptions::from_policy(eff_policy);
        } else {
            eff_policy = ctx.resolve_fallback_policy();
        }
        if ws_ptr.is_null()
            && matches!(
                eff_policy,
                AttentionPrecisionPolicy::Sage3NvFp4
                    | AttentionPrecisionPolicy::Sage2Fp8
                    | AttentionPrecisionPolicy::SageInt8Fp8
                    | AttentionPrecisionPolicy::CkInt8
            )
        {
            dk_get_attention_workspace(&mut ws_ptr, &mut ws_cap);
        }
    }

    let quant_min = if opts.min_tokens > 0 {
        (opts.min_tokens as usize).max(64)
    } else {
        LOWBIT_ATTN_MIN_SEQ
    };

    if eff_policy == AttentionPrecisionPolicy::SageInt8Fp8 {
        // The packed kernel uses signed 32-bit row offsets and vector stores.
        let strides = [q_stride_s, k_stride_s, v_stride_s, o_stride_s];
        if is_bf16
            && !is_causal
            && b == 1
            && head_dim == 128
            && hq == hkv
            && (1..=16383).contains(&hq)
            && sq == skv
            && (quant_min..=i32::MAX as usize / 128).contains(&sq)
            && strides.iter().all(|&s| {
                s >= hq * 128 && s <= i32::MAX as usize / sq.next_multiple_of(128)
            })
        {
            if let Some(launch) = active_kernel_vtable().dk_sage_int8_fp8 {
                match launch(
                    q, q_stride_s as i32, k, k_stride_s as i32, v, v_stride_s as i32, out,
                    o_stride_s as i32, sq as i32, hq as i32, ws_ptr, ws_cap, stream,
                ) {
                    1 => {
                        crate::trace::note("dk_sage_int8_fp8");
                        return done(eff_policy.as_str());
                    }
                    0 => {}
                    _ => bail!("sage_int8_fp8 CUDA launch failed"),
                }
            }
        }
        if !require {
            eff_policy = AttentionPrecisionPolicy::AutoExact;
        }
    }

    if matches!(
        eff_policy,
        AttentionPrecisionPolicy::Sage3NvFp4 | AttentionPrecisionPolicy::Sage2Fp8
    ) && sq >= quant_min
        && skv >= quant_min
        && (head_dim == 64 || head_dim == 128)
    {
        if !ws_ptr.is_null() && ws_cap > 0 {
            if eff_policy == AttentionPrecisionPolicy::Sage3NvFp4
                && dk_sage3_nvfp4_attn_fwd(
                    q,
                    q_stride_b as i64,
                    q_stride_s as i64,
                    hd,
                    k,
                    k_stride_b as i64,
                    k_stride_s as i64,
                    hd,
                    v,
                    v_stride_b as i64,
                    v_stride_s as i64,
                    hd,
                    out,
                    o_stride_b as i64,
                    o_stride_s as i64,
                    hd,
                    ws_ptr,
                    ws_cap,
                    b as i32,
                    sq as i32,
                    skv as i32,
                    hq as i32,
                    hkv as i32,
                    head_dim as i32,
                    i32::from(is_bf16),
                    i32::from(is_causal),
                    1,
                    stream,
                )
            {
                return done(Method::Sage3NvFp4.as_str());
            }
            if (!require || eff_policy == Method::Sage2Fp8) && is_bf16
                && dk_fp8_pvskip_attn_bf16(
                    q,
                    q_stride_b as i64,
                    q_stride_s as i64,
                    hd,
                    k,
                    k_stride_b as i64,
                    k_stride_s as i64,
                    hd,
                    v,
                    v_stride_b as i64,
                    v_stride_s as i64,
                    hd,
                    out,
                    o_stride_b as i64,
                    o_stride_s as i64,
                    hd,
                    ws_ptr,
                    ws_cap,
                    b as i32,
                    sq as i32,
                    skv as i32,
                    hq as i32,
                    hkv as i32,
                    head_dim as i32,
                    i32::from(is_causal),
                    0.0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    stream,
                )
            {
                return done(Method::Sage2Fp8.as_str());
            }
            // On Ampere (`sm_80..sm_86`, e.g. RTX 3090 / A100) where `FP8` Tensor Cores are absent,
            // fall back smoothly to `CkInt8` (`62.4 dB` INT8 Tensor Core attention) when non-causal!
            if !require && !is_causal
                && try_run_ck_int8_chunked(
                    q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b,
                    v_stride_s, out, o_stride_b, o_stride_s, ws_ptr, ws_cap, b, sq, skv, hq, hkv,
                    head_dim, is_bf16, stream,
                )
            {
                return done(Method::CkInt8.as_str());
            }
        }
    }

    let ck_min = if opts.min_tokens > 0 {
        (opts.min_tokens as usize).max(64)
    } else {
        128
    };
    if eff_policy == AttentionPrecisionPolicy::CkInt8
        && !is_causal
        && sq >= ck_min
        && skv >= ck_min
        && try_run_ck_int8_chunked(
            q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out,
            o_stride_b, o_stride_s, ws_ptr, ws_cap, b, sq, skv, hq, hkv, head_dim, is_bf16, stream,
        )
    {
        return done(Method::CkInt8.as_str());
    }

    if require && matches!(eff_policy, Method::CkInt8 | Method::SageInt8Fp8 | Method::Sage3NvFp4 | Method::Sage2Fp8) {
        bail!("Required {} unavailable at step {}, block {:?}, site {:?} for {sq}x{skv}, width {head_dim}, scratch {ws_cap}", requested.as_str(), ctx.step_idx, current_attention_block_index(), ctx.site);
    }
    if let Some(actual) = run_exact_attn_hierarchy(
        eff_policy,
        require,
        q,
        q_stride_b,
        q_stride_s,
        k,
        k_stride_b,
        k_stride_s,
        v,
        v_stride_b,
        v_stride_s,
        out,
        o_stride_b,
        o_stride_s,
        b,
        sq,
        skv,
        hq,
        hkv,
        head_dim,
        is_bf16,
        is_causal,
        stream,
    ) {
        return done(actual);
    }

    bail!(
        "flash_attn strided_out unsupported head_dim={head_dim} (is_bf16={is_bf16}, policy={})",
        eff_policy.as_str()
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_bf16_strided_out_checked(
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
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    stream: *mut c_void,
) -> Result<()> {
    flash_attn_strided_out_dispatch(
        q,
        q_stride_b,
        q_stride_s,
        k,
        k_stride_b,
        k_stride_s,
        v,
        v_stride_b,
        v_stride_s,
        out,
        o_stride_b,
        o_stride_s,
        b,
        sq,
        skv,
        hq,
        hkv,
        head_dim,
        true,
        is_causal,
        stream,
    )
}

/// Packed byte length `[float scales[total_vecs] | fp8 data[total_vecs * head_dim]]` for FP8 E4M3 P2P collectives.
#[inline]
pub const fn p2p_fp8_packed_bytes(total_vecs: usize, head_dim: usize) -> usize {
    total_vecs * (4 + head_dim)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_bf16_lse_strided_out_checked(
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
    out_lse_f32: *mut f32,
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    stream: *mut c_void,
) -> Result<()> {
    crate::trace::note("dk_fa2_fwd_lse");
    let ok = (active_kernel_vtable().dk_fa2_fwd_lse)(
        q,
        q_stride_b as i64,
        q_stride_s as i64,
        head_dim as i64,
        k,
        k_stride_b as i64,
        k_stride_s as i64,
        head_dim as i64,
        v,
        v_stride_b as i64,
        v_stride_s as i64,
        head_dim as i64,
        out,
        o_stride_b as i64,
        o_stride_s as i64,
        head_dim as i64,
        out_lse_f32,
        b as i32,
        sq as i32,
        skv as i32,
        hq as i32,
        hkv as i32,
        head_dim as i32,
        1,
        i32::from(is_causal),
        stream,
    );
    if !ok {
        anyhow::bail!(
            "dk_fa2_fwd_lse failed (b={b}, sq={sq}, skv={skv}, hq={hq}, hkv={hkv}, head_dim={head_dim})"
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_lse_ring_update_bf16_checked(
    acc_o_f32: *mut f32,
    acc_lse_f32: *mut f32,
    step_o_bf16: *const c_void,
    step_o_stride_b: usize,
    step_o_stride_s: usize,
    step_lse_f32: *const f32,
    finalize_out_bf16: *mut c_void,
    out_stride_b: usize,
    out_stride_s: usize,
    b_count: usize,
    sq: usize,
    hq: usize,
    head_dim: usize,
    ring_step: usize,
    stream: *mut c_void,
) {
    crate::trace::note("dk_lse_ring_update_bf16");
    (active_kernel_vtable().dk_lse_ring_update_bf16)(
        acc_o_f32,
        acc_lse_f32,
        step_o_bf16,
        step_o_stride_b as i64,
        step_o_stride_s as i64,
        step_lse_f32,
        finalize_out_bf16,
        out_stride_b as i64,
        out_stride_s as i64,
        b_count as i32,
        sq as i32,
        hq as i32,
        head_dim as i32,
        ring_step as i32,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_p2p_pack_bf16_to_fp8_checked(
    src_bf16: *const c_void,
    src_b_stride: usize,
    src_s_stride: usize,
    dst_packed_fp8: *mut c_void,
    b_count: usize,
    s_len: usize,
    h_count: usize,
    head_dim: usize,
    stream: *mut c_void,
) {
    crate::trace::note("dk_p2p_pack_bf16_to_fp8");
    (active_kernel_vtable().dk_p2p_pack_bf16_to_fp8)(
        src_bf16,
        src_b_stride as i64,
        src_s_stride as i64,
        dst_packed_fp8,
        b_count as i32,
        s_len as i32,
        h_count as i32,
        head_dim as i32,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_p2p_unpack_fp8_to_bf16_checked(
    src_packed_fp8: *const c_void,
    dst_bf16: *mut c_void,
    dst_b_stride: usize,
    dst_s_stride: usize,
    b_count: usize,
    s_len: usize,
    h_count: usize,
    head_dim: usize,
    stream: *mut c_void,
) {
    crate::trace::note("dk_p2p_unpack_fp8_to_bf16");
    (active_kernel_vtable().dk_p2p_unpack_fp8_to_bf16)(
        src_packed_fp8,
        dst_bf16,
        dst_b_stride as i64,
        dst_s_stride as i64,
        b_count as i32,
        s_len as i32,
        h_count as i32,
        head_dim as i32,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_ulysses_scatter_seq_to_heads_p2p_fp8_checked(
    src_bf16: *const c_void,
    src_b_stride: usize,
    src_s_stride: usize,
    peer_recv_bufs_host: *const *mut c_void,
    rank: usize,
    world_size: usize,
    b_count: usize,
    s_local: usize,
    h_local: usize,
    head_dim: usize,
    stream: *mut c_void,
) {
    crate::trace::note("dk_ulysses_scatter_seq_to_heads_p2p_fp8");
    (active_kernel_vtable().dk_ulysses_scatter_seq_to_heads_p2p_fp8)(
        src_bf16,
        src_b_stride as i64,
        src_s_stride as i64,
        peer_recv_bufs_host,
        rank as i32,
        world_size as i32,
        b_count as i32,
        s_local as i32,
        h_local as i32,
        head_dim as i32,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_ulysses_scatter_heads_to_seq_p2p_fp8_checked(
    local_attn_bf16: *const c_void,
    peer_out_bufs_host: *const *mut c_void,
    rank: usize,
    world_size: usize,
    b_count: usize,
    s_local: usize,
    h_local: usize,
    head_dim: usize,
    stream: *mut c_void,
) {
    crate::trace::note("dk_ulysses_scatter_heads_to_seq_p2p_fp8");
    (active_kernel_vtable().dk_ulysses_scatter_heads_to_seq_p2p_fp8)(
        local_attn_bf16,
        peer_out_bufs_host,
        rank as i32,
        world_size as i32,
        b_count as i32,
        s_local as i32,
        h_local as i32,
        head_dim as i32,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_mgpu_allreduce_1cta_f32_to_bf16_checked(
    local_src_f32: *const f32,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    ring_bases_host: *const *mut c_void,
    local_seq_dev: *mut u64,
    ready_flags_dev: *mut u64,
    ack_flags_dev: *mut u64,
    rank: i32,
    world_size: i32,
    slot_stride_f32_elems: i32,
    count: i32,
    stream: *mut c_void,
) {
    crate::trace::note("dk_mgpu_allreduce_1cta_f32_to_bf16");
    (active_kernel_vtable().dk_mgpu_allreduce_1cta_f32_to_bf16)(
        local_src_f32,
        residual_bf16,
        out_bf16,
        ring_bases_host,
        local_seq_dev,
        ready_flags_dev,
        ack_flags_dev,
        rank,
        world_size,
        slot_stride_f32_elems,
        count,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_mgpu_reduce_peers_f32_to_bf16_checked(
    peer_srcs_f32_host: *const *mut c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    world_size: i32,
    count: i64,
    stream: *mut c_void,
) {
    crate::trace::note("dk_mgpu_reduce_peers_f32_to_bf16");
    (active_kernel_vtable().dk_mgpu_reduce_peers_f32_to_bf16)(
        peer_srcs_f32_host,
        residual_bf16,
        out_bf16,
        world_size,
        count,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_bf16_checked(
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
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    stream: *mut c_void,
) -> Result<()> {
    let o_stride_s = hq * head_dim;
    let o_stride_b = sq * o_stride_s;
    flash_attn_bf16_strided_out_checked(
        q,
        q_stride_b,
        q_stride_s,
        k,
        k_stride_b,
        k_stride_s,
        v,
        v_stride_b,
        v_stride_s,
        out,
        o_stride_b,
        o_stride_s,
        b,
        sq,
        skv,
        hq,
        hkv,
        head_dim,
        is_causal,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_f16_strided_out_checked(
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
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    stream: *mut c_void,
) -> Result<()> {
    flash_attn_strided_out_dispatch(
        q,
        q_stride_b,
        q_stride_s,
        k,
        k_stride_b,
        k_stride_s,
        v,
        v_stride_b,
        v_stride_s,
        out,
        o_stride_b,
        o_stride_s,
        b,
        sq,
        skv,
        hq,
        hkv,
        head_dim,
        false,
        is_causal,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_f16_checked(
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
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    stream: *mut c_void,
) -> Result<()> {
    let o_stride_s = hq * head_dim;
    let o_stride_b = sq * o_stride_s;
    flash_attn_f16_strided_out_checked(
        q,
        q_stride_b,
        q_stride_s,
        k,
        k_stride_b,
        k_stride_s,
        v,
        v_stride_b,
        v_stride_s,
        out,
        o_stride_b,
        o_stride_s,
        b,
        sq,
        skv,
        hq,
        hkv,
        head_dim,
        is_causal,
        stream,
    )
}

/// Computes the 256-byte-aligned scratch buffer byte size required by `ck_int8_sdpa_strided`.
pub fn ck_int8_sdpa_scratch_bytes(
    b: usize,
    h_q: usize,
    lq: usize,
    h_kv: usize,
    lk: usize,
    head_dim: usize,
) -> usize {
    let align256 = |x: usize| (x + 255) & !255;
    let cta_k = if head_dim >= 128 && lk > 1024 { 128 } else { 64 };
    let padded_lk = ((lk + cta_k - 1) / cta_k) * cta_k;
    let q_scales_per_block = if head_dim == 256 { 64 } else { 32 };

    let mut off = 0usize;
    off = align256(off + b * h_q * lq * head_dim); // q_int8
    off = align256(off + b * h_kv * lk * head_dim); // k_int8
    off = align256(off + b * h_kv * head_dim * padded_lk); // v_int8
    off = align256(off + b * h_q * ((lq + 127) / 128) * q_scales_per_block * 4); // q_scale
    off = align256(off + b * h_kv * ((lk + cta_k - 1) / cta_k) * 4 * 4); // k_scale
    off = align256(off + b * h_kv * head_dim * 4); // v_scale
    off = align256(off + b * h_kv * 4); // anchor_indices
    off
}


/// Executes `comfy-kitchen` / Sage1-derived pure `INT8` Tensor Core SDPA (`INT8 QK^T + INT8 PV`)
/// using a caller-owned VMM `scratch` buffer (zero heap/CUDA allocations, 100% command-graph safe).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn ck_int8_sdpa_strided(
    q: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    q_stride_h: usize,
    k: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    k_stride_h: usize,
    v: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    v_stride_h: usize,
    out: *mut c_void,
    o_stride_b: usize,
    o_stride_s: usize,
    o_stride_h: usize,
    scratch: *mut u8,
    b: usize,
    lq: usize,
    lk: usize,
    h_q: usize,
    h_kv: usize,
    head_dim: usize,
    dtype_code: i32,
    stream: *mut c_void,
) {
    crate::trace::note("ck_int8_sdpa_strided");
    (active_kernel_vtable().ck_int8_sdpa_strided)(
        q,
        q_stride_b,
        q_stride_s,
        q_stride_h,
        k,
        k_stride_b,
        k_stride_s,
        k_stride_h,
        v,
        v_stride_b,
        v_stride_s,
        v_stride_h,
        out,
        o_stride_b,
        o_stride_s,
        o_stride_h,
        scratch,
        b,
        lq,
        lk,
        h_q,
        h_kv,
        head_dim,
        dtype_code,
        stream,
    )
}

/// Queries the active backend's `sol_attn` planner for `(workspace_total_bytes, stage_bytes)`.
#[inline]
pub fn sol_attn_workspace_bytes(
    batch: usize,
    seq_len: usize,
    key_len: usize,
    num_heads: usize,
    n_tok: usize,
) -> (usize, usize) {
    crate::trace::note("sol_attn_workspace_bytes");
    (active_kernel_vtable().sol_attn_workspace_bytes)(batch, seq_len, key_len, num_heads, n_tok)
}

/// Returns `true` when the active thread's backend provides a native fused INT8 GEMM + dequant kernel.
#[inline]
pub fn has_cutlass_int8() -> bool {
    crate::trace::note("has_cutlass_int8");
    (active_kernel_vtable().has_cutlass_int8)()
}

#[cfg(all(test, feature = "rocm", target_os = "linux"))]
#[path = "../rocm/tests.rs"]
mod rocm_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_attention_precision_policy_and_hybrid_step_routing() {
        assert_eq!(
            AttentionPrecisionPolicy::from_name("auto_exact").unwrap(),
            AttentionPrecisionPolicy::AutoExact
        );
        assert_eq!(
            AttentionPrecisionPolicy::from_name("builtin_tma_bf16").unwrap(),
            AttentionPrecisionPolicy::BuiltinTmaBf16
        );
        assert_eq!(
            AttentionPrecisionPolicy::from_name("builtin_fa2_bf16").unwrap(),
            AttentionPrecisionPolicy::BuiltinFa2Bf16
        );
        assert_eq!(
            AttentionPrecisionPolicy::from_name("cudnn_bf16").unwrap(),
            AttentionPrecisionPolicy::CudnnBf16
        );
        assert_eq!(
            AttentionPrecisionPolicy::from_name("sage2_fp8").unwrap(),
            AttentionPrecisionPolicy::Sage2Fp8
        );
        let mixed = AttentionPrecisionPolicy::from_name("sage_int8_fp8").unwrap();
        assert_eq!(mixed, AttentionPrecisionPolicy::SageInt8Fp8);
        assert_eq!(AttentionPrecisionPolicy::from_u8(mixed as u8), mixed);
        assert_eq!(mixed.as_str(), "sage_int8_fp8");
        assert_eq!(
            AttentionPrecisionPolicy::from_name("sage3_nvfp4").unwrap(),
            AttentionPrecisionPolicy::Sage3NvFp4
        );
        assert_eq!(
            AttentionPrecisionPolicy::from_name("hybrid_lossless").unwrap(),
            AttentionPrecisionPolicy::HybridLossless
        );
        assert_eq!(
            AttentionPrecisionPolicy::from_name("ck_int8").unwrap(),
            AttentionPrecisionPolicy::CkInt8
        );
        assert_eq!(
            AttentionPrecisionPolicy::from_name("sol_sparse").unwrap(),
            AttentionPrecisionPolicy::SolSparse
        );
        assert_eq!(
            AttentionPrecisionPolicy::from_name("spark_sparse").unwrap(),
            AttentionPrecisionPolicy::SparkSparse
        );
        assert_eq!(
            AttentionOptions::from_preset_name("spark_top25")
                .unwrap()
                .topk_permille,
            250
        );
        assert!(AttentionPrecisionPolicy::from_name("nonexistent_mode").is_err());

        {
            let _g0 = AttentionStepGuard::new(AttentionPrecisionPolicy::HybridLossless, 0, 6);
            assert_eq!(
                current_effective_attention_policy(),
                AttentionPrecisionPolicy::AutoExact
            );
            let tag_boundary = current_effective_attention_graph_tag();
            {
                let _g2 = AttentionStepGuard::new(AttentionPrecisionPolicy::HybridLossless, 2, 6);
                let interior = current_effective_attention_policy();
                assert!(matches!(
                    interior,
                    AttentionPrecisionPolicy::Sage3NvFp4 | AttentionPrecisionPolicy::CkInt8
                ));
                assert_ne!(current_effective_attention_graph_tag(), tag_boundary);
            }
            // Restores outer step 0 boundary guard on drop:
            assert_eq!(
                current_effective_attention_policy(),
                AttentionPrecisionPolicy::AutoExact
            );
        }
        {
            let mut opts = AttentionOptions::from_policy(AttentionPrecisionPolicy::SparkSparse);
            opts.fallback_policy = AttentionPrecisionPolicy::CkInt8;
            opts.start_permille = 200;
            opts.end_permille = 800;
            opts.topk_permille = 250;
            opts.dense_blocks_mask = (1u64 << 0) | (1u64 << 29);

            // Step 0 of 10 (`0 permille < 200`): runs `fallback_policy` (`CkInt8`):
            let _s0 = AttentionStepGuard::with_options(opts, 0, 10);
            assert_eq!(
                current_effective_attention_policy(),
                AttentionPrecisionPolicy::CkInt8
            );
            let tag_s0 = current_effective_attention_graph_tag();

            // Step 4 of 10 (`400 permille in [200, 800)`): runs `SparkSparse` with distinct graph tag:
            let _s4 = AttentionStepGuard::with_options(opts, 4, 10);
            assert_eq!(
                current_effective_attention_policy(),
                AttentionPrecisionPolicy::SparkSparse
            );
            let tag_s4_25 = current_effective_attention_graph_tag();
            assert_ne!(tag_s0, tag_s4_25);

            // Changing `topk_permille` (`250 -> 500`) produces a distinct `CUgraph` tag:
            let mut opts50 = opts;
            opts50.topk_permille = 500;
            let _s4_50 = AttentionStepGuard::with_options(opts50, 4, 10);
            assert_ne!(current_effective_attention_graph_tag(), tag_s4_25);
        }
        {
            let _g_last = AttentionStepGuard::new(AttentionPrecisionPolicy::HybridLossless, 5, 6);
            assert_eq!(
                current_effective_attention_policy(),
                AttentionPrecisionPolicy::AutoExact
            );
        }
    }
}
