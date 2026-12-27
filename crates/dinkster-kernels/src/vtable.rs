//! Per-backend runtime kernel dispatch vtable (`KernelVtable`).
//!
//! Every compiled hardware backend (`cuda`, `rocm`, `xpu`, `metal`, `vulkan`, plus `cpu_stubs`)
//! populates a static [`KernelVtable`] indexed in `O(1)` (`~0.3 ns`) by
//! [`dinkster_hal::active_thread_backend_kind`]. Backends inherit type-safe, non-aborting fallback
//! stubs from [`CPU_STUB_KERNEL_VTABLE`] for any unported entry points, eliminating compile-time
//! `pub use` symbol hijacking and C variadic/zero-arg `abort()` stubs.

use dinkster_hal::BackendKind;
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, Ordering};

#[repr(C)]
pub struct TelaW4A8 {
    pub x: *const c_void,
    pub smooth: *const c_void,
    pub weights: *const u8,
    pub scales: *const c_void,
    pub mid: *const c_void,
    pub up: *const c_void,
    pub bias: *const f32,
    pub residual: *const c_void,
    pub gate: *const f32,
    pub segments: *const i32,
    pub out: *mut c_void,
    pub codes: *mut i8,
    pub act_scales: *mut c_void,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub rank: i32,
    pub group: i32,
    pub epilogue: i32,
}

#[repr(C)]
pub struct TokenSampling {
    pub logits: *const c_void,
    pub scratch: *mut c_void,
    pub scratch_bytes: usize,
    pub current: *mut i32,
    pub generated: *mut i32,
    pub step: *mut i32,
    pub position: *mut i32,
    pub rng: *mut u64,
    pub vocab: i32,
    pub max_steps: i32,
    pub fp32: i32,
    pub top_k: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition: f32,
    pub presence: f32,
}

#[repr(C)]
#[allow(clippy::type_complexity)]
pub struct KernelVtable {
    pub kind: BackendKind,
    pub tela_w4a8: Option<unsafe extern "C" fn(&TelaW4A8, *mut c_void) -> i32>,
    pub sample_sorted: Option<unsafe extern "C" fn(&TokenSampling, *mut c_void) -> i32>,
    pub grouped_int8_mma: Option<unsafe extern "C" fn(a: *const i8, rows: *const f32, weight: *const u8, scales: *const u8, channels: *const f32, lut: *const f32, bias: *const f32, residual: *const c_void, gate: *const f32, segments: *const i32, out: *mut c_void, dtype: i32, m: i64, n: i64, k: i64, group_size: i32, bits: i32, epilogue: i32, scratch: *mut i8, available: usize, stream: *mut c_void) -> i32>,
    pub supports_ck_int8_sdpa: bool,
    pub supports_sol_spark_sparse: bool,
    pub has_cutlass_int8: fn() -> bool,
    pub ck_int8_sdpa_strided: unsafe fn(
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
    ),
    pub sol_attn_workspace_bytes: fn(
        batch: usize,
        seq_len: usize,
        key_len: usize,
        num_heads: usize,
        n_tok: usize,
    ) -> (usize, usize),
    pub cutlass_int8_selected_config: unsafe fn(m: i64, n: i64, k: i64) -> i32,
    pub dk_set_cutlass_workspace: unsafe fn(ptr: *mut c_void, cap: usize),
    pub launch_cutlass_int8_dequant: unsafe fn(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool,
    pub launch_cutlass_int8_dequant_residual: unsafe fn(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, rscale: *const c_void, resid: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool,
    pub launch_quantize_int8_rowwise_convrot64_kernel: unsafe fn(input: *const c_void, output: *mut c_void, scales: *mut c_void, num_rows: i64, num_cols: i64, group_size: i32, input_dtype_code: i32, stochastic: bool, act_code: i32, seed: u64, act_weight: *const c_void, act_eps: f32, stream: *mut c_void),
    pub launch_quant_qk_per_thread_int8: unsafe fn(q: *const c_void, q_int8: *mut c_void, q_scale: *mut c_void, k: *const c_void, k_int8: *mut c_void, k_scale: *mut c_void, b: i32, h_q: i32, lq: i32, h_kv: i32, lk: i32, c: i32, blkq: i32, warpq: i32, blkk: i32, warpk: i32, q_stride_b: i64, q_stride_h: i64, q_stride_n: i64, k_stride_b: i64, k_stride_h: i64, k_stride_n: i64, input_dtype_code: i32, anchor_indices: *mut c_void, stream: *mut c_void),
    pub launch_quant_v_int8_kernel: unsafe fn(v: *const c_void, out: *mut c_void, scale: *mut c_void, b: i32, h: i32, n: i32, d: i32, padded_n: i32, sb: i64, sh: i64, sn: i64, input_dtype_code: i32, stream: *mut c_void),
    pub launch_sage_attn_kernel: unsafe fn(q: *const c_void, k: *const c_void, v: *const c_void, o: *mut c_void, q_scale: *const c_void, k_scale: *const c_void, v_scale: *const c_void, mask: *const c_void, mask_stride_b: i64, mask_stride_h: i64, mask_stride_q: i64, mask_stride_k: i64, mask_dtype_code: i32, cta_k: i32, b: i32, lq: i32, lk: i32, h_q: i32, h_kv: i32, d: i32, q_st_bz: i64, q_st_n: i32, q_st_h: i64, k_st_bz: i64, k_st_n: i32, k_st_h: i64, v_st_bz: i64, v_st_h: i64, v_st_d: i32, o_st_bz: i64, o_st_n: i32, o_st_h: i64, sm_scale: f32, output_dtype_code: i32, stream: *mut c_void, mask_tile_bias: *const f32),
    pub sol_attn_plan: unsafe fn(batch: i32, seq_len: i32, key_len: i32, num_heads: i32, n_tok: i32, out: *mut i64, cap: i32) -> i32,
    pub sol_producer_begin: unsafe fn(workspace: *mut c_void, batch: i32, seq_len: i32, num_heads: i32, n_tok: i32, stream: *mut c_void),
    pub sol_producer_chunk: unsafe fn(workspace: *mut c_void, qkv: *const c_void, fab: *const c_void, qw: *const c_void, kw: *const c_void, kmean: *const c_void, vscale: *const c_void, blen: *const c_void, rope_eps: f32, rot_dim: i32, split_half: bool, t0: i32, m: i32, batch: i32, seq_len: i32, num_heads: i32, n_tok: i32, stream: *mut c_void, staging: *mut c_void),
    pub launch_sol_attn_core: unsafe fn(workspace: *mut c_void, out: *mut c_void, vscale: *const c_void, kmean_next: *mut c_void, vamax_out: *mut c_void, blen: *const c_void, tail: i32, batch: i32, seq_len: i32, num_heads: i32, tau: f32, scale: f32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32),
    pub launch_sol_attn: unsafe fn(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, key_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, key_bias: *const c_void, blen: *const c_void, tail: i32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, q_offset: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32),
    pub launch_sol_attn_strided: unsafe fn(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, key_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, key_bias: *const c_void, blen: *const c_void, tail: i32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, q_offset: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, os_b: i64, os_t: i64, os_h: i64, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32),
    pub spark_attn_workspace_bytes: unsafe fn(batch: i32, seq_len: i32, num_heads: i32) -> usize,
    pub launch_spark_attn_strided: unsafe fn(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, sink_blocks: i32, topk_count: i32, enable_reblock: i32, enable_reweight: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, os_b: i64, os_t: i64, os_h: i64, stream: *mut c_void),
    pub dk_prewarm_ck_int8: unsafe fn(),
    pub dk_cast_f32_to_bf16: unsafe fn(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void),
    pub dk_cast_bf16_to_f32: unsafe fn(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void),
    pub dk_cast_f32_to_f16: unsafe fn(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void),
    pub dk_cast_f16_to_f32: unsafe fn(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void),
    pub dk_cast_f16_to_bf16: unsafe fn(src: *const c_void, dst: *mut c_void, n: i64, stream: *mut c_void),
    pub dk_transpose_to_f32: unsafe fn(src: *const c_void, dst: *mut f32, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void),
    pub dk_transpose_to_bf16: unsafe fn(src: *const c_void, dst: *mut c_void, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void),
    pub dk_transpose_from_bf16: unsafe fn(src_bf16: *const c_void, dst: *mut c_void, rows: i64, cols: i64, out_dtype_code: i32, stream: *mut c_void),
    pub dk_strided_rms_split_rope_bf16: unsafe fn(src: *const c_void, src_stride: i64, rms_w_bf16: *const c_void, cos_table: *const f32, sin_table: *const f32, dst: *mut c_void, rows: i64, dim: i64, heads: i32, head_dim: i32, eps: f32, stream: *mut c_void),
    pub dk_uniform_gated_residual_bf16: unsafe fn(x: *mut c_void, branch: *const c_void, gate_bf16: *const c_void, rows: i64, dim: i64, stream: *mut c_void),
    pub dk_ltx_audio_patchify_to_bf16: unsafe fn(src: *const c_void, dst_bf16: *mut c_void, aud_t: i64, in_dtype_code: i32, stream: *mut c_void),
    pub dk_ltx_audio_unpatchify_from_bf16: unsafe fn(src_bf16: *const c_void, dst: *mut c_void, aud_t: i64, out_dtype_code: i32, stream: *mut c_void),
    pub dk_h3_patchify_video_to_f32: unsafe fn(src: *const c_void, dst_f32: *mut f32, vid_t: i32, orig_h: i32, orig_w: i32, in_dtype_code: i32, stream: *mut c_void),
    pub dk_h3_unpatchify_neg_video_from_f32: unsafe fn(src_f32: *const f32, dst: *mut c_void, vid_t: i32, orig_h: i32, orig_w: i32, out_dtype_code: i32, stream: *mut c_void),
    pub dk_h3_pack_audio_to_f32: unsafe fn(src: *const c_void, dst_f32: *mut f32, aud_t: i32, in_dtype_code: i32, stream: *mut c_void),
    pub dk_h3_unpack_neg_audio_from_f32: unsafe fn(src_f32: *const f32, dst: *mut c_void, aud_t: i32, out_dtype_code: i32, stream: *mut c_void),
    pub dk_silu_f32: unsafe fn(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void),
    pub dk_silu_bf16: unsafe fn(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void),
    pub dk_gelu_tanh_bf16: unsafe fn(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void),
    pub dk_gelu_tanh_f16: unsafe fn(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void),
    pub dk_scale_shift_segmented_bf16: unsafe fn(x: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, stream: *mut c_void),
    pub dk_apply_head_sigmoid_gate_bf16: unsafe fn(out: *mut c_void, gate_logits: *const c_void, rows: i64, heads: i32, head_dim: i32, stream: *mut c_void),
    pub dk_rope_per_head_bf16: unsafe fn(x: *mut c_void, cos_table: *const f32, sin_table: *const f32, rows: i64, heads: i32, head_dim: i32, split_pe: i32, stream: *mut c_void),
    pub dk_swiglu_bf16: unsafe fn(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void),
    pub dk_swiglu_f16: unsafe fn(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void),
    pub dk_add_inplace_bf16: unsafe fn(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void),
    pub dk_add_inplace_f16: unsafe fn(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void),
    pub dk_add_inplace_f32: unsafe fn(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void),
    pub dk_gated_residual_segmented_bf16: unsafe fn(x: *mut c_void, branch: *const c_void, gate_table: *const f32, seg_ids: *const i32, rows: i64, dim: i64, stream: *mut c_void),
    pub dk_scaled_residual_f16: unsafe fn(x: *mut c_void, branch: *const c_void, scale: *const f32, rows: i64, dim: i64, stream: *mut c_void),
    pub dk_rms_norm_bf16: unsafe fn(x: *const c_void, w_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void),
    pub dk_rms_norm_f16: unsafe fn(x: *const c_void, w_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void),
    pub dk_layer_norm_bf16: unsafe fn(x: *const c_void, w_bf16: *const c_void, b_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void),
    pub dk_layer_norm_f16: unsafe fn(x: *const c_void, w_f16: *const c_void, b_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void),
    pub dk_layer_norm_f32: unsafe fn(x: *const f32, w: *const f32, b: *const f32, out: *mut f32, rows: i64, dim: i64, eps: f32, stream: *mut c_void),
    pub dk_rms_adaln_segmented_bf16: unsafe fn(x: *const c_void, norm_w_bf16: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, eps: f32, out_is_f32: i32, stream: *mut c_void),
    pub dk_qk_rms_rope_split_half_bf16: unsafe fn(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void),
    pub dk_qk_rms_rope_split_half_f16: unsafe fn(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void),
    pub dk_qk_rms_rope_split_half_f32: unsafe fn(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void),
    pub dk_qk_rms_rope_split_half_f32_w16: unsafe fn(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void),
    pub dk_act_f32_split: unsafe fn(x: *const f32, rms_w_bf16: *const c_void, col_scale_bf16: *const c_void, out_f32: *mut f32, hi_bf16: *mut c_void, lo_bf16: *mut c_void, rows: i64, k: i64, act_mode: i32, rms_eps: f32, stream: *mut c_void),
    pub dk_act_f32_to_scaled_f16: unsafe fn(x: *const f32, rms_w_bf16: *const c_void, col_scale_bf16: *const c_void, out_f16: *mut c_void, row_scale: *mut f32, rows: i64, k: i64, act_mode: i32, rms_eps: f32, stream: *mut c_void),
    pub dk_scale_rows_add_f32: unsafe fn(src: *const f32, row_scale: *const f32, bias: *const f32, dst: *mut f32, dst_stride: i64, m: i64, n: i64, beta: f32, stream: *mut c_void),
    pub dk_flash_attn_bf16: unsafe fn(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32,
    pub dk_flash_attn_f16: unsafe fn(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32,
    pub dk_sdpa_f32: unsafe fn(q: *const f32, k: *const f32, v: *const f32, out: *mut f32, b: i32, h: i32, s: i32, dh: i32, is_causal: i32, stream: *mut c_void),
    pub dk_has_cute_fa2: unsafe fn() -> bool,
    pub dk_fa2_fwd: unsafe fn(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool,
    pub dk_fa2_splitkv_scratch_bytes: unsafe fn(b: i32, hq: i32, head_dim: i32, max_splits: i32) -> usize,
    pub dk_fa2_splitkv_decode: unsafe fn(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, kv_stride_b: i64, kv_stride_s: i64, kv_stride_h: i64, k_new: *const c_void, v_new: *const c_void, knew_stride_b: i64, knew_stride_s: i64, knew_stride_h: i64, cache_pos_dev: *const i32, out: *mut c_void, splitkv_scratch: *mut c_void, b: i32, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, num_splits_override: i32, is_bf16: i32, stream: *mut c_void) -> bool,
    pub dk_int8_gemv_convrot_fused: unsafe fn(input: *const c_void, input_dtype_code: i32, act_code: i32, act_weight: *const c_void, act_eps: f32, weight: *const c_void, weight_scales: *const c_void, bias: *const c_void, has_bias: bool, output: *mut c_void, output_dtype_code: i32, n: i64, k: i64, weight_scale_size: i64, residual: *const c_void, stream: *mut c_void) -> bool,
    pub dk_bf16_gemv_fused: unsafe fn(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void),
    pub dk_gemv_fused_f32: unsafe fn(x: *const c_void, x_is_f16: i32, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_f32: *const f32, out_f32: *mut f32, n: i32, k: i32, act_mode: i32, stream: *mut c_void),
    pub dk_llm_embed_gather_bf16: unsafe fn(weight: *const c_void, w_scales: *const f32, w_scale_is_scalar: i32, is_int8: i32, convrot_group_size: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void),
    pub dk_llm_embed_gather_bf16_table_f32: unsafe fn(weight_bf16: *const c_void, token_ids_dev: *const i32, out_f32: *mut f32, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void),
    pub dk_qk_rms_rope_decode_bf16: unsafe fn(q_ptr: *mut c_void, k_ptr: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void),
    pub dk_qkv_rms_rope_decode_f32_to_f16: unsafe fn(qkv: *const f32, qkv_f16: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void),
    pub dk_kv_cache_write_prefill_bf16: unsafe fn(k_src: *const c_void, v_src: *const c_void, src_row_stride: i64, k_cache: *mut c_void, v_cache: *mut c_void, start_pos: i32, seq_len: i32, kv_width: i32, stream: *mut c_void),
    pub dk_gqa_decode_fallback_bf16: unsafe fn(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void),
    pub dk_gqa_decode_fallback_f16: unsafe fn(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void),
    pub dk_llm_decode_attn_f32: unsafe fn(qkv: *const f32, k_cache: *mut c_void, v_cache: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, out: *mut f32, scratch: *mut c_void, scratch_bytes: i64, max_kv_len: i32, h_q: i32, h_k: i32, head_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) -> bool,
    pub dk_llm_sample_token_bf16: unsafe fn(logits_bf16: *const c_void, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void),
    pub dk_llm_sample_token_f32: unsafe fn(logits: *const f32, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void),
    pub dk_hadamard_quant_int8_bf16: unsafe fn(x_bf16: *const c_void, rms_w_bf16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void),
    pub dk_hadamard_quant_int8_f16: unsafe fn(x_f16: *const c_void, rms_w_f16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void),
    pub dk_int8_dequant_epilogue_bf16: unsafe fn(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void),
    pub dk_int8_dequant_epilogue_f16: unsafe fn(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void),
    pub dk_int8_embedding_gather_bf16: unsafe fn(weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids: *const i64, out_bf16: *mut c_void, num_tokens: i64, dim: i64, stream: *mut c_void),
    pub dk_dequant_convrot_i8_to_f32: unsafe fn(q_weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, out_f32: *mut f32, n: i64, k: i64, group_size: i32, stream: *mut c_void),
    pub dk_rotate_quant_f32_to_i8: unsafe fn(w_f32: *const f32, q_out: *mut i8, w_scales: *mut f32, n: i64, k: i64, group_size: i32, sr_seed: u64, stream: *mut c_void),
    pub dk_conv1d_f32: unsafe fn(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad_left: i32, dilation: i32, groups: i32, pad_mode: i32, stream: *mut c_void),
    pub dk_conv_transpose1d_f32: unsafe fn(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad: i32, groups: i32, scale_mul: f32, stream: *mut c_void),
    pub dk_snake_f32: unsafe fn(x: *const f32, alpha: *const f32, beta: *const f32, out: *mut f32, b: i32, c: i32, l: i32, is_log: i32, stream: *mut c_void),
    pub dk_upsample1d_kaiser2x12_f32: unsafe fn(x: *const f32, filter12: *const f32, out: *mut f32, b: i32, c: i32, lin: i32, stream: *mut c_void),
    pub dk_clamp_scale_f32: unsafe fn(x: *mut f32, scale: f32, lo: f32, hi: f32, n: i64, stream: *mut c_void),
    pub dk_conv3d_f16: unsafe fn(x: *const c_void, weight: *const c_void, bias: *const c_void, out: *mut c_void, b: i32, cin: i32, tin: i32, hin: i32, win: i32, cout: i32, tout: i32, hout: i32, wout: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, front_pad_t: i32, pad_h_top: i32, pad_w_left: i32, reflect_spatial: i32, stream: *mut c_void),
    pub dk_rms_rope_2x2_strided_bf16: unsafe fn(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, heads: i32, head_dim: i32, norm_mode: i32, eps: f32, stream: *mut c_void),
    pub dk_layernorm_adaln_bf16: unsafe fn(x_bf16: *const c_void, norm_w_bf16: *const c_void, norm_b_bf16: *const c_void, shift_bf16: *const c_void, shift_b_stride: i64, shift_s_stride: i64, scale_bf16: *const c_void, scale_b_stride: i64, scale_s_stride: i64, base_shift_bf16: *const c_void, base_scale_bf16: *const c_void, mod_s: i32, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void),
    pub dk_gated_residual_adaln_bf16: unsafe fn(x_bf16: *mut c_void, branch_bf16: *const c_void, branch_b_stride: i64, branch_s_stride: i64, gate_bf16: *const c_void, gate_b_stride: i64, gate_s_stride: i64, base_gate_bf16: *const c_void, mod_s: i32, b_count: i32, s_count: i32, dim: i32, stream: *mut c_void),
    pub dk_flux_mlp_act_strided_bf16: unsafe fn(src_bf16: *const c_void, src_row_stride: i64, dst_bf16: *mut c_void, dst_row_stride: i64, rows: i64, mlp_hidden_dim: i32, act_type: i32, stream: *mut c_void),
    pub dk_copy_2d_strided_bf16: unsafe fn(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, cols: i32, stream: *mut c_void),
    pub dk_nchw_to_nhwc_bf16: unsafe fn(src: *const c_void, dst_bf16: *mut c_void, n: i32, c: i32, hw: i32, in_dtype_code: i32, stream: *mut c_void),
    pub dk_nhwc_bf16_to_nchw: unsafe fn(src_bf16: *const c_void, dst: *mut c_void, n: i32, c: i32, hw: i32, out_dtype_code: i32, stream: *mut c_void),
    pub dk_groupnorm_silu_nhwc_bf16: unsafe fn(x_bf16: *const c_void, w_f32: *const f32, b_f32: *const f32, out_bf16: *mut c_void, n: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void),
    pub dk_im2col_2d_slice_nhwc_bf16: unsafe fn(x_bf16: *const c_void, col_bf16: *mut c_void, row_offset: i64, row_count: i64, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void),
    pub dk_im2col_2d_nhwc_bf16: unsafe fn(x_bf16: *const c_void, col_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void),
    pub dk_bias_add_residual_bf16: unsafe fn(y_bf16: *mut c_void, bias_f32: *const f32, resid_bf16: *const c_void, rows: i64, cols: i32, resid_scale: f32, stream: *mut c_void),
    pub dk_add_emb_nhwc_bf16: unsafe fn(h_bf16: *mut c_void, emb_bf16: *const c_void, n: i32, n_emb: i32, hw: i32, c: i32, is_scale_shift: i32, stream: *mut c_void),
    pub dk_upsample2x_nearest_nhwc_bf16: unsafe fn(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void),
    pub dk_avgpool2x_nhwc_bf16: unsafe fn(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void),
    pub dk_concat_last_dim_bf16: unsafe fn(a_bf16: *const c_void, c_a: i32, b_bf16: *const c_void, c_b: i32, out_bf16: *mut c_void, rows: i64, stream: *mut c_void),
    pub dk_geglu_bf16: unsafe fn(proj_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, dim: i32, stream: *mut c_void),
    pub dk_gelu_exact_bf16: unsafe fn(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void),
    pub dk_scale_bf16: unsafe fn(x_bf16: *mut c_void, scale: f32, n: i64, stream: *mut c_void),
    pub dk_ad_bfsc_to_bsfc_pe_bf16: unsafe fn(src_bf16: *const c_void, pe_f32: *const f32, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, stream: *mut c_void),
    pub dk_ad_bsfc_to_bfsc_bf16: unsafe fn(src_bf16: *const c_void, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void),
    pub dk_ad_gather_window_bf16: unsafe fn(src_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, dst_sub_bf16: *mut c_void, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void),
    pub dk_ad_scatter_add_window_f32: unsafe fn(sub_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, weights_f32: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void),
    pub dk_ad_finalize_window_bf16: unsafe fn(acc_val_f32: *const f32, acc_w_f32: *const f32, dst_bfsc_bf16: *mut c_void, b_cond: i32, full_f: i32, s_c: i64, stream: *mut c_void),
    pub dk_softmax_rows_bf16: unsafe fn(x_bf16: *mut c_void, rows: i32, cols: i32, stream: *mut c_void),
    pub dk_patchify_3d_to_bf16: unsafe fn(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, in_dtype_code: i32, stream: *mut c_void),
    pub dk_unpatchify_3d_from_bf16: unsafe fn(src_bf16: *const c_void, src_b_stride: i64, dst: *mut c_void, b_count: i32, c_out: i32, f_out: i32, h_out: i32, w_out: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, out_dtype_code: i32, stream: *mut c_void),
    pub dk_scale_bypass_lora_lanes_bf16: unsafe fn(mid_bf16: *mut c_void, d_hook_scales: *const f32, adapter_ids: *const i32, spatial_mask: *const f32, b_lanes: i32, s_tokens: i32, rank_sum: i32, num_adapters: i32, mask_has_lane_dim: i32, stream: *mut c_void),
    pub dk_window_gather_nd: unsafe fn(src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void),
    pub dk_window_scatter_add_nd_f32: unsafe fn(sub_src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, t_weights: *const f32, h_weights: *const f32, w_weights: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_t_raw: i32, t_skip_front: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void),
    pub dk_window_finalize_nd: unsafe fn(acc_val_f32: *const f32, acc_w_f32: *const f32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, dtype_code: i32, stream: *mut c_void),
    pub dk_mgpu_allreduce_1cta_bf16: unsafe fn(local_src: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, ring_bases_host: *const *mut c_void, local_seq_dev: *mut u64, ready_flags_dev: *mut u64, ack_flags_dev: *mut u64, rank: i32, world_size: i32, slot_stride_elems: i32, count: i32, stream: *mut c_void),
    pub dk_mgpu_system_barrier: unsafe fn(local_seq_dev: *mut u64, ready_flags_dev: *mut u64, rank: i32, world_size: i32, stream: *mut c_void),
    pub dk_mgpu_reduce_peers_bf16: unsafe fn(peer_srcs_host: *const *mut c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, world_size: i32, count: i64, stream: *mut c_void),
    pub dk_mgpu_bcast_sampled_token: unsafe fn(cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, tok_ring_dev: *mut i32, local_tok_seq_dev: *mut u64, tok_ready_flag_dev: *mut u64, rank: i32, max_steps: i32, stream: *mut c_void),
    pub dk_ulysses_scatter_seq_to_heads_p2p_bf16: unsafe fn(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, peer_recv_bufs_host: *const *mut c_void, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void),
    pub dk_ulysses_scatter_heads_to_seq_p2p_bf16: unsafe fn(local_attn_bf16: *const c_void, peer_out_bufs_host: *const *mut c_void, dst_b_stride: i64, dst_s_stride: i64, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void),
    pub dk_llm_embed_gather_fp8_bf16: unsafe fn(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void),
    pub dk_fp8_dequant_tile: unsafe fn(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void),
    pub dk_nvfp4_quant_act: unsafe fn(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_act_out: *mut c_void, q_fp4_out: *mut u8, sfa_ue4m3_out: *mut u8, act_scale2_out: *mut f32, m_real: i64, m_pad: i64, k: i64, stream: *mut c_void),
    pub dk_nvfp4_gemm: unsafe fn(a_fp4: *const u8, b_fp4: *const u8, sfa_ue4m3: *const u8, sfb_ue4m3: *const u8, act_scale2: *const f32, w_scale2: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m_real: i64, m_pad: i64, n: i64, k: i64, epilogue_mode: i32, stream: *mut c_void) -> bool,
    pub dk_nvfp4_dequant_tile: unsafe fn(w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void),
    pub dk_apply_prequant_or_smooth: unsafe fn(x_in: *const c_void, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_out: *mut c_void, dtype_code: i32, rows: i64, k: i64, stream: *mut c_void),
    pub dk_nvfp4_gemv_fused_bf16: unsafe fn(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, pre_quant_scale_bf16: *const c_void, smooth_scale_bf16: *const c_void, x_act_out_bf16: *mut c_void, w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void),
    pub dk_fp8_quant_act: unsafe fn(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, d_static_input_scale: *const f32, act_cache_scratch: *mut c_void, q_fp8_out: *mut u8, d_scale_out: *mut f32, m: i64, k: i64, stream: *mut c_void),
    pub dk_fp8_gemv_fused_bf16: unsafe fn(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void),
    pub dk_w4a8_gemv_i8act_bf16: unsafe fn(q_act_i8: *const i8, d_row_scale: *const f32, w_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, group_size: i32, stream: *mut c_void),
    pub dk_w4a8_unpack_i8_tile: unsafe fn(w_q4: *const u8, s_rel_e4m3: *const u8, codebook16: *const f32, out_i8_tile: *mut i8, row_offset: i64, row_count: i64, k: i64, group_size: i32, stream: *mut c_void),
    pub dk_w4a8_mma_gemm: unsafe fn(a_i8: *const i8, row_scales: *const f32, b_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m: i64, n: i64, k: i64, group_size: i32, epilogue_mode: i32, stream: *mut c_void) -> bool,
    pub dk_svd_residual_m1_bf16: unsafe fn(x_act_bf16: *const c_void, down_bf16: *const c_void, up_bf16: *const c_void, mid_f32_scratch: *mut f32, y_inout_bf16: *mut c_void, n: i32, k: i32, r: i32, stream: *mut c_void),
    pub dk_fp8_pvskip_attn_bf16: unsafe fn(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, k_fp8_scratch: *mut c_void, k_fp8_scratch_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, pv_skip_eps: f32, skipped_tiles_out: *mut u64, total_tiles_out: *mut u64, stream: *mut c_void) -> bool,
    pub dk_nvfp4_w4a16_mma_gemm: unsafe fn(a: *const c_void, b_fp4: *const u8, sfb: *const u8, w_scale2: *const f32, bias_f32: *const f32, out: *mut c_void, dtype_code: i32, m: i64, n: i64, k: i64, stream: *mut c_void) -> bool,
    pub dk_quantize_f32_to_nvfp4_hi_first: unsafe fn(w_f32: *const f32, per_tensor_scale: f32, q_hi_first_out: *mut u8, scale_unsw_out: *mut u8, n: i64, k: i64, stream: *mut c_void),
    pub dk_quantize_f32_to_w4a8_convrot256: unsafe fn(w_f32: *const f32, codebook16: *const f32, q_w4_out: *mut u8, s_rel_e4m3_out: *mut u8, s_channel_out: *mut f32, w_rot_scratch: *mut f32, n: i64, k: i64, stream: *mut c_void),
    pub dk_pdd_head_combine_f32: unsafe fn(raw_pdd: *const f32, out_f32: *mut f32, rows: i64, pdd_steps: i32, patch_dim: i32, host_weights8: *const f32, stream: *mut c_void),
    pub dk_patchify_3d_ex_to_bf16: unsafe fn(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, in_dtype_code: i32, stream: *mut c_void),
    pub dk_negate_inplace_any: unsafe fn(dst: *mut c_void, n: i64, dtype_code: i32, stream: *mut c_void),
    pub dk_scaled_add_bf16: unsafe fn(dst: *mut c_void, src: *const c_void, scale: f32, n: i64, stream: *mut c_void),
    pub dk_rms_modulate_bf16: unsafe fn(x_bf16: *const c_void, rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void),
    pub dk_rms_tanh_gated_residual_bf16: unsafe fn(x_bf16: *mut c_void, branch_bf16: *const c_void, rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void),
    pub dk_wan_rms_norm_nthwc_bf16: unsafe fn(x_bf16: *const c_void, gamma_f32: *const f32, out_bf16: *mut c_void, rows: i64, c: i32, apply_silu: i32, stream: *mut c_void),
    pub dk_wan_causal_im2col_3d_slice_bf16: unsafe fn(x_bf16: *const c_void, t_x: i32, cache_bf16: *const c_void, t_cache: i32, col_bf16: *mut c_void, row_offset: i64, row_count: i64, t_pad_zeros: i32, h_in: i32, w_in: i32, c_in: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void),
    pub dk_wan_time_upsample2x_interleave_bf16: unsafe fn(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, hw: i32, c: i32, stream: *mut c_void),
    pub dk_wan_avg_down_3d_bf16: unsafe fn(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, add_to_dst: i32, stream: *mut c_void),
    pub dk_wan_dup_up_3d_bf16: unsafe fn(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, first_chunk: i32, add_to_dst: i32, stream: *mut c_void),
    pub dk_wan_ncthw_to_nthwc_patchify_bf16: unsafe fn(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, t_len: i32, h_in: i32, w_in: i32, patch_size: i32, in_dtype_code: i32, stream: *mut c_void),
    pub dk_wan_nthwc_unpatchify_to_ncthw: unsafe fn(src_bf16: *const c_void, dst: *mut c_void, b_count: i32, c_out: i32, t_len: i32, h_p: i32, w_p: i32, patch_size: i32, out_dtype_code: i32, stream: *mut c_void),
    pub dk_quick_gelu_bf16: unsafe fn(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void),
    pub dk_geglu_split_bf16: unsafe fn(wi0_wi1_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, ff_dim: i32, act_mode: i32, stream: *mut c_void),
    pub dk_masked_biased_sdpa_bf16: unsafe fn(q_bf16: *const c_void, q_s_stride: i64, k_bf16: *const c_void, k_s_stride: i64, v_bf16: *const c_void, v_s_stride: i64, bias_f32: *const f32, bias_heads: i32, valid_lens_dev: *const i32, out_bf16: *mut c_void, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void),
    pub dk_t5_rel_pos_bias_f32: unsafe fn(rel_table_f32: *const f32, out_bias_f32: *mut f32, s_len: i32, heads: i32, num_buckets: i32, max_distance: i32, stream: *mut c_void),
    pub dk_zero_masked_tail_bf16: unsafe fn(x_bf16: *mut c_void, valid_lens_dev: *const i32, b_count: i32, s_len: i32, dim: i32, stream: *mut c_void),
    pub dk_implicit_gemm_conv3d_causal_bf16: unsafe fn(x_bf16: *const c_void, b_count: i32, t_x: i32, cache_bf16: *const c_void, t_cache: i32, t_pad_zeros: i32, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, h_in: i32, w_in: i32, c_in: i32, c_out: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void) -> bool,
    pub dk_implicit_gemm_conv2d_nhwc_bf16: unsafe fn(x_bf16: *const c_void, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) -> bool,
    pub dk_groupnorm_silu_inplace_nhwc_bf16: unsafe fn(x_bf16: *mut c_void, w_f32: *const f32, b_f32: *const f32, n: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void) -> bool,
    pub dk_implicit_gemm_conv2d_takes_nhwc_bf16: unsafe fn(n: i32, h_out: i32, w_out: i32, c_in: i32, c_out: i32, kh: i32, kw: i32) -> bool,
    pub dk_implicit_gemm_conv2d_up2x_nhwc_bf16: unsafe fn(x_bf16: *const c_void, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, n: i32, c_in: i32, c_out: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) -> bool,
    pub dk_groupnorm_rows_sums_nhwc_bf16: unsafe fn(rows_bf16: *const c_void, sums_f64: *mut c_void, sp_begin: i32, sp_count: i32, hw: i32, c: i32, num_groups: i32, stream: *mut c_void) -> bool,
    pub dk_groupnorm_silu_rows_nhwc_bf16: unsafe fn(rows_bf16: *mut c_void, sums_f64: *const c_void, w_f32: *const f32, b_f32: *const f32, sp_count: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void) -> bool,
    pub dk_implicit_gemm_conv2d_rows_nhwc_bf16: unsafe fn(x_rows_bf16: *const c_void, w_bf16: *const c_void, bias_f32: *const f32, resid_rows_bf16: *const c_void, resid_scale: f32, out_rows_bf16: *mut c_void, n: i32, c_in: i32, c_out: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, pad_top: i32, pad_left: i32, up2x: i32, image: i32, row_begin: i32, row_count: i32, x_row_begin: i32, stream: *mut c_void) -> bool,
    pub dk_fused_qk_rms_rope_2x2_inplace_bf16: unsafe fn(qkv_bf16: *mut c_void, qkv_b_stride: i64, qkv_s_stride: i64, k_elem_offset: i32, k_compact_out_bf16: *mut c_void, q_rms_w_bf16: *const c_void, k_rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, b_count: i32, s_count: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void),
    pub dk_rms_tanh_resid_rms_modulate_bf16: unsafe fn(x_bf16: *mut c_void, branch_bf16: *const c_void, res_rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, mod_rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, mod_out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void),
    pub dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16: unsafe fn(txt_qkv_bf16: *const c_void, txt_b_stride: i64, txt_s_stride: i64, txt_q_w_bf16: *const c_void, txt_k_w_bf16: *const c_void, pe_txt: *const f32, img_qkv_bf16: *const c_void, img_b_stride: i64, img_s_stride: i64, img_q_w_bf16: *const c_void, img_k_w_bf16: *const c_void, pe_img: *const f32, freqs_b: i32, rot_pairs: i32, joint_q_bf16: *mut c_void, joint_k_bf16: *mut c_void, joint_v_bf16: *mut c_void, joint_b_stride: i64, b_count: i32, s_txt: i32, s_img: i32, num_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void),
    pub dk_ad_ln_bfsc_to_bsfc_pe_bf16: unsafe fn(src_bfsc_bf16: *const c_void, ln_w_bf16: *const c_void, ln_b_bf16: *const c_void, pe_f32: *const f32, dst_bsfc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, eps: f32, stream: *mut c_void),
    pub dk_ad_bsfc_to_bfsc_add_bf16: unsafe fn(src_bsfc_bf16: *const c_void, dst_bfsc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void),
    pub dk_mxfp8_dequant_tile: unsafe fn(w_e4m3: *const u8, scale_e8m0: *const u8, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void),
    pub dk_mxfp8_quantize_act_swizzled: unsafe fn(x_in: *const c_void, dtype_code: i32, act_mode: i32, q_fp8_out: *mut u8, scale_swiz_out: *mut u8, m_rows: i64, k_cols: i64, stream: *mut c_void),
    pub dk_mxfp8_gemv_fused_bf16: unsafe fn(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_e4m3: *const u8, scale_e8m0: *const u8, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void),
    pub dk_gguf_dequant_tile: unsafe fn(raw_blocks: *const u8, ggml_type: u32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) -> bool,
    pub dk_gguf_gemv_fused_bf16: unsafe fn(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool,
    pub dk_gguf_gemv_fused_f32: unsafe fn(x: *const c_void, x_is_f16: i32, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_f32: *const f32, out_f32: *mut f32, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool,
    pub dk_gguf_gemm_f32: unsafe fn(x: *const f32, raw_blocks: *const u8, ggml_type: u32, bias_f32: *const f32, out_f32: *mut f32, out_stride: i64, m: i64, n: i64, k: i64, beta: f32, stream: *mut c_void) -> bool,
    pub dk_relu_bf16: unsafe fn(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void),
    pub dk_accum_modulated_control_bf16: unsafe fn(src_bf16: *const c_void, src_b_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_tok_offset: i64, d_lane_frame_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, src_b: i32, f: i32, h_dst: i32, w_dst: i32, c: i32, mask_f: i32, h_mask: i32, w_mask: i32, accumulate: i32, stream: *mut c_void),
    pub dk_adain_spatial_blend_bf16: unsafe fn(x_bf16: *mut c_void, x_b_stride: i64, ref_bf16: *const c_void, ref_b_stride: i64, d_lane_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, ref_b: i32, h_dst: i32, w_dst: i32, s_ref: i32, c: i32, h_mask: i32, w_mask: i32, eps: f32, stream: *mut c_void),
    pub dk_patchify_2d_nchw_f32: unsafe fn(src_nchw: *const f32, dst_patches: *mut f32, b_count: i32, c_in: i32, h_in: i32, w_in: i32, patch_size: i32, stream: *mut c_void),
    pub dk_vision_act_f32: unsafe fn(x: *const f32, out: *mut f32, n: i64, act_mode: i32, stream: *mut c_void),
    pub dk_strided_sdpa_f32: unsafe fn(q: *const f32, q_s_stride: i64, k: *const f32, k_s_stride: i64, v: *const f32, v_s_stride: i64, out: *mut f32, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void),
    pub dk_set_attention_workspace: unsafe fn(ptr: *mut c_void, cap_bytes: usize),
    pub dk_get_attention_workspace: unsafe fn(out_ptr: *mut *mut c_void, out_cap_bytes: *mut usize),
    pub dk_prewarm_cudnn_sdpa: unsafe fn(),
    pub dk_has_cudnn_sdpa: unsafe fn() -> bool,
    pub dk_cudnn_version: unsafe fn() -> usize,
    pub dk_cudnn_sdpa_fwd: unsafe fn(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, explicit_ws: *mut c_void, explicit_ws_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool,
    pub dk_prewarm_fa_tma_ws: unsafe fn(),
    pub dk_fa_tma_ws_fwd: unsafe fn(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool,
    pub dk_prewarm_sage3_nvfp4: unsafe fn(),
    pub dk_sage_int8_fp8: Option<unsafe extern "C" fn(q: *const c_void, qs: i32, k: *const c_void, ks: i32, v: *const c_void, vs: i32, out: *mut c_void, os: i32, n: i32, heads: i32, scratch: *mut c_void, capacity: usize, stream: *mut c_void) -> i32>,
    /// INT8 attention over part of a row's keys, with the row statistic Ring combines.
    /// `rows` counts the `lq` query rows and the rows of padding after them.
    pub dk_ck_int8_partial_attn_bf16: Option<unsafe extern "C" fn(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, lse: *mut f32, scratch: *mut u8, b: i32, lq: i32, rows: i32, lk: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void) -> i32>,
    /// Names the heads and query rows exact attention of this thread chooses its tiles by,
    /// until called with zeros.
    pub dk_fa2_tiles_as: Option<unsafe extern "C" fn(heads: i32, rows: i32)>,
    pub dk_has_sage3_nvfp4: unsafe fn() -> bool,
    pub dk_sage3_nvfp4_scratch_bytes: unsafe fn(b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, per_block_mean: i32) -> usize,
    pub dk_sage3_nvfp4_attn_fwd: unsafe fn(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, scratch: *mut c_void, scratch_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, per_block_mean: i32, stream: *mut c_void) -> bool,
    pub dk_cutlass_fallback_workspace_bytes: unsafe fn() -> u64,
    pub dk_cutlass_workspace_probe_begin: unsafe fn(),
    pub dk_cutlass_workspace_probe_end: unsafe fn() -> usize,
    pub dk_dequant_convrot_i8_to_bf16: unsafe fn(q_weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, out_bf16: *mut c_void, n: i64, k: i64, group_size: i32, stream: *mut c_void),
    pub dk_rotate_quant_bf16_to_i8: unsafe fn(w_bf16: *const c_void, q_out: *mut i8, w_scales: *mut f32, n: i64, k: i64, group_size: i32, sr_seed: u64, stream: *mut c_void),
    pub dk_vit_vae_post_quant_f16: unsafe fn(latent: *const f32, pq_params: *const f32, z_pq_f16: *mut c_void, t_lat: i32, z_t_padded: i32, hw: i32, stream: *mut c_void),
    pub dk_vit_vae_gather_tiles_f16: unsafe fn(z_pq_f16: *const c_void, tile_coords: *const i32, chunk_in_f16: *mut c_void, total_tiles: i32, ts: i32, clip_t: i32, tile_h_lat: i32, tile_w_lat: i32, h_lat: i32, w_lat: i32, stream: *mut c_void),
    pub dk_vit_vae_pack_embed_tokens_f16: unsafe fn(embed_patches: *const c_void, reg_tokens: *const c_void, dst_h: *mut c_void, b_tiles: i32, patches_per_tile: i32, num_reg: i32, s_tok: i32, dim: i32, stream: *mut c_void),
    pub dk_vit_vae_unpatch_blend_tile_f16: unsafe fn(proj_tile: *const c_void, pt_ratio: i32, proj_out_d: i32, zhl: i32, zwl: i32, tile_i: i32, tile_j: i32, n_y: i32, n_x: i32, x0: i32, out_y: i32, out_x: i32, out_h: i32, out_w: i32, prev_ov_h: i32, next_ov_h: i32, prev_ov_w: i32, next_ov_w: i32, max_th: i32, max_y_ov: i32, max_x_ov: i32, strip_prev: *const f32, strip_curr: *mut f32, left_prev: *const f32, left_curr: *mut f32, prev_temporal_ov: *const f32, chunk_final_out: *mut f32, next_temporal_ov: *mut f32, tasks: *const c_void, num_active_frames: i32, stream: *mut c_void),
    pub dk_fa2_fwd_lse: unsafe fn(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, out_lse: *mut f32, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool,
    pub dk_lse_ring_update_bf16: unsafe fn(acc_o_f32: *mut f32, acc_lse_f32: *mut f32, step_o_bf16: *const c_void, step_o_stride_b: i64, step_o_stride_s: i64, step_lse_f32: *const f32, finalize_out_bf16: *mut c_void, out_stride_b: i64, out_stride_s: i64, b_count: i32, sq: i32, hq: i32, head_dim: i32, ring_step: i32, stream: *mut c_void),
    pub dk_p2p_pack_bf16_to_fp8: unsafe fn(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, dst_packed_fp8: *mut c_void, b_count: i32, s_len: i32, h_count: i32, head_dim: i32, stream: *mut c_void),
    pub dk_p2p_unpack_fp8_to_bf16: unsafe fn(src_packed_fp8: *const c_void, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_len: i32, h_count: i32, head_dim: i32, stream: *mut c_void),
    pub dk_ulysses_scatter_seq_to_heads_p2p_fp8: unsafe fn(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, peer_recv_bufs_host: *const *mut c_void, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void),
    pub dk_ulysses_scatter_heads_to_seq_p2p_fp8: unsafe fn(local_attn_bf16: *const c_void, peer_out_bufs_host: *const *mut c_void, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void),
    pub dk_mgpu_allreduce_1cta_f32_to_bf16: unsafe fn(local_src_f32: *const f32, residual_bf16: *const c_void, out_bf16: *mut c_void, ring_bases_host: *const *mut c_void, local_seq_dev: *mut u64, ready_flags_dev: *mut u64, ack_flags_dev: *mut u64, rank: i32, world_size: i32, slot_stride_f32_elems: i32, count: i32, stream: *mut c_void),
    pub dk_mgpu_reduce_peers_f32_to_bf16: unsafe fn(peer_srcs_f32_host: *const *mut c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, world_size: i32, count: i64, stream: *mut c_void),
    /// Decodes row `token_ids_dev[t]` of a `[vocab_size, dim]` table of `ggml_type` blocks into
    /// `out_bf16[t, :]`, a token id clamped into the table. `false` when not supported.
    pub dk_llm_embed_gather_gguf_bf16: unsafe fn(raw_blocks: *const u8, ggml_type: u32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) -> bool,
    pub dk_llm_embed_gather_gguf_f32: unsafe fn(raw_blocks: *const u8, ggml_type: u32, token_ids_dev: *const i32, out_f32: *mut f32, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) -> bool,
}

pub(crate) mod cpu_stubs {
    use std::ffi::c_void;

    pub fn has_cutlass_int8() -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn ck_int8_sdpa_strided(
        _q: *const c_void,
        _q_stride_b: usize,
        _q_stride_s: usize,
        _q_stride_h: usize,
        _k: *const c_void,
        _k_stride_b: usize,
        _k_stride_s: usize,
        _k_stride_h: usize,
        _v: *const c_void,
        _v_stride_b: usize,
        _v_stride_s: usize,
        _v_stride_h: usize,
        _out: *mut c_void,
        _o_stride_b: usize,
        _o_stride_s: usize,
        _o_stride_h: usize,
        _scratch: *mut u8,
        _b: usize,
        _lq: usize,
        _lk: usize,
        _h_q: usize,
        _h_kv: usize,
        _head_dim: usize,
        _dtype_code: i32,
        _stream: *mut c_void,
    ) {
        panic!(
            "Kernel 'ck_int8_sdpa_strided' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }

    pub fn sol_attn_workspace_bytes(
        _batch: usize,
        _seq_len: usize,
        _key_len: usize,
        _num_heads: usize,
        _n_tok: usize,
    ) -> (usize, usize) {
        (usize::MAX, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn cutlass_int8_selected_config(_m: i64, _n: i64, _k: i64) -> i32 { -1 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_set_cutlass_workspace(_ptr: *mut c_void, _cap: usize) {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_cutlass_int8_dequant(_a: *const c_void, _b: *const c_void, _xs: *const c_void, _ws: *const c_void, _bias: *const c_void, _d: *mut c_void, _m: i64, _n: i64, _k: i64, _out_dtype_code: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_cutlass_int8_dequant_residual(_a: *const c_void, _b: *const c_void, _xs: *const c_void, _ws: *const c_void, _bias: *const c_void, _rscale: *const c_void, _resid: *const c_void, _d: *mut c_void, _m: i64, _n: i64, _k: i64, _out_dtype_code: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_quantize_int8_rowwise_convrot64_kernel(_input: *const c_void, _output: *mut c_void, _scales: *mut c_void, _num_rows: i64, _num_cols: i64, _group_size: i32, _input_dtype_code: i32, _stochastic: bool, _act_code: i32, _seed: u64, _act_weight: *const c_void, _act_eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'launch_quantize_int8_rowwise_convrot64_kernel' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_quant_qk_per_thread_int8(_q: *const c_void, _q_int8: *mut c_void, _q_scale: *mut c_void, _k: *const c_void, _k_int8: *mut c_void, _k_scale: *mut c_void, _b: i32, _h_q: i32, _lq: i32, _h_kv: i32, _lk: i32, _c: i32, _blkq: i32, _warpq: i32, _blkk: i32, _warpk: i32, _q_stride_b: i64, _q_stride_h: i64, _q_stride_n: i64, _k_stride_b: i64, _k_stride_h: i64, _k_stride_n: i64, _input_dtype_code: i32, _anchor_indices: *mut c_void, _stream: *mut c_void) {
        panic!(
            "Kernel 'launch_quant_qk_per_thread_int8' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_quant_v_int8_kernel(_v: *const c_void, _out: *mut c_void, _scale: *mut c_void, _b: i32, _h: i32, _n: i32, _d: i32, _padded_n: i32, _sb: i64, _sh: i64, _sn: i64, _input_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'launch_quant_v_int8_kernel' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_sage_attn_kernel(_q: *const c_void, _k: *const c_void, _v: *const c_void, _o: *mut c_void, _q_scale: *const c_void, _k_scale: *const c_void, _v_scale: *const c_void, _mask: *const c_void, _mask_stride_b: i64, _mask_stride_h: i64, _mask_stride_q: i64, _mask_stride_k: i64, _mask_dtype_code: i32, _cta_k: i32, _b: i32, _lq: i32, _lk: i32, _h_q: i32, _h_kv: i32, _d: i32, _q_st_bz: i64, _q_st_n: i32, _q_st_h: i64, _k_st_bz: i64, _k_st_n: i32, _k_st_h: i64, _v_st_bz: i64, _v_st_h: i64, _v_st_d: i32, _o_st_bz: i64, _o_st_n: i32, _o_st_h: i64, _sm_scale: f32, _output_dtype_code: i32, _stream: *mut c_void, _mask_tile_bias: *const f32) {
        panic!(
            "Kernel 'launch_sage_attn_kernel' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sol_attn_plan(_batch: i32, _seq_len: i32, _key_len: i32, _num_heads: i32, _n_tok: i32, out: *mut i64, cap: i32) -> i32 {
        if !out.is_null() && cap >= 2 {
            *out = 0;
            *out.add(1) = 0;
        }
        0
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sol_producer_begin(_workspace: *mut c_void, _batch: i32, _seq_len: i32, _num_heads: i32, _n_tok: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'sol_producer_begin' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sol_producer_chunk(_workspace: *mut c_void, _qkv: *const c_void, _fab: *const c_void, _qw: *const c_void, _kw: *const c_void, _kmean: *const c_void, _vscale: *const c_void, _blen: *const c_void, _rope_eps: f32, _rot_dim: i32, _split_half: bool, _t0: i32, _m: i32, _batch: i32, _seq_len: i32, _num_heads: i32, _n_tok: i32, _stream: *mut c_void, _staging: *mut c_void) {
        panic!(
            "Kernel 'sol_producer_chunk' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_sol_attn_core(_workspace: *mut c_void, _out: *mut c_void, _vscale: *const c_void, _kmean_next: *mut c_void, _vamax_out: *mut c_void, _blen: *const c_void, _tail: i32, _batch: i32, _seq_len: i32, _num_heads: i32, _tau: f32, _scale: f32, _sink_start: i32, _sink_end: i32, _sink_q_start: i32, _sink_q_end: i32, _n_tok: i32, _stream: *mut c_void, _order: *const c_void, _topk_count: i32) {
        panic!(
            "Kernel 'launch_sol_attn_core' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_sol_attn(_q: *const c_void, _k: *const c_void, _v: *const c_void, _out: *mut c_void, _workspace: *mut c_void, _batch: i32, _seq_len: i32, _key_len: i32, _num_heads: i32, _head_dim: i32, _elem: i32, _tau: f32, _scale: f32, _key_bias: *const c_void, _blen: *const c_void, _tail: i32, _sink_start: i32, _sink_end: i32, _sink_q_start: i32, _sink_q_end: i32, _q_offset: i32, _qs_b: i64, _qs_t: i64, _qs_h: i64, _ks_b: i64, _ks_t: i64, _ks_h: i64, _vs_b: i64, _vs_t: i64, _vs_h: i64, _n_tok: i32, _stream: *mut c_void, _order: *const c_void, _topk_count: i32) {
        panic!(
            "Kernel 'launch_sol_attn' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_sol_attn_strided(_q: *const c_void, _k: *const c_void, _v: *const c_void, _out: *mut c_void, _workspace: *mut c_void, _batch: i32, _seq_len: i32, _key_len: i32, _num_heads: i32, _head_dim: i32, _elem: i32, _tau: f32, _scale: f32, _key_bias: *const c_void, _blen: *const c_void, _tail: i32, _sink_start: i32, _sink_end: i32, _sink_q_start: i32, _sink_q_end: i32, _q_offset: i32, _qs_b: i64, _qs_t: i64, _qs_h: i64, _ks_b: i64, _ks_t: i64, _ks_h: i64, _vs_b: i64, _vs_t: i64, _vs_h: i64, _os_b: i64, _os_t: i64, _os_h: i64, _n_tok: i32, _stream: *mut c_void, _order: *const c_void, _topk_count: i32) {
        panic!(
            "Kernel 'launch_sol_attn_strided' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn spark_attn_workspace_bytes(_batch: i32, _seq_len: i32, _num_heads: i32) -> usize { usize::MAX }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_spark_attn_strided(_q: *const c_void, _k: *const c_void, _v: *const c_void, _out: *mut c_void, _workspace: *mut c_void, _batch: i32, _seq_len: i32, _num_heads: i32, _head_dim: i32, _elem: i32, _tau: f32, _scale: f32, _sink_blocks: i32, _topk_count: i32, _enable_reblock: i32, _enable_reweight: i32, _qs_b: i64, _qs_t: i64, _qs_h: i64, _ks_b: i64, _ks_t: i64, _ks_h: i64, _vs_b: i64, _vs_t: i64, _vs_h: i64, _os_b: i64, _os_t: i64, _os_h: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'launch_spark_attn_strided' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_prewarm_ck_int8() {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_cast_f32_to_bf16(_src: *const f32, _dst: *mut c_void, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_cast_f32_to_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_cast_bf16_to_f32(_src: *const c_void, _dst: *mut f32, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_cast_bf16_to_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_cast_f32_to_f16(_src: *const f32, _dst: *mut c_void, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_cast_f32_to_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_cast_f16_to_f32(_src: *const c_void, _dst: *mut f32, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_cast_f16_to_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_cast_f16_to_bf16(_src: *const c_void, _dst: *mut c_void, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_cast_f16_to_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_transpose_to_f32(_src: *const c_void, _dst: *mut f32, _rows: i64, _cols: i64, _dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_transpose_to_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_transpose_to_bf16(_src: *const c_void, _dst: *mut c_void, _rows: i64, _cols: i64, _dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_transpose_to_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_transpose_from_bf16(_src_bf16: *const c_void, _dst: *mut c_void, _rows: i64, _cols: i64, _out_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_transpose_from_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_strided_rms_split_rope_bf16(_src: *const c_void, _src_stride: i64, _rms_w_bf16: *const c_void, _cos_table: *const f32, _sin_table: *const f32, _dst: *mut c_void, _rows: i64, _dim: i64, _heads: i32, _head_dim: i32, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_strided_rms_split_rope_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_uniform_gated_residual_bf16(_x: *mut c_void, _branch: *const c_void, _gate_bf16: *const c_void, _rows: i64, _dim: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_uniform_gated_residual_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ltx_audio_patchify_to_bf16(_src: *const c_void, _dst_bf16: *mut c_void, _aud_t: i64, _in_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_ltx_audio_patchify_to_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ltx_audio_unpatchify_from_bf16(_src_bf16: *const c_void, _dst: *mut c_void, _aud_t: i64, _out_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_ltx_audio_unpatchify_from_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_h3_patchify_video_to_f32(_src: *const c_void, _dst_f32: *mut f32, _vid_t: i32, _orig_h: i32, _orig_w: i32, _in_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_h3_patchify_video_to_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_h3_unpatchify_neg_video_from_f32(_src_f32: *const f32, _dst: *mut c_void, _vid_t: i32, _orig_h: i32, _orig_w: i32, _out_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_h3_unpatchify_neg_video_from_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_h3_pack_audio_to_f32(_src: *const c_void, _dst_f32: *mut f32, _aud_t: i32, _in_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_h3_pack_audio_to_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_h3_unpack_neg_audio_from_f32(_src_f32: *const f32, _dst: *mut c_void, _aud_t: i32, _out_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_h3_unpack_neg_audio_from_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_silu_f32(_x: *const f32, _y: *mut f32, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_silu_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_silu_bf16(_x: *const c_void, _y: *mut c_void, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_silu_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gelu_tanh_bf16(_x: *const c_void, _y: *mut c_void, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_gelu_tanh_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gelu_tanh_f16(_x: *const c_void, _y: *mut c_void, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_gelu_tanh_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_scale_shift_segmented_bf16(_x: *const c_void, _shift_table: *const f32, _scale_table: *const f32, _seg_ids: *const i32, _out: *mut c_void, _rows: i64, _dim: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_scale_shift_segmented_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_apply_head_sigmoid_gate_bf16(_out: *mut c_void, _gate_logits: *const c_void, _rows: i64, _heads: i32, _head_dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_apply_head_sigmoid_gate_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_rope_per_head_bf16(_x: *mut c_void, _cos_table: *const f32, _sin_table: *const f32, _rows: i64, _heads: i32, _head_dim: i32, _split_pe: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_rope_per_head_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_swiglu_bf16(_x: *const c_void, _out: *mut c_void, _rows: i64, _half_dim: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_swiglu_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_swiglu_f16(_x: *const c_void, _out: *mut c_void, _rows: i64, _half_dim: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_swiglu_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_add_inplace_bf16(_dst: *mut c_void, _src: *const c_void, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_add_inplace_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_add_inplace_f16(_dst: *mut c_void, _src: *const c_void, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_add_inplace_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_add_inplace_f32(_dst: *mut f32, _src: *const f32, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_add_inplace_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gated_residual_segmented_bf16(_x: *mut c_void, _branch: *const c_void, _gate_table: *const f32, _seg_ids: *const i32, _rows: i64, _dim: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_gated_residual_segmented_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_scaled_residual_f16(_x: *mut c_void, _branch: *const c_void, _scale: *const f32, _rows: i64, _dim: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_scaled_residual_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_rms_norm_bf16(_x: *const c_void, _w_bf16: *const c_void, _out: *mut c_void, _rows: i64, _dim: i64, _eps: f32, _add_one: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_rms_norm_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_rms_norm_f16(_x: *const c_void, _w_f16: *const c_void, _out: *mut c_void, _rows: i64, _dim: i64, _eps: f32, _add_one: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_rms_norm_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_layer_norm_bf16(_x: *const c_void, _w_bf16: *const c_void, _b_bf16: *const c_void, _out: *mut c_void, _rows: i64, _dim: i64, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_layer_norm_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_layer_norm_f16(_x: *const c_void, _w_f16: *const c_void, _b_f16: *const c_void, _out: *mut c_void, _rows: i64, _dim: i64, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_layer_norm_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_layer_norm_f32(_x: *const f32, _w: *const f32, _b: *const f32, _out: *mut f32, _rows: i64, _dim: i64, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_layer_norm_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_rms_adaln_segmented_bf16(_x: *const c_void, _norm_w_bf16: *const c_void, _shift_table: *const f32, _scale_table: *const f32, _seg_ids: *const i32, _out: *mut c_void, _rows: i64, _dim: i64, _eps: f32, _out_is_f32: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_rms_adaln_segmented_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_qk_rms_rope_split_half_bf16(_q_base: *mut c_void, _q_stride_s: i64, _k_base: *mut c_void, _k_stride_s: i64, _q_norm_w: *const c_void, _k_norm_w: *const c_void, _cos_table: *const f32, _sin_table: *const f32, _seq_len: i64, _h_q: i32, _h_k: i32, _head_dim: i32, _rot_dim: i32, _eps: f32, _add_one: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_qk_rms_rope_split_half_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_qk_rms_rope_split_half_f16(_q_base: *mut c_void, _q_stride_s: i64, _k_base: *mut c_void, _k_stride_s: i64, _q_norm_w: *const c_void, _k_norm_w: *const c_void, _cos_table: *const f32, _sin_table: *const f32, _seq_len: i64, _h_q: i32, _h_k: i32, _head_dim: i32, _rot_dim: i32, _eps: f32, _add_one: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_qk_rms_rope_split_half_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_qk_rms_rope_split_half_f32(_q_base: *mut c_void, _q_stride_s: i64, _k_base: *mut c_void, _k_stride_s: i64, _q_norm_w: *const c_void, _k_norm_w: *const c_void, _cos_table: *const f32, _sin_table: *const f32, _seq_len: i64, _h_q: i32, _h_k: i32, _head_dim: i32, _rot_dim: i32, _eps: f32, _add_one: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_qk_rms_rope_split_half_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_qk_rms_rope_split_half_f32_w16(_q_base: *mut c_void, _q_stride_s: i64, _k_base: *mut c_void, _k_stride_s: i64, _q_norm_w: *const c_void, _k_norm_w: *const c_void, _cos_table: *const f32, _sin_table: *const f32, _seq_len: i64, _h_q: i32, _h_k: i32, _head_dim: i32, _rot_dim: i32, _eps: f32, _add_one: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_qk_rms_rope_split_half_f32_w16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_act_f32_to_scaled_f16(_x: *const f32, _rms_w_bf16: *const c_void, _col_scale_bf16: *const c_void, _out_f16: *mut c_void, _row_scale: *mut f32, _rows: i64, _k: i64, _act_mode: i32, _rms_eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_act_f32_to_scaled_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_scale_rows_add_f32(_src: *const f32, _row_scale: *const f32, _bias: *const f32, _dst: *mut f32, _dst_stride: i64, _m: i64, _n: i64, _beta: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_scale_rows_add_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_act_f32_split(_x: *const f32, _rms_w_bf16: *const c_void, _col_scale_bf16: *const c_void, _out_f32: *mut f32, _hi_bf16: *mut c_void, _lo_bf16: *mut c_void, _rows: i64, _k: i64, _act_mode: i32, _rms_eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_act_f32_split' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_flash_attn_bf16(_q: *const c_void, _q_stride_b: i64, _q_stride_s: i64, _k: *const c_void, _k_stride_b: i64, _k_stride_s: i64, _v: *const c_void, _v_stride_b: i64, _v_stride_s: i64, _out: *mut c_void, _b: i32, _sq: i32, _skv: i32, _hq: i32, _hkv: i32, _head_dim: i32, _is_causal: i32, _stream: *mut c_void) -> i32 { -1 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_flash_attn_f16(_q: *const c_void, _q_stride_b: i64, _q_stride_s: i64, _k: *const c_void, _k_stride_b: i64, _k_stride_s: i64, _v: *const c_void, _v_stride_b: i64, _v_stride_s: i64, _out: *mut c_void, _b: i32, _sq: i32, _skv: i32, _hq: i32, _hkv: i32, _head_dim: i32, _is_causal: i32, _stream: *mut c_void) -> i32 { -1 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_sdpa_f32(_q: *const f32, _k: *const f32, _v: *const f32, _out: *mut f32, _b: i32, _h: i32, _s: i32, _dh: i32, _is_causal: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_sdpa_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_has_cute_fa2() -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_fa2_fwd(_q: *const c_void, _q_stride_b: i64, _q_stride_s: i64, _q_stride_h: i64, _k: *const c_void, _k_stride_b: i64, _k_stride_s: i64, _k_stride_h: i64, _v: *const c_void, _v_stride_b: i64, _v_stride_s: i64, _v_stride_h: i64, _out: *mut c_void, _o_stride_b: i64, _o_stride_s: i64, _o_stride_h: i64, _b: i32, _sq: i32, _skv: i32, _hq: i32, _hkv: i32, _head_dim: i32, _is_bf16: i32, _is_causal: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_fa2_splitkv_scratch_bytes(b: i32, hq: i32, head_dim: i32, max_splits: i32) -> usize {
        let ms = max_splits.clamp(1, 128) as usize;
        let elems = ms * (b.max(1) as usize) * (hq.max(1) as usize);
        let lse_bytes = (elems * 4 + 255) & !255usize;
        let o_bytes = (elems * (head_dim.max(1) as usize) * 4 + 255) & !255usize;
        lse_bytes + o_bytes
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_fa2_splitkv_decode(_q: *const c_void, _k_cache: *mut c_void, _v_cache: *mut c_void, _kv_stride_b: i64, _kv_stride_s: i64, _kv_stride_h: i64, _k_new: *const c_void, _v_new: *const c_void, _knew_stride_b: i64, _knew_stride_s: i64, _knew_stride_h: i64, _cache_pos_dev: *const i32, _out: *mut c_void, _splitkv_scratch: *mut c_void, _b: i32, _max_kv_len: i32, _hq: i32, _hkv: i32, _head_dim: i32, _num_splits_override: i32, _is_bf16: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_int8_gemv_convrot_fused(_input: *const c_void, _input_dtype_code: i32, _act_code: i32, _act_weight: *const c_void, _act_eps: f32, _weight: *const c_void, _weight_scales: *const c_void, _bias: *const c_void, _has_bias: bool, _output: *mut c_void, _output_dtype_code: i32, _n: i64, _k: i64, _weight_scale_size: i64, _residual: *const c_void, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_bf16_gemv_fused(_x_bf16: *const c_void, _rms_w_bf16: *const c_void, _rms_eps: f32, _weight_bf16: *const c_void, _bias_bf16: *const c_void, _residual_bf16: *const c_void, _out_bf16: *mut c_void, _n: i32, _k: i32, _act_mode: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_bf16_gemv_fused' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gemv_fused_f32(_x: *const c_void, _x_is_f16: i32, _rms_w_bf16: *const c_void, _rms_eps: f32, _weight_bf16: *const c_void, _bias_bf16: *const c_void, _residual_f32: *const f32, _out_f32: *mut f32, _n: i32, _k: i32, _act_mode: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_gemv_fused_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_llm_embed_gather_bf16(_weight: *const c_void, _w_scales: *const f32, _w_scale_is_scalar: i32, _is_int8: i32, _convrot_group_size: i32, _token_ids_dev: *const i32, _out_bf16: *mut c_void, _num_tokens: i32, _vocab_size: i32, _dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_llm_embed_gather_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_llm_embed_gather_bf16_table_f32(_weight_bf16: *const c_void, _token_ids_dev: *const i32, _out_f32: *mut f32, _num_tokens: i32, _vocab_size: i32, _dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_llm_embed_gather_bf16_table_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_qk_rms_rope_decode_bf16(_q_ptr: *mut c_void, _k_ptr: *mut c_void, _q_norm_w: *const c_void, _k_norm_w: *const c_void, _cos_table: *const f32, _sin_table: *const f32, _cache_pos_dev: *const i32, _h_q: i32, _h_k: i32, _head_dim: i32, _max_seq_len: i32, _eps: f32, _add_one: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_qk_rms_rope_decode_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_qkv_rms_rope_decode_f32_to_f16(_qkv: *const f32, _qkv_f16: *mut c_void, _q_norm_w: *const c_void, _k_norm_w: *const c_void, _cos_table: *const f32, _sin_table: *const f32, _cache_pos_dev: *const i32, _h_q: i32, _h_k: i32, _head_dim: i32, _max_seq_len: i32, _eps: f32, _add_one: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_qkv_rms_rope_decode_f32_to_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_kv_cache_write_prefill_bf16(_k_src: *const c_void, _v_src: *const c_void, _src_row_stride: i64, _k_cache: *mut c_void, _v_cache: *mut c_void, _start_pos: i32, _seq_len: i32, _kv_width: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_kv_cache_write_prefill_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gqa_decode_fallback_bf16(_q: *const c_void, _k_cache: *mut c_void, _v_cache: *mut c_void, _k_new: *const c_void, _v_new: *const c_void, _cache_pos_dev: *const i32, _out: *mut c_void, _max_kv_len: i32, _hq: i32, _hkv: i32, _head_dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_gqa_decode_fallback_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gqa_decode_fallback_f16(_q: *const c_void, _k_cache: *mut c_void, _v_cache: *mut c_void, _k_new: *const c_void, _v_new: *const c_void, _cache_pos_dev: *const i32, _out: *mut c_void, _max_kv_len: i32, _hq: i32, _hkv: i32, _head_dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_gqa_decode_fallback_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_llm_decode_attn_f32(_qkv: *const f32, _k_cache: *mut c_void, _v_cache: *mut c_void, _q_norm_w: *const c_void, _k_norm_w: *const c_void, _cos_table: *const f32, _sin_table: *const f32, _cache_pos_dev: *const i32, _out: *mut f32, _scratch: *mut c_void, _scratch_bytes: i64, _max_kv_len: i32, _h_q: i32, _h_k: i32, _head_dim: i32, _eps: f32, _add_one: i32, _stream: *mut c_void) -> bool {
        // The backend runs the steps of a decode step's attention one by one.
        false
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_llm_sample_token_bf16(_logits_bf16: *const c_void, _sampler_scratch_dev: *mut c_void, _cur_tok_dev: *mut i32, _gen_ids_dev: *mut i32, _step_idx_dev: *mut i32, _cache_pos_dev: *mut i32, _rng_state_dev: *mut u64, _vocab_size: i32, _max_steps: i32, _do_sample: i32, _temperature: f32, _top_k: i32, _top_p: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_llm_sample_token_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_llm_sample_token_f32(_logits: *const f32, _sampler_scratch_dev: *mut c_void, _cur_tok_dev: *mut i32, _gen_ids_dev: *mut i32, _step_idx_dev: *mut i32, _cache_pos_dev: *mut i32, _rng_state_dev: *mut u64, _vocab_size: i32, _max_steps: i32, _do_sample: i32, _temperature: f32, _top_k: i32, _top_p: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_llm_sample_token_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_hadamard_quant_int8_bf16(_x_bf16: *const c_void, _rms_w_bf16: *const c_void, _q_out: *mut i8, _row_scales: *mut f32, _m: i64, _k: i64, _group_size: i32, _act_mode: i32, _rms_eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_hadamard_quant_int8_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_hadamard_quant_int8_f16(_x_f16: *const c_void, _rms_w_f16: *const c_void, _q_out: *mut i8, _row_scales: *mut f32, _m: i64, _k: i64, _group_size: i32, _act_mode: i32, _rms_eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_hadamard_quant_int8_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_int8_dequant_epilogue_bf16(_c_i32: *const i32, _row_scales: *const f32, _w_scales: *const f32, _w_scale_is_scalar: i32, _bias_f32: *const f32, _residual: *const c_void, _gate_or_scale: *const f32, _seg_ids: *const i32, _out: *mut c_void, _m: i64, _n: i64, _epilogue_mode: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_int8_dequant_epilogue_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_int8_dequant_epilogue_f16(_c_i32: *const i32, _row_scales: *const f32, _w_scales: *const f32, _w_scale_is_scalar: i32, _bias_f32: *const f32, _residual: *const c_void, _gate_or_scale: *const f32, _seg_ids: *const i32, _out: *mut c_void, _m: i64, _n: i64, _epilogue_mode: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_int8_dequant_epilogue_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_int8_embedding_gather_bf16(_weight: *const i8, _w_scales: *const f32, _w_scale_is_scalar: i32, _token_ids: *const i64, _out_bf16: *mut c_void, _num_tokens: i64, _dim: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_int8_embedding_gather_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_dequant_convrot_i8_to_f32(_q_weight: *const i8, _w_scales: *const f32, _w_scale_is_scalar: i32, _out_f32: *mut f32, _n: i64, _k: i64, _group_size: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_dequant_convrot_i8_to_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_rotate_quant_f32_to_i8(_w_f32: *const f32, _q_out: *mut i8, _w_scales: *mut f32, _n: i64, _k: i64, _group_size: i32, _sr_seed: u64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_rotate_quant_f32_to_i8' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_conv1d_f32(_x: *const f32, _weight: *const f32, _bias: *const f32, _out: *mut f32, _b: i32, _cin: i32, _lin: i32, _cout: i32, _lout: i32, _k: i32, _stride: i32, _pad_left: i32, _dilation: i32, _groups: i32, _pad_mode: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_conv1d_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_conv_transpose1d_f32(_x: *const f32, _weight: *const f32, _bias: *const f32, _out: *mut f32, _b: i32, _cin: i32, _lin: i32, _cout: i32, _lout: i32, _k: i32, _stride: i32, _pad: i32, _groups: i32, _scale_mul: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_conv_transpose1d_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_snake_f32(_x: *const f32, _alpha: *const f32, _beta: *const f32, _out: *mut f32, _b: i32, _c: i32, _l: i32, _is_log: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_snake_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_upsample1d_kaiser2x12_f32(_x: *const f32, _filter12: *const f32, _out: *mut f32, _b: i32, _c: i32, _lin: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_upsample1d_kaiser2x12_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_clamp_scale_f32(_x: *mut f32, _scale: f32, _lo: f32, _hi: f32, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_clamp_scale_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_conv3d_f16(_x: *const c_void, _weight: *const c_void, _bias: *const c_void, _out: *mut c_void, _b: i32, _cin: i32, _tin: i32, _hin: i32, _win: i32, _cout: i32, _tout: i32, _hout: i32, _wout: i32, _kt: i32, _kh: i32, _kw: i32, _st: i32, _sh: i32, _sw: i32, _front_pad_t: i32, _pad_h_top: i32, _pad_w_left: i32, _reflect_spatial: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_conv3d_f16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_rms_rope_2x2_strided_bf16(_src_bf16: *const c_void, _src_b_stride: i64, _src_s_stride: i64, _rms_w_bf16: *const c_void, _freqs_2x2: *const f32, _freqs_b: i32, _rot_pairs: i32, _dst_bf16: *mut c_void, _dst_b_stride: i64, _dst_s_stride: i64, _b_count: i32, _s_count: i32, _heads: i32, _head_dim: i32, _norm_mode: i32, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_rms_rope_2x2_strided_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_layernorm_adaln_bf16(_x_bf16: *const c_void, _norm_w_bf16: *const c_void, _norm_b_bf16: *const c_void, _shift_bf16: *const c_void, _shift_b_stride: i64, _shift_s_stride: i64, _scale_bf16: *const c_void, _scale_b_stride: i64, _scale_s_stride: i64, _base_shift_bf16: *const c_void, _base_scale_bf16: *const c_void, _mod_s: i32, _out_bf16: *mut c_void, _b_count: i32, _s_count: i32, _dim: i32, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_layernorm_adaln_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gated_residual_adaln_bf16(_x_bf16: *mut c_void, _branch_bf16: *const c_void, _branch_b_stride: i64, _branch_s_stride: i64, _gate_bf16: *const c_void, _gate_b_stride: i64, _gate_s_stride: i64, _base_gate_bf16: *const c_void, _mod_s: i32, _b_count: i32, _s_count: i32, _dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_gated_residual_adaln_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_flux_mlp_act_strided_bf16(_src_bf16: *const c_void, _src_row_stride: i64, _dst_bf16: *mut c_void, _dst_row_stride: i64, _rows: i64, _mlp_hidden_dim: i32, _act_type: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_flux_mlp_act_strided_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_copy_2d_strided_bf16(_src_bf16: *const c_void, _src_b_stride: i64, _src_s_stride: i64, _dst_bf16: *mut c_void, _dst_b_stride: i64, _dst_s_stride: i64, _b_count: i32, _s_count: i32, _cols: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_copy_2d_strided_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_nchw_to_nhwc_bf16(_src: *const c_void, _dst_bf16: *mut c_void, _n: i32, _c: i32, _hw: i32, _in_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_nchw_to_nhwc_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_nhwc_bf16_to_nchw(_src_bf16: *const c_void, _dst: *mut c_void, _n: i32, _c: i32, _hw: i32, _out_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_nhwc_bf16_to_nchw' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_groupnorm_silu_nhwc_bf16(_x_bf16: *const c_void, _w_f32: *const f32, _b_f32: *const f32, _out_bf16: *mut c_void, _n: i32, _hw: i32, _c: i32, _num_groups: i32, _eps: f32, _apply_silu: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_groupnorm_silu_nhwc_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_im2col_2d_slice_nhwc_bf16(_x_bf16: *const c_void, _col_bf16: *mut c_void, _row_offset: i64, _row_count: i64, _h_in: i32, _w_in: i32, _c_in: i32, _h_out: i32, _w_out: i32, _kh: i32, _kw: i32, _stride_h: i32, _stride_w: i32, _pad_top: i32, _pad_left: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_im2col_2d_slice_nhwc_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_im2col_2d_nhwc_bf16(_x_bf16: *const c_void, _col_bf16: *mut c_void, _n: i32, _h_in: i32, _w_in: i32, _c_in: i32, _h_out: i32, _w_out: i32, _kh: i32, _kw: i32, _stride_h: i32, _stride_w: i32, _pad_top: i32, _pad_left: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_im2col_2d_nhwc_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_bias_add_residual_bf16(_y_bf16: *mut c_void, _bias_f32: *const f32, _resid_bf16: *const c_void, _rows: i64, _cols: i32, _resid_scale: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_bias_add_residual_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_add_emb_nhwc_bf16(_h_bf16: *mut c_void, _emb_bf16: *const c_void, _n: i32, _n_emb: i32, _hw: i32, _c: i32, _is_scale_shift: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_add_emb_nhwc_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_upsample2x_nearest_nhwc_bf16(_src_bf16: *const c_void, _dst_bf16: *mut c_void, _n: i32, _h_in: i32, _w_in: i32, _c: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_upsample2x_nearest_nhwc_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_avgpool2x_nhwc_bf16(_src_bf16: *const c_void, _dst_bf16: *mut c_void, _n: i32, _h_in: i32, _w_in: i32, _c: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_avgpool2x_nhwc_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_concat_last_dim_bf16(_a_bf16: *const c_void, _c_a: i32, _b_bf16: *const c_void, _c_b: i32, _out_bf16: *mut c_void, _rows: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_concat_last_dim_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_geglu_bf16(_proj_bf16: *const c_void, _out_bf16: *mut c_void, _rows: i64, _dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_geglu_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gelu_exact_bf16(_x_bf16: *const c_void, _out_bf16: *mut c_void, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_gelu_exact_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_scale_bf16(_x_bf16: *mut c_void, _scale: f32, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_scale_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ad_bfsc_to_bsfc_pe_bf16(_src_bf16: *const c_void, _pe_f32: *const f32, _dst_bf16: *mut c_void, _b_cond: i32, _f: i32, _s: i32, _c: i32, _pe_len: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_ad_bfsc_to_bsfc_pe_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ad_bsfc_to_bfsc_bf16(_src_bf16: *const c_void, _dst_bf16: *mut c_void, _b_cond: i32, _f: i32, _s: i32, _c: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_ad_bsfc_to_bfsc_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ad_gather_window_bf16(_src_bfsc_bf16: *const c_void, _sub_idxs_dev: *const i32, _dst_sub_bf16: *mut c_void, _b_cond: i32, _full_f: i32, _sub_f: i32, _s_c: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_ad_gather_window_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ad_scatter_add_window_f32(_sub_bfsc_bf16: *const c_void, _sub_idxs_dev: *const i32, _weights_f32: *const f32, _acc_val_f32: *mut f32, _acc_w_f32: *mut f32, _b_cond: i32, _full_f: i32, _sub_f: i32, _s_c: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_ad_scatter_add_window_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ad_finalize_window_bf16(_acc_val_f32: *const f32, _acc_w_f32: *const f32, _dst_bfsc_bf16: *mut c_void, _b_cond: i32, _full_f: i32, _s_c: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_ad_finalize_window_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_softmax_rows_bf16(_x_bf16: *mut c_void, _rows: i32, _cols: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_softmax_rows_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_patchify_3d_to_bf16(_src: *const c_void, _dst_bf16: *mut c_void, _b_count: i32, _c_in: i32, _f_in: i32, _h_in: i32, _w_in: i32, _pt: i32, _ph: i32, _pw: i32, _in_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_patchify_3d_to_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_unpatchify_3d_from_bf16(_src_bf16: *const c_void, _src_b_stride: i64, _dst: *mut c_void, _b_count: i32, _c_out: i32, _f_out: i32, _h_out: i32, _w_out: i32, _pt: i32, _ph: i32, _pw: i32, _c_innermost: i32, _out_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_unpatchify_3d_from_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_scale_bypass_lora_lanes_bf16(_mid_bf16: *mut c_void, _d_hook_scales: *const f32, _adapter_ids: *const i32, _spatial_mask: *const f32, _b_lanes: i32, _s_tokens: i32, _rank_sum: i32, _num_adapters: i32, _mask_has_lane_dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_scale_bypass_lora_lanes_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_window_gather_nd(_src: *const c_void, _t_idxs: *const i32, _h_idxs: *const i32, _w_idxs: *const i32, _dst: *mut c_void, _outer: i32, _full_t: i32, _mid_c: i32, _full_h: i32, _full_w: i32, _sub_t: i32, _sub_h: i32, _sub_w: i32, _dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_window_gather_nd' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_window_scatter_add_nd_f32(_sub_src: *const c_void, _t_idxs: *const i32, _h_idxs: *const i32, _w_idxs: *const i32, _t_weights: *const f32, _h_weights: *const f32, _w_weights: *const f32, _acc_val_f32: *mut f32, _acc_w_f32: *mut f32, _outer: i32, _full_t: i32, _mid_c: i32, _full_h: i32, _full_w: i32, _sub_t: i32, _sub_t_raw: i32, _t_skip_front: i32, _sub_h: i32, _sub_w: i32, _dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_window_scatter_add_nd_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_window_finalize_nd(_acc_val_f32: *const f32, _acc_w_f32: *const f32, _dst: *mut c_void, _outer: i32, _full_t: i32, _mid_c: i32, _full_h: i32, _full_w: i32, _dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_window_finalize_nd' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_mgpu_allreduce_1cta_bf16(_local_src: *const c_void, _residual_bf16: *const c_void, _out_bf16: *mut c_void, _ring_bases_host: *const *mut c_void, _local_seq_dev: *mut u64, _ready_flags_dev: *mut u64, _ack_flags_dev: *mut u64, _rank: i32, _world_size: i32, _slot_stride_elems: i32, _count: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_mgpu_allreduce_1cta_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_mgpu_system_barrier(_local_seq_dev: *mut u64, _ready_flags_dev: *mut u64, _rank: i32, _world_size: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_mgpu_system_barrier' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_mgpu_reduce_peers_bf16(_peer_srcs_host: *const *mut c_void, _residual_bf16: *const c_void, _out_bf16: *mut c_void, _world_size: i32, _count: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_mgpu_reduce_peers_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_mgpu_bcast_sampled_token(_cur_tok_dev: *mut i32, _gen_ids_dev: *mut i32, _step_idx_dev: *mut i32, _cache_pos_dev: *mut i32, _tok_ring_dev: *mut i32, _local_tok_seq_dev: *mut u64, _tok_ready_flag_dev: *mut u64, _rank: i32, _max_steps: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_mgpu_bcast_sampled_token' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ulysses_scatter_seq_to_heads_p2p_bf16(_src_bf16: *const c_void, _src_b_stride: i64, _src_s_stride: i64, _peer_recv_bufs_host: *const *mut c_void, _rank: i32, _world_size: i32, _b_count: i32, _s_local: i32, _h_local: i32, _head_dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_ulysses_scatter_seq_to_heads_p2p_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ulysses_scatter_heads_to_seq_p2p_bf16(_local_attn_bf16: *const c_void, _peer_out_bufs_host: *const *mut c_void, _dst_b_stride: i64, _dst_s_stride: i64, _rank: i32, _world_size: i32, _b_count: i32, _s_local: i32, _h_local: i32, _head_dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_ulysses_scatter_heads_to_seq_p2p_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_llm_embed_gather_fp8_bf16(_w_fp8: *const u8, _w_scales: *const f32, _w_scale_is_scalar: i32, _token_ids_dev: *const i32, _out_bf16: *mut c_void, _num_tokens: i32, _vocab_size: i32, _dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_llm_embed_gather_fp8_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_fp8_dequant_tile(_w_fp8: *const u8, _w_scales: *const f32, _w_scale_is_scalar: i32, _out_tile: *mut c_void, _dtype_code: i32, _row_offset: i64, _row_count: i64, _k: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_fp8_dequant_tile' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_nvfp4_quant_act(_x: *const c_void, _dtype_code: i32, _act_mode: i32, _rms_w: *const c_void, _rms_eps: f32, _pre_quant_scale: *const c_void, _smooth_scale: *const c_void, _x_act_out: *mut c_void, _q_fp4_out: *mut u8, _sfa_ue4m3_out: *mut u8, _act_scale2_out: *mut f32, _m_real: i64, _m_pad: i64, _k: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_nvfp4_quant_act' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_nvfp4_gemm(_a_fp4: *const u8, _b_fp4: *const u8, _sfa_ue4m3: *const u8, _sfb_ue4m3: *const u8, _act_scale2: *const f32, _w_scale2: *const f32, _bias_f32: *const f32, _residual: *const c_void, _gate_or_scale: *const f32, _seg_ids: *const i32, _out: *mut c_void, _dtype_code: i32, _m_real: i64, _m_pad: i64, _n: i64, _k: i64, _epilogue_mode: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_nvfp4_dequant_tile(_w_fp4: *const u8, _sfb_ue4m3: *const u8, _w_scale2: *const f32, _out_tile: *mut c_void, _dtype_code: i32, _row_offset: i64, _row_count: i64, _k: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_nvfp4_dequant_tile' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_apply_prequant_or_smooth(_x_in: *const c_void, _pre_quant_scale: *const c_void, _smooth_scale: *const c_void, _x_out: *mut c_void, _dtype_code: i32, _rows: i64, _k: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_apply_prequant_or_smooth' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_nvfp4_gemv_fused_bf16(_x_bf16: *const c_void, _rms_w_bf16: *const c_void, _rms_eps: f32, _pre_quant_scale_bf16: *const c_void, _smooth_scale_bf16: *const c_void, _x_act_out_bf16: *mut c_void, _w_fp4: *const u8, _sfb_ue4m3: *const u8, _w_scale2: *const f32, _bias_bf16: *const c_void, _residual_bf16: *const c_void, _out_bf16: *mut c_void, _n: i32, _k: i32, _act_mode: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_nvfp4_gemv_fused_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_fp8_quant_act(_x: *const c_void, _dtype_code: i32, _act_mode: i32, _rms_w: *const c_void, _rms_eps: f32, _d_static_input_scale: *const f32, _act_cache_scratch: *mut c_void, _q_fp8_out: *mut u8, _d_scale_out: *mut f32, _m: i64, _k: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_fp8_quant_act' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_fp8_gemv_fused_bf16(_x_bf16: *const c_void, _rms_w_bf16: *const c_void, _rms_eps: f32, _w_fp8: *const u8, _w_scales: *const f32, _w_scale_is_scalar: i32, _bias_bf16: *const c_void, _residual_bf16: *const c_void, _out_bf16: *mut c_void, _n: i32, _k: i32, _act_mode: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_fp8_gemv_fused_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_w4a8_gemv_i8act_bf16(_q_act_i8: *const i8, _d_row_scale: *const f32, _w_q4: *const u8, _s_rel_e4m3: *const u8, _s_channel: *const f32, _codebook16: *const f32, _bias_bf16: *const c_void, _residual_bf16: *const c_void, _out_bf16: *mut c_void, _n: i32, _k: i32, _group_size: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_w4a8_gemv_i8act_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_w4a8_unpack_i8_tile(_w_q4: *const u8, _s_rel_e4m3: *const u8, _codebook16: *const f32, _out_i8_tile: *mut i8, _row_offset: i64, _row_count: i64, _k: i64, _group_size: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_w4a8_unpack_i8_tile' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_w4a8_mma_gemm(_a_i8: *const i8, _row_scales: *const f32, _b_q4: *const u8, _s_rel_e4m3: *const u8, _s_channel: *const f32, _codebook16: *const f32, _bias_f32: *const f32, _residual: *const c_void, _gate_or_scale: *const f32, _seg_ids: *const i32, _out: *mut c_void, _dtype_code: i32, _m: i64, _n: i64, _k: i64, _group_size: i32, _epilogue_mode: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_svd_residual_m1_bf16(_x_act_bf16: *const c_void, _down_bf16: *const c_void, _up_bf16: *const c_void, _mid_f32_scratch: *mut f32, _y_inout_bf16: *mut c_void, _n: i32, _k: i32, _r: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_svd_residual_m1_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_fp8_pvskip_attn_bf16(_q: *const c_void, _q_stride_b: i64, _q_stride_s: i64, _q_stride_h: i64, _k: *const c_void, _k_stride_b: i64, _k_stride_s: i64, _k_stride_h: i64, _v: *const c_void, _v_stride_b: i64, _v_stride_s: i64, _v_stride_h: i64, _out: *mut c_void, _o_stride_b: i64, _o_stride_s: i64, _o_stride_h: i64, _k_fp8_scratch: *mut c_void, _k_fp8_scratch_bytes: usize, _b: i32, _sq: i32, _skv: i32, _hq: i32, _hkv: i32, _head_dim: i32, _is_causal: i32, _pv_skip_eps: f32, _skipped_tiles_out: *mut u64, _total_tiles_out: *mut u64, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_nvfp4_w4a16_mma_gemm(_a: *const c_void, _b_fp4: *const u8, _sfb: *const u8, _w_scale2: *const f32, _bias_f32: *const f32, _out: *mut c_void, _dtype_code: i32, _m: i64, _n: i64, _k: i64, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_quantize_f32_to_nvfp4_hi_first(_w_f32: *const f32, _per_tensor_scale: f32, _q_hi_first_out: *mut u8, _scale_unsw_out: *mut u8, _n: i64, _k: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_quantize_f32_to_nvfp4_hi_first' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_quantize_f32_to_w4a8_convrot256(_w_f32: *const f32, _codebook16: *const f32, _q_w4_out: *mut u8, _s_rel_e4m3_out: *mut u8, _s_channel_out: *mut f32, _w_rot_scratch: *mut f32, _n: i64, _k: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_quantize_f32_to_w4a8_convrot256' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_pdd_head_combine_f32(_raw_pdd: *const f32, _out_f32: *mut f32, _rows: i64, _pdd_steps: i32, _patch_dim: i32, _host_weights8: *const f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_pdd_head_combine_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_patchify_3d_ex_to_bf16(_src: *const c_void, _dst_bf16: *mut c_void, _b_count: i32, _c_in: i32, _f_in: i32, _h_in: i32, _w_in: i32, _pt: i32, _ph: i32, _pw: i32, _c_innermost: i32, _in_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_patchify_3d_ex_to_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_negate_inplace_any(_dst: *mut c_void, _n: i64, _dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_negate_inplace_any' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_scaled_add_bf16(_dst: *mut c_void, _src: *const c_void, _scale: f32, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_scaled_add_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_rms_modulate_bf16(_x_bf16: *const c_void, _rms_w_bf16: *const c_void, _scale_bf16: *const c_void, _scale_b_stride: i64, _out_bf16: *mut c_void, _b_count: i32, _s_count: i32, _dim: i32, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_rms_modulate_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_rms_tanh_gated_residual_bf16(_x_bf16: *mut c_void, _branch_bf16: *const c_void, _rms_w_bf16: *const c_void, _gate_bf16: *const c_void, _gate_b_stride: i64, _b_count: i32, _s_count: i32, _dim: i32, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_rms_tanh_gated_residual_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_wan_rms_norm_nthwc_bf16(_x_bf16: *const c_void, _gamma_f32: *const f32, _out_bf16: *mut c_void, _rows: i64, _c: i32, _apply_silu: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_wan_rms_norm_nthwc_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_wan_causal_im2col_3d_slice_bf16(_x_bf16: *const c_void, _t_x: i32, _cache_bf16: *const c_void, _t_cache: i32, _col_bf16: *mut c_void, _row_offset: i64, _row_count: i64, _t_pad_zeros: i32, _h_in: i32, _w_in: i32, _c_in: i32, _t_out: i32, _h_out: i32, _w_out: i32, _kt: i32, _kh: i32, _kw: i32, _st: i32, _sh: i32, _sw: i32, _pad_h_top: i32, _pad_w_left: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_wan_causal_im2col_3d_slice_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_wan_time_upsample2x_interleave_bf16(_src_bf16: *const c_void, _dst_bf16: *mut c_void, _b_count: i32, _t_in: i32, _hw: i32, _c: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_wan_time_upsample2x_interleave_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_wan_avg_down_3d_bf16(_src_bf16: *const c_void, _dst_bf16: *mut c_void, _b_count: i32, _t_in: i32, _h_in: i32, _w_in: i32, _c_in: i32, _c_out: i32, _factor_t: i32, _factor_s: i32, _add_to_dst: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_wan_avg_down_3d_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_wan_dup_up_3d_bf16(_src_bf16: *const c_void, _dst_bf16: *mut c_void, _b_count: i32, _t_in: i32, _h_in: i32, _w_in: i32, _c_in: i32, _c_out: i32, _factor_t: i32, _factor_s: i32, _first_chunk: i32, _add_to_dst: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_wan_dup_up_3d_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_wan_ncthw_to_nthwc_patchify_bf16(_src: *const c_void, _dst_bf16: *mut c_void, _b_count: i32, _c_in: i32, _t_len: i32, _h_in: i32, _w_in: i32, _patch_size: i32, _in_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_wan_ncthw_to_nthwc_patchify_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_wan_nthwc_unpatchify_to_ncthw(_src_bf16: *const c_void, _dst: *mut c_void, _b_count: i32, _c_out: i32, _t_len: i32, _h_p: i32, _w_p: i32, _patch_size: i32, _out_dtype_code: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_wan_nthwc_unpatchify_to_ncthw' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_quick_gelu_bf16(_x_bf16: *const c_void, _out_bf16: *mut c_void, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_quick_gelu_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_geglu_split_bf16(_wi0_wi1_bf16: *const c_void, _out_bf16: *mut c_void, _rows: i64, _ff_dim: i32, _act_mode: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_geglu_split_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_masked_biased_sdpa_bf16(_q_bf16: *const c_void, _q_s_stride: i64, _k_bf16: *const c_void, _k_s_stride: i64, _v_bf16: *const c_void, _v_s_stride: i64, _bias_f32: *const f32, _bias_heads: i32, _valid_lens_dev: *const i32, _out_bf16: *mut c_void, _b_count: i32, _s_len: i32, _heads: i32, _head_dim: i32, _sm_scale: f32, _is_causal: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_masked_biased_sdpa_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_t5_rel_pos_bias_f32(_rel_table_f32: *const f32, _out_bias_f32: *mut f32, _s_len: i32, _heads: i32, _num_buckets: i32, _max_distance: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_t5_rel_pos_bias_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_zero_masked_tail_bf16(_x_bf16: *mut c_void, _valid_lens_dev: *const i32, _b_count: i32, _s_len: i32, _dim: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_zero_masked_tail_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_implicit_gemm_conv3d_causal_bf16(_x_bf16: *const c_void, _b_count: i32, _t_x: i32, _cache_bf16: *const c_void, _t_cache: i32, _t_pad_zeros: i32, _w_bf16: *const c_void, _bias_f32: *const f32, _resid_bf16: *const c_void, _resid_scale: f32, _out_bf16: *mut c_void, _h_in: i32, _w_in: i32, _c_in: i32, _c_out: i32, _t_out: i32, _h_out: i32, _w_out: i32, _kt: i32, _kh: i32, _kw: i32, _st: i32, _sh: i32, _sw: i32, _pad_h_top: i32, _pad_w_left: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_implicit_gemm_conv2d_nhwc_bf16(_x_bf16: *const c_void, _w_bf16: *const c_void, _bias_f32: *const f32, _resid_bf16: *const c_void, _resid_scale: f32, _out_bf16: *mut c_void, _n: i32, _h_in: i32, _w_in: i32, _c_in: i32, _c_out: i32, _h_out: i32, _w_out: i32, _kh: i32, _kw: i32, _stride_h: i32, _stride_w: i32, _pad_top: i32, _pad_left: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_groupnorm_silu_inplace_nhwc_bf16(
        _x_bf16: *mut c_void,
        _w_f32: *const f32,
        _b_f32: *const f32,
        _n: i32,
        _hw: i32,
        _c: i32,
        _num_groups: i32,
        _eps: f32,
        _apply_silu: i32,
        _stream: *mut c_void,
    ) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_implicit_gemm_conv2d_takes_nhwc_bf16(
        _n: i32,
        _h_out: i32,
        _w_out: i32,
        _c_in: i32,
        _c_out: i32,
        _kh: i32,
        _kw: i32,
    ) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_implicit_gemm_conv2d_up2x_nhwc_bf16(
        _x_bf16: *const c_void,
        _w_bf16: *const c_void,
        _bias_f32: *const f32,
        _resid_bf16: *const c_void,
        _resid_scale: f32,
        _out_bf16: *mut c_void,
        _n: i32,
        _c_in: i32,
        _c_out: i32,
        _h_out: i32,
        _w_out: i32,
        _kh: i32,
        _kw: i32,
        _pad_top: i32,
        _pad_left: i32,
        _stream: *mut c_void,
    ) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_groupnorm_rows_sums_nhwc_bf16(
        _rows_bf16: *const c_void,
        _sums_f64: *mut c_void,
        _sp_begin: i32,
        _sp_count: i32,
        _hw: i32,
        _c: i32,
        _num_groups: i32,
        _stream: *mut c_void,
    ) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_groupnorm_silu_rows_nhwc_bf16(
        _rows_bf16: *mut c_void,
        _sums_f64: *const c_void,
        _w_f32: *const f32,
        _b_f32: *const f32,
        _sp_count: i32,
        _hw: i32,
        _c: i32,
        _num_groups: i32,
        _eps: f32,
        _apply_silu: i32,
        _stream: *mut c_void,
    ) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_implicit_gemm_conv2d_rows_nhwc_bf16(
        _x_rows_bf16: *const c_void,
        _w_bf16: *const c_void,
        _bias_f32: *const f32,
        _resid_rows_bf16: *const c_void,
        _resid_scale: f32,
        _out_rows_bf16: *mut c_void,
        _n: i32,
        _c_in: i32,
        _c_out: i32,
        _h_out: i32,
        _w_out: i32,
        _kh: i32,
        _kw: i32,
        _pad_top: i32,
        _pad_left: i32,
        _up2x: i32,
        _image: i32,
        _row_begin: i32,
        _row_count: i32,
        _x_row_begin: i32,
        _stream: *mut c_void,
    ) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_fused_qk_rms_rope_2x2_inplace_bf16(_qkv_bf16: *mut c_void, _qkv_b_stride: i64, _qkv_s_stride: i64, _k_elem_offset: i32, _k_compact_out_bf16: *mut c_void, _q_rms_w_bf16: *const c_void, _k_rms_w_bf16: *const c_void, _freqs_2x2: *const f32, _freqs_b: i32, _rot_pairs: i32, _b_count: i32, _s_count: i32, _n_q_heads: i32, _n_kv_heads: i32, _head_dim: i32, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_fused_qk_rms_rope_2x2_inplace_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_rms_tanh_resid_rms_modulate_bf16(_x_bf16: *mut c_void, _branch_bf16: *const c_void, _res_rms_w_bf16: *const c_void, _gate_bf16: *const c_void, _gate_b_stride: i64, _mod_rms_w_bf16: *const c_void, _scale_bf16: *const c_void, _scale_b_stride: i64, _mod_out_bf16: *mut c_void, _b_count: i32, _s_count: i32, _dim: i32, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_rms_tanh_resid_rms_modulate_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(_txt_qkv_bf16: *const c_void, _txt_b_stride: i64, _txt_s_stride: i64, _txt_q_w_bf16: *const c_void, _txt_k_w_bf16: *const c_void, _pe_txt: *const f32, _img_qkv_bf16: *const c_void, _img_b_stride: i64, _img_s_stride: i64, _img_q_w_bf16: *const c_void, _img_k_w_bf16: *const c_void, _pe_img: *const f32, _freqs_b: i32, _rot_pairs: i32, _joint_q_bf16: *mut c_void, _joint_k_bf16: *mut c_void, _joint_v_bf16: *mut c_void, _joint_b_stride: i64, _b_count: i32, _s_txt: i32, _s_img: i32, _num_heads: i32, _head_dim: i32, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ad_ln_bfsc_to_bsfc_pe_bf16(_src_bfsc_bf16: *const c_void, _ln_w_bf16: *const c_void, _ln_b_bf16: *const c_void, _pe_f32: *const f32, _dst_bsfc_bf16: *mut c_void, _b_cond: i32, _f: i32, _s: i32, _c: i32, _pe_len: i32, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_ad_ln_bfsc_to_bsfc_pe_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ad_bsfc_to_bfsc_add_bf16(_src_bsfc_bf16: *const c_void, _dst_bfsc_bf16: *mut c_void, _b_cond: i32, _f: i32, _s: i32, _c: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_ad_bsfc_to_bfsc_add_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_mxfp8_dequant_tile(_w_e4m3: *const u8, _scale_e8m0: *const u8, _out_tile: *mut c_void, _dtype_code: i32, _row_offset: i64, _row_count: i64, _k: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_mxfp8_dequant_tile' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_mxfp8_quantize_act_swizzled(_x_in: *const c_void, _dtype_code: i32, _act_mode: i32, _q_fp8_out: *mut u8, _scale_swiz_out: *mut u8, _m_rows: i64, _k_cols: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_mxfp8_quantize_act_swizzled' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_mxfp8_gemv_fused_bf16(_x_bf16: *const c_void, _rms_w_bf16: *const c_void, _rms_eps: f32, _w_e4m3: *const u8, _scale_e8m0: *const u8, _bias_bf16: *const c_void, _residual_bf16: *const c_void, _out_bf16: *mut c_void, _n: i32, _k: i32, _act_mode: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_mxfp8_gemv_fused_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gguf_dequant_tile(_raw_blocks: *const u8, _ggml_type: u32, _out_tile: *mut c_void, _dtype_code: i32, _row_offset: i64, _row_count: i64, _k: i64, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gguf_gemv_fused_bf16(_x_bf16: *const c_void, _rms_w_bf16: *const c_void, _rms_eps: f32, _raw_blocks: *const u8, _ggml_type: u32, _bias_bf16: *const c_void, _residual_bf16: *const c_void, _out_bf16: *mut c_void, _n: i32, _k: i32, _act_mode: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_relu_bf16(_x_bf16: *const c_void, _out_bf16: *mut c_void, _n: i64, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_relu_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gguf_gemv_fused_f32(_x: *const c_void, _x_is_f16: i32, _rms_w_bf16: *const c_void, _rms_eps: f32, _raw_blocks: *const u8, _ggml_type: u32, _bias_bf16: *const c_void, _residual_f32: *const f32, _out_f32: *mut f32, _n: i32, _k: i32, _act_mode: i32, _stream: *mut c_void) -> bool {
        panic!(
            "Kernel 'dk_gguf_gemv_fused_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gguf_gemm_f32(_x: *const f32, _raw_blocks: *const u8, _ggml_type: u32, _bias_f32: *const f32, _out_f32: *mut f32, _out_stride: i64, _m: i64, _n: i64, _k: i64, _beta: f32, _stream: *mut c_void) -> bool {
        panic!(
            "Kernel 'dk_gguf_gemm_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_accum_modulated_control_bf16(_src_bf16: *const c_void, _src_b_stride: i64, _dst_bf16: *mut c_void, _dst_b_stride: i64, _dst_tok_offset: i64, _d_lane_frame_scales: *const f32, _d_block_weights: *const f32, _block_idx: i32, _scalar_block_weight: f32, _d_mask_f32: *const f32, _b_lanes: i32, _src_b: i32, _f: i32, _h_dst: i32, _w_dst: i32, _c: i32, _mask_f: i32, _h_mask: i32, _w_mask: i32, _accumulate: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_accum_modulated_control_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_adain_spatial_blend_bf16(_x_bf16: *mut c_void, _x_b_stride: i64, _ref_bf16: *const c_void, _ref_b_stride: i64, _d_lane_scales: *const f32, _d_block_weights: *const f32, _block_idx: i32, _scalar_block_weight: f32, _d_mask_f32: *const f32, _b_lanes: i32, _ref_b: i32, _h_dst: i32, _w_dst: i32, _s_ref: i32, _c: i32, _h_mask: i32, _w_mask: i32, _eps: f32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_adain_spatial_blend_bf16' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_patchify_2d_nchw_f32(_src_nchw: *const f32, _dst_patches: *mut f32, _b_count: i32, _c_in: i32, _h_in: i32, _w_in: i32, _patch_size: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_patchify_2d_nchw_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_vision_act_f32(_x: *const f32, _out: *mut f32, _n: i64, _act_mode: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_vision_act_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_strided_sdpa_f32(_q: *const f32, _q_s_stride: i64, _k: *const f32, _k_s_stride: i64, _v: *const f32, _v_s_stride: i64, _out: *mut f32, _b_count: i32, _s_len: i32, _heads: i32, _head_dim: i32, _sm_scale: f32, _is_causal: i32, _stream: *mut c_void) {
        panic!(
            "Kernel 'dk_strided_sdpa_f32' is not implemented on active backend '{}'",
            dinkster_hal::active_thread_backend_kind().as_str()
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_set_attention_workspace(_ptr: *mut c_void, _cap_bytes: usize) {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_get_attention_workspace(out_ptr: *mut *mut c_void, out_cap_bytes: *mut usize) {
        if !out_ptr.is_null() { *out_ptr = std::ptr::null_mut(); }
        if !out_cap_bytes.is_null() { *out_cap_bytes = 0; }
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_prewarm_cudnn_sdpa() {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_has_cudnn_sdpa() -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_cudnn_version() -> usize { 0 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_cudnn_sdpa_fwd(_q: *const c_void, _q_stride_b: i64, _q_stride_s: i64, _q_stride_h: i64, _k: *const c_void, _k_stride_b: i64, _k_stride_s: i64, _k_stride_h: i64, _v: *const c_void, _v_stride_b: i64, _v_stride_s: i64, _v_stride_h: i64, _out: *mut c_void, _o_stride_b: i64, _o_stride_s: i64, _o_stride_h: i64, _explicit_ws: *mut c_void, _explicit_ws_bytes: usize, _b: i32, _sq: i32, _skv: i32, _hq: i32, _hkv: i32, _head_dim: i32, _is_bf16: i32, _is_causal: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_prewarm_fa_tma_ws() {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_fa_tma_ws_fwd(_q: *const c_void, _q_stride_b: i64, _q_stride_s: i64, _q_stride_h: i64, _k: *const c_void, _k_stride_b: i64, _k_stride_s: i64, _k_stride_h: i64, _v: *const c_void, _v_stride_b: i64, _v_stride_s: i64, _v_stride_h: i64, _out: *mut c_void, _o_stride_b: i64, _o_stride_s: i64, _o_stride_h: i64, _b: i32, _sq: i32, _skv: i32, _hq: i32, _hkv: i32, _head_dim: i32, _is_bf16: i32, _is_causal: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_prewarm_sage3_nvfp4() {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_has_sage3_nvfp4() -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_sage3_nvfp4_scratch_bytes(_b: i32, _sq: i32, _skv: i32, _hq: i32, _hkv: i32, _head_dim: i32, _per_block_mean: i32) -> usize { 0 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_sage3_nvfp4_attn_fwd(_q: *const c_void, _q_stride_b: i64, _q_stride_s: i64, _q_stride_h: i64, _k: *const c_void, _k_stride_b: i64, _k_stride_s: i64, _k_stride_h: i64, _v: *const c_void, _v_stride_b: i64, _v_stride_s: i64, _v_stride_h: i64, _out: *mut c_void, _o_stride_b: i64, _o_stride_s: i64, _o_stride_h: i64, _scratch: *mut c_void, _scratch_bytes: usize, _b: i32, _sq: i32, _skv: i32, _hq: i32, _hkv: i32, _head_dim: i32, _is_bf16: i32, _is_causal: i32, _per_block_mean: i32, _stream: *mut c_void) -> bool { false }
    pub unsafe fn dk_cutlass_fallback_workspace_bytes() -> u64 { 0 }
    pub unsafe fn dk_cutlass_workspace_probe_begin() {}
    pub unsafe fn dk_cutlass_workspace_probe_end() -> usize { 0 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_dequant_convrot_i8_to_bf16(_qw: *const i8, _ws: *const f32, _sc: i32, _out: *mut c_void, _n: i64, _k: i64, _gs: i32, _st: *mut c_void) {
        panic!("dk_dequant_convrot_i8_to_bf16 is not implemented on active backend");
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_rotate_quant_bf16_to_i8(_w: *const c_void, _qo: *mut i8, _ws: *mut f32, _n: i64, _k: i64, _gs: i32, _seed: u64, _st: *mut c_void) {
        panic!("dk_rotate_quant_bf16_to_i8 is not implemented on active backend");
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_vit_vae_post_quant_f16(_l: *const f32, _pq: *const f32, _z: *mut c_void, _tl: i32, _zt: i32, _hw: i32, _st: *mut c_void) {
        panic!("dk_vit_vae_post_quant_f16 is not implemented on active backend");
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_vit_vae_gather_tiles_f16(_z: *const c_void, _tc: *const i32, _ci: *mut c_void, _tt: i32, _ts: i32, _ct: i32, _th: i32, _tw: i32, _hl: i32, _wl: i32, _st: *mut c_void) {
        panic!("dk_vit_vae_gather_tiles_f16 is not implemented on active backend");
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_vit_vae_pack_embed_tokens_f16(_ep: *const c_void, _rt: *const c_void, _dst: *mut c_void, _bt: i32, _ppt: i32, _nr: i32, _sk: i32, _d: i32, _st: *mut c_void) {
        panic!("dk_vit_vae_pack_embed_tokens_f16 is not implemented on active backend");
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_vit_vae_unpatch_blend_tile_f16(_pt: *const c_void, _ptr: i32, _pod: i32, _zhl: i32, _zwl: i32, _ti: i32, _tj: i32, _ny: i32, _nx: i32, _x0: i32, _oy: i32, _ox: i32, _oh: i32, _ow: i32, _poh: i32, _noh: i32, _pow: i32, _now: i32, _mth: i32, _myo: i32, _mxo: i32, _sp: *const f32, _sc: *mut f32, _lp: *const f32, _lc: *mut f32, _pto: *const f32, _cfo: *mut f32, _nto: *mut f32, _tasks: *const c_void, _naf: i32, _st: *mut c_void) {
        panic!("dk_vit_vae_unpatch_blend_tile_f16 is not implemented on active backend");
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_fa2_fwd_lse(_q: *const c_void, _qsb: i64, _qss: i64, _qsh: i64, _k: *const c_void, _ksb: i64, _kss: i64, _ksh: i64, _v: *const c_void, _vsb: i64, _vss: i64, _vsh: i64, _o: *mut c_void, _osb: i64, _oss: i64, _osh: i64, _lse: *mut f32, _b: i32, _sq: i32, _skv: i32, _hq: i32, _hkv: i32, _hd: i32, _bf16: i32, _c: i32, _st: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_lse_ring_update_bf16(_ao: *mut f32, _al: *mut f32, _so: *const c_void, _sb: i64, _ss: i64, _sl: *const f32, _fo: *mut c_void, _ob: i64, _os: i64, _bc: i32, _sq: i32, _hq: i32, _hd: i32, _rs: i32, _st: *mut c_void) {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_p2p_pack_bf16_to_fp8(_s: *const c_void, _sb: i64, _ss: i64, _d: *mut c_void, _bc: i32, _sl: i32, _hc: i32, _hd: i32, _st: *mut c_void) {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_p2p_unpack_fp8_to_bf16(_s: *const c_void, _d: *mut c_void, _db: i64, _ds: i64, _bc: i32, _sl: i32, _hc: i32, _hd: i32, _st: *mut c_void) {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ulysses_scatter_seq_to_heads_p2p_fp8(_s: *const c_void, _sb: i64, _ss: i64, _pr: *const *mut c_void, _r: i32, _ws: i32, _bc: i32, _sl: i32, _hl: i32, _hd: i32, _st: *mut c_void) {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_ulysses_scatter_heads_to_seq_p2p_fp8(_l: *const c_void, _po: *const *mut c_void, _r: i32, _ws: i32, _bc: i32, _sl: i32, _hl: i32, _hd: i32, _st: *mut c_void) {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_mgpu_allreduce_1cta_f32_to_bf16(_ls: *const f32, _rb: *const c_void, _ob: *mut c_void, _rbh: *const *mut c_void, _lsd: *mut u64, _rfd: *mut u64, _afd: *mut u64, _r: i32, _ws: i32, _ss: i32, _c: i32, _st: *mut c_void) {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_mgpu_reduce_peers_f32_to_bf16(_ps: *const *mut c_void, _rb: *const c_void, _ob: *mut c_void, _ws: i32, _c: i64, _st: *mut c_void) {}
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_llm_embed_gather_gguf_bf16(_raw_blocks: *const u8, _ggml_type: u32, _token_ids_dev: *const i32, _out_bf16: *mut c_void, _num_tokens: i32, _vocab_size: i32, _dim: i32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_llm_embed_gather_gguf_f32(_raw_blocks: *const u8, _ggml_type: u32, _token_ids_dev: *const i32, _out_f32: *mut f32, _num_tokens: i32, _vocab_size: i32, _dim: i32, _stream: *mut c_void) -> bool { false }
}

pub static CPU_STUB_KERNEL_VTABLE: KernelVtable = KernelVtable {
    kind: BackendKind::Cpu,
    tela_w4a8: None,
    sample_sorted: None,
    grouped_int8_mma: None,
    supports_ck_int8_sdpa: false,
    supports_sol_spark_sparse: false,
    has_cutlass_int8: cpu_stubs::has_cutlass_int8,
    ck_int8_sdpa_strided: cpu_stubs::ck_int8_sdpa_strided,
    sol_attn_workspace_bytes: cpu_stubs::sol_attn_workspace_bytes,
    cutlass_int8_selected_config: cpu_stubs::cutlass_int8_selected_config,
    dk_set_cutlass_workspace: cpu_stubs::dk_set_cutlass_workspace,
    launch_cutlass_int8_dequant: cpu_stubs::launch_cutlass_int8_dequant,
    launch_cutlass_int8_dequant_residual: cpu_stubs::launch_cutlass_int8_dequant_residual,
    launch_quantize_int8_rowwise_convrot64_kernel: cpu_stubs::launch_quantize_int8_rowwise_convrot64_kernel,
    launch_quant_qk_per_thread_int8: cpu_stubs::launch_quant_qk_per_thread_int8,
    launch_quant_v_int8_kernel: cpu_stubs::launch_quant_v_int8_kernel,
    launch_sage_attn_kernel: cpu_stubs::launch_sage_attn_kernel,
    sol_attn_plan: cpu_stubs::sol_attn_plan,
    sol_producer_begin: cpu_stubs::sol_producer_begin,
    sol_producer_chunk: cpu_stubs::sol_producer_chunk,
    launch_sol_attn_core: cpu_stubs::launch_sol_attn_core,
    launch_sol_attn: cpu_stubs::launch_sol_attn,
    launch_sol_attn_strided: cpu_stubs::launch_sol_attn_strided,
    spark_attn_workspace_bytes: cpu_stubs::spark_attn_workspace_bytes,
    launch_spark_attn_strided: cpu_stubs::launch_spark_attn_strided,
    dk_prewarm_ck_int8: cpu_stubs::dk_prewarm_ck_int8,
    dk_cast_f32_to_bf16: cpu_stubs::dk_cast_f32_to_bf16,
    dk_cast_bf16_to_f32: cpu_stubs::dk_cast_bf16_to_f32,
    dk_cast_f32_to_f16: cpu_stubs::dk_cast_f32_to_f16,
    dk_cast_f16_to_f32: cpu_stubs::dk_cast_f16_to_f32,
    dk_cast_f16_to_bf16: cpu_stubs::dk_cast_f16_to_bf16,
    dk_transpose_to_f32: cpu_stubs::dk_transpose_to_f32,
    dk_transpose_to_bf16: cpu_stubs::dk_transpose_to_bf16,
    dk_transpose_from_bf16: cpu_stubs::dk_transpose_from_bf16,
    dk_strided_rms_split_rope_bf16: cpu_stubs::dk_strided_rms_split_rope_bf16,
    dk_uniform_gated_residual_bf16: cpu_stubs::dk_uniform_gated_residual_bf16,
    dk_ltx_audio_patchify_to_bf16: cpu_stubs::dk_ltx_audio_patchify_to_bf16,
    dk_ltx_audio_unpatchify_from_bf16: cpu_stubs::dk_ltx_audio_unpatchify_from_bf16,
    dk_h3_patchify_video_to_f32: cpu_stubs::dk_h3_patchify_video_to_f32,
    dk_h3_unpatchify_neg_video_from_f32: cpu_stubs::dk_h3_unpatchify_neg_video_from_f32,
    dk_h3_pack_audio_to_f32: cpu_stubs::dk_h3_pack_audio_to_f32,
    dk_h3_unpack_neg_audio_from_f32: cpu_stubs::dk_h3_unpack_neg_audio_from_f32,
    dk_silu_f32: cpu_stubs::dk_silu_f32,
    dk_silu_bf16: cpu_stubs::dk_silu_bf16,
    dk_gelu_tanh_bf16: cpu_stubs::dk_gelu_tanh_bf16,
    dk_gelu_tanh_f16: cpu_stubs::dk_gelu_tanh_f16,
    dk_scale_shift_segmented_bf16: cpu_stubs::dk_scale_shift_segmented_bf16,
    dk_apply_head_sigmoid_gate_bf16: cpu_stubs::dk_apply_head_sigmoid_gate_bf16,
    dk_rope_per_head_bf16: cpu_stubs::dk_rope_per_head_bf16,
    dk_swiglu_bf16: cpu_stubs::dk_swiglu_bf16,
    dk_swiglu_f16: cpu_stubs::dk_swiglu_f16,
    dk_add_inplace_bf16: cpu_stubs::dk_add_inplace_bf16,
    dk_add_inplace_f16: cpu_stubs::dk_add_inplace_f16,
    dk_add_inplace_f32: cpu_stubs::dk_add_inplace_f32,
    dk_gated_residual_segmented_bf16: cpu_stubs::dk_gated_residual_segmented_bf16,
    dk_scaled_residual_f16: cpu_stubs::dk_scaled_residual_f16,
    dk_rms_norm_bf16: cpu_stubs::dk_rms_norm_bf16,
    dk_rms_norm_f16: cpu_stubs::dk_rms_norm_f16,
    dk_layer_norm_bf16: cpu_stubs::dk_layer_norm_bf16,
    dk_layer_norm_f16: cpu_stubs::dk_layer_norm_f16,
    dk_layer_norm_f32: cpu_stubs::dk_layer_norm_f32,
    dk_rms_adaln_segmented_bf16: cpu_stubs::dk_rms_adaln_segmented_bf16,
    dk_qk_rms_rope_split_half_bf16: cpu_stubs::dk_qk_rms_rope_split_half_bf16,
    dk_qk_rms_rope_split_half_f16: cpu_stubs::dk_qk_rms_rope_split_half_f16,
    dk_qk_rms_rope_split_half_f32: cpu_stubs::dk_qk_rms_rope_split_half_f32,
    dk_qk_rms_rope_split_half_f32_w16: cpu_stubs::dk_qk_rms_rope_split_half_f32_w16,
    dk_act_f32_split: cpu_stubs::dk_act_f32_split,
    dk_act_f32_to_scaled_f16: cpu_stubs::dk_act_f32_to_scaled_f16,
    dk_scale_rows_add_f32: cpu_stubs::dk_scale_rows_add_f32,
    dk_flash_attn_bf16: cpu_stubs::dk_flash_attn_bf16,
    dk_flash_attn_f16: cpu_stubs::dk_flash_attn_f16,
    dk_sdpa_f32: cpu_stubs::dk_sdpa_f32,
    dk_has_cute_fa2: cpu_stubs::dk_has_cute_fa2,
    dk_fa2_fwd: cpu_stubs::dk_fa2_fwd,
    dk_fa2_splitkv_scratch_bytes: cpu_stubs::dk_fa2_splitkv_scratch_bytes,
    dk_fa2_splitkv_decode: cpu_stubs::dk_fa2_splitkv_decode,
    dk_int8_gemv_convrot_fused: cpu_stubs::dk_int8_gemv_convrot_fused,
    dk_bf16_gemv_fused: cpu_stubs::dk_bf16_gemv_fused,
    dk_gemv_fused_f32: cpu_stubs::dk_gemv_fused_f32,
    dk_llm_embed_gather_bf16: cpu_stubs::dk_llm_embed_gather_bf16,
    dk_llm_embed_gather_bf16_table_f32: cpu_stubs::dk_llm_embed_gather_bf16_table_f32,
    dk_qk_rms_rope_decode_bf16: cpu_stubs::dk_qk_rms_rope_decode_bf16,
    dk_qkv_rms_rope_decode_f32_to_f16: cpu_stubs::dk_qkv_rms_rope_decode_f32_to_f16,
    dk_kv_cache_write_prefill_bf16: cpu_stubs::dk_kv_cache_write_prefill_bf16,
    dk_gqa_decode_fallback_bf16: cpu_stubs::dk_gqa_decode_fallback_bf16,
    dk_gqa_decode_fallback_f16: cpu_stubs::dk_gqa_decode_fallback_f16,
    dk_llm_decode_attn_f32: cpu_stubs::dk_llm_decode_attn_f32,
    dk_llm_sample_token_bf16: cpu_stubs::dk_llm_sample_token_bf16,
    dk_llm_sample_token_f32: cpu_stubs::dk_llm_sample_token_f32,
    dk_hadamard_quant_int8_bf16: cpu_stubs::dk_hadamard_quant_int8_bf16,
    dk_hadamard_quant_int8_f16: cpu_stubs::dk_hadamard_quant_int8_f16,
    dk_int8_dequant_epilogue_bf16: cpu_stubs::dk_int8_dequant_epilogue_bf16,
    dk_int8_dequant_epilogue_f16: cpu_stubs::dk_int8_dequant_epilogue_f16,
    dk_int8_embedding_gather_bf16: cpu_stubs::dk_int8_embedding_gather_bf16,
    dk_dequant_convrot_i8_to_f32: cpu_stubs::dk_dequant_convrot_i8_to_f32,
    dk_rotate_quant_f32_to_i8: cpu_stubs::dk_rotate_quant_f32_to_i8,
    dk_conv1d_f32: cpu_stubs::dk_conv1d_f32,
    dk_conv_transpose1d_f32: cpu_stubs::dk_conv_transpose1d_f32,
    dk_snake_f32: cpu_stubs::dk_snake_f32,
    dk_upsample1d_kaiser2x12_f32: cpu_stubs::dk_upsample1d_kaiser2x12_f32,
    dk_clamp_scale_f32: cpu_stubs::dk_clamp_scale_f32,
    dk_conv3d_f16: cpu_stubs::dk_conv3d_f16,
    dk_rms_rope_2x2_strided_bf16: cpu_stubs::dk_rms_rope_2x2_strided_bf16,
    dk_layernorm_adaln_bf16: cpu_stubs::dk_layernorm_adaln_bf16,
    dk_gated_residual_adaln_bf16: cpu_stubs::dk_gated_residual_adaln_bf16,
    dk_flux_mlp_act_strided_bf16: cpu_stubs::dk_flux_mlp_act_strided_bf16,
    dk_copy_2d_strided_bf16: cpu_stubs::dk_copy_2d_strided_bf16,
    dk_nchw_to_nhwc_bf16: cpu_stubs::dk_nchw_to_nhwc_bf16,
    dk_nhwc_bf16_to_nchw: cpu_stubs::dk_nhwc_bf16_to_nchw,
    dk_groupnorm_silu_nhwc_bf16: cpu_stubs::dk_groupnorm_silu_nhwc_bf16,
    dk_im2col_2d_slice_nhwc_bf16: cpu_stubs::dk_im2col_2d_slice_nhwc_bf16,
    dk_im2col_2d_nhwc_bf16: cpu_stubs::dk_im2col_2d_nhwc_bf16,
    dk_bias_add_residual_bf16: cpu_stubs::dk_bias_add_residual_bf16,
    dk_add_emb_nhwc_bf16: cpu_stubs::dk_add_emb_nhwc_bf16,
    dk_upsample2x_nearest_nhwc_bf16: cpu_stubs::dk_upsample2x_nearest_nhwc_bf16,
    dk_avgpool2x_nhwc_bf16: cpu_stubs::dk_avgpool2x_nhwc_bf16,
    dk_concat_last_dim_bf16: cpu_stubs::dk_concat_last_dim_bf16,
    dk_geglu_bf16: cpu_stubs::dk_geglu_bf16,
    dk_gelu_exact_bf16: cpu_stubs::dk_gelu_exact_bf16,
    dk_scale_bf16: cpu_stubs::dk_scale_bf16,
    dk_ad_bfsc_to_bsfc_pe_bf16: cpu_stubs::dk_ad_bfsc_to_bsfc_pe_bf16,
    dk_ad_bsfc_to_bfsc_bf16: cpu_stubs::dk_ad_bsfc_to_bfsc_bf16,
    dk_ad_gather_window_bf16: cpu_stubs::dk_ad_gather_window_bf16,
    dk_ad_scatter_add_window_f32: cpu_stubs::dk_ad_scatter_add_window_f32,
    dk_ad_finalize_window_bf16: cpu_stubs::dk_ad_finalize_window_bf16,
    dk_softmax_rows_bf16: cpu_stubs::dk_softmax_rows_bf16,
    dk_patchify_3d_to_bf16: cpu_stubs::dk_patchify_3d_to_bf16,
    dk_unpatchify_3d_from_bf16: cpu_stubs::dk_unpatchify_3d_from_bf16,
    dk_scale_bypass_lora_lanes_bf16: cpu_stubs::dk_scale_bypass_lora_lanes_bf16,
    dk_window_gather_nd: cpu_stubs::dk_window_gather_nd,
    dk_window_scatter_add_nd_f32: cpu_stubs::dk_window_scatter_add_nd_f32,
    dk_window_finalize_nd: cpu_stubs::dk_window_finalize_nd,
    dk_mgpu_allreduce_1cta_bf16: cpu_stubs::dk_mgpu_allreduce_1cta_bf16,
    dk_mgpu_system_barrier: cpu_stubs::dk_mgpu_system_barrier,
    dk_mgpu_reduce_peers_bf16: cpu_stubs::dk_mgpu_reduce_peers_bf16,
    dk_mgpu_bcast_sampled_token: cpu_stubs::dk_mgpu_bcast_sampled_token,
    dk_ulysses_scatter_seq_to_heads_p2p_bf16: cpu_stubs::dk_ulysses_scatter_seq_to_heads_p2p_bf16,
    dk_ulysses_scatter_heads_to_seq_p2p_bf16: cpu_stubs::dk_ulysses_scatter_heads_to_seq_p2p_bf16,
    dk_llm_embed_gather_fp8_bf16: cpu_stubs::dk_llm_embed_gather_fp8_bf16,
    dk_fp8_dequant_tile: cpu_stubs::dk_fp8_dequant_tile,
    dk_nvfp4_quant_act: cpu_stubs::dk_nvfp4_quant_act,
    dk_nvfp4_gemm: cpu_stubs::dk_nvfp4_gemm,
    dk_nvfp4_dequant_tile: cpu_stubs::dk_nvfp4_dequant_tile,
    dk_apply_prequant_or_smooth: cpu_stubs::dk_apply_prequant_or_smooth,
    dk_nvfp4_gemv_fused_bf16: cpu_stubs::dk_nvfp4_gemv_fused_bf16,
    dk_fp8_quant_act: cpu_stubs::dk_fp8_quant_act,
    dk_fp8_gemv_fused_bf16: cpu_stubs::dk_fp8_gemv_fused_bf16,
    dk_w4a8_gemv_i8act_bf16: cpu_stubs::dk_w4a8_gemv_i8act_bf16,
    dk_w4a8_unpack_i8_tile: cpu_stubs::dk_w4a8_unpack_i8_tile,
    dk_w4a8_mma_gemm: cpu_stubs::dk_w4a8_mma_gemm,
    dk_svd_residual_m1_bf16: cpu_stubs::dk_svd_residual_m1_bf16,
    dk_fp8_pvskip_attn_bf16: cpu_stubs::dk_fp8_pvskip_attn_bf16,
    dk_nvfp4_w4a16_mma_gemm: cpu_stubs::dk_nvfp4_w4a16_mma_gemm,
    dk_quantize_f32_to_nvfp4_hi_first: cpu_stubs::dk_quantize_f32_to_nvfp4_hi_first,
    dk_quantize_f32_to_w4a8_convrot256: cpu_stubs::dk_quantize_f32_to_w4a8_convrot256,
    dk_pdd_head_combine_f32: cpu_stubs::dk_pdd_head_combine_f32,
    dk_patchify_3d_ex_to_bf16: cpu_stubs::dk_patchify_3d_ex_to_bf16,
    dk_negate_inplace_any: cpu_stubs::dk_negate_inplace_any,
    dk_scaled_add_bf16: cpu_stubs::dk_scaled_add_bf16,
    dk_rms_modulate_bf16: cpu_stubs::dk_rms_modulate_bf16,
    dk_rms_tanh_gated_residual_bf16: cpu_stubs::dk_rms_tanh_gated_residual_bf16,
    dk_wan_rms_norm_nthwc_bf16: cpu_stubs::dk_wan_rms_norm_nthwc_bf16,
    dk_wan_causal_im2col_3d_slice_bf16: cpu_stubs::dk_wan_causal_im2col_3d_slice_bf16,
    dk_wan_time_upsample2x_interleave_bf16: cpu_stubs::dk_wan_time_upsample2x_interleave_bf16,
    dk_wan_avg_down_3d_bf16: cpu_stubs::dk_wan_avg_down_3d_bf16,
    dk_wan_dup_up_3d_bf16: cpu_stubs::dk_wan_dup_up_3d_bf16,
    dk_wan_ncthw_to_nthwc_patchify_bf16: cpu_stubs::dk_wan_ncthw_to_nthwc_patchify_bf16,
    dk_wan_nthwc_unpatchify_to_ncthw: cpu_stubs::dk_wan_nthwc_unpatchify_to_ncthw,
    dk_quick_gelu_bf16: cpu_stubs::dk_quick_gelu_bf16,
    dk_geglu_split_bf16: cpu_stubs::dk_geglu_split_bf16,
    dk_masked_biased_sdpa_bf16: cpu_stubs::dk_masked_biased_sdpa_bf16,
    dk_t5_rel_pos_bias_f32: cpu_stubs::dk_t5_rel_pos_bias_f32,
    dk_zero_masked_tail_bf16: cpu_stubs::dk_zero_masked_tail_bf16,
    dk_implicit_gemm_conv3d_causal_bf16: cpu_stubs::dk_implicit_gemm_conv3d_causal_bf16,
    dk_implicit_gemm_conv2d_nhwc_bf16: cpu_stubs::dk_implicit_gemm_conv2d_nhwc_bf16,
    dk_groupnorm_silu_inplace_nhwc_bf16: cpu_stubs::dk_groupnorm_silu_inplace_nhwc_bf16,
    dk_implicit_gemm_conv2d_takes_nhwc_bf16: cpu_stubs::dk_implicit_gemm_conv2d_takes_nhwc_bf16,
    dk_implicit_gemm_conv2d_up2x_nhwc_bf16: cpu_stubs::dk_implicit_gemm_conv2d_up2x_nhwc_bf16,
    dk_groupnorm_rows_sums_nhwc_bf16: cpu_stubs::dk_groupnorm_rows_sums_nhwc_bf16,
    dk_groupnorm_silu_rows_nhwc_bf16: cpu_stubs::dk_groupnorm_silu_rows_nhwc_bf16,
    dk_implicit_gemm_conv2d_rows_nhwc_bf16: cpu_stubs::dk_implicit_gemm_conv2d_rows_nhwc_bf16,
    dk_fused_qk_rms_rope_2x2_inplace_bf16: cpu_stubs::dk_fused_qk_rms_rope_2x2_inplace_bf16,
    dk_rms_tanh_resid_rms_modulate_bf16: cpu_stubs::dk_rms_tanh_resid_rms_modulate_bf16,
    dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16: cpu_stubs::dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16,
    dk_ad_ln_bfsc_to_bsfc_pe_bf16: cpu_stubs::dk_ad_ln_bfsc_to_bsfc_pe_bf16,
    dk_ad_bsfc_to_bfsc_add_bf16: cpu_stubs::dk_ad_bsfc_to_bfsc_add_bf16,
    dk_mxfp8_dequant_tile: cpu_stubs::dk_mxfp8_dequant_tile,
    dk_mxfp8_quantize_act_swizzled: cpu_stubs::dk_mxfp8_quantize_act_swizzled,
    dk_mxfp8_gemv_fused_bf16: cpu_stubs::dk_mxfp8_gemv_fused_bf16,
    dk_gguf_dequant_tile: cpu_stubs::dk_gguf_dequant_tile,
    dk_gguf_gemv_fused_bf16: cpu_stubs::dk_gguf_gemv_fused_bf16,
    dk_gguf_gemv_fused_f32: cpu_stubs::dk_gguf_gemv_fused_f32,
    dk_gguf_gemm_f32: cpu_stubs::dk_gguf_gemm_f32,
    dk_relu_bf16: cpu_stubs::dk_relu_bf16,
    dk_accum_modulated_control_bf16: cpu_stubs::dk_accum_modulated_control_bf16,
    dk_adain_spatial_blend_bf16: cpu_stubs::dk_adain_spatial_blend_bf16,
    dk_patchify_2d_nchw_f32: cpu_stubs::dk_patchify_2d_nchw_f32,
    dk_vision_act_f32: cpu_stubs::dk_vision_act_f32,
    dk_strided_sdpa_f32: cpu_stubs::dk_strided_sdpa_f32,
    dk_set_attention_workspace: cpu_stubs::dk_set_attention_workspace,
    dk_get_attention_workspace: cpu_stubs::dk_get_attention_workspace,
    dk_prewarm_cudnn_sdpa: cpu_stubs::dk_prewarm_cudnn_sdpa,
    dk_has_cudnn_sdpa: cpu_stubs::dk_has_cudnn_sdpa,
    dk_cudnn_version: cpu_stubs::dk_cudnn_version,
    dk_cudnn_sdpa_fwd: cpu_stubs::dk_cudnn_sdpa_fwd,
    dk_prewarm_fa_tma_ws: cpu_stubs::dk_prewarm_fa_tma_ws,
    dk_fa_tma_ws_fwd: cpu_stubs::dk_fa_tma_ws_fwd,
    dk_prewarm_sage3_nvfp4: cpu_stubs::dk_prewarm_sage3_nvfp4,
    dk_sage_int8_fp8: None,
    dk_ck_int8_partial_attn_bf16: None,
    dk_fa2_tiles_as: None,
    dk_has_sage3_nvfp4: cpu_stubs::dk_has_sage3_nvfp4,
    dk_sage3_nvfp4_scratch_bytes: cpu_stubs::dk_sage3_nvfp4_scratch_bytes,
    dk_sage3_nvfp4_attn_fwd: cpu_stubs::dk_sage3_nvfp4_attn_fwd,
    dk_cutlass_fallback_workspace_bytes: cpu_stubs::dk_cutlass_fallback_workspace_bytes,
    dk_cutlass_workspace_probe_begin: cpu_stubs::dk_cutlass_workspace_probe_begin,
    dk_cutlass_workspace_probe_end: cpu_stubs::dk_cutlass_workspace_probe_end,
    dk_dequant_convrot_i8_to_bf16: cpu_stubs::dk_dequant_convrot_i8_to_bf16,
    dk_rotate_quant_bf16_to_i8: cpu_stubs::dk_rotate_quant_bf16_to_i8,
    dk_vit_vae_post_quant_f16: cpu_stubs::dk_vit_vae_post_quant_f16,
    dk_vit_vae_gather_tiles_f16: cpu_stubs::dk_vit_vae_gather_tiles_f16,
    dk_vit_vae_pack_embed_tokens_f16: cpu_stubs::dk_vit_vae_pack_embed_tokens_f16,
    dk_vit_vae_unpatch_blend_tile_f16: cpu_stubs::dk_vit_vae_unpatch_blend_tile_f16,
    dk_fa2_fwd_lse: cpu_stubs::dk_fa2_fwd_lse,
    dk_lse_ring_update_bf16: cpu_stubs::dk_lse_ring_update_bf16,
    dk_p2p_pack_bf16_to_fp8: cpu_stubs::dk_p2p_pack_bf16_to_fp8,
    dk_p2p_unpack_fp8_to_bf16: cpu_stubs::dk_p2p_unpack_fp8_to_bf16,
    dk_ulysses_scatter_seq_to_heads_p2p_fp8: cpu_stubs::dk_ulysses_scatter_seq_to_heads_p2p_fp8,
    dk_ulysses_scatter_heads_to_seq_p2p_fp8: cpu_stubs::dk_ulysses_scatter_heads_to_seq_p2p_fp8,
    dk_mgpu_allreduce_1cta_f32_to_bf16: cpu_stubs::dk_mgpu_allreduce_1cta_f32_to_bf16,
    dk_mgpu_reduce_peers_f32_to_bf16: cpu_stubs::dk_mgpu_reduce_peers_f32_to_bf16,
    dk_llm_embed_gather_gguf_bf16: cpu_stubs::dk_llm_embed_gather_gguf_bf16,
    dk_llm_embed_gather_gguf_f32: cpu_stubs::dk_llm_embed_gather_gguf_f32,
};

#[cfg(dk_has_cuda_kernels)]
mod cuda_ffi {
    use super::*;
    #[allow(improper_ctypes)]
    extern "C" {
        fn dk_tela_w4a8(params: &TelaW4A8, stream: *mut c_void) -> i32;
        fn dk_cuda_sample_sorted(params: &TokenSampling, stream: *mut c_void) -> i32;
        fn dk_grouped_int8_mma(a: *const i8, rows: *const f32, weight: *const u8, scales: *const u8, channels: *const f32, lut: *const f32, bias: *const f32, residual: *const c_void, gate: *const f32, segments: *const i32, out: *mut c_void, dtype: i32, m: i64, n: i64, k: i64, group_size: i32, bits: i32, epilogue: i32, scratch: *mut i8, available: usize, stream: *mut c_void) -> i32;
        fn dk_cutlass_fallback_workspace_bytes() -> u64;
        fn dk_cutlass_workspace_probe_begin();
        fn dk_cutlass_workspace_probe_end() -> usize;
        fn dk_cuda_dequant_convrot_i8_to_bf16(q_weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, out_bf16: *mut c_void, n: i64, k: i64, group_size: i32, stream: *mut c_void);
        fn dk_cuda_rotate_quant_bf16_to_i8(w_bf16: *const c_void, q_out: *mut i8, w_scales: *mut f32, n: i64, k: i64, group_size: i32, sr_seed: u64, stream: *mut c_void);
        fn dk_cuda_vit_vae_post_quant_f16(latent: *const f32, pq_params: *const f32, z_pq_f16: *mut c_void, t_lat: i32, z_t_padded: i32, hw: i32, stream: *mut c_void);
        fn dk_cuda_vit_vae_gather_tiles_f16(z_pq_f16: *const c_void, tile_coords: *const i32, chunk_in_f16: *mut c_void, total_tiles: i32, ts: i32, clip_t: i32, tile_h_lat: i32, tile_w_lat: i32, h_lat: i32, w_lat: i32, stream: *mut c_void);
        fn dk_cuda_vit_vae_pack_embed_tokens_f16(embed_patches: *const c_void, reg_tokens: *const c_void, dst_h: *mut c_void, b_tiles: i32, patches_per_tile: i32, num_reg: i32, s_tok: i32, dim: i32, stream: *mut c_void);
        fn dk_cuda_vit_vae_unpatch_blend_tile_f16(proj_tile: *const c_void, pt_ratio: i32, proj_out_d: i32, zhl: i32, zwl: i32, tile_i: i32, tile_j: i32, n_y: i32, n_x: i32, x0: i32, out_y: i32, out_x: i32, out_h: i32, out_w: i32, prev_ov_h: i32, next_ov_h: i32, prev_ov_w: i32, next_ov_w: i32, max_th: i32, max_y_ov: i32, max_x_ov: i32, strip_prev: *const f32, strip_curr: *mut f32, left_prev: *const f32, left_curr: *mut f32, prev_temporal_ov: *const f32, chunk_final_out: *mut f32, next_temporal_ov: *mut f32, tasks: *const c_void, num_active_frames: i32, stream: *mut c_void);
        fn dk_fa2_fwd_lse(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, out_lse: *mut f32, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool;
        fn dk_lse_ring_update_bf16(acc_o_f32: *mut f32, acc_lse_f32: *mut f32, step_o_bf16: *const c_void, step_o_stride_b: i64, step_o_stride_s: i64, step_lse_f32: *const f32, finalize_out_bf16: *mut c_void, out_stride_b: i64, out_stride_s: i64, b_count: i32, sq: i32, hq: i32, head_dim: i32, ring_step: i32, stream: *mut c_void);
        fn dk_p2p_pack_bf16_to_fp8(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, dst_packed_fp8: *mut c_void, b_count: i32, s_len: i32, h_count: i32, head_dim: i32, stream: *mut c_void);
        fn dk_p2p_unpack_fp8_to_bf16(src_packed_fp8: *const c_void, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_len: i32, h_count: i32, head_dim: i32, stream: *mut c_void);
        fn dk_ulysses_scatter_seq_to_heads_p2p_fp8(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, peer_recv_bufs_host: *const *mut c_void, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void);
        fn dk_ulysses_scatter_heads_to_seq_p2p_fp8(local_attn_bf16: *const c_void, peer_out_bufs_host: *const *mut c_void, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void);
        fn dk_mgpu_allreduce_1cta_f32_to_bf16(local_src_f32: *const f32, residual_bf16: *const c_void, out_bf16: *mut c_void, ring_bases_host: *const *mut c_void, local_seq_dev: *mut u64, ready_flags_dev: *mut u64, ack_flags_dev: *mut u64, rank: i32, world_size: i32, slot_stride_f32_elems: i32, count: i32, stream: *mut c_void);
        fn dk_mgpu_reduce_peers_f32_to_bf16(peer_srcs_f32_host: *const *mut c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, world_size: i32, count: i64, stream: *mut c_void);
        fn dk_llm_embed_gather_gguf_bf16(raw_blocks: *const u8, ggml_type: u32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) -> bool;
        fn dk_llm_embed_gather_gguf_f32(raw_blocks: *const u8, ggml_type: u32, token_ids_dev: *const i32, out_f32: *mut f32, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) -> bool;
        fn cutlass_int8_selected_config(m: i64, n: i64, k: i64) -> i32;
        fn dk_set_cutlass_workspace(ptr: *mut c_void, cap: usize);
        fn launch_cutlass_int8_dequant(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool;
        fn launch_cutlass_int8_dequant_residual(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, rscale: *const c_void, resid: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool;
        fn launch_quantize_int8_rowwise_convrot64_kernel(input: *const c_void, output: *mut c_void, scales: *mut c_void, num_rows: i64, num_cols: i64, group_size: i32, input_dtype_code: i32, stochastic: bool, act_code: i32, seed: u64, act_weight: *const c_void, act_eps: f32, stream: *mut c_void);
        fn launch_quant_qk_per_thread_int8(q: *const c_void, q_int8: *mut c_void, q_scale: *mut c_void, k: *const c_void, k_int8: *mut c_void, k_scale: *mut c_void, b: i32, h_q: i32, lq: i32, h_kv: i32, lk: i32, c: i32, blkq: i32, warpq: i32, blkk: i32, warpk: i32, q_stride_b: i64, q_stride_h: i64, q_stride_n: i64, k_stride_b: i64, k_stride_h: i64, k_stride_n: i64, input_dtype_code: i32, anchor_indices: *mut c_void, stream: *mut c_void);
        fn launch_quant_v_int8_kernel(v: *const c_void, out: *mut c_void, scale: *mut c_void, b: i32, h: i32, n: i32, d: i32, padded_n: i32, sb: i64, sh: i64, sn: i64, input_dtype_code: i32, stream: *mut c_void);
        fn launch_sage_attn_kernel(q: *const c_void, k: *const c_void, v: *const c_void, o: *mut c_void, q_scale: *const c_void, k_scale: *const c_void, v_scale: *const c_void, mask: *const c_void, mask_stride_b: i64, mask_stride_h: i64, mask_stride_q: i64, mask_stride_k: i64, mask_dtype_code: i32, cta_k: i32, b: i32, lq: i32, lk: i32, h_q: i32, h_kv: i32, d: i32, q_st_bz: i64, q_st_n: i32, q_st_h: i64, k_st_bz: i64, k_st_n: i32, k_st_h: i64, v_st_bz: i64, v_st_h: i64, v_st_d: i32, o_st_bz: i64, o_st_n: i32, o_st_h: i64, sm_scale: f32, output_dtype_code: i32, stream: *mut c_void, mask_tile_bias: *const f32);
        fn sol_attn_plan(batch: i32, seq_len: i32, key_len: i32, num_heads: i32, n_tok: i32, out: *mut i64, cap: i32) -> i32;
        fn sol_producer_begin(workspace: *mut c_void, batch: i32, seq_len: i32, num_heads: i32, n_tok: i32, stream: *mut c_void);
        fn sol_producer_chunk(workspace: *mut c_void, qkv: *const c_void, fab: *const c_void, qw: *const c_void, kw: *const c_void, kmean: *const c_void, vscale: *const c_void, blen: *const c_void, rope_eps: f32, rot_dim: i32, split_half: bool, t0: i32, m: i32, batch: i32, seq_len: i32, num_heads: i32, n_tok: i32, stream: *mut c_void, staging: *mut c_void);
        fn launch_sol_attn_core(workspace: *mut c_void, out: *mut c_void, vscale: *const c_void, kmean_next: *mut c_void, vamax_out: *mut c_void, blen: *const c_void, tail: i32, batch: i32, seq_len: i32, num_heads: i32, tau: f32, scale: f32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32);
        fn launch_sol_attn(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, key_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, key_bias: *const c_void, blen: *const c_void, tail: i32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, q_offset: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32);
        fn launch_sol_attn_strided(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, key_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, key_bias: *const c_void, blen: *const c_void, tail: i32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, q_offset: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, os_b: i64, os_t: i64, os_h: i64, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32);
        fn spark_attn_workspace_bytes(batch: i32, seq_len: i32, num_heads: i32) -> usize;
        fn launch_spark_attn_strided(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, sink_blocks: i32, topk_count: i32, enable_reblock: i32, enable_reweight: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, os_b: i64, os_t: i64, os_h: i64, stream: *mut c_void);
        fn dk_prewarm_ck_int8();
        fn dk_cast_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void);
        fn dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void);
        fn dk_cast_f16_to_bf16(src: *const c_void, dst: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_transpose_to_f32(src: *const c_void, dst: *mut f32, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void);
        fn dk_transpose_to_bf16(src: *const c_void, dst: *mut c_void, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void);
        fn dk_transpose_from_bf16(src_bf16: *const c_void, dst: *mut c_void, rows: i64, cols: i64, out_dtype_code: i32, stream: *mut c_void);
        fn dk_strided_rms_split_rope_bf16(src: *const c_void, src_stride: i64, rms_w_bf16: *const c_void, cos_table: *const f32, sin_table: *const f32, dst: *mut c_void, rows: i64, dim: i64, heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        fn dk_uniform_gated_residual_bf16(x: *mut c_void, branch: *const c_void, gate_bf16: *const c_void, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_ltx_audio_patchify_to_bf16(src: *const c_void, dst_bf16: *mut c_void, aud_t: i64, in_dtype_code: i32, stream: *mut c_void);
        fn dk_ltx_audio_unpatchify_from_bf16(src_bf16: *const c_void, dst: *mut c_void, aud_t: i64, out_dtype_code: i32, stream: *mut c_void);
        fn dk_h3_patchify_video_to_f32(src: *const c_void, dst_f32: *mut f32, vid_t: i32, orig_h: i32, orig_w: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_h3_unpatchify_neg_video_from_f32(src_f32: *const f32, dst: *mut c_void, vid_t: i32, orig_h: i32, orig_w: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_h3_pack_audio_to_f32(src: *const c_void, dst_f32: *mut f32, aud_t: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_h3_unpack_neg_audio_from_f32(src_f32: *const f32, dst: *mut c_void, aud_t: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void);
        fn dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_gelu_tanh_f16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_scale_shift_segmented_bf16(x: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_apply_head_sigmoid_gate_bf16(out: *mut c_void, gate_logits: *const c_void, rows: i64, heads: i32, head_dim: i32, stream: *mut c_void);
        fn dk_rope_per_head_bf16(x: *mut c_void, cos_table: *const f32, sin_table: *const f32, rows: i64, heads: i32, head_dim: i32, split_pe: i32, stream: *mut c_void);
        fn dk_swiglu_bf16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void);
        fn dk_swiglu_f16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void);
        fn dk_add_inplace_bf16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void);
        fn dk_add_inplace_f16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void);
        fn dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void);
        fn dk_gated_residual_segmented_bf16(x: *mut c_void, branch: *const c_void, gate_table: *const f32, seg_ids: *const i32, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_scaled_residual_f16(x: *mut c_void, branch: *const c_void, scale: *const f32, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_rms_norm_bf16(x: *const c_void, w_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_rms_norm_f16(x: *const c_void, w_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_layer_norm_bf16(x: *const c_void, w_bf16: *const c_void, b_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        fn dk_layer_norm_f16(x: *const c_void, w_f16: *const c_void, b_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        fn dk_layer_norm_f32(x: *const f32, w: *const f32, b: *const f32, out: *mut f32, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        fn dk_rms_adaln_segmented_bf16(x: *const c_void, norm_w_bf16: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, eps: f32, out_is_f32: i32, stream: *mut c_void);
        fn dk_qk_rms_rope_split_half_bf16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_qk_rms_rope_split_half_f16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_qk_rms_rope_split_half_f32(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_qk_rms_rope_split_half_f32_w16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_act_f32_split(x: *const f32, rms_w_bf16: *const c_void, col_scale_bf16: *const c_void, out_f32: *mut f32, hi_bf16: *mut c_void, lo_bf16: *mut c_void, rows: i64, k: i64, act_mode: i32, rms_eps: f32, stream: *mut c_void);
        fn dk_act_f32_to_scaled_f16(x: *const f32, rms_w_bf16: *const c_void, col_scale_bf16: *const c_void, out_f16: *mut c_void, row_scale: *mut f32, rows: i64, k: i64, act_mode: i32, rms_eps: f32, stream: *mut c_void);
        fn dk_scale_rows_add_f32(src: *const f32, row_scale: *const f32, bias: *const f32, dst: *mut f32, dst_stride: i64, m: i64, n: i64, beta: f32, stream: *mut c_void);
        fn dk_flash_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32;
        fn dk_flash_attn_f16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32;
        fn dk_sdpa_f32(q: *const f32, k: *const f32, v: *const f32, out: *mut f32, b: i32, h: i32, s: i32, dh: i32, is_causal: i32, stream: *mut c_void);
        fn dk_has_cute_fa2() -> bool;
        fn dk_fa2_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool;
        fn dk_fa2_splitkv_scratch_bytes(b: i32, hq: i32, head_dim: i32, max_splits: i32) -> usize;
        fn dk_fa2_splitkv_decode(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, kv_stride_b: i64, kv_stride_s: i64, kv_stride_h: i64, k_new: *const c_void, v_new: *const c_void, knew_stride_b: i64, knew_stride_s: i64, knew_stride_h: i64, cache_pos_dev: *const i32, out: *mut c_void, splitkv_scratch: *mut c_void, b: i32, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, num_splits_override: i32, is_bf16: i32, stream: *mut c_void) -> bool;
        fn dk_int8_gemv_convrot_fused(input: *const c_void, input_dtype_code: i32, act_code: i32, act_weight: *const c_void, act_eps: f32, weight: *const c_void, weight_scales: *const c_void, bias: *const c_void, has_bias: bool, output: *mut c_void, output_dtype_code: i32, n: i64, k: i64, weight_scale_size: i64, residual: *const c_void, stream: *mut c_void) -> bool;
        fn dk_bf16_gemv_fused(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_gemv_fused_f32(x: *const c_void, x_is_f16: i32, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_f32: *const f32, out_f32: *mut f32, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_llm_embed_gather_bf16(weight: *const c_void, w_scales: *const f32, w_scale_is_scalar: i32, is_int8: i32, convrot_group_size: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void);
        fn dk_llm_embed_gather_bf16_table_f32(weight_bf16: *const c_void, token_ids_dev: *const i32, out_f32: *mut f32, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void);
        fn dk_qk_rms_rope_decode_bf16(q_ptr: *mut c_void, k_ptr: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_qkv_rms_rope_decode_f32_to_f16(qkv: *const f32, qkv_f16: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_kv_cache_write_prefill_bf16(k_src: *const c_void, v_src: *const c_void, src_row_stride: i64, k_cache: *mut c_void, v_cache: *mut c_void, start_pos: i32, seq_len: i32, kv_width: i32, stream: *mut c_void);
        fn dk_gqa_decode_fallback_bf16(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void);
        fn dk_gqa_decode_fallback_f16(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void);
        fn dk_llm_decode_attn_f32(qkv: *const f32, k_cache: *mut c_void, v_cache: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, out: *mut f32, scratch: *mut c_void, scratch_bytes: i64, max_kv_len: i32, h_q: i32, h_k: i32, head_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) -> bool;
        fn dk_llm_sample_token_bf16(logits_bf16: *const c_void, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void);
        fn dk_llm_sample_token_f32(logits: *const f32, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void);
        fn dk_hadamard_quant_int8_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void);
        fn dk_hadamard_quant_int8_f16(x_f16: *const c_void, rms_w_f16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void);
        fn dk_int8_dequant_epilogue_bf16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void);
        fn dk_int8_dequant_epilogue_f16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void);
        fn dk_int8_embedding_gather_bf16(weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids: *const i64, out_bf16: *mut c_void, num_tokens: i64, dim: i64, stream: *mut c_void);
        fn dk_dequant_convrot_i8_to_f32(q_weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, out_f32: *mut f32, n: i64, k: i64, group_size: i32, stream: *mut c_void);
        fn dk_rotate_quant_f32_to_i8(w_f32: *const f32, q_out: *mut i8, w_scales: *mut f32, n: i64, k: i64, group_size: i32, sr_seed: u64, stream: *mut c_void);
        fn dk_conv1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad_left: i32, dilation: i32, groups: i32, pad_mode: i32, stream: *mut c_void);
        fn dk_conv_transpose1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad: i32, groups: i32, scale_mul: f32, stream: *mut c_void);
        fn dk_snake_f32(x: *const f32, alpha: *const f32, beta: *const f32, out: *mut f32, b: i32, c: i32, l: i32, is_log: i32, stream: *mut c_void);
        fn dk_upsample1d_kaiser2x12_f32(x: *const f32, filter12: *const f32, out: *mut f32, b: i32, c: i32, lin: i32, stream: *mut c_void);
        fn dk_clamp_scale_f32(x: *mut f32, scale: f32, lo: f32, hi: f32, n: i64, stream: *mut c_void);
        fn dk_conv3d_f16(x: *const c_void, weight: *const c_void, bias: *const c_void, out: *mut c_void, b: i32, cin: i32, tin: i32, hin: i32, win: i32, cout: i32, tout: i32, hout: i32, wout: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, front_pad_t: i32, pad_h_top: i32, pad_w_left: i32, reflect_spatial: i32, stream: *mut c_void);
        fn dk_rms_rope_2x2_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, heads: i32, head_dim: i32, norm_mode: i32, eps: f32, stream: *mut c_void);
        fn dk_layernorm_adaln_bf16(x_bf16: *const c_void, norm_w_bf16: *const c_void, norm_b_bf16: *const c_void, shift_bf16: *const c_void, shift_b_stride: i64, shift_s_stride: i64, scale_bf16: *const c_void, scale_b_stride: i64, scale_s_stride: i64, base_shift_bf16: *const c_void, base_scale_bf16: *const c_void, mod_s: i32, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_gated_residual_adaln_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, branch_b_stride: i64, branch_s_stride: i64, gate_bf16: *const c_void, gate_b_stride: i64, gate_s_stride: i64, base_gate_bf16: *const c_void, mod_s: i32, b_count: i32, s_count: i32, dim: i32, stream: *mut c_void);
        fn dk_flux_mlp_act_strided_bf16(src_bf16: *const c_void, src_row_stride: i64, dst_bf16: *mut c_void, dst_row_stride: i64, rows: i64, mlp_hidden_dim: i32, act_type: i32, stream: *mut c_void);
        fn dk_copy_2d_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, cols: i32, stream: *mut c_void);
        fn dk_nchw_to_nhwc_bf16(src: *const c_void, dst_bf16: *mut c_void, n: i32, c: i32, hw: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_nhwc_bf16_to_nchw(src_bf16: *const c_void, dst: *mut c_void, n: i32, c: i32, hw: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_groupnorm_silu_nhwc_bf16(x_bf16: *const c_void, w_f32: *const f32, b_f32: *const f32, out_bf16: *mut c_void, n: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void);
        fn dk_im2col_2d_slice_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, row_offset: i64, row_count: i64, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void);
        fn dk_im2col_2d_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void);
        fn dk_bias_add_residual_bf16(y_bf16: *mut c_void, bias_f32: *const f32, resid_bf16: *const c_void, rows: i64, cols: i32, resid_scale: f32, stream: *mut c_void);
        fn dk_add_emb_nhwc_bf16(h_bf16: *mut c_void, emb_bf16: *const c_void, n: i32, n_emb: i32, hw: i32, c: i32, is_scale_shift: i32, stream: *mut c_void);
        fn dk_upsample2x_nearest_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void);
        fn dk_avgpool2x_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void);
        fn dk_concat_last_dim_bf16(a_bf16: *const c_void, c_a: i32, b_bf16: *const c_void, c_b: i32, out_bf16: *mut c_void, rows: i64, stream: *mut c_void);
        fn dk_geglu_bf16(proj_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, dim: i32, stream: *mut c_void);
        fn dk_gelu_exact_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_scale_bf16(x_bf16: *mut c_void, scale: f32, n: i64, stream: *mut c_void);
        fn dk_ad_bfsc_to_bsfc_pe_bf16(src_bf16: *const c_void, pe_f32: *const f32, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, stream: *mut c_void);
        fn dk_ad_bsfc_to_bfsc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void);
        fn dk_ad_gather_window_bf16(src_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, dst_sub_bf16: *mut c_void, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void);
        fn dk_ad_scatter_add_window_f32(sub_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, weights_f32: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void);
        fn dk_ad_finalize_window_bf16(acc_val_f32: *const f32, acc_w_f32: *const f32, dst_bfsc_bf16: *mut c_void, b_cond: i32, full_f: i32, s_c: i64, stream: *mut c_void);
        fn dk_softmax_rows_bf16(x_bf16: *mut c_void, rows: i32, cols: i32, stream: *mut c_void);
        fn dk_patchify_3d_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_unpatchify_3d_from_bf16(src_bf16: *const c_void, src_b_stride: i64, dst: *mut c_void, b_count: i32, c_out: i32, f_out: i32, h_out: i32, w_out: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_scale_bypass_lora_lanes_bf16(mid_bf16: *mut c_void, d_hook_scales: *const f32, adapter_ids: *const i32, spatial_mask: *const f32, b_lanes: i32, s_tokens: i32, rank_sum: i32, num_adapters: i32, mask_has_lane_dim: i32, stream: *mut c_void);
        fn dk_window_gather_nd(src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void);
        fn dk_window_scatter_add_nd_f32(sub_src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, t_weights: *const f32, h_weights: *const f32, w_weights: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_t_raw: i32, t_skip_front: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void);
        fn dk_window_finalize_nd(acc_val_f32: *const f32, acc_w_f32: *const f32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, dtype_code: i32, stream: *mut c_void);
        fn dk_mgpu_allreduce_1cta_bf16(local_src: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, ring_bases_host: *const *mut c_void, local_seq_dev: *mut u64, ready_flags_dev: *mut u64, ack_flags_dev: *mut u64, rank: i32, world_size: i32, slot_stride_elems: i32, count: i32, stream: *mut c_void);
        fn dk_mgpu_system_barrier(local_seq_dev: *mut u64, ready_flags_dev: *mut u64, rank: i32, world_size: i32, stream: *mut c_void);
        fn dk_mgpu_reduce_peers_bf16(peer_srcs_host: *const *mut c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, world_size: i32, count: i64, stream: *mut c_void);
        fn dk_mgpu_bcast_sampled_token(cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, tok_ring_dev: *mut i32, local_tok_seq_dev: *mut u64, tok_ready_flag_dev: *mut u64, rank: i32, max_steps: i32, stream: *mut c_void);
        fn dk_ulysses_scatter_seq_to_heads_p2p_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, peer_recv_bufs_host: *const *mut c_void, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void);
        fn dk_ulysses_scatter_heads_to_seq_p2p_bf16(local_attn_bf16: *const c_void, peer_out_bufs_host: *const *mut c_void, dst_b_stride: i64, dst_s_stride: i64, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void);
        fn dk_llm_embed_gather_fp8_bf16(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void);
        fn dk_fp8_dequant_tile(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        fn dk_nvfp4_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_act_out: *mut c_void, q_fp4_out: *mut u8, sfa_ue4m3_out: *mut u8, act_scale2_out: *mut f32, m_real: i64, m_pad: i64, k: i64, stream: *mut c_void);
        fn dk_nvfp4_gemm(a_fp4: *const u8, b_fp4: *const u8, sfa_ue4m3: *const u8, sfb_ue4m3: *const u8, act_scale2: *const f32, w_scale2: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m_real: i64, m_pad: i64, n: i64, k: i64, epilogue_mode: i32, stream: *mut c_void) -> bool;
        fn dk_nvfp4_dequant_tile(w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        fn dk_apply_prequant_or_smooth(x_in: *const c_void, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_out: *mut c_void, dtype_code: i32, rows: i64, k: i64, stream: *mut c_void);
        fn dk_nvfp4_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, pre_quant_scale_bf16: *const c_void, smooth_scale_bf16: *const c_void, x_act_out_bf16: *mut c_void, w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_fp8_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, d_static_input_scale: *const f32, act_cache_scratch: *mut c_void, q_fp8_out: *mut u8, d_scale_out: *mut f32, m: i64, k: i64, stream: *mut c_void);
        fn dk_fp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_w4a8_gemv_i8act_bf16(q_act_i8: *const i8, d_row_scale: *const f32, w_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, group_size: i32, stream: *mut c_void);
        fn dk_w4a8_unpack_i8_tile(w_q4: *const u8, s_rel_e4m3: *const u8, codebook16: *const f32, out_i8_tile: *mut i8, row_offset: i64, row_count: i64, k: i64, group_size: i32, stream: *mut c_void);
        fn dk_w4a8_mma_gemm(a_i8: *const i8, row_scales: *const f32, b_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m: i64, n: i64, k: i64, group_size: i32, epilogue_mode: i32, stream: *mut c_void) -> bool;
        fn dk_svd_residual_m1_bf16(x_act_bf16: *const c_void, down_bf16: *const c_void, up_bf16: *const c_void, mid_f32_scratch: *mut f32, y_inout_bf16: *mut c_void, n: i32, k: i32, r: i32, stream: *mut c_void);
        fn dk_fp8_pvskip_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, k_fp8_scratch: *mut c_void, k_fp8_scratch_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, pv_skip_eps: f32, skipped_tiles_out: *mut u64, total_tiles_out: *mut u64, stream: *mut c_void) -> bool;
        fn dk_nvfp4_w4a16_mma_gemm(a: *const c_void, b_fp4: *const u8, sfb: *const u8, w_scale2: *const f32, bias_f32: *const f32, out: *mut c_void, dtype_code: i32, m: i64, n: i64, k: i64, stream: *mut c_void) -> bool;
        fn dk_quantize_f32_to_nvfp4_hi_first(w_f32: *const f32, per_tensor_scale: f32, q_hi_first_out: *mut u8, scale_unsw_out: *mut u8, n: i64, k: i64, stream: *mut c_void);
        fn dk_quantize_f32_to_w4a8_convrot256(w_f32: *const f32, codebook16: *const f32, q_w4_out: *mut u8, s_rel_e4m3_out: *mut u8, s_channel_out: *mut f32, w_rot_scratch: *mut f32, n: i64, k: i64, stream: *mut c_void);
        fn dk_pdd_head_combine_f32(raw_pdd: *const f32, out_f32: *mut f32, rows: i64, pdd_steps: i32, patch_dim: i32, host_weights8: *const f32, stream: *mut c_void);
        fn dk_patchify_3d_ex_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_negate_inplace_any(dst: *mut c_void, n: i64, dtype_code: i32, stream: *mut c_void);
        fn dk_scaled_add_bf16(dst: *mut c_void, src: *const c_void, scale: f32, n: i64, stream: *mut c_void);
        fn dk_rms_modulate_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_rms_tanh_gated_residual_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_wan_rms_norm_nthwc_bf16(x_bf16: *const c_void, gamma_f32: *const f32, out_bf16: *mut c_void, rows: i64, c: i32, apply_silu: i32, stream: *mut c_void);
        fn dk_wan_causal_im2col_3d_slice_bf16(x_bf16: *const c_void, t_x: i32, cache_bf16: *const c_void, t_cache: i32, col_bf16: *mut c_void, row_offset: i64, row_count: i64, t_pad_zeros: i32, h_in: i32, w_in: i32, c_in: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void);
        fn dk_wan_time_upsample2x_interleave_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, hw: i32, c: i32, stream: *mut c_void);
        fn dk_wan_avg_down_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, add_to_dst: i32, stream: *mut c_void);
        fn dk_wan_dup_up_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, first_chunk: i32, add_to_dst: i32, stream: *mut c_void);
        fn dk_wan_ncthw_to_nthwc_patchify_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, t_len: i32, h_in: i32, w_in: i32, patch_size: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_wan_nthwc_unpatchify_to_ncthw(src_bf16: *const c_void, dst: *mut c_void, b_count: i32, c_out: i32, t_len: i32, h_p: i32, w_p: i32, patch_size: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_quick_gelu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_geglu_split_bf16(wi0_wi1_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, ff_dim: i32, act_mode: i32, stream: *mut c_void);
        fn dk_masked_biased_sdpa_bf16(q_bf16: *const c_void, q_s_stride: i64, k_bf16: *const c_void, k_s_stride: i64, v_bf16: *const c_void, v_s_stride: i64, bias_f32: *const f32, bias_heads: i32, valid_lens_dev: *const i32, out_bf16: *mut c_void, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void);
        fn dk_t5_rel_pos_bias_f32(rel_table_f32: *const f32, out_bias_f32: *mut f32, s_len: i32, heads: i32, num_buckets: i32, max_distance: i32, stream: *mut c_void);
        fn dk_zero_masked_tail_bf16(x_bf16: *mut c_void, valid_lens_dev: *const i32, b_count: i32, s_len: i32, dim: i32, stream: *mut c_void);
        fn dk_implicit_gemm_conv3d_causal_bf16(x_bf16: *const c_void, b_count: i32, t_x: i32, cache_bf16: *const c_void, t_cache: i32, t_pad_zeros: i32, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, h_in: i32, w_in: i32, c_in: i32, c_out: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void) -> bool;
        fn dk_implicit_gemm_conv2d_nhwc_bf16(x_bf16: *const c_void, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) -> bool;
        fn dk_groupnorm_silu_inplace_nhwc_bf16(x_bf16: *mut c_void, w_f32: *const f32, b_f32: *const f32, n: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void) -> bool;
        fn dk_implicit_gemm_conv2d_takes_nhwc_bf16(n: i32, h_out: i32, w_out: i32, c_in: i32, c_out: i32, kh: i32, kw: i32) -> bool;
        fn dk_implicit_gemm_conv2d_up2x_nhwc_bf16(x_bf16: *const c_void, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, n: i32, c_in: i32, c_out: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) -> bool;
        fn dk_groupnorm_rows_sums_nhwc_bf16(rows_bf16: *const c_void, sums_f64: *mut c_void, sp_begin: i32, sp_count: i32, hw: i32, c: i32, num_groups: i32, stream: *mut c_void) -> bool;
        fn dk_groupnorm_silu_rows_nhwc_bf16(rows_bf16: *mut c_void, sums_f64: *const c_void, w_f32: *const f32, b_f32: *const f32, sp_count: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void) -> bool;
        fn dk_implicit_gemm_conv2d_rows_nhwc_bf16(x_rows_bf16: *const c_void, w_bf16: *const c_void, bias_f32: *const f32, resid_rows_bf16: *const c_void, resid_scale: f32, out_rows_bf16: *mut c_void, n: i32, c_in: i32, c_out: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, pad_top: i32, pad_left: i32, up2x: i32, image: i32, row_begin: i32, row_count: i32, x_row_begin: i32, stream: *mut c_void) -> bool;
        fn dk_fused_qk_rms_rope_2x2_inplace_bf16(qkv_bf16: *mut c_void, qkv_b_stride: i64, qkv_s_stride: i64, k_elem_offset: i32, k_compact_out_bf16: *mut c_void, q_rms_w_bf16: *const c_void, k_rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, b_count: i32, s_count: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        fn dk_rms_tanh_resid_rms_modulate_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, res_rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, mod_rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, mod_out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(txt_qkv_bf16: *const c_void, txt_b_stride: i64, txt_s_stride: i64, txt_q_w_bf16: *const c_void, txt_k_w_bf16: *const c_void, pe_txt: *const f32, img_qkv_bf16: *const c_void, img_b_stride: i64, img_s_stride: i64, img_q_w_bf16: *const c_void, img_k_w_bf16: *const c_void, pe_img: *const f32, freqs_b: i32, rot_pairs: i32, joint_q_bf16: *mut c_void, joint_k_bf16: *mut c_void, joint_v_bf16: *mut c_void, joint_b_stride: i64, b_count: i32, s_txt: i32, s_img: i32, num_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        fn dk_ad_ln_bfsc_to_bsfc_pe_bf16(src_bfsc_bf16: *const c_void, ln_w_bf16: *const c_void, ln_b_bf16: *const c_void, pe_f32: *const f32, dst_bsfc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, eps: f32, stream: *mut c_void);
        fn dk_ad_bsfc_to_bfsc_add_bf16(src_bsfc_bf16: *const c_void, dst_bfsc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void);
        fn dk_mxfp8_dequant_tile(w_e4m3: *const u8, scale_e8m0: *const u8, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        fn dk_mxfp8_quantize_act_swizzled(x_in: *const c_void, dtype_code: i32, act_mode: i32, q_fp8_out: *mut u8, scale_swiz_out: *mut u8, m_rows: i64, k_cols: i64, stream: *mut c_void);
        fn dk_mxfp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_e4m3: *const u8, scale_e8m0: *const u8, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_gguf_dequant_tile(raw_blocks: *const u8, ggml_type: u32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) -> bool;
        fn dk_gguf_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool;
        fn dk_gguf_gemv_fused_f32(x: *const c_void, x_is_f16: i32, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_f32: *const f32, out_f32: *mut f32, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool;
        fn dk_relu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_accum_modulated_control_bf16(src_bf16: *const c_void, src_b_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_tok_offset: i64, d_lane_frame_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, src_b: i32, f: i32, h_dst: i32, w_dst: i32, c: i32, mask_f: i32, h_mask: i32, w_mask: i32, accumulate: i32, stream: *mut c_void);
        fn dk_adain_spatial_blend_bf16(x_bf16: *mut c_void, x_b_stride: i64, ref_bf16: *const c_void, ref_b_stride: i64, d_lane_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, ref_b: i32, h_dst: i32, w_dst: i32, s_ref: i32, c: i32, h_mask: i32, w_mask: i32, eps: f32, stream: *mut c_void);
        fn dk_patchify_2d_nchw_f32(src_nchw: *const f32, dst_patches: *mut f32, b_count: i32, c_in: i32, h_in: i32, w_in: i32, patch_size: i32, stream: *mut c_void);
        fn dk_vision_act_f32(x: *const f32, out: *mut f32, n: i64, act_mode: i32, stream: *mut c_void);
        fn dk_strided_sdpa_f32(q: *const f32, q_s_stride: i64, k: *const f32, k_s_stride: i64, v: *const f32, v_s_stride: i64, out: *mut f32, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void);
        fn dk_set_attention_workspace(ptr: *mut c_void, cap_bytes: usize);
        fn dk_get_attention_workspace(out_ptr: *mut *mut c_void, out_cap_bytes: *mut usize);
        fn dk_prewarm_cudnn_sdpa();
        fn dk_has_cudnn_sdpa() -> bool;
        fn dk_cudnn_version() -> usize;
        fn dk_cudnn_sdpa_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, explicit_ws: *mut c_void, explicit_ws_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool;
        fn dk_prewarm_fa_tma_ws();
        fn dk_fa_tma_ws_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool;
        fn dk_prewarm_sage3_nvfp4();
        fn dk_sage_int8_fp8(q: *const c_void, qs: i32, k: *const c_void, ks: i32, v: *const c_void, vs: i32, out: *mut c_void, os: i32, n: i32, heads: i32, scratch: *mut c_void, capacity: usize, stream: *mut c_void) -> i32;
        fn dk_ck_int8_partial_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, lse: *mut f32, scratch: *mut u8, b: i32, lq: i32, rows: i32, lk: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void) -> i32;
        fn dk_fa2_tiles_as(heads: i32, rows: i32);
        fn dk_has_sage3_nvfp4() -> bool;
        fn dk_sage3_nvfp4_scratch_bytes(b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, per_block_mean: i32) -> usize;
        fn dk_sage3_nvfp4_attn_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, scratch: *mut c_void, scratch_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, per_block_mean: i32, stream: *mut c_void) -> bool;
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_cutlass_int8_selected_config(m: i64, n: i64, k: i64) -> i32 { cutlass_int8_selected_config(m, n, k) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_set_cutlass_workspace(ptr: *mut c_void, cap: usize) { dk_set_cutlass_workspace(ptr, cap) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_cutlass_int8_dequant(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool { launch_cutlass_int8_dequant(a, b, xs, ws, bias, d, m, n, k, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_cutlass_int8_dequant_residual(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, rscale: *const c_void, resid: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool { launch_cutlass_int8_dequant_residual(a, b, xs, ws, bias, rscale, resid, d, m, n, k, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_quantize_int8_rowwise_convrot64_kernel(input: *const c_void, output: *mut c_void, scales: *mut c_void, num_rows: i64, num_cols: i64, group_size: i32, input_dtype_code: i32, stochastic: bool, act_code: i32, seed: u64, act_weight: *const c_void, act_eps: f32, stream: *mut c_void) { launch_quantize_int8_rowwise_convrot64_kernel(input, output, scales, num_rows, num_cols, group_size, input_dtype_code, stochastic, act_code, seed, act_weight, act_eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_quant_qk_per_thread_int8(q: *const c_void, q_int8: *mut c_void, q_scale: *mut c_void, k: *const c_void, k_int8: *mut c_void, k_scale: *mut c_void, b: i32, h_q: i32, lq: i32, h_kv: i32, lk: i32, c: i32, blkq: i32, warpq: i32, blkk: i32, warpk: i32, q_stride_b: i64, q_stride_h: i64, q_stride_n: i64, k_stride_b: i64, k_stride_h: i64, k_stride_n: i64, input_dtype_code: i32, anchor_indices: *mut c_void, stream: *mut c_void) { launch_quant_qk_per_thread_int8(q, q_int8, q_scale, k, k_int8, k_scale, b, h_q, lq, h_kv, lk, c, blkq, warpq, blkk, warpk, q_stride_b, q_stride_h, q_stride_n, k_stride_b, k_stride_h, k_stride_n, input_dtype_code, anchor_indices, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_quant_v_int8_kernel(v: *const c_void, out: *mut c_void, scale: *mut c_void, b: i32, h: i32, n: i32, d: i32, padded_n: i32, sb: i64, sh: i64, sn: i64, input_dtype_code: i32, stream: *mut c_void) { launch_quant_v_int8_kernel(v, out, scale, b, h, n, d, padded_n, sb, sh, sn, input_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_sage_attn_kernel(q: *const c_void, k: *const c_void, v: *const c_void, o: *mut c_void, q_scale: *const c_void, k_scale: *const c_void, v_scale: *const c_void, mask: *const c_void, mask_stride_b: i64, mask_stride_h: i64, mask_stride_q: i64, mask_stride_k: i64, mask_dtype_code: i32, cta_k: i32, b: i32, lq: i32, lk: i32, h_q: i32, h_kv: i32, d: i32, q_st_bz: i64, q_st_n: i32, q_st_h: i64, k_st_bz: i64, k_st_n: i32, k_st_h: i64, v_st_bz: i64, v_st_h: i64, v_st_d: i32, o_st_bz: i64, o_st_n: i32, o_st_h: i64, sm_scale: f32, output_dtype_code: i32, stream: *mut c_void, mask_tile_bias: *const f32) { launch_sage_attn_kernel(q, k, v, o, q_scale, k_scale, v_scale, mask, mask_stride_b, mask_stride_h, mask_stride_q, mask_stride_k, mask_dtype_code, cta_k, b, lq, lk, h_q, h_kv, d, q_st_bz, q_st_n, q_st_h, k_st_bz, k_st_n, k_st_h, v_st_bz, v_st_h, v_st_d, o_st_bz, o_st_n, o_st_h, sm_scale, output_dtype_code, stream, mask_tile_bias) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_sol_attn_plan(batch: i32, seq_len: i32, key_len: i32, num_heads: i32, n_tok: i32, out: *mut i64, cap: i32) -> i32 { sol_attn_plan(batch, seq_len, key_len, num_heads, n_tok, out, cap) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_sol_producer_begin(workspace: *mut c_void, batch: i32, seq_len: i32, num_heads: i32, n_tok: i32, stream: *mut c_void) { sol_producer_begin(workspace, batch, seq_len, num_heads, n_tok, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_sol_producer_chunk(workspace: *mut c_void, qkv: *const c_void, fab: *const c_void, qw: *const c_void, kw: *const c_void, kmean: *const c_void, vscale: *const c_void, blen: *const c_void, rope_eps: f32, rot_dim: i32, split_half: bool, t0: i32, m: i32, batch: i32, seq_len: i32, num_heads: i32, n_tok: i32, stream: *mut c_void, staging: *mut c_void) { sol_producer_chunk(workspace, qkv, fab, qw, kw, kmean, vscale, blen, rope_eps, rot_dim, split_half, t0, m, batch, seq_len, num_heads, n_tok, stream, staging) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_sol_attn_core(workspace: *mut c_void, out: *mut c_void, vscale: *const c_void, kmean_next: *mut c_void, vamax_out: *mut c_void, blen: *const c_void, tail: i32, batch: i32, seq_len: i32, num_heads: i32, tau: f32, scale: f32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32) { launch_sol_attn_core(workspace, out, vscale, kmean_next, vamax_out, blen, tail, batch, seq_len, num_heads, tau, scale, sink_start, sink_end, sink_q_start, sink_q_end, n_tok, stream, order, topk_count) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_sol_attn(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, key_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, key_bias: *const c_void, blen: *const c_void, tail: i32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, q_offset: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32) { launch_sol_attn(q, k, v, out, workspace, batch, seq_len, key_len, num_heads, head_dim, elem, tau, scale, key_bias, blen, tail, sink_start, sink_end, sink_q_start, sink_q_end, q_offset, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h, n_tok, stream, order, topk_count) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_sol_attn_strided(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, key_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, key_bias: *const c_void, blen: *const c_void, tail: i32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, q_offset: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, os_b: i64, os_t: i64, os_h: i64, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32) { launch_sol_attn_strided(q, k, v, out, workspace, batch, seq_len, key_len, num_heads, head_dim, elem, tau, scale, key_bias, blen, tail, sink_start, sink_end, sink_q_start, sink_q_end, q_offset, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h, os_b, os_t, os_h, n_tok, stream, order, topk_count) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_spark_attn_workspace_bytes(batch: i32, seq_len: i32, num_heads: i32) -> usize { spark_attn_workspace_bytes(batch, seq_len, num_heads) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_spark_attn_strided(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, sink_blocks: i32, topk_count: i32, enable_reblock: i32, enable_reweight: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, os_b: i64, os_t: i64, os_h: i64, stream: *mut c_void) { launch_spark_attn_strided(q, k, v, out, workspace, batch, seq_len, num_heads, head_dim, elem, tau, scale, sink_blocks, topk_count, enable_reblock, enable_reweight, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h, os_b, os_t, os_h, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_prewarm_ck_int8() { dk_prewarm_ck_int8() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) { dk_cast_f32_to_bf16(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) { dk_cast_bf16_to_f32(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) { dk_cast_f32_to_f16(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) { dk_cast_f16_to_f32(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f16_to_bf16(src: *const c_void, dst: *mut c_void, n: i64, stream: *mut c_void) { dk_cast_f16_to_bf16(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_transpose_to_f32(src: *const c_void, dst: *mut f32, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void) { dk_transpose_to_f32(src, dst, rows, cols, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_transpose_to_bf16(src: *const c_void, dst: *mut c_void, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void) { dk_transpose_to_bf16(src, dst, rows, cols, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_transpose_from_bf16(src_bf16: *const c_void, dst: *mut c_void, rows: i64, cols: i64, out_dtype_code: i32, stream: *mut c_void) { dk_transpose_from_bf16(src_bf16, dst, rows, cols, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_strided_rms_split_rope_bf16(src: *const c_void, src_stride: i64, rms_w_bf16: *const c_void, cos_table: *const f32, sin_table: *const f32, dst: *mut c_void, rows: i64, dim: i64, heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) { dk_strided_rms_split_rope_bf16(src, src_stride, rms_w_bf16, cos_table, sin_table, dst, rows, dim, heads, head_dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_uniform_gated_residual_bf16(x: *mut c_void, branch: *const c_void, gate_bf16: *const c_void, rows: i64, dim: i64, stream: *mut c_void) { dk_uniform_gated_residual_bf16(x, branch, gate_bf16, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ltx_audio_patchify_to_bf16(src: *const c_void, dst_bf16: *mut c_void, aud_t: i64, in_dtype_code: i32, stream: *mut c_void) { dk_ltx_audio_patchify_to_bf16(src, dst_bf16, aud_t, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ltx_audio_unpatchify_from_bf16(src_bf16: *const c_void, dst: *mut c_void, aud_t: i64, out_dtype_code: i32, stream: *mut c_void) { dk_ltx_audio_unpatchify_from_bf16(src_bf16, dst, aud_t, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_patchify_video_to_f32(src: *const c_void, dst_f32: *mut f32, vid_t: i32, orig_h: i32, orig_w: i32, in_dtype_code: i32, stream: *mut c_void) { dk_h3_patchify_video_to_f32(src, dst_f32, vid_t, orig_h, orig_w, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_unpatchify_neg_video_from_f32(src_f32: *const f32, dst: *mut c_void, vid_t: i32, orig_h: i32, orig_w: i32, out_dtype_code: i32, stream: *mut c_void) { dk_h3_unpatchify_neg_video_from_f32(src_f32, dst, vid_t, orig_h, orig_w, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_pack_audio_to_f32(src: *const c_void, dst_f32: *mut f32, aud_t: i32, in_dtype_code: i32, stream: *mut c_void) { dk_h3_pack_audio_to_f32(src, dst_f32, aud_t, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_unpack_neg_audio_from_f32(src_f32: *const f32, dst: *mut c_void, aud_t: i32, out_dtype_code: i32, stream: *mut c_void) { dk_h3_unpack_neg_audio_from_f32(src_f32, dst, aud_t, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void) { dk_silu_f32(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) { dk_silu_bf16(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) { dk_gelu_tanh_bf16(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gelu_tanh_f16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) { dk_gelu_tanh_f16(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scale_shift_segmented_bf16(x: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, stream: *mut c_void) { dk_scale_shift_segmented_bf16(x, shift_table, scale_table, seg_ids, out, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_apply_head_sigmoid_gate_bf16(out: *mut c_void, gate_logits: *const c_void, rows: i64, heads: i32, head_dim: i32, stream: *mut c_void) { dk_apply_head_sigmoid_gate_bf16(out, gate_logits, rows, heads, head_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rope_per_head_bf16(x: *mut c_void, cos_table: *const f32, sin_table: *const f32, rows: i64, heads: i32, head_dim: i32, split_pe: i32, stream: *mut c_void) { dk_rope_per_head_bf16(x, cos_table, sin_table, rows, heads, head_dim, split_pe, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_swiglu_bf16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void) { dk_swiglu_bf16(x, out, rows, half_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_swiglu_f16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void) { dk_swiglu_f16(x, out, rows, half_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_inplace_bf16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void) { dk_add_inplace_bf16(dst, src, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_inplace_f16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void) { dk_add_inplace_f16(dst, src, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void) { dk_add_inplace_f32(dst, src, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gated_residual_segmented_bf16(x: *mut c_void, branch: *const c_void, gate_table: *const f32, seg_ids: *const i32, rows: i64, dim: i64, stream: *mut c_void) { dk_gated_residual_segmented_bf16(x, branch, gate_table, seg_ids, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scaled_residual_f16(x: *mut c_void, branch: *const c_void, scale: *const f32, rows: i64, dim: i64, stream: *mut c_void) { dk_scaled_residual_f16(x, branch, scale, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_norm_bf16(x: *const c_void, w_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void) { dk_rms_norm_bf16(x, w_bf16, out, rows, dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_norm_f16(x: *const c_void, w_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void) { dk_rms_norm_f16(x, w_f16, out, rows, dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layer_norm_bf16(x: *const c_void, w_bf16: *const c_void, b_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void) { dk_layer_norm_bf16(x, w_bf16, b_bf16, out, rows, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layer_norm_f16(x: *const c_void, w_f16: *const c_void, b_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void) { dk_layer_norm_f16(x, w_f16, b_f16, out, rows, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layer_norm_f32(x: *const f32, w: *const f32, b: *const f32, out: *mut f32, rows: i64, dim: i64, eps: f32, stream: *mut c_void) { dk_layer_norm_f32(x, w, b, out, rows, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_adaln_segmented_bf16(x: *const c_void, norm_w_bf16: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, eps: f32, out_is_f32: i32, stream: *mut c_void) { dk_rms_adaln_segmented_bf16(x, norm_w_bf16, shift_table, scale_table, seg_ids, out, rows, dim, eps, out_is_f32, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_qk_rms_rope_split_half_bf16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_qk_rms_rope_split_half_bf16(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_qk_rms_rope_split_half_f16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_qk_rms_rope_split_half_f16(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream) }
    unsafe fn w_dk_qk_rms_rope_split_half_f32(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_qk_rms_rope_split_half_f32(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_qk_rms_rope_split_half_f32_w16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_qk_rms_rope_split_half_f32_w16(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_act_f32_split(x: *const f32, rms_w_bf16: *const c_void, col_scale_bf16: *const c_void, out_f32: *mut f32, hi_bf16: *mut c_void, lo_bf16: *mut c_void, rows: i64, k: i64, act_mode: i32, rms_eps: f32, stream: *mut c_void) { dk_act_f32_split(x, rms_w_bf16, col_scale_bf16, out_f32, hi_bf16, lo_bf16, rows, k, act_mode, rms_eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_act_f32_to_scaled_f16(x: *const f32, rms_w_bf16: *const c_void, col_scale_bf16: *const c_void, out_f16: *mut c_void, row_scale: *mut f32, rows: i64, k: i64, act_mode: i32, rms_eps: f32, stream: *mut c_void) { dk_act_f32_to_scaled_f16(x, rms_w_bf16, col_scale_bf16, out_f16, row_scale, rows, k, act_mode, rms_eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scale_rows_add_f32(src: *const f32, row_scale: *const f32, bias: *const f32, dst: *mut f32, dst_stride: i64, m: i64, n: i64, beta: f32, stream: *mut c_void) { dk_scale_rows_add_f32(src, row_scale, bias, dst, dst_stride, m, n, beta, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_flash_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32 { dk_flash_attn_bf16(q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b, sq, skv, hq, hkv, head_dim, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_flash_attn_f16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32 { dk_flash_attn_f16(q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b, sq, skv, hq, hkv, head_dim, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_sdpa_f32(q: *const f32, k: *const f32, v: *const f32, out: *mut f32, b: i32, h: i32, s: i32, dh: i32, is_causal: i32, stream: *mut c_void) { dk_sdpa_f32(q, k, v, out, b, h, s, dh, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_has_cute_fa2() -> bool { dk_has_cute_fa2() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fa2_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool { dk_fa2_fwd(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, b, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fa2_splitkv_scratch_bytes(b: i32, hq: i32, head_dim: i32, max_splits: i32) -> usize { dk_fa2_splitkv_scratch_bytes(b, hq, head_dim, max_splits) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fa2_splitkv_decode(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, kv_stride_b: i64, kv_stride_s: i64, kv_stride_h: i64, k_new: *const c_void, v_new: *const c_void, knew_stride_b: i64, knew_stride_s: i64, knew_stride_h: i64, cache_pos_dev: *const i32, out: *mut c_void, splitkv_scratch: *mut c_void, b: i32, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, num_splits_override: i32, is_bf16: i32, stream: *mut c_void) -> bool { dk_fa2_splitkv_decode(q, k_cache, v_cache, kv_stride_b, kv_stride_s, kv_stride_h, k_new, v_new, knew_stride_b, knew_stride_s, knew_stride_h, cache_pos_dev, out, splitkv_scratch, b, max_kv_len, hq, hkv, head_dim, num_splits_override, is_bf16, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_gemv_convrot_fused(input: *const c_void, input_dtype_code: i32, act_code: i32, act_weight: *const c_void, act_eps: f32, weight: *const c_void, weight_scales: *const c_void, bias: *const c_void, has_bias: bool, output: *mut c_void, output_dtype_code: i32, n: i64, k: i64, weight_scale_size: i64, residual: *const c_void, stream: *mut c_void) -> bool { dk_int8_gemv_convrot_fused(input, input_dtype_code, act_code, act_weight, act_eps, weight, weight_scales, bias, has_bias, output, output_dtype_code, n, k, weight_scale_size, residual, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_bf16_gemv_fused(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_bf16_gemv_fused(x_bf16, rms_w_bf16, rms_eps, weight_bf16, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gemv_fused_f32(x: *const c_void, x_is_f16: i32, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_f32: *const f32, out_f32: *mut f32, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_gemv_fused_f32(x, x_is_f16, rms_w_bf16, rms_eps, weight_bf16, bias_bf16, residual_f32, out_f32, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_embed_gather_bf16(weight: *const c_void, w_scales: *const f32, w_scale_is_scalar: i32, is_int8: i32, convrot_group_size: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) { dk_llm_embed_gather_bf16(weight, w_scales, w_scale_is_scalar, is_int8, convrot_group_size, token_ids_dev, out_bf16, num_tokens, vocab_size, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_embed_gather_bf16_table_f32(weight_bf16: *const c_void, token_ids_dev: *const i32, out_f32: *mut f32, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) { dk_llm_embed_gather_bf16_table_f32(weight_bf16, token_ids_dev, out_f32, num_tokens, vocab_size, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_qk_rms_rope_decode_bf16(q_ptr: *mut c_void, k_ptr: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_qk_rms_rope_decode_bf16(q_ptr, k_ptr, q_norm_w, k_norm_w, cos_table, sin_table, cache_pos_dev, h_q, h_k, head_dim, max_seq_len, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_qkv_rms_rope_decode_f32_to_f16(qkv: *const f32, qkv_f16: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_qkv_rms_rope_decode_f32_to_f16(qkv, qkv_f16, q_norm_w, k_norm_w, cos_table, sin_table, cache_pos_dev, h_q, h_k, head_dim, max_seq_len, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_kv_cache_write_prefill_bf16(k_src: *const c_void, v_src: *const c_void, src_row_stride: i64, k_cache: *mut c_void, v_cache: *mut c_void, start_pos: i32, seq_len: i32, kv_width: i32, stream: *mut c_void) { dk_kv_cache_write_prefill_bf16(k_src, v_src, src_row_stride, k_cache, v_cache, start_pos, seq_len, kv_width, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gqa_decode_fallback_bf16(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void) { dk_gqa_decode_fallback_bf16(q, k_cache, v_cache, k_new, v_new, cache_pos_dev, out, max_kv_len, hq, hkv, head_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gqa_decode_fallback_f16(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void) { dk_gqa_decode_fallback_f16(q, k_cache, v_cache, k_new, v_new, cache_pos_dev, out, max_kv_len, hq, hkv, head_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_decode_attn_f32(qkv: *const f32, k_cache: *mut c_void, v_cache: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, out: *mut f32, scratch: *mut c_void, scratch_bytes: i64, max_kv_len: i32, h_q: i32, h_k: i32, head_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) -> bool { dk_llm_decode_attn_f32(qkv, k_cache, v_cache, q_norm_w, k_norm_w, cos_table, sin_table, cache_pos_dev, out, scratch, scratch_bytes, max_kv_len, h_q, h_k, head_dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_sample_token_bf16(logits_bf16: *const c_void, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void) { dk_llm_sample_token_bf16(logits_bf16, sampler_scratch_dev, cur_tok_dev, gen_ids_dev, step_idx_dev, cache_pos_dev, rng_state_dev, vocab_size, max_steps, do_sample, temperature, top_k, top_p, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_sample_token_f32(logits: *const f32, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void) { dk_llm_sample_token_f32(logits, sampler_scratch_dev, cur_tok_dev, gen_ids_dev, step_idx_dev, cache_pos_dev, rng_state_dev, vocab_size, max_steps, do_sample, temperature, top_k, top_p, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_hadamard_quant_int8_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void) { dk_hadamard_quant_int8_bf16(x_bf16, rms_w_bf16, q_out, row_scales, m, k, group_size, act_mode, rms_eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_hadamard_quant_int8_f16(x_f16: *const c_void, rms_w_f16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void) { dk_hadamard_quant_int8_f16(x_f16, rms_w_f16, q_out, row_scales, m, k, group_size, act_mode, rms_eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_dequant_epilogue_bf16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void) { dk_int8_dequant_epilogue_bf16(c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32, residual, gate_or_scale, seg_ids, out, m, n, epilogue_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_dequant_epilogue_f16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void) { dk_int8_dequant_epilogue_f16(c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32, residual, gate_or_scale, seg_ids, out, m, n, epilogue_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_embedding_gather_bf16(weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids: *const i64, out_bf16: *mut c_void, num_tokens: i64, dim: i64, stream: *mut c_void) { dk_int8_embedding_gather_bf16(weight, w_scales, w_scale_is_scalar, token_ids, out_bf16, num_tokens, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_dequant_convrot_i8_to_f32(q_weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, out_f32: *mut f32, n: i64, k: i64, group_size: i32, stream: *mut c_void) { dk_dequant_convrot_i8_to_f32(q_weight, w_scales, w_scale_is_scalar, out_f32, n, k, group_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rotate_quant_f32_to_i8(w_f32: *const f32, q_out: *mut i8, w_scales: *mut f32, n: i64, k: i64, group_size: i32, sr_seed: u64, stream: *mut c_void) { dk_rotate_quant_f32_to_i8(w_f32, q_out, w_scales, n, k, group_size, sr_seed, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_conv1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad_left: i32, dilation: i32, groups: i32, pad_mode: i32, stream: *mut c_void) { dk_conv1d_f32(x, weight, bias, out, b, cin, lin, cout, lout, k, stride, pad_left, dilation, groups, pad_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_conv_transpose1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad: i32, groups: i32, scale_mul: f32, stream: *mut c_void) { dk_conv_transpose1d_f32(x, weight, bias, out, b, cin, lin, cout, lout, k, stride, pad, groups, scale_mul, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_snake_f32(x: *const f32, alpha: *const f32, beta: *const f32, out: *mut f32, b: i32, c: i32, l: i32, is_log: i32, stream: *mut c_void) { dk_snake_f32(x, alpha, beta, out, b, c, l, is_log, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_upsample1d_kaiser2x12_f32(x: *const f32, filter12: *const f32, out: *mut f32, b: i32, c: i32, lin: i32, stream: *mut c_void) { dk_upsample1d_kaiser2x12_f32(x, filter12, out, b, c, lin, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_clamp_scale_f32(x: *mut f32, scale: f32, lo: f32, hi: f32, n: i64, stream: *mut c_void) { dk_clamp_scale_f32(x, scale, lo, hi, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_conv3d_f16(x: *const c_void, weight: *const c_void, bias: *const c_void, out: *mut c_void, b: i32, cin: i32, tin: i32, hin: i32, win: i32, cout: i32, tout: i32, hout: i32, wout: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, front_pad_t: i32, pad_h_top: i32, pad_w_left: i32, reflect_spatial: i32, stream: *mut c_void) { dk_conv3d_f16(x, weight, bias, out, b, cin, tin, hin, win, cout, tout, hout, wout, kt, kh, kw, st, sh, sw, front_pad_t, pad_h_top, pad_w_left, reflect_spatial, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_rope_2x2_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, heads: i32, head_dim: i32, norm_mode: i32, eps: f32, stream: *mut c_void) { dk_rms_rope_2x2_strided_bf16(src_bf16, src_b_stride, src_s_stride, rms_w_bf16, freqs_2x2, freqs_b, rot_pairs, dst_bf16, dst_b_stride, dst_s_stride, b_count, s_count, heads, head_dim, norm_mode, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layernorm_adaln_bf16(x_bf16: *const c_void, norm_w_bf16: *const c_void, norm_b_bf16: *const c_void, shift_bf16: *const c_void, shift_b_stride: i64, shift_s_stride: i64, scale_bf16: *const c_void, scale_b_stride: i64, scale_s_stride: i64, base_shift_bf16: *const c_void, base_scale_bf16: *const c_void, mod_s: i32, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_layernorm_adaln_bf16(x_bf16, norm_w_bf16, norm_b_bf16, shift_bf16, shift_b_stride, shift_s_stride, scale_bf16, scale_b_stride, scale_s_stride, base_shift_bf16, base_scale_bf16, mod_s, out_bf16, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gated_residual_adaln_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, branch_b_stride: i64, branch_s_stride: i64, gate_bf16: *const c_void, gate_b_stride: i64, gate_s_stride: i64, base_gate_bf16: *const c_void, mod_s: i32, b_count: i32, s_count: i32, dim: i32, stream: *mut c_void) { dk_gated_residual_adaln_bf16(x_bf16, branch_bf16, branch_b_stride, branch_s_stride, gate_bf16, gate_b_stride, gate_s_stride, base_gate_bf16, mod_s, b_count, s_count, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_flux_mlp_act_strided_bf16(src_bf16: *const c_void, src_row_stride: i64, dst_bf16: *mut c_void, dst_row_stride: i64, rows: i64, mlp_hidden_dim: i32, act_type: i32, stream: *mut c_void) { dk_flux_mlp_act_strided_bf16(src_bf16, src_row_stride, dst_bf16, dst_row_stride, rows, mlp_hidden_dim, act_type, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_copy_2d_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, cols: i32, stream: *mut c_void) { dk_copy_2d_strided_bf16(src_bf16, src_b_stride, src_s_stride, dst_bf16, dst_b_stride, dst_s_stride, b_count, s_count, cols, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nchw_to_nhwc_bf16(src: *const c_void, dst_bf16: *mut c_void, n: i32, c: i32, hw: i32, in_dtype_code: i32, stream: *mut c_void) { dk_nchw_to_nhwc_bf16(src, dst_bf16, n, c, hw, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nhwc_bf16_to_nchw(src_bf16: *const c_void, dst: *mut c_void, n: i32, c: i32, hw: i32, out_dtype_code: i32, stream: *mut c_void) { dk_nhwc_bf16_to_nchw(src_bf16, dst, n, c, hw, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_groupnorm_silu_nhwc_bf16(x_bf16: *const c_void, w_f32: *const f32, b_f32: *const f32, out_bf16: *mut c_void, n: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void) { dk_groupnorm_silu_nhwc_bf16(x_bf16, w_f32, b_f32, out_bf16, n, hw, c, num_groups, eps, apply_silu, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_im2col_2d_slice_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, row_offset: i64, row_count: i64, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) { dk_im2col_2d_slice_nhwc_bf16(x_bf16, col_bf16, row_offset, row_count, h_in, w_in, c_in, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_im2col_2d_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) { dk_im2col_2d_nhwc_bf16(x_bf16, col_bf16, n, h_in, w_in, c_in, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_bias_add_residual_bf16(y_bf16: *mut c_void, bias_f32: *const f32, resid_bf16: *const c_void, rows: i64, cols: i32, resid_scale: f32, stream: *mut c_void) { dk_bias_add_residual_bf16(y_bf16, bias_f32, resid_bf16, rows, cols, resid_scale, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_emb_nhwc_bf16(h_bf16: *mut c_void, emb_bf16: *const c_void, n: i32, n_emb: i32, hw: i32, c: i32, is_scale_shift: i32, stream: *mut c_void) { dk_add_emb_nhwc_bf16(h_bf16, emb_bf16, n, n_emb, hw, c, is_scale_shift, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_upsample2x_nearest_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void) { dk_upsample2x_nearest_nhwc_bf16(src_bf16, dst_bf16, n, h_in, w_in, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_avgpool2x_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void) { dk_avgpool2x_nhwc_bf16(src_bf16, dst_bf16, n, h_in, w_in, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_concat_last_dim_bf16(a_bf16: *const c_void, c_a: i32, b_bf16: *const c_void, c_b: i32, out_bf16: *mut c_void, rows: i64, stream: *mut c_void) { dk_concat_last_dim_bf16(a_bf16, c_a, b_bf16, c_b, out_bf16, rows, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_geglu_bf16(proj_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, dim: i32, stream: *mut c_void) { dk_geglu_bf16(proj_bf16, out_bf16, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gelu_exact_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) { dk_gelu_exact_bf16(x_bf16, out_bf16, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scale_bf16(x_bf16: *mut c_void, scale: f32, n: i64, stream: *mut c_void) { dk_scale_bf16(x_bf16, scale, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_bfsc_to_bsfc_pe_bf16(src_bf16: *const c_void, pe_f32: *const f32, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, stream: *mut c_void) { dk_ad_bfsc_to_bsfc_pe_bf16(src_bf16, pe_f32, dst_bf16, b_cond, f, s, c, pe_len, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_bsfc_to_bfsc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void) { dk_ad_bsfc_to_bfsc_bf16(src_bf16, dst_bf16, b_cond, f, s, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_gather_window_bf16(src_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, dst_sub_bf16: *mut c_void, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void) { dk_ad_gather_window_bf16(src_bfsc_bf16, sub_idxs_dev, dst_sub_bf16, b_cond, full_f, sub_f, s_c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_scatter_add_window_f32(sub_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, weights_f32: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void) { dk_ad_scatter_add_window_f32(sub_bfsc_bf16, sub_idxs_dev, weights_f32, acc_val_f32, acc_w_f32, b_cond, full_f, sub_f, s_c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_finalize_window_bf16(acc_val_f32: *const f32, acc_w_f32: *const f32, dst_bfsc_bf16: *mut c_void, b_cond: i32, full_f: i32, s_c: i64, stream: *mut c_void) { dk_ad_finalize_window_bf16(acc_val_f32, acc_w_f32, dst_bfsc_bf16, b_cond, full_f, s_c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_softmax_rows_bf16(x_bf16: *mut c_void, rows: i32, cols: i32, stream: *mut c_void) { dk_softmax_rows_bf16(x_bf16, rows, cols, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_patchify_3d_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, in_dtype_code: i32, stream: *mut c_void) { dk_patchify_3d_to_bf16(src, dst_bf16, b_count, c_in, f_in, h_in, w_in, pt, ph, pw, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_unpatchify_3d_from_bf16(src_bf16: *const c_void, src_b_stride: i64, dst: *mut c_void, b_count: i32, c_out: i32, f_out: i32, h_out: i32, w_out: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, out_dtype_code: i32, stream: *mut c_void) { dk_unpatchify_3d_from_bf16(src_bf16, src_b_stride, dst, b_count, c_out, f_out, h_out, w_out, pt, ph, pw, c_innermost, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scale_bypass_lora_lanes_bf16(mid_bf16: *mut c_void, d_hook_scales: *const f32, adapter_ids: *const i32, spatial_mask: *const f32, b_lanes: i32, s_tokens: i32, rank_sum: i32, num_adapters: i32, mask_has_lane_dim: i32, stream: *mut c_void) { dk_scale_bypass_lora_lanes_bf16(mid_bf16, d_hook_scales, adapter_ids, spatial_mask, b_lanes, s_tokens, rank_sum, num_adapters, mask_has_lane_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_window_gather_nd(src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void) { dk_window_gather_nd(src, t_idxs, h_idxs, w_idxs, dst, outer, full_t, mid_c, full_h, full_w, sub_t, sub_h, sub_w, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_window_scatter_add_nd_f32(sub_src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, t_weights: *const f32, h_weights: *const f32, w_weights: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_t_raw: i32, t_skip_front: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void) { dk_window_scatter_add_nd_f32(sub_src, t_idxs, h_idxs, w_idxs, t_weights, h_weights, w_weights, acc_val_f32, acc_w_f32, outer, full_t, mid_c, full_h, full_w, sub_t, sub_t_raw, t_skip_front, sub_h, sub_w, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_window_finalize_nd(acc_val_f32: *const f32, acc_w_f32: *const f32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, dtype_code: i32, stream: *mut c_void) { dk_window_finalize_nd(acc_val_f32, acc_w_f32, dst, outer, full_t, mid_c, full_h, full_w, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mgpu_allreduce_1cta_bf16(local_src: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, ring_bases_host: *const *mut c_void, local_seq_dev: *mut u64, ready_flags_dev: *mut u64, ack_flags_dev: *mut u64, rank: i32, world_size: i32, slot_stride_elems: i32, count: i32, stream: *mut c_void) { dk_mgpu_allreduce_1cta_bf16(local_src, residual_bf16, out_bf16, ring_bases_host, local_seq_dev, ready_flags_dev, ack_flags_dev, rank, world_size, slot_stride_elems, count, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mgpu_system_barrier(local_seq_dev: *mut u64, ready_flags_dev: *mut u64, rank: i32, world_size: i32, stream: *mut c_void) { dk_mgpu_system_barrier(local_seq_dev, ready_flags_dev, rank, world_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mgpu_reduce_peers_bf16(peer_srcs_host: *const *mut c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, world_size: i32, count: i64, stream: *mut c_void) { dk_mgpu_reduce_peers_bf16(peer_srcs_host, residual_bf16, out_bf16, world_size, count, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mgpu_bcast_sampled_token(cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, tok_ring_dev: *mut i32, local_tok_seq_dev: *mut u64, tok_ready_flag_dev: *mut u64, rank: i32, max_steps: i32, stream: *mut c_void) { dk_mgpu_bcast_sampled_token(cur_tok_dev, gen_ids_dev, step_idx_dev, cache_pos_dev, tok_ring_dev, local_tok_seq_dev, tok_ready_flag_dev, rank, max_steps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ulysses_scatter_seq_to_heads_p2p_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, peer_recv_bufs_host: *const *mut c_void, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void) { dk_ulysses_scatter_seq_to_heads_p2p_bf16(src_bf16, src_b_stride, src_s_stride, peer_recv_bufs_host, rank, world_size, b_count, s_local, h_local, head_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ulysses_scatter_heads_to_seq_p2p_bf16(local_attn_bf16: *const c_void, peer_out_bufs_host: *const *mut c_void, dst_b_stride: i64, dst_s_stride: i64, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void) { dk_ulysses_scatter_heads_to_seq_p2p_bf16(local_attn_bf16, peer_out_bufs_host, dst_b_stride, dst_s_stride, rank, world_size, b_count, s_local, h_local, head_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_embed_gather_fp8_bf16(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) { dk_llm_embed_gather_fp8_bf16(w_fp8, w_scales, w_scale_is_scalar, token_ids_dev, out_bf16, num_tokens, vocab_size, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fp8_dequant_tile(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) { dk_fp8_dequant_tile(w_fp8, w_scales, w_scale_is_scalar, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_act_out: *mut c_void, q_fp4_out: *mut u8, sfa_ue4m3_out: *mut u8, act_scale2_out: *mut f32, m_real: i64, m_pad: i64, k: i64, stream: *mut c_void) { dk_nvfp4_quant_act(x, dtype_code, act_mode, rms_w, rms_eps, pre_quant_scale, smooth_scale, x_act_out, q_fp4_out, sfa_ue4m3_out, act_scale2_out, m_real, m_pad, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_gemm(a_fp4: *const u8, b_fp4: *const u8, sfa_ue4m3: *const u8, sfb_ue4m3: *const u8, act_scale2: *const f32, w_scale2: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m_real: i64, m_pad: i64, n: i64, k: i64, epilogue_mode: i32, stream: *mut c_void) -> bool { dk_nvfp4_gemm(a_fp4, b_fp4, sfa_ue4m3, sfb_ue4m3, act_scale2, w_scale2, bias_f32, residual, gate_or_scale, seg_ids, out, dtype_code, m_real, m_pad, n, k, epilogue_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_dequant_tile(w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) { dk_nvfp4_dequant_tile(w_fp4, sfb_ue4m3, w_scale2, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_apply_prequant_or_smooth(x_in: *const c_void, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_out: *mut c_void, dtype_code: i32, rows: i64, k: i64, stream: *mut c_void) { dk_apply_prequant_or_smooth(x_in, pre_quant_scale, smooth_scale, x_out, dtype_code, rows, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, pre_quant_scale_bf16: *const c_void, smooth_scale_bf16: *const c_void, x_act_out_bf16: *mut c_void, w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_nvfp4_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, pre_quant_scale_bf16, smooth_scale_bf16, x_act_out_bf16, w_fp4, sfb_ue4m3, w_scale2, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fp8_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, d_static_input_scale: *const f32, act_cache_scratch: *mut c_void, q_fp8_out: *mut u8, d_scale_out: *mut f32, m: i64, k: i64, stream: *mut c_void) { dk_fp8_quant_act(x, dtype_code, act_mode, rms_w, rms_eps, d_static_input_scale, act_cache_scratch, q_fp8_out, d_scale_out, m, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_fp8_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, w_fp8, w_scales, w_scale_is_scalar, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_w4a8_gemv_i8act_bf16(q_act_i8: *const i8, d_row_scale: *const f32, w_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, group_size: i32, stream: *mut c_void) { dk_w4a8_gemv_i8act_bf16(q_act_i8, d_row_scale, w_q4, s_rel_e4m3, s_channel, codebook16, bias_bf16, residual_bf16, out_bf16, n, k, group_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_w4a8_unpack_i8_tile(w_q4: *const u8, s_rel_e4m3: *const u8, codebook16: *const f32, out_i8_tile: *mut i8, row_offset: i64, row_count: i64, k: i64, group_size: i32, stream: *mut c_void) { dk_w4a8_unpack_i8_tile(w_q4, s_rel_e4m3, codebook16, out_i8_tile, row_offset, row_count, k, group_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_w4a8_mma_gemm(a_i8: *const i8, row_scales: *const f32, b_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m: i64, n: i64, k: i64, group_size: i32, epilogue_mode: i32, stream: *mut c_void) -> bool { dk_w4a8_mma_gemm(a_i8, row_scales, b_q4, s_rel_e4m3, s_channel, codebook16, bias_f32, residual, gate_or_scale, seg_ids, out, dtype_code, m, n, k, group_size, epilogue_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_svd_residual_m1_bf16(x_act_bf16: *const c_void, down_bf16: *const c_void, up_bf16: *const c_void, mid_f32_scratch: *mut f32, y_inout_bf16: *mut c_void, n: i32, k: i32, r: i32, stream: *mut c_void) { dk_svd_residual_m1_bf16(x_act_bf16, down_bf16, up_bf16, mid_f32_scratch, y_inout_bf16, n, k, r, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fp8_pvskip_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, k_fp8_scratch: *mut c_void, k_fp8_scratch_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, pv_skip_eps: f32, skipped_tiles_out: *mut u64, total_tiles_out: *mut u64, stream: *mut c_void) -> bool { dk_fp8_pvskip_attn_bf16(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, k_fp8_scratch, k_fp8_scratch_bytes, b, sq, skv, hq, hkv, head_dim, is_causal, pv_skip_eps, skipped_tiles_out, total_tiles_out, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_w4a16_mma_gemm(a: *const c_void, b_fp4: *const u8, sfb: *const u8, w_scale2: *const f32, bias_f32: *const f32, out: *mut c_void, dtype_code: i32, m: i64, n: i64, k: i64, stream: *mut c_void) -> bool { dk_nvfp4_w4a16_mma_gemm(a, b_fp4, sfb, w_scale2, bias_f32, out, dtype_code, m, n, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_quantize_f32_to_nvfp4_hi_first(w_f32: *const f32, per_tensor_scale: f32, q_hi_first_out: *mut u8, scale_unsw_out: *mut u8, n: i64, k: i64, stream: *mut c_void) { dk_quantize_f32_to_nvfp4_hi_first(w_f32, per_tensor_scale, q_hi_first_out, scale_unsw_out, n, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_quantize_f32_to_w4a8_convrot256(w_f32: *const f32, codebook16: *const f32, q_w4_out: *mut u8, s_rel_e4m3_out: *mut u8, s_channel_out: *mut f32, w_rot_scratch: *mut f32, n: i64, k: i64, stream: *mut c_void) { dk_quantize_f32_to_w4a8_convrot256(w_f32, codebook16, q_w4_out, s_rel_e4m3_out, s_channel_out, w_rot_scratch, n, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_pdd_head_combine_f32(raw_pdd: *const f32, out_f32: *mut f32, rows: i64, pdd_steps: i32, patch_dim: i32, host_weights8: *const f32, stream: *mut c_void) { dk_pdd_head_combine_f32(raw_pdd, out_f32, rows, pdd_steps, patch_dim, host_weights8, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_patchify_3d_ex_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, in_dtype_code: i32, stream: *mut c_void) { dk_patchify_3d_ex_to_bf16(src, dst_bf16, b_count, c_in, f_in, h_in, w_in, pt, ph, pw, c_innermost, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_negate_inplace_any(dst: *mut c_void, n: i64, dtype_code: i32, stream: *mut c_void) { dk_negate_inplace_any(dst, n, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scaled_add_bf16(dst: *mut c_void, src: *const c_void, scale: f32, n: i64, stream: *mut c_void) { dk_scaled_add_bf16(dst, src, scale, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_modulate_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_rms_modulate_bf16(x_bf16, rms_w_bf16, scale_bf16, scale_b_stride, out_bf16, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_tanh_gated_residual_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_rms_tanh_gated_residual_bf16(x_bf16, branch_bf16, rms_w_bf16, gate_bf16, gate_b_stride, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_rms_norm_nthwc_bf16(x_bf16: *const c_void, gamma_f32: *const f32, out_bf16: *mut c_void, rows: i64, c: i32, apply_silu: i32, stream: *mut c_void) { dk_wan_rms_norm_nthwc_bf16(x_bf16, gamma_f32, out_bf16, rows, c, apply_silu, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_causal_im2col_3d_slice_bf16(x_bf16: *const c_void, t_x: i32, cache_bf16: *const c_void, t_cache: i32, col_bf16: *mut c_void, row_offset: i64, row_count: i64, t_pad_zeros: i32, h_in: i32, w_in: i32, c_in: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void) { dk_wan_causal_im2col_3d_slice_bf16(x_bf16, t_x, cache_bf16, t_cache, col_bf16, row_offset, row_count, t_pad_zeros, h_in, w_in, c_in, t_out, h_out, w_out, kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_time_upsample2x_interleave_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, hw: i32, c: i32, stream: *mut c_void) { dk_wan_time_upsample2x_interleave_bf16(src_bf16, dst_bf16, b_count, t_in, hw, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_avg_down_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, add_to_dst: i32, stream: *mut c_void) { dk_wan_avg_down_3d_bf16(src_bf16, dst_bf16, b_count, t_in, h_in, w_in, c_in, c_out, factor_t, factor_s, add_to_dst, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_dup_up_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, first_chunk: i32, add_to_dst: i32, stream: *mut c_void) { dk_wan_dup_up_3d_bf16(src_bf16, dst_bf16, b_count, t_in, h_in, w_in, c_in, c_out, factor_t, factor_s, first_chunk, add_to_dst, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_ncthw_to_nthwc_patchify_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, t_len: i32, h_in: i32, w_in: i32, patch_size: i32, in_dtype_code: i32, stream: *mut c_void) { dk_wan_ncthw_to_nthwc_patchify_bf16(src, dst_bf16, b_count, c_in, t_len, h_in, w_in, patch_size, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_nthwc_unpatchify_to_ncthw(src_bf16: *const c_void, dst: *mut c_void, b_count: i32, c_out: i32, t_len: i32, h_p: i32, w_p: i32, patch_size: i32, out_dtype_code: i32, stream: *mut c_void) { dk_wan_nthwc_unpatchify_to_ncthw(src_bf16, dst, b_count, c_out, t_len, h_p, w_p, patch_size, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_quick_gelu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) { dk_quick_gelu_bf16(x_bf16, out_bf16, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_geglu_split_bf16(wi0_wi1_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, ff_dim: i32, act_mode: i32, stream: *mut c_void) { dk_geglu_split_bf16(wi0_wi1_bf16, out_bf16, rows, ff_dim, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_masked_biased_sdpa_bf16(q_bf16: *const c_void, q_s_stride: i64, k_bf16: *const c_void, k_s_stride: i64, v_bf16: *const c_void, v_s_stride: i64, bias_f32: *const f32, bias_heads: i32, valid_lens_dev: *const i32, out_bf16: *mut c_void, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void) { dk_masked_biased_sdpa_bf16(q_bf16, q_s_stride, k_bf16, k_s_stride, v_bf16, v_s_stride, bias_f32, bias_heads, valid_lens_dev, out_bf16, b_count, s_len, heads, head_dim, sm_scale, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_t5_rel_pos_bias_f32(rel_table_f32: *const f32, out_bias_f32: *mut f32, s_len: i32, heads: i32, num_buckets: i32, max_distance: i32, stream: *mut c_void) { dk_t5_rel_pos_bias_f32(rel_table_f32, out_bias_f32, s_len, heads, num_buckets, max_distance, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_zero_masked_tail_bf16(x_bf16: *mut c_void, valid_lens_dev: *const i32, b_count: i32, s_len: i32, dim: i32, stream: *mut c_void) { dk_zero_masked_tail_bf16(x_bf16, valid_lens_dev, b_count, s_len, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_implicit_gemm_conv3d_causal_bf16(x_bf16: *const c_void, b_count: i32, t_x: i32, cache_bf16: *const c_void, t_cache: i32, t_pad_zeros: i32, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, h_in: i32, w_in: i32, c_in: i32, c_out: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void) -> bool { dk_implicit_gemm_conv3d_causal_bf16(x_bf16, b_count, t_x, cache_bf16, t_cache, t_pad_zeros, w_bf16, bias_f32, resid_bf16, resid_scale, out_bf16, h_in, w_in, c_in, c_out, t_out, h_out, w_out, kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_implicit_gemm_conv2d_nhwc_bf16(x_bf16: *const c_void, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) -> bool { dk_implicit_gemm_conv2d_nhwc_bf16(x_bf16, w_bf16, bias_f32, resid_bf16, resid_scale, out_bf16, n, h_in, w_in, c_in, c_out, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_groupnorm_silu_inplace_nhwc_bf16(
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
        dk_groupnorm_silu_inplace_nhwc_bf16(
            x_bf16, w_f32, b_f32, n, hw, c, num_groups, eps, apply_silu, stream,
        )
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_implicit_gemm_conv2d_takes_nhwc_bf16(
        n: i32,
        h_out: i32,
        w_out: i32,
        c_in: i32,
        c_out: i32,
        kh: i32,
        kw: i32,
    ) -> bool {
        dk_implicit_gemm_conv2d_takes_nhwc_bf16(n, h_out, w_out, c_in, c_out, kh, kw)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_implicit_gemm_conv2d_up2x_nhwc_bf16(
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
        dk_implicit_gemm_conv2d_up2x_nhwc_bf16(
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
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_groupnorm_rows_sums_nhwc_bf16(
        rows_bf16: *const c_void,
        sums_f64: *mut c_void,
        sp_begin: i32,
        sp_count: i32,
        hw: i32,
        c: i32,
        num_groups: i32,
        stream: *mut c_void,
    ) -> bool {
        dk_groupnorm_rows_sums_nhwc_bf16(
            rows_bf16, sums_f64, sp_begin, sp_count, hw, c, num_groups, stream,
        )
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_groupnorm_silu_rows_nhwc_bf16(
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
        dk_groupnorm_silu_rows_nhwc_bf16(
            rows_bf16, sums_f64, w_f32, b_f32, sp_count, hw, c, num_groups, eps, apply_silu, stream,
        )
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_implicit_gemm_conv2d_rows_nhwc_bf16(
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
        dk_implicit_gemm_conv2d_rows_nhwc_bf16(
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
    unsafe fn w_dk_fused_qk_rms_rope_2x2_inplace_bf16(qkv_bf16: *mut c_void, qkv_b_stride: i64, qkv_s_stride: i64, k_elem_offset: i32, k_compact_out_bf16: *mut c_void, q_rms_w_bf16: *const c_void, k_rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, b_count: i32, s_count: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) { dk_fused_qk_rms_rope_2x2_inplace_bf16(qkv_bf16, qkv_b_stride, qkv_s_stride, k_elem_offset, k_compact_out_bf16, q_rms_w_bf16, k_rms_w_bf16, freqs_2x2, freqs_b, rot_pairs, b_count, s_count, n_q_heads, n_kv_heads, head_dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_tanh_resid_rms_modulate_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, res_rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, mod_rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, mod_out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_rms_tanh_resid_rms_modulate_bf16(x_bf16, branch_bf16, res_rms_w_bf16, gate_bf16, gate_b_stride, mod_rms_w_bf16, scale_bf16, scale_b_stride, mod_out_bf16, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(txt_qkv_bf16: *const c_void, txt_b_stride: i64, txt_s_stride: i64, txt_q_w_bf16: *const c_void, txt_k_w_bf16: *const c_void, pe_txt: *const f32, img_qkv_bf16: *const c_void, img_b_stride: i64, img_s_stride: i64, img_q_w_bf16: *const c_void, img_k_w_bf16: *const c_void, pe_img: *const f32, freqs_b: i32, rot_pairs: i32, joint_q_bf16: *mut c_void, joint_k_bf16: *mut c_void, joint_v_bf16: *mut c_void, joint_b_stride: i64, b_count: i32, s_txt: i32, s_img: i32, num_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) { dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(txt_qkv_bf16, txt_b_stride, txt_s_stride, txt_q_w_bf16, txt_k_w_bf16, pe_txt, img_qkv_bf16, img_b_stride, img_s_stride, img_q_w_bf16, img_k_w_bf16, pe_img, freqs_b, rot_pairs, joint_q_bf16, joint_k_bf16, joint_v_bf16, joint_b_stride, b_count, s_txt, s_img, num_heads, head_dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_ln_bfsc_to_bsfc_pe_bf16(src_bfsc_bf16: *const c_void, ln_w_bf16: *const c_void, ln_b_bf16: *const c_void, pe_f32: *const f32, dst_bsfc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, eps: f32, stream: *mut c_void) { dk_ad_ln_bfsc_to_bsfc_pe_bf16(src_bfsc_bf16, ln_w_bf16, ln_b_bf16, pe_f32, dst_bsfc_bf16, b_cond, f, s, c, pe_len, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_bsfc_to_bfsc_add_bf16(src_bsfc_bf16: *const c_void, dst_bfsc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void) { dk_ad_bsfc_to_bfsc_add_bf16(src_bsfc_bf16, dst_bfsc_bf16, b_cond, f, s, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mxfp8_dequant_tile(w_e4m3: *const u8, scale_e8m0: *const u8, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) { dk_mxfp8_dequant_tile(w_e4m3, scale_e8m0, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mxfp8_quantize_act_swizzled(x_in: *const c_void, dtype_code: i32, act_mode: i32, q_fp8_out: *mut u8, scale_swiz_out: *mut u8, m_rows: i64, k_cols: i64, stream: *mut c_void) { dk_mxfp8_quantize_act_swizzled(x_in, dtype_code, act_mode, q_fp8_out, scale_swiz_out, m_rows, k_cols, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mxfp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_e4m3: *const u8, scale_e8m0: *const u8, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_mxfp8_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, w_e4m3, scale_e8m0, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gguf_dequant_tile(raw_blocks: *const u8, ggml_type: u32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) -> bool { dk_gguf_dequant_tile(raw_blocks, ggml_type, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gguf_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool { dk_gguf_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, raw_blocks, ggml_type, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gguf_gemv_fused_f32(x: *const c_void, x_is_f16: i32, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_f32: *const f32, out_f32: *mut f32, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool { dk_gguf_gemv_fused_f32(x, x_is_f16, rms_w_bf16, rms_eps, raw_blocks, ggml_type, bias_bf16, residual_f32, out_f32, n, k, act_mode, stream) }
    // A GPU decodes a tile of rows with `dk_gguf_dequant_tile` and multiplies it with the
    // device's GEMM, so this declines.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gguf_gemm_f32(_x: *const f32, _raw_blocks: *const u8, _ggml_type: u32, _bias_f32: *const f32, _out_f32: *mut f32, _out_stride: i64, _m: i64, _n: i64, _k: i64, _beta: f32, _stream: *mut c_void) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_relu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) { dk_relu_bf16(x_bf16, out_bf16, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_accum_modulated_control_bf16(src_bf16: *const c_void, src_b_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_tok_offset: i64, d_lane_frame_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, src_b: i32, f: i32, h_dst: i32, w_dst: i32, c: i32, mask_f: i32, h_mask: i32, w_mask: i32, accumulate: i32, stream: *mut c_void) { dk_accum_modulated_control_bf16(src_bf16, src_b_stride, dst_bf16, dst_b_stride, dst_tok_offset, d_lane_frame_scales, d_block_weights, block_idx, scalar_block_weight, d_mask_f32, b_lanes, src_b, f, h_dst, w_dst, c, mask_f, h_mask, w_mask, accumulate, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_adain_spatial_blend_bf16(x_bf16: *mut c_void, x_b_stride: i64, ref_bf16: *const c_void, ref_b_stride: i64, d_lane_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, ref_b: i32, h_dst: i32, w_dst: i32, s_ref: i32, c: i32, h_mask: i32, w_mask: i32, eps: f32, stream: *mut c_void) { dk_adain_spatial_blend_bf16(x_bf16, x_b_stride, ref_bf16, ref_b_stride, d_lane_scales, d_block_weights, block_idx, scalar_block_weight, d_mask_f32, b_lanes, ref_b, h_dst, w_dst, s_ref, c, h_mask, w_mask, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_patchify_2d_nchw_f32(src_nchw: *const f32, dst_patches: *mut f32, b_count: i32, c_in: i32, h_in: i32, w_in: i32, patch_size: i32, stream: *mut c_void) { dk_patchify_2d_nchw_f32(src_nchw, dst_patches, b_count, c_in, h_in, w_in, patch_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_vision_act_f32(x: *const f32, out: *mut f32, n: i64, act_mode: i32, stream: *mut c_void) { dk_vision_act_f32(x, out, n, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_strided_sdpa_f32(q: *const f32, q_s_stride: i64, k: *const f32, k_s_stride: i64, v: *const f32, v_s_stride: i64, out: *mut f32, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void) { dk_strided_sdpa_f32(q, q_s_stride, k, k_s_stride, v, v_s_stride, out, b_count, s_len, heads, head_dim, sm_scale, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_set_attention_workspace(ptr: *mut c_void, cap_bytes: usize) { dk_set_attention_workspace(ptr, cap_bytes) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_get_attention_workspace(out_ptr: *mut *mut c_void, out_cap_bytes: *mut usize) { dk_get_attention_workspace(out_ptr, out_cap_bytes) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_prewarm_cudnn_sdpa() { dk_prewarm_cudnn_sdpa() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_has_cudnn_sdpa() -> bool { dk_has_cudnn_sdpa() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cudnn_version() -> usize { dk_cudnn_version() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cudnn_sdpa_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, explicit_ws: *mut c_void, explicit_ws_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool { dk_cudnn_sdpa_fwd(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, explicit_ws, explicit_ws_bytes, b, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_prewarm_fa_tma_ws() { dk_prewarm_fa_tma_ws() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fa_tma_ws_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool { dk_fa_tma_ws_fwd(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, b, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_prewarm_sage3_nvfp4() { dk_prewarm_sage3_nvfp4() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_has_sage3_nvfp4() -> bool { dk_has_sage3_nvfp4() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_sage3_nvfp4_scratch_bytes(b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, per_block_mean: i32) -> usize { dk_sage3_nvfp4_scratch_bytes(b, sq, skv, hq, hkv, head_dim, per_block_mean) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_sage3_nvfp4_attn_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, scratch: *mut c_void, scratch_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, per_block_mean: i32, stream: *mut c_void) -> bool { dk_sage3_nvfp4_attn_fwd(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, scratch, scratch_bytes, b, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, per_block_mean, stream) }

    fn cuda_has_cutlass_int8() -> bool {
        unsafe { cutlass_int8_selected_config(128, 256, 256) >= 0 }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn cuda_ck_int8_sdpa_strided(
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
        let align256 = |x: usize| (x + 255) & !255;
        let cta_k = if head_dim >= 128 && lk > 1024 { 128 } else { 64 };
        let padded_lk = ((lk + cta_k - 1) / cta_k) * cta_k;
        let q_scales_per_block = if head_dim == 256 { 64 } else { 32 };
        let warpq = if head_dim == 256 { 16 } else { 32 };

        let off_qi = 0usize;
        let off_ki = align256(off_qi + b * h_q * lq * head_dim);
        let off_vi = align256(off_ki + b * h_kv * lk * head_dim);
        let off_qs = align256(off_vi + b * h_kv * head_dim * padded_lk);
        let off_ks = align256(off_qs + b * h_q * ((lq + 127) / 128) * q_scales_per_block * 4);
        let off_vs = align256(off_ks + b * h_kv * ((lk + cta_k - 1) / cta_k) * 4 * 4);
        let off_anc = align256(off_vs + b * h_kv * head_dim * 4);

        let q_int8 = scratch.add(off_qi) as *mut c_void;
        let k_int8 = scratch.add(off_ki) as *mut c_void;
        let v_int8 = scratch.add(off_vi) as *mut c_void;
        let q_scale = scratch.add(off_qs) as *mut c_void;
        let k_scale = scratch.add(off_ks) as *mut c_void;
        let v_scale = scratch.add(off_vs) as *mut c_void;
        let anchor = scratch.add(off_anc) as *mut c_void;

        launch_quant_qk_per_thread_int8(
            q, q_int8, q_scale, k, k_int8, k_scale,
            b as i32, h_q as i32, lq as i32, h_kv as i32, lk as i32, head_dim as i32,
            128, warpq, cta_k as i32, cta_k as i32,
            q_stride_b as i64, q_stride_h as i64, q_stride_s as i64,
            k_stride_b as i64, k_stride_h as i64, k_stride_s as i64,
            dtype_code, anchor, stream,
        );
        launch_quant_v_int8_kernel(
            v, v_int8, v_scale,
            b as i32, h_kv as i32, lk as i32, head_dim as i32, padded_lk as i32,
            v_stride_b as i64, v_stride_h as i64, v_stride_s as i64,
            dtype_code, stream,
        );

        let qi_st_h = (lq * head_dim) as i64;
        let qi_st_bz = (h_q as i64) * qi_st_h;
        let ki_st_h = (lk * head_dim) as i64;
        let ki_st_bz = (h_kv as i64) * ki_st_h;
        let v_st_d = padded_lk as i32;
        let v_st_h = (head_dim * padded_lk) as i64;
        let v_st_bz = (h_kv as i64) * v_st_h;
        let sm_scale = 1.0f32 / (head_dim as f32).sqrt();

        launch_sage_attn_kernel(
            q_int8, k_int8, v_int8, out, q_scale, k_scale, v_scale,
            std::ptr::null(), 0, 0, 0, 0, 0,
            cta_k as i32, b as i32, lq as i32, lk as i32, h_q as i32, h_kv as i32, head_dim as i32,
            qi_st_bz, head_dim as i32, qi_st_h,
            ki_st_bz, head_dim as i32, ki_st_h,
            v_st_bz, v_st_h, v_st_d,
            o_stride_b as i64, o_stride_s as i32, o_stride_h as i64,
            sm_scale, dtype_code, stream, std::ptr::null(),
        );
    }

    fn cuda_sol_attn_workspace_bytes(
        batch: usize,
        seq_len: usize,
        key_len: usize,
        num_heads: usize,
        n_tok: usize,
    ) -> (usize, usize) {
        let mut vals = [0i64; 64];
        let n = unsafe {
            sol_attn_plan(
                batch as i32,
                seq_len as i32,
                key_len as i32,
                num_heads as i32,
                n_tok as i32,
                vals.as_mut_ptr(),
                vals.len() as i32,
            )
        } as usize;
        if n < 2 || n > vals.len() {
            return (usize::MAX, 0);
        }
        let stage = vals[n - 2] as usize;
        let total = vals[n - 1] as usize;
        (((total + 255) & !255), ((stage + 255) & !255))
    }

    #[inline]
    unsafe fn w_dk_cutlass_fallback_workspace_bytes() -> u64 { dk_cutlass_fallback_workspace_bytes() }
    #[inline]
    unsafe fn w_dk_cutlass_workspace_probe_begin() { dk_cutlass_workspace_probe_begin() }
    #[inline]
    unsafe fn w_dk_cutlass_workspace_probe_end() -> usize { dk_cutlass_workspace_probe_end() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_dequant_convrot_i8_to_bf16(qw: *const i8, ws: *const f32, sc: i32, out: *mut c_void, n: i64, k: i64, gs: i32, st: *mut c_void) { dk_cuda_dequant_convrot_i8_to_bf16(qw, ws, sc, out, n, k, gs, st) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rotate_quant_bf16_to_i8(w: *const c_void, qo: *mut i8, ws: *mut f32, n: i64, k: i64, gs: i32, seed: u64, st: *mut c_void) { dk_cuda_rotate_quant_bf16_to_i8(w, qo, ws, n, k, gs, seed, st) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_vit_vae_post_quant_f16(l: *const f32, pq: *const f32, z: *mut c_void, tl: i32, zt: i32, hw: i32, st: *mut c_void) { dk_cuda_vit_vae_post_quant_f16(l, pq, z, tl, zt, hw, st) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_vit_vae_gather_tiles_f16(z: *const c_void, tc: *const i32, ci: *mut c_void, tt: i32, ts: i32, ct: i32, th: i32, tw: i32, hl: i32, wl: i32, st: *mut c_void) { dk_cuda_vit_vae_gather_tiles_f16(z, tc, ci, tt, ts, ct, th, tw, hl, wl, st) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_vit_vae_pack_embed_tokens_f16(ep: *const c_void, rt: *const c_void, dst: *mut c_void, bt: i32, ppt: i32, nr: i32, sk: i32, d: i32, st: *mut c_void) { dk_cuda_vit_vae_pack_embed_tokens_f16(ep, rt, dst, bt, ppt, nr, sk, d, st) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_vit_vae_unpatch_blend_tile_f16(pt: *const c_void, ptr: i32, pod: i32, zhl: i32, zwl: i32, ti: i32, tj: i32, ny: i32, nx: i32, x0: i32, oy: i32, ox: i32, oh: i32, ow: i32, poh: i32, noh: i32, pow: i32, now: i32, mth: i32, myo: i32, mxo: i32, sp: *const f32, sc: *mut f32, lp: *const f32, lc: *mut f32, pto: *const f32, cfo: *mut f32, nto: *mut f32, tasks: *const c_void, naf: i32, st: *mut c_void) {
        dk_cuda_vit_vae_unpatch_blend_tile_f16(pt, ptr, pod, zhl, zwl, ti, tj, ny, nx, x0, oy, ox, oh, ow, poh, noh, pow, now, mth, myo, mxo, sp, sc, lp, lc, pto, cfo, nto, tasks, naf, st)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fa2_fwd_lse(q: *const c_void, qsb: i64, qss: i64, qsh: i64, k: *const c_void, ksb: i64, kss: i64, ksh: i64, v: *const c_void, vsb: i64, vss: i64, vsh: i64, o: *mut c_void, osb: i64, oss: i64, osh: i64, lse: *mut f32, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, hd: i32, bf16: i32, c: i32, st: *mut c_void) -> bool {
        dk_fa2_fwd_lse(q, qsb, qss, qsh, k, ksb, kss, ksh, v, vsb, vss, vsh, o, osb, oss, osh, lse, b, sq, skv, hq, hkv, hd, bf16, c, st)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_lse_ring_update_bf16(ao: *mut f32, al: *mut f32, so: *const c_void, sb: i64, ss: i64, sl: *const f32, fo: *mut c_void, ob: i64, os: i64, bc: i32, sq: i32, hq: i32, hd: i32, rs: i32, st: *mut c_void) {
        dk_lse_ring_update_bf16(ao, al, so, sb, ss, sl, fo, ob, os, bc, sq, hq, hd, rs, st)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_p2p_pack_bf16_to_fp8(s: *const c_void, sb: i64, ss: i64, d: *mut c_void, bc: i32, sl: i32, hc: i32, hd: i32, st: *mut c_void) {
        dk_p2p_pack_bf16_to_fp8(s, sb, ss, d, bc, sl, hc, hd, st)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_p2p_unpack_fp8_to_bf16(s: *const c_void, d: *mut c_void, db: i64, ds: i64, bc: i32, sl: i32, hc: i32, hd: i32, st: *mut c_void) {
        dk_p2p_unpack_fp8_to_bf16(s, d, db, ds, bc, sl, hc, hd, st)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ulysses_scatter_seq_to_heads_p2p_fp8(s: *const c_void, sb: i64, ss: i64, pr: *const *mut c_void, r: i32, ws: i32, bc: i32, sl: i32, hl: i32, hd: i32, st: *mut c_void) {
        dk_ulysses_scatter_seq_to_heads_p2p_fp8(s, sb, ss, pr, r, ws, bc, sl, hl, hd, st)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ulysses_scatter_heads_to_seq_p2p_fp8(l: *const c_void, po: *const *mut c_void, r: i32, ws: i32, bc: i32, sl: i32, hl: i32, hd: i32, st: *mut c_void) {
        dk_ulysses_scatter_heads_to_seq_p2p_fp8(l, po, r, ws, bc, sl, hl, hd, st)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mgpu_allreduce_1cta_f32_to_bf16(ls: *const f32, rb: *const c_void, ob: *mut c_void, rbh: *const *mut c_void, lsd: *mut u64, rfd: *mut u64, afd: *mut u64, r: i32, ws: i32, ss: i32, c: i32, st: *mut c_void) {
        dk_mgpu_allreduce_1cta_f32_to_bf16(ls, rb, ob, rbh, lsd, rfd, afd, r, ws, ss, c, st)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mgpu_reduce_peers_f32_to_bf16(ps: *const *mut c_void, rb: *const c_void, ob: *mut c_void, ws: i32, c: i64, st: *mut c_void) {
        dk_mgpu_reduce_peers_f32_to_bf16(ps, rb, ob, ws, c, st)
    }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_embed_gather_gguf_bf16(raw_blocks: *const u8, ggml_type: u32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) -> bool { dk_llm_embed_gather_gguf_bf16(raw_blocks, ggml_type, token_ids_dev, out_bf16, num_tokens, vocab_size, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_embed_gather_gguf_f32(raw_blocks: *const u8, ggml_type: u32, token_ids_dev: *const i32, out_f32: *mut f32, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) -> bool { dk_llm_embed_gather_gguf_f32(raw_blocks, ggml_type, token_ids_dev, out_f32, num_tokens, vocab_size, dim, stream) }

    pub static VTABLE: KernelVtable = KernelVtable {
        kind: BackendKind::Cuda,
        tela_w4a8: Some(dk_tela_w4a8),
        sample_sorted: Some(dk_cuda_sample_sorted),
        grouped_int8_mma: Some(dk_grouped_int8_mma),
        supports_ck_int8_sdpa: true,
        supports_sol_spark_sparse: true,
        has_cutlass_int8: cuda_has_cutlass_int8,
        ck_int8_sdpa_strided: cuda_ck_int8_sdpa_strided,
        sol_attn_workspace_bytes: cuda_sol_attn_workspace_bytes,
        cutlass_int8_selected_config: w_cutlass_int8_selected_config,
        dk_set_cutlass_workspace: w_dk_set_cutlass_workspace,
        launch_cutlass_int8_dequant: w_launch_cutlass_int8_dequant,
        launch_cutlass_int8_dequant_residual: w_launch_cutlass_int8_dequant_residual,
        launch_quantize_int8_rowwise_convrot64_kernel: w_launch_quantize_int8_rowwise_convrot64_kernel,
        launch_quant_qk_per_thread_int8: w_launch_quant_qk_per_thread_int8,
        launch_quant_v_int8_kernel: w_launch_quant_v_int8_kernel,
        launch_sage_attn_kernel: w_launch_sage_attn_kernel,
        sol_attn_plan: w_sol_attn_plan,
        sol_producer_begin: w_sol_producer_begin,
        sol_producer_chunk: w_sol_producer_chunk,
        launch_sol_attn_core: w_launch_sol_attn_core,
        launch_sol_attn: w_launch_sol_attn,
        launch_sol_attn_strided: w_launch_sol_attn_strided,
        spark_attn_workspace_bytes: w_spark_attn_workspace_bytes,
        launch_spark_attn_strided: w_launch_spark_attn_strided,
        dk_prewarm_ck_int8: w_dk_prewarm_ck_int8,
        dk_cast_f32_to_bf16: w_dk_cast_f32_to_bf16,
        dk_cast_bf16_to_f32: w_dk_cast_bf16_to_f32,
        dk_cast_f32_to_f16: w_dk_cast_f32_to_f16,
        dk_cast_f16_to_f32: w_dk_cast_f16_to_f32,
        dk_cast_f16_to_bf16: w_dk_cast_f16_to_bf16,
        dk_transpose_to_f32: w_dk_transpose_to_f32,
        dk_transpose_to_bf16: w_dk_transpose_to_bf16,
        dk_transpose_from_bf16: w_dk_transpose_from_bf16,
        dk_strided_rms_split_rope_bf16: w_dk_strided_rms_split_rope_bf16,
        dk_uniform_gated_residual_bf16: w_dk_uniform_gated_residual_bf16,
        dk_ltx_audio_patchify_to_bf16: w_dk_ltx_audio_patchify_to_bf16,
        dk_ltx_audio_unpatchify_from_bf16: w_dk_ltx_audio_unpatchify_from_bf16,
        dk_h3_patchify_video_to_f32: w_dk_h3_patchify_video_to_f32,
        dk_h3_unpatchify_neg_video_from_f32: w_dk_h3_unpatchify_neg_video_from_f32,
        dk_h3_pack_audio_to_f32: w_dk_h3_pack_audio_to_f32,
        dk_h3_unpack_neg_audio_from_f32: w_dk_h3_unpack_neg_audio_from_f32,
        dk_silu_f32: w_dk_silu_f32,
        dk_silu_bf16: w_dk_silu_bf16,
        dk_gelu_tanh_bf16: w_dk_gelu_tanh_bf16,
        dk_gelu_tanh_f16: w_dk_gelu_tanh_f16,
        dk_scale_shift_segmented_bf16: w_dk_scale_shift_segmented_bf16,
        dk_apply_head_sigmoid_gate_bf16: w_dk_apply_head_sigmoid_gate_bf16,
        dk_rope_per_head_bf16: w_dk_rope_per_head_bf16,
        dk_swiglu_bf16: w_dk_swiglu_bf16,
        dk_swiglu_f16: w_dk_swiglu_f16,
        dk_add_inplace_bf16: w_dk_add_inplace_bf16,
        dk_add_inplace_f16: w_dk_add_inplace_f16,
        dk_add_inplace_f32: w_dk_add_inplace_f32,
        dk_gated_residual_segmented_bf16: w_dk_gated_residual_segmented_bf16,
        dk_scaled_residual_f16: w_dk_scaled_residual_f16,
        dk_rms_norm_bf16: w_dk_rms_norm_bf16,
        dk_rms_norm_f16: w_dk_rms_norm_f16,
        dk_layer_norm_bf16: w_dk_layer_norm_bf16,
        dk_layer_norm_f16: w_dk_layer_norm_f16,
        dk_layer_norm_f32: w_dk_layer_norm_f32,
        dk_rms_adaln_segmented_bf16: w_dk_rms_adaln_segmented_bf16,
        dk_qk_rms_rope_split_half_bf16: w_dk_qk_rms_rope_split_half_bf16,
        dk_qk_rms_rope_split_half_f16: w_dk_qk_rms_rope_split_half_f16,
        dk_qk_rms_rope_split_half_f32: w_dk_qk_rms_rope_split_half_f32,
        dk_qk_rms_rope_split_half_f32_w16: w_dk_qk_rms_rope_split_half_f32_w16,
        dk_act_f32_split: w_dk_act_f32_split,
        dk_act_f32_to_scaled_f16: w_dk_act_f32_to_scaled_f16,
        dk_scale_rows_add_f32: w_dk_scale_rows_add_f32,
        dk_flash_attn_bf16: w_dk_flash_attn_bf16,
        dk_flash_attn_f16: w_dk_flash_attn_f16,
        dk_sdpa_f32: w_dk_sdpa_f32,
        dk_has_cute_fa2: w_dk_has_cute_fa2,
        dk_fa2_fwd: w_dk_fa2_fwd,
        dk_fa2_splitkv_scratch_bytes: w_dk_fa2_splitkv_scratch_bytes,
        dk_fa2_splitkv_decode: w_dk_fa2_splitkv_decode,
        dk_int8_gemv_convrot_fused: w_dk_int8_gemv_convrot_fused,
        dk_bf16_gemv_fused: w_dk_bf16_gemv_fused,
        dk_gemv_fused_f32: w_dk_gemv_fused_f32,
        dk_llm_embed_gather_bf16: w_dk_llm_embed_gather_bf16,
        dk_llm_embed_gather_bf16_table_f32: w_dk_llm_embed_gather_bf16_table_f32,
        dk_qk_rms_rope_decode_bf16: w_dk_qk_rms_rope_decode_bf16,
        dk_qkv_rms_rope_decode_f32_to_f16: w_dk_qkv_rms_rope_decode_f32_to_f16,
        dk_kv_cache_write_prefill_bf16: w_dk_kv_cache_write_prefill_bf16,
        dk_gqa_decode_fallback_bf16: w_dk_gqa_decode_fallback_bf16,
        dk_gqa_decode_fallback_f16: w_dk_gqa_decode_fallback_f16,
        dk_llm_decode_attn_f32: w_dk_llm_decode_attn_f32,
        dk_llm_sample_token_bf16: w_dk_llm_sample_token_bf16,
        dk_llm_sample_token_f32: w_dk_llm_sample_token_f32,
        dk_hadamard_quant_int8_bf16: w_dk_hadamard_quant_int8_bf16,
        dk_hadamard_quant_int8_f16: w_dk_hadamard_quant_int8_f16,
        dk_int8_dequant_epilogue_bf16: w_dk_int8_dequant_epilogue_bf16,
        dk_int8_dequant_epilogue_f16: w_dk_int8_dequant_epilogue_f16,
        dk_int8_embedding_gather_bf16: w_dk_int8_embedding_gather_bf16,
        dk_dequant_convrot_i8_to_f32: w_dk_dequant_convrot_i8_to_f32,
        dk_rotate_quant_f32_to_i8: w_dk_rotate_quant_f32_to_i8,
        dk_conv1d_f32: w_dk_conv1d_f32,
        dk_conv_transpose1d_f32: w_dk_conv_transpose1d_f32,
        dk_snake_f32: w_dk_snake_f32,
        dk_upsample1d_kaiser2x12_f32: w_dk_upsample1d_kaiser2x12_f32,
        dk_clamp_scale_f32: w_dk_clamp_scale_f32,
        dk_conv3d_f16: w_dk_conv3d_f16,
        dk_rms_rope_2x2_strided_bf16: w_dk_rms_rope_2x2_strided_bf16,
        dk_layernorm_adaln_bf16: w_dk_layernorm_adaln_bf16,
        dk_gated_residual_adaln_bf16: w_dk_gated_residual_adaln_bf16,
        dk_flux_mlp_act_strided_bf16: w_dk_flux_mlp_act_strided_bf16,
        dk_copy_2d_strided_bf16: w_dk_copy_2d_strided_bf16,
        dk_nchw_to_nhwc_bf16: w_dk_nchw_to_nhwc_bf16,
        dk_nhwc_bf16_to_nchw: w_dk_nhwc_bf16_to_nchw,
        dk_groupnorm_silu_nhwc_bf16: w_dk_groupnorm_silu_nhwc_bf16,
        dk_im2col_2d_slice_nhwc_bf16: w_dk_im2col_2d_slice_nhwc_bf16,
        dk_im2col_2d_nhwc_bf16: w_dk_im2col_2d_nhwc_bf16,
        dk_bias_add_residual_bf16: w_dk_bias_add_residual_bf16,
        dk_add_emb_nhwc_bf16: w_dk_add_emb_nhwc_bf16,
        dk_upsample2x_nearest_nhwc_bf16: w_dk_upsample2x_nearest_nhwc_bf16,
        dk_avgpool2x_nhwc_bf16: w_dk_avgpool2x_nhwc_bf16,
        dk_concat_last_dim_bf16: w_dk_concat_last_dim_bf16,
        dk_geglu_bf16: w_dk_geglu_bf16,
        dk_gelu_exact_bf16: w_dk_gelu_exact_bf16,
        dk_scale_bf16: w_dk_scale_bf16,
        dk_ad_bfsc_to_bsfc_pe_bf16: w_dk_ad_bfsc_to_bsfc_pe_bf16,
        dk_ad_bsfc_to_bfsc_bf16: w_dk_ad_bsfc_to_bfsc_bf16,
        dk_ad_gather_window_bf16: w_dk_ad_gather_window_bf16,
        dk_ad_scatter_add_window_f32: w_dk_ad_scatter_add_window_f32,
        dk_ad_finalize_window_bf16: w_dk_ad_finalize_window_bf16,
        dk_softmax_rows_bf16: w_dk_softmax_rows_bf16,
        dk_patchify_3d_to_bf16: w_dk_patchify_3d_to_bf16,
        dk_unpatchify_3d_from_bf16: w_dk_unpatchify_3d_from_bf16,
        dk_scale_bypass_lora_lanes_bf16: w_dk_scale_bypass_lora_lanes_bf16,
        dk_window_gather_nd: w_dk_window_gather_nd,
        dk_window_scatter_add_nd_f32: w_dk_window_scatter_add_nd_f32,
        dk_window_finalize_nd: w_dk_window_finalize_nd,
        dk_mgpu_allreduce_1cta_bf16: w_dk_mgpu_allreduce_1cta_bf16,
        dk_mgpu_system_barrier: w_dk_mgpu_system_barrier,
        dk_mgpu_reduce_peers_bf16: w_dk_mgpu_reduce_peers_bf16,
        dk_mgpu_bcast_sampled_token: w_dk_mgpu_bcast_sampled_token,
        dk_ulysses_scatter_seq_to_heads_p2p_bf16: w_dk_ulysses_scatter_seq_to_heads_p2p_bf16,
        dk_ulysses_scatter_heads_to_seq_p2p_bf16: w_dk_ulysses_scatter_heads_to_seq_p2p_bf16,
        dk_llm_embed_gather_fp8_bf16: w_dk_llm_embed_gather_fp8_bf16,
        dk_fp8_dequant_tile: w_dk_fp8_dequant_tile,
        dk_nvfp4_quant_act: w_dk_nvfp4_quant_act,
        dk_nvfp4_gemm: w_dk_nvfp4_gemm,
        dk_nvfp4_dequant_tile: w_dk_nvfp4_dequant_tile,
        dk_apply_prequant_or_smooth: w_dk_apply_prequant_or_smooth,
        dk_nvfp4_gemv_fused_bf16: w_dk_nvfp4_gemv_fused_bf16,
        dk_fp8_quant_act: w_dk_fp8_quant_act,
        dk_fp8_gemv_fused_bf16: w_dk_fp8_gemv_fused_bf16,
        dk_w4a8_gemv_i8act_bf16: w_dk_w4a8_gemv_i8act_bf16,
        dk_w4a8_unpack_i8_tile: w_dk_w4a8_unpack_i8_tile,
        dk_w4a8_mma_gemm: w_dk_w4a8_mma_gemm,
        dk_svd_residual_m1_bf16: w_dk_svd_residual_m1_bf16,
        dk_fp8_pvskip_attn_bf16: w_dk_fp8_pvskip_attn_bf16,
        dk_nvfp4_w4a16_mma_gemm: w_dk_nvfp4_w4a16_mma_gemm,
        dk_quantize_f32_to_nvfp4_hi_first: w_dk_quantize_f32_to_nvfp4_hi_first,
        dk_quantize_f32_to_w4a8_convrot256: w_dk_quantize_f32_to_w4a8_convrot256,
        dk_pdd_head_combine_f32: w_dk_pdd_head_combine_f32,
        dk_patchify_3d_ex_to_bf16: w_dk_patchify_3d_ex_to_bf16,
        dk_negate_inplace_any: w_dk_negate_inplace_any,
        dk_scaled_add_bf16: w_dk_scaled_add_bf16,
        dk_rms_modulate_bf16: w_dk_rms_modulate_bf16,
        dk_rms_tanh_gated_residual_bf16: w_dk_rms_tanh_gated_residual_bf16,
        dk_wan_rms_norm_nthwc_bf16: w_dk_wan_rms_norm_nthwc_bf16,
        dk_wan_causal_im2col_3d_slice_bf16: w_dk_wan_causal_im2col_3d_slice_bf16,
        dk_wan_time_upsample2x_interleave_bf16: w_dk_wan_time_upsample2x_interleave_bf16,
        dk_wan_avg_down_3d_bf16: w_dk_wan_avg_down_3d_bf16,
        dk_wan_dup_up_3d_bf16: w_dk_wan_dup_up_3d_bf16,
        dk_wan_ncthw_to_nthwc_patchify_bf16: w_dk_wan_ncthw_to_nthwc_patchify_bf16,
        dk_wan_nthwc_unpatchify_to_ncthw: w_dk_wan_nthwc_unpatchify_to_ncthw,
        dk_quick_gelu_bf16: w_dk_quick_gelu_bf16,
        dk_geglu_split_bf16: w_dk_geglu_split_bf16,
        dk_masked_biased_sdpa_bf16: w_dk_masked_biased_sdpa_bf16,
        dk_t5_rel_pos_bias_f32: w_dk_t5_rel_pos_bias_f32,
        dk_zero_masked_tail_bf16: w_dk_zero_masked_tail_bf16,
        dk_implicit_gemm_conv3d_causal_bf16: w_dk_implicit_gemm_conv3d_causal_bf16,
        dk_implicit_gemm_conv2d_nhwc_bf16: w_dk_implicit_gemm_conv2d_nhwc_bf16,
        dk_groupnorm_silu_inplace_nhwc_bf16: w_dk_groupnorm_silu_inplace_nhwc_bf16,
        dk_implicit_gemm_conv2d_takes_nhwc_bf16: w_dk_implicit_gemm_conv2d_takes_nhwc_bf16,
        dk_implicit_gemm_conv2d_up2x_nhwc_bf16: w_dk_implicit_gemm_conv2d_up2x_nhwc_bf16,
        dk_groupnorm_rows_sums_nhwc_bf16: w_dk_groupnorm_rows_sums_nhwc_bf16,
        dk_groupnorm_silu_rows_nhwc_bf16: w_dk_groupnorm_silu_rows_nhwc_bf16,
        dk_implicit_gemm_conv2d_rows_nhwc_bf16: w_dk_implicit_gemm_conv2d_rows_nhwc_bf16,
        dk_fused_qk_rms_rope_2x2_inplace_bf16: w_dk_fused_qk_rms_rope_2x2_inplace_bf16,
        dk_rms_tanh_resid_rms_modulate_bf16: w_dk_rms_tanh_resid_rms_modulate_bf16,
        dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16: w_dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16,
        dk_ad_ln_bfsc_to_bsfc_pe_bf16: w_dk_ad_ln_bfsc_to_bsfc_pe_bf16,
        dk_ad_bsfc_to_bfsc_add_bf16: w_dk_ad_bsfc_to_bfsc_add_bf16,
        dk_mxfp8_dequant_tile: w_dk_mxfp8_dequant_tile,
        dk_mxfp8_quantize_act_swizzled: w_dk_mxfp8_quantize_act_swizzled,
        dk_mxfp8_gemv_fused_bf16: w_dk_mxfp8_gemv_fused_bf16,
        dk_gguf_dequant_tile: w_dk_gguf_dequant_tile,
        dk_gguf_gemv_fused_bf16: w_dk_gguf_gemv_fused_bf16,
        dk_gguf_gemv_fused_f32: w_dk_gguf_gemv_fused_f32,
        dk_gguf_gemm_f32: w_dk_gguf_gemm_f32,
        dk_relu_bf16: w_dk_relu_bf16,
        dk_accum_modulated_control_bf16: w_dk_accum_modulated_control_bf16,
        dk_adain_spatial_blend_bf16: w_dk_adain_spatial_blend_bf16,
        dk_patchify_2d_nchw_f32: w_dk_patchify_2d_nchw_f32,
        dk_vision_act_f32: w_dk_vision_act_f32,
        dk_strided_sdpa_f32: w_dk_strided_sdpa_f32,
        dk_set_attention_workspace: w_dk_set_attention_workspace,
        dk_get_attention_workspace: w_dk_get_attention_workspace,
        dk_prewarm_cudnn_sdpa: w_dk_prewarm_cudnn_sdpa,
        dk_has_cudnn_sdpa: w_dk_has_cudnn_sdpa,
        dk_cudnn_version: w_dk_cudnn_version,
        dk_cudnn_sdpa_fwd: w_dk_cudnn_sdpa_fwd,
        dk_prewarm_fa_tma_ws: w_dk_prewarm_fa_tma_ws,
        dk_fa_tma_ws_fwd: w_dk_fa_tma_ws_fwd,
        dk_prewarm_sage3_nvfp4: w_dk_prewarm_sage3_nvfp4,
        dk_sage_int8_fp8: Some(dk_sage_int8_fp8),
        dk_ck_int8_partial_attn_bf16: Some(dk_ck_int8_partial_attn_bf16),
        dk_fa2_tiles_as: Some(dk_fa2_tiles_as),
        dk_has_sage3_nvfp4: w_dk_has_sage3_nvfp4,
        dk_sage3_nvfp4_scratch_bytes: w_dk_sage3_nvfp4_scratch_bytes,
        dk_sage3_nvfp4_attn_fwd: w_dk_sage3_nvfp4_attn_fwd,
        dk_cutlass_fallback_workspace_bytes: w_dk_cutlass_fallback_workspace_bytes,
        dk_cutlass_workspace_probe_begin: w_dk_cutlass_workspace_probe_begin,
        dk_cutlass_workspace_probe_end: w_dk_cutlass_workspace_probe_end,
        dk_dequant_convrot_i8_to_bf16: w_dk_dequant_convrot_i8_to_bf16,
        dk_rotate_quant_bf16_to_i8: w_dk_rotate_quant_bf16_to_i8,
        dk_vit_vae_post_quant_f16: w_dk_vit_vae_post_quant_f16,
        dk_vit_vae_gather_tiles_f16: w_dk_vit_vae_gather_tiles_f16,
        dk_vit_vae_pack_embed_tokens_f16: w_dk_vit_vae_pack_embed_tokens_f16,
        dk_vit_vae_unpatch_blend_tile_f16: w_dk_vit_vae_unpatch_blend_tile_f16,
        dk_fa2_fwd_lse: w_dk_fa2_fwd_lse,
        dk_lse_ring_update_bf16: w_dk_lse_ring_update_bf16,
        dk_p2p_pack_bf16_to_fp8: w_dk_p2p_pack_bf16_to_fp8,
        dk_p2p_unpack_fp8_to_bf16: w_dk_p2p_unpack_fp8_to_bf16,
        dk_ulysses_scatter_seq_to_heads_p2p_fp8: w_dk_ulysses_scatter_seq_to_heads_p2p_fp8,
        dk_ulysses_scatter_heads_to_seq_p2p_fp8: w_dk_ulysses_scatter_heads_to_seq_p2p_fp8,
        dk_mgpu_allreduce_1cta_f32_to_bf16: w_dk_mgpu_allreduce_1cta_f32_to_bf16,
        dk_mgpu_reduce_peers_f32_to_bf16: w_dk_mgpu_reduce_peers_f32_to_bf16,
        dk_llm_embed_gather_gguf_bf16: w_dk_llm_embed_gather_gguf_bf16,
        dk_llm_embed_gather_gguf_f32: w_dk_llm_embed_gather_gguf_f32,
    };
}

#[cfg(dk_rocm_kernels)]
mod rocm_ffi {
    use super::*;
    #[allow(improper_ctypes)]
    extern "C" {
        fn dk_rocm_k_launch_quantize_int8_rowwise_convrot64_kernel(input: *const c_void, output: *mut c_void, scales: *mut c_void, num_rows: i64, num_cols: i64, group_size: i32, input_dtype_code: i32, stochastic: bool, act_code: i32, seed: u64, act_weight: *const c_void, act_eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_cast_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_cast_f16_to_bf16(src: *const c_void, dst: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_transpose_to_f32(src: *const c_void, dst: *mut f32, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_transpose_to_bf16(src: *const c_void, dst: *mut c_void, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_transpose_from_bf16(src_bf16: *const c_void, dst: *mut c_void, rows: i64, cols: i64, out_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_strided_rms_split_rope_bf16(src: *const c_void, src_stride: i64, rms_w_bf16: *const c_void, cos_table: *const f32, sin_table: *const f32, dst: *mut c_void, rows: i64, dim: i64, heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_uniform_gated_residual_bf16(x: *mut c_void, branch: *const c_void, gate_bf16: *const c_void, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_ltx_audio_patchify_to_bf16(src: *const c_void, dst_bf16: *mut c_void, aud_t: i64, in_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_ltx_audio_unpatchify_from_bf16(src_bf16: *const c_void, dst: *mut c_void, aud_t: i64, out_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_h3_patchify_video_to_f32(src: *const c_void, dst_f32: *mut f32, vid_t: i32, orig_h: i32, orig_w: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_h3_unpatchify_neg_video_from_f32(src_f32: *const f32, dst: *mut c_void, vid_t: i32, orig_h: i32, orig_w: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_h3_pack_audio_to_f32(src: *const c_void, dst_f32: *mut f32, aud_t: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_h3_unpack_neg_audio_from_f32(src_f32: *const f32, dst: *mut c_void, aud_t: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_gelu_tanh_f16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_scale_shift_segmented_bf16(x: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_apply_head_sigmoid_gate_bf16(out: *mut c_void, gate_logits: *const c_void, rows: i64, heads: i32, head_dim: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_rope_per_head_bf16(x: *mut c_void, cos_table: *const f32, sin_table: *const f32, rows: i64, heads: i32, head_dim: i32, split_pe: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_swiglu_bf16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_swiglu_f16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_add_inplace_bf16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_add_inplace_f16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_gated_residual_segmented_bf16(x: *mut c_void, branch: *const c_void, gate_table: *const f32, seg_ids: *const i32, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_scaled_residual_f16(x: *mut c_void, branch: *const c_void, scale: *const f32, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_rms_norm_bf16(x: *const c_void, w_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_rms_norm_f16(x: *const c_void, w_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_layer_norm_bf16(x: *const c_void, w_bf16: *const c_void, b_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_layer_norm_f16(x: *const c_void, w_f16: *const c_void, b_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_layer_norm_f32(x: *const f32, w: *const f32, b: *const f32, out: *mut f32, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_rms_adaln_segmented_bf16(x: *const c_void, norm_w_bf16: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, eps: f32, out_is_f32: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_qk_rms_rope_split_half_bf16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_qk_rms_rope_split_half_f16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_qk_rms_rope_split_half_f32(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_flash_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32;
        fn dk_rocm_k_dk_flash_attn_f16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32;
        fn dk_rocm_k_dk_sdpa_f32(q: *const f32, k: *const f32, v: *const f32, out: *mut f32, b: i32, h: i32, s: i32, dh: i32, is_causal: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_fa2_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool;
        fn dk_rocm_k_launch_cutlass_int8_dequant(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool;
        fn dk_rocm_k_launch_cutlass_int8_dequant_residual(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, rscale: *const c_void, resid: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool;
        fn dk_rocm_k_dk_int8_gemv_convrot_fused(input: *const c_void, input_dtype_code: i32, act_code: i32, act_weight: *const c_void, act_eps: f32, weight: *const c_void, weight_scales: *const c_void, bias: *const c_void, has_bias: bool, output: *mut c_void, output_dtype_code: i32, n: i64, k: i64, weight_scale_size: i64, residual: *const c_void, stream: *mut c_void) -> bool;
        fn dk_rocm_k_dk_bf16_gemv_fused(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_llm_embed_gather_bf16(weight: *const c_void, w_scales: *const f32, w_scale_is_scalar: i32, is_int8: i32, convrot_group_size: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_qk_rms_rope_decode_bf16(q_ptr: *mut c_void, k_ptr: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_kv_cache_write_prefill_bf16(k_src: *const c_void, v_src: *const c_void, src_row_stride: i64, k_cache: *mut c_void, v_cache: *mut c_void, start_pos: i32, seq_len: i32, kv_width: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_gqa_decode_fallback_bf16(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_llm_sample_token_bf16(logits_bf16: *const c_void, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_hadamard_quant_int8_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_hadamard_quant_int8_f16(x_f16: *const c_void, rms_w_f16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_int8_dequant_epilogue_bf16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_int8_dequant_epilogue_f16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_int8_embedding_gather_bf16(weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids: *const i64, out_bf16: *mut c_void, num_tokens: i64, dim: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_dequant_convrot_i8_to_f32(q_weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, out_f32: *mut f32, n: i64, k: i64, group_size: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_rotate_quant_f32_to_i8(w_f32: *const f32, q_out: *mut i8, w_scales: *mut f32, n: i64, k: i64, group_size: i32, sr_seed: u64, stream: *mut c_void);
        fn dk_rocm_k_dk_conv1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad_left: i32, dilation: i32, groups: i32, pad_mode: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_conv_transpose1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad: i32, groups: i32, scale_mul: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_snake_f32(x: *const f32, alpha: *const f32, beta: *const f32, out: *mut f32, b: i32, c: i32, l: i32, is_log: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_upsample1d_kaiser2x12_f32(x: *const f32, filter12: *const f32, out: *mut f32, b: i32, c: i32, lin: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_clamp_scale_f32(x: *mut f32, scale: f32, lo: f32, hi: f32, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_conv3d_f16(x: *const c_void, weight: *const c_void, bias: *const c_void, out: *mut c_void, b: i32, cin: i32, tin: i32, hin: i32, win: i32, cout: i32, tout: i32, hout: i32, wout: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, front_pad_t: i32, pad_h_top: i32, pad_w_left: i32, reflect_spatial: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_rms_rope_2x2_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, heads: i32, head_dim: i32, norm_mode: i32, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_layernorm_adaln_bf16(x_bf16: *const c_void, norm_w_bf16: *const c_void, norm_b_bf16: *const c_void, shift_bf16: *const c_void, shift_b_stride: i64, shift_s_stride: i64, scale_bf16: *const c_void, scale_b_stride: i64, scale_s_stride: i64, base_shift_bf16: *const c_void, base_scale_bf16: *const c_void, mod_s: i32, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_gated_residual_adaln_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, branch_b_stride: i64, branch_s_stride: i64, gate_bf16: *const c_void, gate_b_stride: i64, gate_s_stride: i64, base_gate_bf16: *const c_void, mod_s: i32, b_count: i32, s_count: i32, dim: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_flux_mlp_act_strided_bf16(src_bf16: *const c_void, src_row_stride: i64, dst_bf16: *mut c_void, dst_row_stride: i64, rows: i64, mlp_hidden_dim: i32, act_type: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_copy_2d_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, cols: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_nchw_to_nhwc_bf16(src: *const c_void, dst_bf16: *mut c_void, n: i32, c: i32, hw: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_nhwc_bf16_to_nchw(src_bf16: *const c_void, dst: *mut c_void, n: i32, c: i32, hw: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_groupnorm_silu_nhwc_bf16(x_bf16: *const c_void, w_f32: *const f32, b_f32: *const f32, out_bf16: *mut c_void, n: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_im2col_2d_slice_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, row_offset: i64, row_count: i64, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_im2col_2d_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_bias_add_residual_bf16(y_bf16: *mut c_void, bias_f32: *const f32, resid_bf16: *const c_void, rows: i64, cols: i32, resid_scale: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_add_emb_nhwc_bf16(h_bf16: *mut c_void, emb_bf16: *const c_void, n: i32, n_emb: i32, hw: i32, c: i32, is_scale_shift: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_upsample2x_nearest_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_avgpool2x_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_concat_last_dim_bf16(a_bf16: *const c_void, c_a: i32, b_bf16: *const c_void, c_b: i32, out_bf16: *mut c_void, rows: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_geglu_bf16(proj_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, dim: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_gelu_exact_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_scale_bf16(x_bf16: *mut c_void, scale: f32, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_ad_bfsc_to_bsfc_pe_bf16(src_bf16: *const c_void, pe_f32: *const f32, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_ad_bsfc_to_bfsc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_ad_gather_window_bf16(src_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, dst_sub_bf16: *mut c_void, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_ad_scatter_add_window_f32(sub_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, weights_f32: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_ad_finalize_window_bf16(acc_val_f32: *const f32, acc_w_f32: *const f32, dst_bfsc_bf16: *mut c_void, b_cond: i32, full_f: i32, s_c: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_softmax_rows_bf16(x_bf16: *mut c_void, rows: i32, cols: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_patchify_3d_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_unpatchify_3d_from_bf16(src_bf16: *const c_void, src_b_stride: i64, dst: *mut c_void, b_count: i32, c_out: i32, f_out: i32, h_out: i32, w_out: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_scale_bypass_lora_lanes_bf16(mid_bf16: *mut c_void, d_hook_scales: *const f32, adapter_ids: *const i32, spatial_mask: *const f32, b_lanes: i32, s_tokens: i32, rank_sum: i32, num_adapters: i32, mask_has_lane_dim: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_window_gather_nd(src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_window_scatter_add_nd_f32(sub_src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, t_weights: *const f32, h_weights: *const f32, w_weights: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_t_raw: i32, t_skip_front: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_window_finalize_nd(acc_val_f32: *const f32, acc_w_f32: *const f32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_mgpu_allreduce_1cta_bf16(local_src: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, ring_bases_host: *const *mut c_void, local_seq_dev: *mut u64, ready_flags_dev: *mut u64, ack_flags_dev: *mut u64, rank: i32, world_size: i32, slot_stride_elems: i32, count: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_mgpu_system_barrier(local_seq_dev: *mut u64, ready_flags_dev: *mut u64, rank: i32, world_size: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_mgpu_reduce_peers_bf16(peer_srcs_host: *const *mut c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, world_size: i32, count: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_mgpu_bcast_sampled_token(cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, tok_ring_dev: *mut i32, local_tok_seq_dev: *mut u64, tok_ready_flag_dev: *mut u64, rank: i32, max_steps: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_ulysses_scatter_seq_to_heads_p2p_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, peer_recv_bufs_host: *const *mut c_void, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_ulysses_scatter_heads_to_seq_p2p_bf16(local_attn_bf16: *const c_void, peer_out_bufs_host: *const *mut c_void, dst_b_stride: i64, dst_s_stride: i64, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_llm_embed_gather_fp8_bf16(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_fp8_dequant_tile(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_nvfp4_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_act_out: *mut c_void, q_fp4_out: *mut u8, sfa_ue4m3_out: *mut u8, act_scale2_out: *mut f32, m_real: i64, m_pad: i64, k: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_nvfp4_gemm(a_fp4: *const u8, b_fp4: *const u8, sfa_ue4m3: *const u8, sfb_ue4m3: *const u8, act_scale2: *const f32, w_scale2: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m_real: i64, m_pad: i64, n: i64, k: i64, epilogue_mode: i32, stream: *mut c_void) -> bool;
        fn dk_rocm_k_dk_nvfp4_dequant_tile(w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_apply_prequant_or_smooth(x_in: *const c_void, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_out: *mut c_void, dtype_code: i32, rows: i64, k: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_nvfp4_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, pre_quant_scale_bf16: *const c_void, smooth_scale_bf16: *const c_void, x_act_out_bf16: *mut c_void, w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_fp8_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, d_static_input_scale: *const f32, act_cache_scratch: *mut c_void, q_fp8_out: *mut u8, d_scale_out: *mut f32, m: i64, k: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_fp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_w4a8_gemv_i8act_bf16(q_act_i8: *const i8, d_row_scale: *const f32, w_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, group_size: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_w4a8_unpack_i8_tile(w_q4: *const u8, s_rel_e4m3: *const u8, codebook16: *const f32, out_i8_tile: *mut i8, row_offset: i64, row_count: i64, k: i64, group_size: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_svd_residual_m1_bf16(x_act_bf16: *const c_void, down_bf16: *const c_void, up_bf16: *const c_void, mid_f32_scratch: *mut f32, y_inout_bf16: *mut c_void, n: i32, k: i32, r: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_quantize_f32_to_nvfp4_hi_first(w_f32: *const f32, per_tensor_scale: f32, q_hi_first_out: *mut u8, scale_unsw_out: *mut u8, n: i64, k: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_quantize_f32_to_w4a8_convrot256(w_f32: *const f32, codebook16: *const f32, q_w4_out: *mut u8, s_rel_e4m3_out: *mut u8, s_channel_out: *mut f32, w_rot_scratch: *mut f32, n: i64, k: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_pdd_head_combine_f32(raw_pdd: *const f32, out_f32: *mut f32, rows: i64, pdd_steps: i32, patch_dim: i32, host_weights8: *const f32, stream: *mut c_void);
        fn dk_rocm_k_dk_patchify_3d_ex_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_negate_inplace_any(dst: *mut c_void, n: i64, dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_scaled_add_bf16(dst: *mut c_void, src: *const c_void, scale: f32, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_rms_modulate_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_rms_tanh_gated_residual_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_wan_rms_norm_nthwc_bf16(x_bf16: *const c_void, gamma_f32: *const f32, out_bf16: *mut c_void, rows: i64, c: i32, apply_silu: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_wan_causal_im2col_3d_slice_bf16(x_bf16: *const c_void, t_x: i32, cache_bf16: *const c_void, t_cache: i32, col_bf16: *mut c_void, row_offset: i64, row_count: i64, t_pad_zeros: i32, h_in: i32, w_in: i32, c_in: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_wan_time_upsample2x_interleave_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, hw: i32, c: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_wan_avg_down_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, add_to_dst: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_wan_dup_up_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, first_chunk: i32, add_to_dst: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_wan_ncthw_to_nthwc_patchify_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, t_len: i32, h_in: i32, w_in: i32, patch_size: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_wan_nthwc_unpatchify_to_ncthw(src_bf16: *const c_void, dst: *mut c_void, b_count: i32, c_out: i32, t_len: i32, h_p: i32, w_p: i32, patch_size: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_quick_gelu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_geglu_split_bf16(wi0_wi1_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, ff_dim: i32, act_mode: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_masked_biased_sdpa_bf16(q_bf16: *const c_void, q_s_stride: i64, k_bf16: *const c_void, k_s_stride: i64, v_bf16: *const c_void, v_s_stride: i64, bias_f32: *const f32, bias_heads: i32, valid_lens_dev: *const i32, out_bf16: *mut c_void, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_t5_rel_pos_bias_f32(rel_table_f32: *const f32, out_bias_f32: *mut f32, s_len: i32, heads: i32, num_buckets: i32, max_distance: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_zero_masked_tail_bf16(x_bf16: *mut c_void, valid_lens_dev: *const i32, b_count: i32, s_len: i32, dim: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_fused_qk_rms_rope_2x2_inplace_bf16(qkv_bf16: *mut c_void, qkv_b_stride: i64, qkv_s_stride: i64, k_elem_offset: i32, k_compact_out_bf16: *mut c_void, q_rms_w_bf16: *const c_void, k_rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, b_count: i32, s_count: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_rms_tanh_resid_rms_modulate_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, res_rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, mod_rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, mod_out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(txt_qkv_bf16: *const c_void, txt_b_stride: i64, txt_s_stride: i64, txt_q_w_bf16: *const c_void, txt_k_w_bf16: *const c_void, pe_txt: *const f32, img_qkv_bf16: *const c_void, img_b_stride: i64, img_s_stride: i64, img_q_w_bf16: *const c_void, img_k_w_bf16: *const c_void, pe_img: *const f32, freqs_b: i32, rot_pairs: i32, joint_q_bf16: *mut c_void, joint_k_bf16: *mut c_void, joint_v_bf16: *mut c_void, joint_b_stride: i64, b_count: i32, s_txt: i32, s_img: i32, num_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_ad_ln_bfsc_to_bsfc_pe_bf16(src_bfsc_bf16: *const c_void, ln_w_bf16: *const c_void, ln_b_bf16: *const c_void, pe_f32: *const f32, dst_bsfc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_ad_bsfc_to_bfsc_add_bf16(src_bsfc_bf16: *const c_void, dst_bfsc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_mxfp8_dequant_tile(w_e4m3: *const u8, scale_e8m0: *const u8, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_mxfp8_quantize_act_swizzled(x_in: *const c_void, dtype_code: i32, act_mode: i32, q_fp8_out: *mut u8, scale_swiz_out: *mut u8, m_rows: i64, k_cols: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_mxfp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_e4m3: *const u8, scale_e8m0: *const u8, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_gguf_dequant_tile(raw_blocks: *const u8, ggml_type: u32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) -> bool;
        fn dk_rocm_k_dk_gguf_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool;
        fn dk_rocm_k_dk_relu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_rocm_k_dk_accum_modulated_control_bf16(src_bf16: *const c_void, src_b_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_tok_offset: i64, d_lane_frame_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, src_b: i32, f: i32, h_dst: i32, w_dst: i32, c: i32, mask_f: i32, h_mask: i32, w_mask: i32, accumulate: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_adain_spatial_blend_bf16(x_bf16: *mut c_void, x_b_stride: i64, ref_bf16: *const c_void, ref_b_stride: i64, d_lane_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, ref_b: i32, h_dst: i32, w_dst: i32, s_ref: i32, c: i32, h_mask: i32, w_mask: i32, eps: f32, stream: *mut c_void);
        fn dk_rocm_k_dk_patchify_2d_nchw_f32(src_nchw: *const f32, dst_patches: *mut f32, b_count: i32, c_in: i32, h_in: i32, w_in: i32, patch_size: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_vision_act_f32(x: *const f32, out: *mut f32, n: i64, act_mode: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_strided_sdpa_f32(q: *const f32, q_s_stride: i64, k: *const f32, k_s_stride: i64, v: *const f32, v_s_stride: i64, out: *mut f32, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void);
        fn dk_rocm_k_dk_set_attention_workspace(ptr: *mut c_void, cap_bytes: usize);
        fn dk_rocm_k_dk_get_attention_workspace(out_ptr: *mut *mut c_void, out_cap_bytes: *mut usize);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_quantize_int8_rowwise_convrot64_kernel(input: *const c_void, output: *mut c_void, scales: *mut c_void, num_rows: i64, num_cols: i64, group_size: i32, input_dtype_code: i32, stochastic: bool, act_code: i32, seed: u64, act_weight: *const c_void, act_eps: f32, stream: *mut c_void) { dk_rocm_k_launch_quantize_int8_rowwise_convrot64_kernel(input, output, scales, num_rows, num_cols, group_size, input_dtype_code, stochastic, act_code, seed, act_weight, act_eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) { dk_rocm_k_dk_cast_f32_to_bf16(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) { dk_rocm_k_dk_cast_bf16_to_f32(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) { dk_rocm_k_dk_cast_f32_to_f16(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) { dk_rocm_k_dk_cast_f16_to_f32(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f16_to_bf16(src: *const c_void, dst: *mut c_void, n: i64, stream: *mut c_void) { dk_rocm_k_dk_cast_f16_to_bf16(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_transpose_to_f32(src: *const c_void, dst: *mut f32, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_transpose_to_f32(src, dst, rows, cols, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_transpose_to_bf16(src: *const c_void, dst: *mut c_void, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_transpose_to_bf16(src, dst, rows, cols, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_transpose_from_bf16(src_bf16: *const c_void, dst: *mut c_void, rows: i64, cols: i64, out_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_transpose_from_bf16(src_bf16, dst, rows, cols, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_strided_rms_split_rope_bf16(src: *const c_void, src_stride: i64, rms_w_bf16: *const c_void, cos_table: *const f32, sin_table: *const f32, dst: *mut c_void, rows: i64, dim: i64, heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_strided_rms_split_rope_bf16(src, src_stride, rms_w_bf16, cos_table, sin_table, dst, rows, dim, heads, head_dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_uniform_gated_residual_bf16(x: *mut c_void, branch: *const c_void, gate_bf16: *const c_void, rows: i64, dim: i64, stream: *mut c_void) { dk_rocm_k_dk_uniform_gated_residual_bf16(x, branch, gate_bf16, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ltx_audio_patchify_to_bf16(src: *const c_void, dst_bf16: *mut c_void, aud_t: i64, in_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_ltx_audio_patchify_to_bf16(src, dst_bf16, aud_t, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ltx_audio_unpatchify_from_bf16(src_bf16: *const c_void, dst: *mut c_void, aud_t: i64, out_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_ltx_audio_unpatchify_from_bf16(src_bf16, dst, aud_t, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_patchify_video_to_f32(src: *const c_void, dst_f32: *mut f32, vid_t: i32, orig_h: i32, orig_w: i32, in_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_h3_patchify_video_to_f32(src, dst_f32, vid_t, orig_h, orig_w, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_unpatchify_neg_video_from_f32(src_f32: *const f32, dst: *mut c_void, vid_t: i32, orig_h: i32, orig_w: i32, out_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_h3_unpatchify_neg_video_from_f32(src_f32, dst, vid_t, orig_h, orig_w, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_pack_audio_to_f32(src: *const c_void, dst_f32: *mut f32, aud_t: i32, in_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_h3_pack_audio_to_f32(src, dst_f32, aud_t, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_unpack_neg_audio_from_f32(src_f32: *const f32, dst: *mut c_void, aud_t: i32, out_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_h3_unpack_neg_audio_from_f32(src_f32, dst, aud_t, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void) { dk_rocm_k_dk_silu_f32(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) { dk_rocm_k_dk_silu_bf16(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) { dk_rocm_k_dk_gelu_tanh_bf16(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gelu_tanh_f16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) { dk_rocm_k_dk_gelu_tanh_f16(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scale_shift_segmented_bf16(x: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, stream: *mut c_void) { dk_rocm_k_dk_scale_shift_segmented_bf16(x, shift_table, scale_table, seg_ids, out, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_apply_head_sigmoid_gate_bf16(out: *mut c_void, gate_logits: *const c_void, rows: i64, heads: i32, head_dim: i32, stream: *mut c_void) { dk_rocm_k_dk_apply_head_sigmoid_gate_bf16(out, gate_logits, rows, heads, head_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rope_per_head_bf16(x: *mut c_void, cos_table: *const f32, sin_table: *const f32, rows: i64, heads: i32, head_dim: i32, split_pe: i32, stream: *mut c_void) { dk_rocm_k_dk_rope_per_head_bf16(x, cos_table, sin_table, rows, heads, head_dim, split_pe, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_swiglu_bf16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void) { dk_rocm_k_dk_swiglu_bf16(x, out, rows, half_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_swiglu_f16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void) { dk_rocm_k_dk_swiglu_f16(x, out, rows, half_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_inplace_bf16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void) { dk_rocm_k_dk_add_inplace_bf16(dst, src, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_inplace_f16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void) { dk_rocm_k_dk_add_inplace_f16(dst, src, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void) { dk_rocm_k_dk_add_inplace_f32(dst, src, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gated_residual_segmented_bf16(x: *mut c_void, branch: *const c_void, gate_table: *const f32, seg_ids: *const i32, rows: i64, dim: i64, stream: *mut c_void) { dk_rocm_k_dk_gated_residual_segmented_bf16(x, branch, gate_table, seg_ids, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scaled_residual_f16(x: *mut c_void, branch: *const c_void, scale: *const f32, rows: i64, dim: i64, stream: *mut c_void) { dk_rocm_k_dk_scaled_residual_f16(x, branch, scale, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_norm_bf16(x: *const c_void, w_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void) { dk_rocm_k_dk_rms_norm_bf16(x, w_bf16, out, rows, dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_norm_f16(x: *const c_void, w_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void) { dk_rocm_k_dk_rms_norm_f16(x, w_f16, out, rows, dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layer_norm_bf16(x: *const c_void, w_bf16: *const c_void, b_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_layer_norm_bf16(x, w_bf16, b_bf16, out, rows, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layer_norm_f16(x: *const c_void, w_f16: *const c_void, b_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_layer_norm_f16(x, w_f16, b_f16, out, rows, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layer_norm_f32(x: *const f32, w: *const f32, b: *const f32, out: *mut f32, rows: i64, dim: i64, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_layer_norm_f32(x, w, b, out, rows, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_adaln_segmented_bf16(x: *const c_void, norm_w_bf16: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, eps: f32, out_is_f32: i32, stream: *mut c_void) { dk_rocm_k_dk_rms_adaln_segmented_bf16(x, norm_w_bf16, shift_table, scale_table, seg_ids, out, rows, dim, eps, out_is_f32, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_qk_rms_rope_split_half_bf16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_rocm_k_dk_qk_rms_rope_split_half_bf16(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_qk_rms_rope_split_half_f16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_rocm_k_dk_qk_rms_rope_split_half_f16(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream) }
    unsafe fn w_dk_qk_rms_rope_split_half_f32(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_rocm_k_dk_qk_rms_rope_split_half_f32(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_flash_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32 { dk_rocm_k_dk_flash_attn_bf16(q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b, sq, skv, hq, hkv, head_dim, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_flash_attn_f16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32 { dk_rocm_k_dk_flash_attn_f16(q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b, sq, skv, hq, hkv, head_dim, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_sdpa_f32(q: *const f32, k: *const f32, v: *const f32, out: *mut f32, b: i32, h: i32, s: i32, dh: i32, is_causal: i32, stream: *mut c_void) { dk_rocm_k_dk_sdpa_f32(q, k, v, out, b, h, s, dh, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fa2_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool { dk_rocm_k_dk_fa2_fwd(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, b, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_cutlass_int8_dequant(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool { dk_rocm_k_launch_cutlass_int8_dequant(a, b, xs, ws, bias, d, m, n, k, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_cutlass_int8_dequant_residual(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, rscale: *const c_void, resid: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool { dk_rocm_k_launch_cutlass_int8_dequant_residual(a, b, xs, ws, bias, rscale, resid, d, m, n, k, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_gemv_convrot_fused(input: *const c_void, input_dtype_code: i32, act_code: i32, act_weight: *const c_void, act_eps: f32, weight: *const c_void, weight_scales: *const c_void, bias: *const c_void, has_bias: bool, output: *mut c_void, output_dtype_code: i32, n: i64, k: i64, weight_scale_size: i64, residual: *const c_void, stream: *mut c_void) -> bool { dk_rocm_k_dk_int8_gemv_convrot_fused(input, input_dtype_code, act_code, act_weight, act_eps, weight, weight_scales, bias, has_bias, output, output_dtype_code, n, k, weight_scale_size, residual, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_bf16_gemv_fused(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_rocm_k_dk_bf16_gemv_fused(x_bf16, rms_w_bf16, rms_eps, weight_bf16, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_embed_gather_bf16(weight: *const c_void, w_scales: *const f32, w_scale_is_scalar: i32, is_int8: i32, convrot_group_size: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) { dk_rocm_k_dk_llm_embed_gather_bf16(weight, w_scales, w_scale_is_scalar, is_int8, convrot_group_size, token_ids_dev, out_bf16, num_tokens, vocab_size, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_qk_rms_rope_decode_bf16(q_ptr: *mut c_void, k_ptr: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_rocm_k_dk_qk_rms_rope_decode_bf16(q_ptr, k_ptr, q_norm_w, k_norm_w, cos_table, sin_table, cache_pos_dev, h_q, h_k, head_dim, max_seq_len, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_kv_cache_write_prefill_bf16(k_src: *const c_void, v_src: *const c_void, src_row_stride: i64, k_cache: *mut c_void, v_cache: *mut c_void, start_pos: i32, seq_len: i32, kv_width: i32, stream: *mut c_void) { dk_rocm_k_dk_kv_cache_write_prefill_bf16(k_src, v_src, src_row_stride, k_cache, v_cache, start_pos, seq_len, kv_width, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gqa_decode_fallback_bf16(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void) { dk_rocm_k_dk_gqa_decode_fallback_bf16(q, k_cache, v_cache, k_new, v_new, cache_pos_dev, out, max_kv_len, hq, hkv, head_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_sample_token_bf16(logits_bf16: *const c_void, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void) { dk_rocm_k_dk_llm_sample_token_bf16(logits_bf16, sampler_scratch_dev, cur_tok_dev, gen_ids_dev, step_idx_dev, cache_pos_dev, rng_state_dev, vocab_size, max_steps, do_sample, temperature, top_k, top_p, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_hadamard_quant_int8_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void) { dk_rocm_k_dk_hadamard_quant_int8_bf16(x_bf16, rms_w_bf16, q_out, row_scales, m, k, group_size, act_mode, rms_eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_hadamard_quant_int8_f16(x_f16: *const c_void, rms_w_f16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void) { dk_rocm_k_dk_hadamard_quant_int8_f16(x_f16, rms_w_f16, q_out, row_scales, m, k, group_size, act_mode, rms_eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_dequant_epilogue_bf16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void) { dk_rocm_k_dk_int8_dequant_epilogue_bf16(c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32, residual, gate_or_scale, seg_ids, out, m, n, epilogue_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_dequant_epilogue_f16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void) { dk_rocm_k_dk_int8_dequant_epilogue_f16(c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32, residual, gate_or_scale, seg_ids, out, m, n, epilogue_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_embedding_gather_bf16(weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids: *const i64, out_bf16: *mut c_void, num_tokens: i64, dim: i64, stream: *mut c_void) { dk_rocm_k_dk_int8_embedding_gather_bf16(weight, w_scales, w_scale_is_scalar, token_ids, out_bf16, num_tokens, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_dequant_convrot_i8_to_f32(q_weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, out_f32: *mut f32, n: i64, k: i64, group_size: i32, stream: *mut c_void) { dk_rocm_k_dk_dequant_convrot_i8_to_f32(q_weight, w_scales, w_scale_is_scalar, out_f32, n, k, group_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rotate_quant_f32_to_i8(w_f32: *const f32, q_out: *mut i8, w_scales: *mut f32, n: i64, k: i64, group_size: i32, sr_seed: u64, stream: *mut c_void) { dk_rocm_k_dk_rotate_quant_f32_to_i8(w_f32, q_out, w_scales, n, k, group_size, sr_seed, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_conv1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad_left: i32, dilation: i32, groups: i32, pad_mode: i32, stream: *mut c_void) { dk_rocm_k_dk_conv1d_f32(x, weight, bias, out, b, cin, lin, cout, lout, k, stride, pad_left, dilation, groups, pad_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_conv_transpose1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad: i32, groups: i32, scale_mul: f32, stream: *mut c_void) { dk_rocm_k_dk_conv_transpose1d_f32(x, weight, bias, out, b, cin, lin, cout, lout, k, stride, pad, groups, scale_mul, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_snake_f32(x: *const f32, alpha: *const f32, beta: *const f32, out: *mut f32, b: i32, c: i32, l: i32, is_log: i32, stream: *mut c_void) { dk_rocm_k_dk_snake_f32(x, alpha, beta, out, b, c, l, is_log, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_upsample1d_kaiser2x12_f32(x: *const f32, filter12: *const f32, out: *mut f32, b: i32, c: i32, lin: i32, stream: *mut c_void) { dk_rocm_k_dk_upsample1d_kaiser2x12_f32(x, filter12, out, b, c, lin, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_clamp_scale_f32(x: *mut f32, scale: f32, lo: f32, hi: f32, n: i64, stream: *mut c_void) { dk_rocm_k_dk_clamp_scale_f32(x, scale, lo, hi, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_conv3d_f16(x: *const c_void, weight: *const c_void, bias: *const c_void, out: *mut c_void, b: i32, cin: i32, tin: i32, hin: i32, win: i32, cout: i32, tout: i32, hout: i32, wout: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, front_pad_t: i32, pad_h_top: i32, pad_w_left: i32, reflect_spatial: i32, stream: *mut c_void) { dk_rocm_k_dk_conv3d_f16(x, weight, bias, out, b, cin, tin, hin, win, cout, tout, hout, wout, kt, kh, kw, st, sh, sw, front_pad_t, pad_h_top, pad_w_left, reflect_spatial, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_rope_2x2_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, heads: i32, head_dim: i32, norm_mode: i32, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_rms_rope_2x2_strided_bf16(src_bf16, src_b_stride, src_s_stride, rms_w_bf16, freqs_2x2, freqs_b, rot_pairs, dst_bf16, dst_b_stride, dst_s_stride, b_count, s_count, heads, head_dim, norm_mode, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layernorm_adaln_bf16(x_bf16: *const c_void, norm_w_bf16: *const c_void, norm_b_bf16: *const c_void, shift_bf16: *const c_void, shift_b_stride: i64, shift_s_stride: i64, scale_bf16: *const c_void, scale_b_stride: i64, scale_s_stride: i64, base_shift_bf16: *const c_void, base_scale_bf16: *const c_void, mod_s: i32, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_layernorm_adaln_bf16(x_bf16, norm_w_bf16, norm_b_bf16, shift_bf16, shift_b_stride, shift_s_stride, scale_bf16, scale_b_stride, scale_s_stride, base_shift_bf16, base_scale_bf16, mod_s, out_bf16, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gated_residual_adaln_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, branch_b_stride: i64, branch_s_stride: i64, gate_bf16: *const c_void, gate_b_stride: i64, gate_s_stride: i64, base_gate_bf16: *const c_void, mod_s: i32, b_count: i32, s_count: i32, dim: i32, stream: *mut c_void) { dk_rocm_k_dk_gated_residual_adaln_bf16(x_bf16, branch_bf16, branch_b_stride, branch_s_stride, gate_bf16, gate_b_stride, gate_s_stride, base_gate_bf16, mod_s, b_count, s_count, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_flux_mlp_act_strided_bf16(src_bf16: *const c_void, src_row_stride: i64, dst_bf16: *mut c_void, dst_row_stride: i64, rows: i64, mlp_hidden_dim: i32, act_type: i32, stream: *mut c_void) { dk_rocm_k_dk_flux_mlp_act_strided_bf16(src_bf16, src_row_stride, dst_bf16, dst_row_stride, rows, mlp_hidden_dim, act_type, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_copy_2d_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, cols: i32, stream: *mut c_void) { dk_rocm_k_dk_copy_2d_strided_bf16(src_bf16, src_b_stride, src_s_stride, dst_bf16, dst_b_stride, dst_s_stride, b_count, s_count, cols, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nchw_to_nhwc_bf16(src: *const c_void, dst_bf16: *mut c_void, n: i32, c: i32, hw: i32, in_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_nchw_to_nhwc_bf16(src, dst_bf16, n, c, hw, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nhwc_bf16_to_nchw(src_bf16: *const c_void, dst: *mut c_void, n: i32, c: i32, hw: i32, out_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_nhwc_bf16_to_nchw(src_bf16, dst, n, c, hw, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_groupnorm_silu_nhwc_bf16(x_bf16: *const c_void, w_f32: *const f32, b_f32: *const f32, out_bf16: *mut c_void, n: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void) { dk_rocm_k_dk_groupnorm_silu_nhwc_bf16(x_bf16, w_f32, b_f32, out_bf16, n, hw, c, num_groups, eps, apply_silu, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_im2col_2d_slice_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, row_offset: i64, row_count: i64, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) { dk_rocm_k_dk_im2col_2d_slice_nhwc_bf16(x_bf16, col_bf16, row_offset, row_count, h_in, w_in, c_in, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_im2col_2d_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) { dk_rocm_k_dk_im2col_2d_nhwc_bf16(x_bf16, col_bf16, n, h_in, w_in, c_in, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_bias_add_residual_bf16(y_bf16: *mut c_void, bias_f32: *const f32, resid_bf16: *const c_void, rows: i64, cols: i32, resid_scale: f32, stream: *mut c_void) { dk_rocm_k_dk_bias_add_residual_bf16(y_bf16, bias_f32, resid_bf16, rows, cols, resid_scale, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_emb_nhwc_bf16(h_bf16: *mut c_void, emb_bf16: *const c_void, n: i32, n_emb: i32, hw: i32, c: i32, is_scale_shift: i32, stream: *mut c_void) { dk_rocm_k_dk_add_emb_nhwc_bf16(h_bf16, emb_bf16, n, n_emb, hw, c, is_scale_shift, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_upsample2x_nearest_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void) { dk_rocm_k_dk_upsample2x_nearest_nhwc_bf16(src_bf16, dst_bf16, n, h_in, w_in, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_avgpool2x_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void) { dk_rocm_k_dk_avgpool2x_nhwc_bf16(src_bf16, dst_bf16, n, h_in, w_in, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_concat_last_dim_bf16(a_bf16: *const c_void, c_a: i32, b_bf16: *const c_void, c_b: i32, out_bf16: *mut c_void, rows: i64, stream: *mut c_void) { dk_rocm_k_dk_concat_last_dim_bf16(a_bf16, c_a, b_bf16, c_b, out_bf16, rows, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_geglu_bf16(proj_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, dim: i32, stream: *mut c_void) { dk_rocm_k_dk_geglu_bf16(proj_bf16, out_bf16, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gelu_exact_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) { dk_rocm_k_dk_gelu_exact_bf16(x_bf16, out_bf16, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scale_bf16(x_bf16: *mut c_void, scale: f32, n: i64, stream: *mut c_void) { dk_rocm_k_dk_scale_bf16(x_bf16, scale, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_bfsc_to_bsfc_pe_bf16(src_bf16: *const c_void, pe_f32: *const f32, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, stream: *mut c_void) { dk_rocm_k_dk_ad_bfsc_to_bsfc_pe_bf16(src_bf16, pe_f32, dst_bf16, b_cond, f, s, c, pe_len, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_bsfc_to_bfsc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void) { dk_rocm_k_dk_ad_bsfc_to_bfsc_bf16(src_bf16, dst_bf16, b_cond, f, s, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_gather_window_bf16(src_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, dst_sub_bf16: *mut c_void, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void) { dk_rocm_k_dk_ad_gather_window_bf16(src_bfsc_bf16, sub_idxs_dev, dst_sub_bf16, b_cond, full_f, sub_f, s_c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_scatter_add_window_f32(sub_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, weights_f32: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void) { dk_rocm_k_dk_ad_scatter_add_window_f32(sub_bfsc_bf16, sub_idxs_dev, weights_f32, acc_val_f32, acc_w_f32, b_cond, full_f, sub_f, s_c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_finalize_window_bf16(acc_val_f32: *const f32, acc_w_f32: *const f32, dst_bfsc_bf16: *mut c_void, b_cond: i32, full_f: i32, s_c: i64, stream: *mut c_void) { dk_rocm_k_dk_ad_finalize_window_bf16(acc_val_f32, acc_w_f32, dst_bfsc_bf16, b_cond, full_f, s_c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_softmax_rows_bf16(x_bf16: *mut c_void, rows: i32, cols: i32, stream: *mut c_void) { dk_rocm_k_dk_softmax_rows_bf16(x_bf16, rows, cols, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_patchify_3d_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, in_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_patchify_3d_to_bf16(src, dst_bf16, b_count, c_in, f_in, h_in, w_in, pt, ph, pw, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_unpatchify_3d_from_bf16(src_bf16: *const c_void, src_b_stride: i64, dst: *mut c_void, b_count: i32, c_out: i32, f_out: i32, h_out: i32, w_out: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, out_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_unpatchify_3d_from_bf16(src_bf16, src_b_stride, dst, b_count, c_out, f_out, h_out, w_out, pt, ph, pw, c_innermost, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scale_bypass_lora_lanes_bf16(mid_bf16: *mut c_void, d_hook_scales: *const f32, adapter_ids: *const i32, spatial_mask: *const f32, b_lanes: i32, s_tokens: i32, rank_sum: i32, num_adapters: i32, mask_has_lane_dim: i32, stream: *mut c_void) { dk_rocm_k_dk_scale_bypass_lora_lanes_bf16(mid_bf16, d_hook_scales, adapter_ids, spatial_mask, b_lanes, s_tokens, rank_sum, num_adapters, mask_has_lane_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_window_gather_nd(src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_window_gather_nd(src, t_idxs, h_idxs, w_idxs, dst, outer, full_t, mid_c, full_h, full_w, sub_t, sub_h, sub_w, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_window_scatter_add_nd_f32(sub_src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, t_weights: *const f32, h_weights: *const f32, w_weights: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_t_raw: i32, t_skip_front: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_window_scatter_add_nd_f32(sub_src, t_idxs, h_idxs, w_idxs, t_weights, h_weights, w_weights, acc_val_f32, acc_w_f32, outer, full_t, mid_c, full_h, full_w, sub_t, sub_t_raw, t_skip_front, sub_h, sub_w, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_window_finalize_nd(acc_val_f32: *const f32, acc_w_f32: *const f32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_window_finalize_nd(acc_val_f32, acc_w_f32, dst, outer, full_t, mid_c, full_h, full_w, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mgpu_allreduce_1cta_bf16(local_src: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, ring_bases_host: *const *mut c_void, local_seq_dev: *mut u64, ready_flags_dev: *mut u64, ack_flags_dev: *mut u64, rank: i32, world_size: i32, slot_stride_elems: i32, count: i32, stream: *mut c_void) { dk_rocm_k_dk_mgpu_allreduce_1cta_bf16(local_src, residual_bf16, out_bf16, ring_bases_host, local_seq_dev, ready_flags_dev, ack_flags_dev, rank, world_size, slot_stride_elems, count, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mgpu_system_barrier(local_seq_dev: *mut u64, ready_flags_dev: *mut u64, rank: i32, world_size: i32, stream: *mut c_void) { dk_rocm_k_dk_mgpu_system_barrier(local_seq_dev, ready_flags_dev, rank, world_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mgpu_reduce_peers_bf16(peer_srcs_host: *const *mut c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, world_size: i32, count: i64, stream: *mut c_void) { dk_rocm_k_dk_mgpu_reduce_peers_bf16(peer_srcs_host, residual_bf16, out_bf16, world_size, count, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mgpu_bcast_sampled_token(cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, tok_ring_dev: *mut i32, local_tok_seq_dev: *mut u64, tok_ready_flag_dev: *mut u64, rank: i32, max_steps: i32, stream: *mut c_void) { dk_rocm_k_dk_mgpu_bcast_sampled_token(cur_tok_dev, gen_ids_dev, step_idx_dev, cache_pos_dev, tok_ring_dev, local_tok_seq_dev, tok_ready_flag_dev, rank, max_steps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ulysses_scatter_seq_to_heads_p2p_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, peer_recv_bufs_host: *const *mut c_void, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void) { dk_rocm_k_dk_ulysses_scatter_seq_to_heads_p2p_bf16(src_bf16, src_b_stride, src_s_stride, peer_recv_bufs_host, rank, world_size, b_count, s_local, h_local, head_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ulysses_scatter_heads_to_seq_p2p_bf16(local_attn_bf16: *const c_void, peer_out_bufs_host: *const *mut c_void, dst_b_stride: i64, dst_s_stride: i64, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void) { dk_rocm_k_dk_ulysses_scatter_heads_to_seq_p2p_bf16(local_attn_bf16, peer_out_bufs_host, dst_b_stride, dst_s_stride, rank, world_size, b_count, s_local, h_local, head_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_embed_gather_fp8_bf16(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) { dk_rocm_k_dk_llm_embed_gather_fp8_bf16(w_fp8, w_scales, w_scale_is_scalar, token_ids_dev, out_bf16, num_tokens, vocab_size, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fp8_dequant_tile(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) { dk_rocm_k_dk_fp8_dequant_tile(w_fp8, w_scales, w_scale_is_scalar, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_act_out: *mut c_void, q_fp4_out: *mut u8, sfa_ue4m3_out: *mut u8, act_scale2_out: *mut f32, m_real: i64, m_pad: i64, k: i64, stream: *mut c_void) { dk_rocm_k_dk_nvfp4_quant_act(x, dtype_code, act_mode, rms_w, rms_eps, pre_quant_scale, smooth_scale, x_act_out, q_fp4_out, sfa_ue4m3_out, act_scale2_out, m_real, m_pad, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_gemm(a_fp4: *const u8, b_fp4: *const u8, sfa_ue4m3: *const u8, sfb_ue4m3: *const u8, act_scale2: *const f32, w_scale2: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m_real: i64, m_pad: i64, n: i64, k: i64, epilogue_mode: i32, stream: *mut c_void) -> bool { dk_rocm_k_dk_nvfp4_gemm(a_fp4, b_fp4, sfa_ue4m3, sfb_ue4m3, act_scale2, w_scale2, bias_f32, residual, gate_or_scale, seg_ids, out, dtype_code, m_real, m_pad, n, k, epilogue_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_dequant_tile(w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) { dk_rocm_k_dk_nvfp4_dequant_tile(w_fp4, sfb_ue4m3, w_scale2, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_apply_prequant_or_smooth(x_in: *const c_void, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_out: *mut c_void, dtype_code: i32, rows: i64, k: i64, stream: *mut c_void) { dk_rocm_k_dk_apply_prequant_or_smooth(x_in, pre_quant_scale, smooth_scale, x_out, dtype_code, rows, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, pre_quant_scale_bf16: *const c_void, smooth_scale_bf16: *const c_void, x_act_out_bf16: *mut c_void, w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_rocm_k_dk_nvfp4_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, pre_quant_scale_bf16, smooth_scale_bf16, x_act_out_bf16, w_fp4, sfb_ue4m3, w_scale2, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fp8_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, d_static_input_scale: *const f32, act_cache_scratch: *mut c_void, q_fp8_out: *mut u8, d_scale_out: *mut f32, m: i64, k: i64, stream: *mut c_void) { dk_rocm_k_dk_fp8_quant_act(x, dtype_code, act_mode, rms_w, rms_eps, d_static_input_scale, act_cache_scratch, q_fp8_out, d_scale_out, m, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_rocm_k_dk_fp8_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, w_fp8, w_scales, w_scale_is_scalar, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_w4a8_gemv_i8act_bf16(q_act_i8: *const i8, d_row_scale: *const f32, w_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, group_size: i32, stream: *mut c_void) { dk_rocm_k_dk_w4a8_gemv_i8act_bf16(q_act_i8, d_row_scale, w_q4, s_rel_e4m3, s_channel, codebook16, bias_bf16, residual_bf16, out_bf16, n, k, group_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_w4a8_unpack_i8_tile(w_q4: *const u8, s_rel_e4m3: *const u8, codebook16: *const f32, out_i8_tile: *mut i8, row_offset: i64, row_count: i64, k: i64, group_size: i32, stream: *mut c_void) { dk_rocm_k_dk_w4a8_unpack_i8_tile(w_q4, s_rel_e4m3, codebook16, out_i8_tile, row_offset, row_count, k, group_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_svd_residual_m1_bf16(x_act_bf16: *const c_void, down_bf16: *const c_void, up_bf16: *const c_void, mid_f32_scratch: *mut f32, y_inout_bf16: *mut c_void, n: i32, k: i32, r: i32, stream: *mut c_void) { dk_rocm_k_dk_svd_residual_m1_bf16(x_act_bf16, down_bf16, up_bf16, mid_f32_scratch, y_inout_bf16, n, k, r, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_quantize_f32_to_nvfp4_hi_first(w_f32: *const f32, per_tensor_scale: f32, q_hi_first_out: *mut u8, scale_unsw_out: *mut u8, n: i64, k: i64, stream: *mut c_void) { dk_rocm_k_dk_quantize_f32_to_nvfp4_hi_first(w_f32, per_tensor_scale, q_hi_first_out, scale_unsw_out, n, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_quantize_f32_to_w4a8_convrot256(w_f32: *const f32, codebook16: *const f32, q_w4_out: *mut u8, s_rel_e4m3_out: *mut u8, s_channel_out: *mut f32, w_rot_scratch: *mut f32, n: i64, k: i64, stream: *mut c_void) { dk_rocm_k_dk_quantize_f32_to_w4a8_convrot256(w_f32, codebook16, q_w4_out, s_rel_e4m3_out, s_channel_out, w_rot_scratch, n, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_pdd_head_combine_f32(raw_pdd: *const f32, out_f32: *mut f32, rows: i64, pdd_steps: i32, patch_dim: i32, host_weights8: *const f32, stream: *mut c_void) { dk_rocm_k_dk_pdd_head_combine_f32(raw_pdd, out_f32, rows, pdd_steps, patch_dim, host_weights8, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_patchify_3d_ex_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, in_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_patchify_3d_ex_to_bf16(src, dst_bf16, b_count, c_in, f_in, h_in, w_in, pt, ph, pw, c_innermost, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_negate_inplace_any(dst: *mut c_void, n: i64, dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_negate_inplace_any(dst, n, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scaled_add_bf16(dst: *mut c_void, src: *const c_void, scale: f32, n: i64, stream: *mut c_void) { dk_rocm_k_dk_scaled_add_bf16(dst, src, scale, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_modulate_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_rms_modulate_bf16(x_bf16, rms_w_bf16, scale_bf16, scale_b_stride, out_bf16, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_tanh_gated_residual_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_rms_tanh_gated_residual_bf16(x_bf16, branch_bf16, rms_w_bf16, gate_bf16, gate_b_stride, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_rms_norm_nthwc_bf16(x_bf16: *const c_void, gamma_f32: *const f32, out_bf16: *mut c_void, rows: i64, c: i32, apply_silu: i32, stream: *mut c_void) { dk_rocm_k_dk_wan_rms_norm_nthwc_bf16(x_bf16, gamma_f32, out_bf16, rows, c, apply_silu, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_causal_im2col_3d_slice_bf16(x_bf16: *const c_void, t_x: i32, cache_bf16: *const c_void, t_cache: i32, col_bf16: *mut c_void, row_offset: i64, row_count: i64, t_pad_zeros: i32, h_in: i32, w_in: i32, c_in: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void) { dk_rocm_k_dk_wan_causal_im2col_3d_slice_bf16(x_bf16, t_x, cache_bf16, t_cache, col_bf16, row_offset, row_count, t_pad_zeros, h_in, w_in, c_in, t_out, h_out, w_out, kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_time_upsample2x_interleave_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, hw: i32, c: i32, stream: *mut c_void) { dk_rocm_k_dk_wan_time_upsample2x_interleave_bf16(src_bf16, dst_bf16, b_count, t_in, hw, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_avg_down_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, add_to_dst: i32, stream: *mut c_void) { dk_rocm_k_dk_wan_avg_down_3d_bf16(src_bf16, dst_bf16, b_count, t_in, h_in, w_in, c_in, c_out, factor_t, factor_s, add_to_dst, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_dup_up_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, first_chunk: i32, add_to_dst: i32, stream: *mut c_void) { dk_rocm_k_dk_wan_dup_up_3d_bf16(src_bf16, dst_bf16, b_count, t_in, h_in, w_in, c_in, c_out, factor_t, factor_s, first_chunk, add_to_dst, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_ncthw_to_nthwc_patchify_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, t_len: i32, h_in: i32, w_in: i32, patch_size: i32, in_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_wan_ncthw_to_nthwc_patchify_bf16(src, dst_bf16, b_count, c_in, t_len, h_in, w_in, patch_size, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_nthwc_unpatchify_to_ncthw(src_bf16: *const c_void, dst: *mut c_void, b_count: i32, c_out: i32, t_len: i32, h_p: i32, w_p: i32, patch_size: i32, out_dtype_code: i32, stream: *mut c_void) { dk_rocm_k_dk_wan_nthwc_unpatchify_to_ncthw(src_bf16, dst, b_count, c_out, t_len, h_p, w_p, patch_size, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_quick_gelu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) { dk_rocm_k_dk_quick_gelu_bf16(x_bf16, out_bf16, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_geglu_split_bf16(wi0_wi1_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, ff_dim: i32, act_mode: i32, stream: *mut c_void) { dk_rocm_k_dk_geglu_split_bf16(wi0_wi1_bf16, out_bf16, rows, ff_dim, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_masked_biased_sdpa_bf16(q_bf16: *const c_void, q_s_stride: i64, k_bf16: *const c_void, k_s_stride: i64, v_bf16: *const c_void, v_s_stride: i64, bias_f32: *const f32, bias_heads: i32, valid_lens_dev: *const i32, out_bf16: *mut c_void, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void) { dk_rocm_k_dk_masked_biased_sdpa_bf16(q_bf16, q_s_stride, k_bf16, k_s_stride, v_bf16, v_s_stride, bias_f32, bias_heads, valid_lens_dev, out_bf16, b_count, s_len, heads, head_dim, sm_scale, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_t5_rel_pos_bias_f32(rel_table_f32: *const f32, out_bias_f32: *mut f32, s_len: i32, heads: i32, num_buckets: i32, max_distance: i32, stream: *mut c_void) { dk_rocm_k_dk_t5_rel_pos_bias_f32(rel_table_f32, out_bias_f32, s_len, heads, num_buckets, max_distance, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_zero_masked_tail_bf16(x_bf16: *mut c_void, valid_lens_dev: *const i32, b_count: i32, s_len: i32, dim: i32, stream: *mut c_void) { dk_rocm_k_dk_zero_masked_tail_bf16(x_bf16, valid_lens_dev, b_count, s_len, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fused_qk_rms_rope_2x2_inplace_bf16(qkv_bf16: *mut c_void, qkv_b_stride: i64, qkv_s_stride: i64, k_elem_offset: i32, k_compact_out_bf16: *mut c_void, q_rms_w_bf16: *const c_void, k_rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, b_count: i32, s_count: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_fused_qk_rms_rope_2x2_inplace_bf16(qkv_bf16, qkv_b_stride, qkv_s_stride, k_elem_offset, k_compact_out_bf16, q_rms_w_bf16, k_rms_w_bf16, freqs_2x2, freqs_b, rot_pairs, b_count, s_count, n_q_heads, n_kv_heads, head_dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_tanh_resid_rms_modulate_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, res_rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, mod_rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, mod_out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_rms_tanh_resid_rms_modulate_bf16(x_bf16, branch_bf16, res_rms_w_bf16, gate_bf16, gate_b_stride, mod_rms_w_bf16, scale_bf16, scale_b_stride, mod_out_bf16, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(txt_qkv_bf16: *const c_void, txt_b_stride: i64, txt_s_stride: i64, txt_q_w_bf16: *const c_void, txt_k_w_bf16: *const c_void, pe_txt: *const f32, img_qkv_bf16: *const c_void, img_b_stride: i64, img_s_stride: i64, img_q_w_bf16: *const c_void, img_k_w_bf16: *const c_void, pe_img: *const f32, freqs_b: i32, rot_pairs: i32, joint_q_bf16: *mut c_void, joint_k_bf16: *mut c_void, joint_v_bf16: *mut c_void, joint_b_stride: i64, b_count: i32, s_txt: i32, s_img: i32, num_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(txt_qkv_bf16, txt_b_stride, txt_s_stride, txt_q_w_bf16, txt_k_w_bf16, pe_txt, img_qkv_bf16, img_b_stride, img_s_stride, img_q_w_bf16, img_k_w_bf16, pe_img, freqs_b, rot_pairs, joint_q_bf16, joint_k_bf16, joint_v_bf16, joint_b_stride, b_count, s_txt, s_img, num_heads, head_dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_ln_bfsc_to_bsfc_pe_bf16(src_bfsc_bf16: *const c_void, ln_w_bf16: *const c_void, ln_b_bf16: *const c_void, pe_f32: *const f32, dst_bsfc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_ad_ln_bfsc_to_bsfc_pe_bf16(src_bfsc_bf16, ln_w_bf16, ln_b_bf16, pe_f32, dst_bsfc_bf16, b_cond, f, s, c, pe_len, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_bsfc_to_bfsc_add_bf16(src_bsfc_bf16: *const c_void, dst_bfsc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void) { dk_rocm_k_dk_ad_bsfc_to_bfsc_add_bf16(src_bsfc_bf16, dst_bfsc_bf16, b_cond, f, s, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mxfp8_dequant_tile(w_e4m3: *const u8, scale_e8m0: *const u8, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) { dk_rocm_k_dk_mxfp8_dequant_tile(w_e4m3, scale_e8m0, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mxfp8_quantize_act_swizzled(x_in: *const c_void, dtype_code: i32, act_mode: i32, q_fp8_out: *mut u8, scale_swiz_out: *mut u8, m_rows: i64, k_cols: i64, stream: *mut c_void) { dk_rocm_k_dk_mxfp8_quantize_act_swizzled(x_in, dtype_code, act_mode, q_fp8_out, scale_swiz_out, m_rows, k_cols, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mxfp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_e4m3: *const u8, scale_e8m0: *const u8, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_rocm_k_dk_mxfp8_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, w_e4m3, scale_e8m0, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gguf_dequant_tile(raw_blocks: *const u8, ggml_type: u32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) -> bool { dk_rocm_k_dk_gguf_dequant_tile(raw_blocks, ggml_type, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gguf_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool { dk_rocm_k_dk_gguf_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, raw_blocks, ggml_type, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_relu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) { dk_rocm_k_dk_relu_bf16(x_bf16, out_bf16, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_accum_modulated_control_bf16(src_bf16: *const c_void, src_b_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_tok_offset: i64, d_lane_frame_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, src_b: i32, f: i32, h_dst: i32, w_dst: i32, c: i32, mask_f: i32, h_mask: i32, w_mask: i32, accumulate: i32, stream: *mut c_void) { dk_rocm_k_dk_accum_modulated_control_bf16(src_bf16, src_b_stride, dst_bf16, dst_b_stride, dst_tok_offset, d_lane_frame_scales, d_block_weights, block_idx, scalar_block_weight, d_mask_f32, b_lanes, src_b, f, h_dst, w_dst, c, mask_f, h_mask, w_mask, accumulate, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_adain_spatial_blend_bf16(x_bf16: *mut c_void, x_b_stride: i64, ref_bf16: *const c_void, ref_b_stride: i64, d_lane_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, ref_b: i32, h_dst: i32, w_dst: i32, s_ref: i32, c: i32, h_mask: i32, w_mask: i32, eps: f32, stream: *mut c_void) { dk_rocm_k_dk_adain_spatial_blend_bf16(x_bf16, x_b_stride, ref_bf16, ref_b_stride, d_lane_scales, d_block_weights, block_idx, scalar_block_weight, d_mask_f32, b_lanes, ref_b, h_dst, w_dst, s_ref, c, h_mask, w_mask, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_patchify_2d_nchw_f32(src_nchw: *const f32, dst_patches: *mut f32, b_count: i32, c_in: i32, h_in: i32, w_in: i32, patch_size: i32, stream: *mut c_void) { dk_rocm_k_dk_patchify_2d_nchw_f32(src_nchw, dst_patches, b_count, c_in, h_in, w_in, patch_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_vision_act_f32(x: *const f32, out: *mut f32, n: i64, act_mode: i32, stream: *mut c_void) { dk_rocm_k_dk_vision_act_f32(x, out, n, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_strided_sdpa_f32(q: *const f32, q_s_stride: i64, k: *const f32, k_s_stride: i64, v: *const f32, v_s_stride: i64, out: *mut f32, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void) { dk_rocm_k_dk_strided_sdpa_f32(q, q_s_stride, k, k_s_stride, v, v_s_stride, out, b_count, s_len, heads, head_dim, sm_scale, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_set_attention_workspace(ptr: *mut c_void, cap_bytes: usize) { dk_rocm_k_dk_set_attention_workspace(ptr, cap_bytes) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_get_attention_workspace(out_ptr: *mut *mut c_void, out_cap_bytes: *mut usize) { dk_rocm_k_dk_get_attention_workspace(out_ptr, out_cap_bytes) }

    pub static VTABLE: KernelVtable = KernelVtable {
        kind: BackendKind::Rocm,
        supports_ck_int8_sdpa: false,
        supports_sol_spark_sparse: false,
        launch_quantize_int8_rowwise_convrot64_kernel: w_launch_quantize_int8_rowwise_convrot64_kernel,
        dk_cast_f32_to_bf16: w_dk_cast_f32_to_bf16,
        dk_cast_bf16_to_f32: w_dk_cast_bf16_to_f32,
        dk_cast_f32_to_f16: w_dk_cast_f32_to_f16,
        dk_cast_f16_to_f32: w_dk_cast_f16_to_f32,
        dk_cast_f16_to_bf16: w_dk_cast_f16_to_bf16,
        dk_transpose_to_f32: w_dk_transpose_to_f32,
        dk_transpose_to_bf16: w_dk_transpose_to_bf16,
        dk_transpose_from_bf16: w_dk_transpose_from_bf16,
        dk_strided_rms_split_rope_bf16: w_dk_strided_rms_split_rope_bf16,
        dk_uniform_gated_residual_bf16: w_dk_uniform_gated_residual_bf16,
        dk_ltx_audio_patchify_to_bf16: w_dk_ltx_audio_patchify_to_bf16,
        dk_ltx_audio_unpatchify_from_bf16: w_dk_ltx_audio_unpatchify_from_bf16,
        dk_h3_patchify_video_to_f32: w_dk_h3_patchify_video_to_f32,
        dk_h3_unpatchify_neg_video_from_f32: w_dk_h3_unpatchify_neg_video_from_f32,
        dk_h3_pack_audio_to_f32: w_dk_h3_pack_audio_to_f32,
        dk_h3_unpack_neg_audio_from_f32: w_dk_h3_unpack_neg_audio_from_f32,
        dk_silu_f32: w_dk_silu_f32,
        dk_silu_bf16: w_dk_silu_bf16,
        dk_gelu_tanh_bf16: w_dk_gelu_tanh_bf16,
        dk_gelu_tanh_f16: w_dk_gelu_tanh_f16,
        dk_scale_shift_segmented_bf16: w_dk_scale_shift_segmented_bf16,
        dk_apply_head_sigmoid_gate_bf16: w_dk_apply_head_sigmoid_gate_bf16,
        dk_rope_per_head_bf16: w_dk_rope_per_head_bf16,
        dk_swiglu_bf16: w_dk_swiglu_bf16,
        dk_swiglu_f16: w_dk_swiglu_f16,
        dk_add_inplace_bf16: w_dk_add_inplace_bf16,
        dk_add_inplace_f16: w_dk_add_inplace_f16,
        dk_add_inplace_f32: w_dk_add_inplace_f32,
        dk_gated_residual_segmented_bf16: w_dk_gated_residual_segmented_bf16,
        dk_scaled_residual_f16: w_dk_scaled_residual_f16,
        dk_rms_norm_bf16: w_dk_rms_norm_bf16,
        dk_rms_norm_f16: w_dk_rms_norm_f16,
        dk_layer_norm_bf16: w_dk_layer_norm_bf16,
        dk_layer_norm_f16: w_dk_layer_norm_f16,
        dk_layer_norm_f32: w_dk_layer_norm_f32,
        dk_rms_adaln_segmented_bf16: w_dk_rms_adaln_segmented_bf16,
        dk_qk_rms_rope_split_half_bf16: w_dk_qk_rms_rope_split_half_bf16,
        dk_qk_rms_rope_split_half_f16: w_dk_qk_rms_rope_split_half_f16,
        dk_qk_rms_rope_split_half_f32: w_dk_qk_rms_rope_split_half_f32,
        dk_flash_attn_bf16: w_dk_flash_attn_bf16,
        dk_flash_attn_f16: w_dk_flash_attn_f16,
        dk_sdpa_f32: w_dk_sdpa_f32,
        dk_fa2_fwd: w_dk_fa2_fwd,
        launch_cutlass_int8_dequant: w_launch_cutlass_int8_dequant,
        launch_cutlass_int8_dequant_residual: w_launch_cutlass_int8_dequant_residual,
        dk_int8_gemv_convrot_fused: w_dk_int8_gemv_convrot_fused,
        dk_bf16_gemv_fused: w_dk_bf16_gemv_fused,
        dk_llm_embed_gather_bf16: w_dk_llm_embed_gather_bf16,
        dk_qk_rms_rope_decode_bf16: w_dk_qk_rms_rope_decode_bf16,
        dk_kv_cache_write_prefill_bf16: w_dk_kv_cache_write_prefill_bf16,
        dk_gqa_decode_fallback_bf16: w_dk_gqa_decode_fallback_bf16,
        dk_llm_sample_token_bf16: w_dk_llm_sample_token_bf16,
        dk_hadamard_quant_int8_bf16: w_dk_hadamard_quant_int8_bf16,
        dk_hadamard_quant_int8_f16: w_dk_hadamard_quant_int8_f16,
        dk_int8_dequant_epilogue_bf16: w_dk_int8_dequant_epilogue_bf16,
        dk_int8_dequant_epilogue_f16: w_dk_int8_dequant_epilogue_f16,
        dk_int8_embedding_gather_bf16: w_dk_int8_embedding_gather_bf16,
        dk_dequant_convrot_i8_to_f32: w_dk_dequant_convrot_i8_to_f32,
        dk_rotate_quant_f32_to_i8: w_dk_rotate_quant_f32_to_i8,
        dk_conv1d_f32: w_dk_conv1d_f32,
        dk_conv_transpose1d_f32: w_dk_conv_transpose1d_f32,
        dk_snake_f32: w_dk_snake_f32,
        dk_upsample1d_kaiser2x12_f32: w_dk_upsample1d_kaiser2x12_f32,
        dk_clamp_scale_f32: w_dk_clamp_scale_f32,
        dk_conv3d_f16: w_dk_conv3d_f16,
        dk_rms_rope_2x2_strided_bf16: w_dk_rms_rope_2x2_strided_bf16,
        dk_layernorm_adaln_bf16: w_dk_layernorm_adaln_bf16,
        dk_gated_residual_adaln_bf16: w_dk_gated_residual_adaln_bf16,
        dk_flux_mlp_act_strided_bf16: w_dk_flux_mlp_act_strided_bf16,
        dk_copy_2d_strided_bf16: w_dk_copy_2d_strided_bf16,
        dk_nchw_to_nhwc_bf16: w_dk_nchw_to_nhwc_bf16,
        dk_nhwc_bf16_to_nchw: w_dk_nhwc_bf16_to_nchw,
        dk_groupnorm_silu_nhwc_bf16: w_dk_groupnorm_silu_nhwc_bf16,
        dk_im2col_2d_slice_nhwc_bf16: w_dk_im2col_2d_slice_nhwc_bf16,
        dk_im2col_2d_nhwc_bf16: w_dk_im2col_2d_nhwc_bf16,
        dk_bias_add_residual_bf16: w_dk_bias_add_residual_bf16,
        dk_add_emb_nhwc_bf16: w_dk_add_emb_nhwc_bf16,
        dk_upsample2x_nearest_nhwc_bf16: w_dk_upsample2x_nearest_nhwc_bf16,
        dk_avgpool2x_nhwc_bf16: w_dk_avgpool2x_nhwc_bf16,
        dk_concat_last_dim_bf16: w_dk_concat_last_dim_bf16,
        dk_geglu_bf16: w_dk_geglu_bf16,
        dk_gelu_exact_bf16: w_dk_gelu_exact_bf16,
        dk_scale_bf16: w_dk_scale_bf16,
        dk_ad_bfsc_to_bsfc_pe_bf16: w_dk_ad_bfsc_to_bsfc_pe_bf16,
        dk_ad_bsfc_to_bfsc_bf16: w_dk_ad_bsfc_to_bfsc_bf16,
        dk_ad_gather_window_bf16: w_dk_ad_gather_window_bf16,
        dk_ad_scatter_add_window_f32: w_dk_ad_scatter_add_window_f32,
        dk_ad_finalize_window_bf16: w_dk_ad_finalize_window_bf16,
        dk_softmax_rows_bf16: w_dk_softmax_rows_bf16,
        dk_patchify_3d_to_bf16: w_dk_patchify_3d_to_bf16,
        dk_unpatchify_3d_from_bf16: w_dk_unpatchify_3d_from_bf16,
        dk_scale_bypass_lora_lanes_bf16: w_dk_scale_bypass_lora_lanes_bf16,
        dk_window_gather_nd: w_dk_window_gather_nd,
        dk_window_scatter_add_nd_f32: w_dk_window_scatter_add_nd_f32,
        dk_window_finalize_nd: w_dk_window_finalize_nd,
        dk_mgpu_allreduce_1cta_bf16: w_dk_mgpu_allreduce_1cta_bf16,
        dk_mgpu_system_barrier: w_dk_mgpu_system_barrier,
        dk_mgpu_reduce_peers_bf16: w_dk_mgpu_reduce_peers_bf16,
        dk_mgpu_bcast_sampled_token: w_dk_mgpu_bcast_sampled_token,
        dk_ulysses_scatter_seq_to_heads_p2p_bf16: w_dk_ulysses_scatter_seq_to_heads_p2p_bf16,
        dk_ulysses_scatter_heads_to_seq_p2p_bf16: w_dk_ulysses_scatter_heads_to_seq_p2p_bf16,
        dk_llm_embed_gather_fp8_bf16: w_dk_llm_embed_gather_fp8_bf16,
        dk_fp8_dequant_tile: w_dk_fp8_dequant_tile,
        dk_nvfp4_quant_act: w_dk_nvfp4_quant_act,
        dk_nvfp4_gemm: w_dk_nvfp4_gemm,
        dk_nvfp4_dequant_tile: w_dk_nvfp4_dequant_tile,
        dk_apply_prequant_or_smooth: w_dk_apply_prequant_or_smooth,
        dk_nvfp4_gemv_fused_bf16: w_dk_nvfp4_gemv_fused_bf16,
        dk_fp8_quant_act: w_dk_fp8_quant_act,
        dk_fp8_gemv_fused_bf16: w_dk_fp8_gemv_fused_bf16,
        dk_w4a8_gemv_i8act_bf16: w_dk_w4a8_gemv_i8act_bf16,
        dk_w4a8_unpack_i8_tile: w_dk_w4a8_unpack_i8_tile,
        dk_svd_residual_m1_bf16: w_dk_svd_residual_m1_bf16,
        dk_quantize_f32_to_nvfp4_hi_first: w_dk_quantize_f32_to_nvfp4_hi_first,
        dk_quantize_f32_to_w4a8_convrot256: w_dk_quantize_f32_to_w4a8_convrot256,
        dk_pdd_head_combine_f32: w_dk_pdd_head_combine_f32,
        dk_patchify_3d_ex_to_bf16: w_dk_patchify_3d_ex_to_bf16,
        dk_negate_inplace_any: w_dk_negate_inplace_any,
        dk_scaled_add_bf16: w_dk_scaled_add_bf16,
        dk_rms_modulate_bf16: w_dk_rms_modulate_bf16,
        dk_rms_tanh_gated_residual_bf16: w_dk_rms_tanh_gated_residual_bf16,
        dk_wan_rms_norm_nthwc_bf16: w_dk_wan_rms_norm_nthwc_bf16,
        dk_wan_causal_im2col_3d_slice_bf16: w_dk_wan_causal_im2col_3d_slice_bf16,
        dk_wan_time_upsample2x_interleave_bf16: w_dk_wan_time_upsample2x_interleave_bf16,
        dk_wan_avg_down_3d_bf16: w_dk_wan_avg_down_3d_bf16,
        dk_wan_dup_up_3d_bf16: w_dk_wan_dup_up_3d_bf16,
        dk_wan_ncthw_to_nthwc_patchify_bf16: w_dk_wan_ncthw_to_nthwc_patchify_bf16,
        dk_wan_nthwc_unpatchify_to_ncthw: w_dk_wan_nthwc_unpatchify_to_ncthw,
        dk_quick_gelu_bf16: w_dk_quick_gelu_bf16,
        dk_geglu_split_bf16: w_dk_geglu_split_bf16,
        dk_masked_biased_sdpa_bf16: w_dk_masked_biased_sdpa_bf16,
        dk_t5_rel_pos_bias_f32: w_dk_t5_rel_pos_bias_f32,
        dk_zero_masked_tail_bf16: w_dk_zero_masked_tail_bf16,
        dk_fused_qk_rms_rope_2x2_inplace_bf16: w_dk_fused_qk_rms_rope_2x2_inplace_bf16,
        dk_rms_tanh_resid_rms_modulate_bf16: w_dk_rms_tanh_resid_rms_modulate_bf16,
        dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16: w_dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16,
        dk_ad_ln_bfsc_to_bsfc_pe_bf16: w_dk_ad_ln_bfsc_to_bsfc_pe_bf16,
        dk_ad_bsfc_to_bfsc_add_bf16: w_dk_ad_bsfc_to_bfsc_add_bf16,
        dk_mxfp8_dequant_tile: w_dk_mxfp8_dequant_tile,
        dk_mxfp8_quantize_act_swizzled: w_dk_mxfp8_quantize_act_swizzled,
        dk_mxfp8_gemv_fused_bf16: w_dk_mxfp8_gemv_fused_bf16,
        dk_gguf_dequant_tile: w_dk_gguf_dequant_tile,
        dk_gguf_gemv_fused_bf16: w_dk_gguf_gemv_fused_bf16,
        dk_relu_bf16: w_dk_relu_bf16,
        dk_accum_modulated_control_bf16: w_dk_accum_modulated_control_bf16,
        dk_adain_spatial_blend_bf16: w_dk_adain_spatial_blend_bf16,
        dk_patchify_2d_nchw_f32: w_dk_patchify_2d_nchw_f32,
        dk_vision_act_f32: w_dk_vision_act_f32,
        dk_strided_sdpa_f32: w_dk_strided_sdpa_f32,
        dk_set_attention_workspace: w_dk_set_attention_workspace,
        dk_get_attention_workspace: w_dk_get_attention_workspace,
        ..CPU_STUB_KERNEL_VTABLE
    };
}

#[cfg(dk_has_metal_kernels)]
mod metal_ffi {
    use super::*;
    #[allow(improper_ctypes)]
    extern "C" {
        fn dk_metal_k_cutlass_int8_selected_config(m: i64, n: i64, k: i64) -> i32;
        fn dk_metal_k_dk_set_cutlass_workspace(ptr: *mut c_void, cap: usize);
        fn dk_metal_k_launch_quantize_int8_rowwise_convrot64_kernel(input: *const c_void, output: *mut c_void, scales: *mut c_void, num_rows: i64, num_cols: i64, group_size: i32, input_dtype_code: i32, stochastic: bool, act_code: i32, seed: u64, act_weight: *const c_void, act_eps: f32, stream: *mut c_void);
        fn dk_metal_k_sol_attn_plan(batch: i32, seq_len: i32, key_len: i32, num_heads: i32, n_tok: i32, out: *mut i64, cap: i32) -> i32;
        fn dk_metal_k_dk_prewarm_ck_int8();
        fn dk_metal_k_dk_cast_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_cast_f16_to_bf16(src: *const c_void, dst: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_transpose_to_f32(src: *const c_void, dst: *mut f32, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_transpose_to_bf16(src: *const c_void, dst: *mut c_void, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_transpose_from_bf16(src_bf16: *const c_void, dst: *mut c_void, rows: i64, cols: i64, out_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_strided_rms_split_rope_bf16(src: *const c_void, src_stride: i64, rms_w_bf16: *const c_void, cos_table: *const f32, sin_table: *const f32, dst: *mut c_void, rows: i64, dim: i64, heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_uniform_gated_residual_bf16(x: *mut c_void, branch: *const c_void, gate_bf16: *const c_void, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_metal_k_dk_ltx_audio_patchify_to_bf16(src: *const c_void, dst_bf16: *mut c_void, aud_t: i64, in_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_ltx_audio_unpatchify_from_bf16(src_bf16: *const c_void, dst: *mut c_void, aud_t: i64, out_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_h3_patchify_video_to_f32(src: *const c_void, dst_f32: *mut f32, vid_t: i32, orig_h: i32, orig_w: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_h3_unpatchify_neg_video_from_f32(src_f32: *const f32, dst: *mut c_void, vid_t: i32, orig_h: i32, orig_w: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_h3_pack_audio_to_f32(src: *const c_void, dst_f32: *mut f32, aud_t: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_h3_unpack_neg_audio_from_f32(src_f32: *const f32, dst: *mut c_void, aud_t: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_gelu_tanh_f16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_scale_shift_segmented_bf16(x: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_metal_k_dk_apply_head_sigmoid_gate_bf16(out: *mut c_void, gate_logits: *const c_void, rows: i64, heads: i32, head_dim: i32, stream: *mut c_void);
        fn dk_metal_k_dk_rope_per_head_bf16(x: *mut c_void, cos_table: *const f32, sin_table: *const f32, rows: i64, heads: i32, head_dim: i32, split_pe: i32, stream: *mut c_void);
        fn dk_metal_k_dk_swiglu_bf16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void);
        fn dk_metal_k_dk_swiglu_f16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void);
        fn dk_metal_k_dk_add_inplace_bf16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_add_inplace_f16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_gated_residual_segmented_bf16(x: *mut c_void, branch: *const c_void, gate_table: *const f32, seg_ids: *const i32, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_metal_k_dk_scaled_residual_f16(x: *mut c_void, branch: *const c_void, scale: *const f32, rows: i64, dim: i64, stream: *mut c_void);
        fn dk_metal_k_dk_rms_norm_bf16(x: *const c_void, w_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_metal_k_dk_rms_norm_f16(x: *const c_void, w_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_metal_k_dk_layer_norm_bf16(x: *const c_void, w_bf16: *const c_void, b_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_layer_norm_f16(x: *const c_void, w_f16: *const c_void, b_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_layer_norm_f32(x: *const f32, w: *const f32, b: *const f32, out: *mut f32, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_rms_adaln_segmented_bf16(x: *const c_void, norm_w_bf16: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, eps: f32, out_is_f32: i32, stream: *mut c_void);
        fn dk_metal_k_dk_qk_rms_rope_split_half_bf16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_metal_k_dk_qk_rms_rope_split_half_f16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_metal_k_dk_qk_rms_rope_split_half_f32(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_metal_k_dk_flash_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32;
        fn dk_metal_k_dk_flash_attn_f16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32;
        fn dk_metal_k_dk_sdpa_f32(q: *const f32, k: *const f32, v: *const f32, out: *mut f32, b: i32, h: i32, s: i32, dh: i32, is_causal: i32, stream: *mut c_void);
        fn dk_metal_k_dk_fa2_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool;
        fn dk_metal_k_dk_int8_gemv_convrot_fused(input: *const c_void, input_dtype_code: i32, act_code: i32, act_weight: *const c_void, act_eps: f32, weight: *const c_void, weight_scales: *const c_void, bias: *const c_void, has_bias: bool, output: *mut c_void, output_dtype_code: i32, n: i64, k: i64, weight_scale_size: i64, residual: *const c_void, stream: *mut c_void) -> bool;
        fn dk_metal_k_dk_bf16_gemv_fused(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_metal_k_dk_llm_embed_gather_bf16(weight: *const c_void, w_scales: *const f32, w_scale_is_scalar: i32, is_int8: i32, convrot_group_size: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void);
        fn dk_metal_k_dk_qk_rms_rope_decode_bf16(q_ptr: *mut c_void, k_ptr: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void);
        fn dk_metal_k_dk_kv_cache_write_prefill_bf16(k_src: *const c_void, v_src: *const c_void, src_row_stride: i64, k_cache: *mut c_void, v_cache: *mut c_void, start_pos: i32, seq_len: i32, kv_width: i32, stream: *mut c_void);
        fn dk_metal_k_dk_gqa_decode_fallback_bf16(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void);
        fn dk_metal_k_dk_llm_sample_token_bf16(logits_bf16: *const c_void, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void);
        fn dk_metal_k_dk_hadamard_quant_int8_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_hadamard_quant_int8_f16(x_f16: *const c_void, rms_w_f16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_int8_dequant_epilogue_bf16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void);
        fn dk_metal_k_dk_int8_dequant_epilogue_f16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void);
        fn dk_metal_k_dk_int8_embedding_gather_bf16(weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids: *const i64, out_bf16: *mut c_void, num_tokens: i64, dim: i64, stream: *mut c_void);
        fn dk_metal_k_dk_dequant_convrot_i8_to_f32(q_weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, out_f32: *mut f32, n: i64, k: i64, group_size: i32, stream: *mut c_void);
        fn dk_metal_k_dk_rotate_quant_f32_to_i8(w_f32: *const f32, q_out: *mut i8, w_scales: *mut f32, n: i64, k: i64, group_size: i32, sr_seed: u64, stream: *mut c_void);
        fn dk_metal_k_dk_conv1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad_left: i32, dilation: i32, groups: i32, pad_mode: i32, stream: *mut c_void);
        fn dk_metal_k_dk_conv_transpose1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad: i32, groups: i32, scale_mul: f32, stream: *mut c_void);
        fn dk_metal_k_dk_snake_f32(x: *const f32, alpha: *const f32, beta: *const f32, out: *mut f32, b: i32, c: i32, l: i32, is_log: i32, stream: *mut c_void);
        fn dk_metal_k_dk_upsample1d_kaiser2x12_f32(x: *const f32, filter12: *const f32, out: *mut f32, b: i32, c: i32, lin: i32, stream: *mut c_void);
        fn dk_metal_k_dk_clamp_scale_f32(x: *mut f32, scale: f32, lo: f32, hi: f32, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_conv3d_f16(x: *const c_void, weight: *const c_void, bias: *const c_void, out: *mut c_void, b: i32, cin: i32, tin: i32, hin: i32, win: i32, cout: i32, tout: i32, hout: i32, wout: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, front_pad_t: i32, pad_h_top: i32, pad_w_left: i32, reflect_spatial: i32, stream: *mut c_void);
        fn dk_metal_k_dk_rms_rope_2x2_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, heads: i32, head_dim: i32, norm_mode: i32, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_layernorm_adaln_bf16(x_bf16: *const c_void, norm_w_bf16: *const c_void, norm_b_bf16: *const c_void, shift_bf16: *const c_void, shift_b_stride: i64, shift_s_stride: i64, scale_bf16: *const c_void, scale_b_stride: i64, scale_s_stride: i64, base_shift_bf16: *const c_void, base_scale_bf16: *const c_void, mod_s: i32, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_gated_residual_adaln_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, branch_b_stride: i64, branch_s_stride: i64, gate_bf16: *const c_void, gate_b_stride: i64, gate_s_stride: i64, base_gate_bf16: *const c_void, mod_s: i32, b_count: i32, s_count: i32, dim: i32, stream: *mut c_void);
        fn dk_metal_k_dk_flux_mlp_act_strided_bf16(src_bf16: *const c_void, src_row_stride: i64, dst_bf16: *mut c_void, dst_row_stride: i64, rows: i64, mlp_hidden_dim: i32, act_type: i32, stream: *mut c_void);
        fn dk_metal_k_dk_copy_2d_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, cols: i32, stream: *mut c_void);
        fn dk_metal_k_dk_nchw_to_nhwc_bf16(src: *const c_void, dst_bf16: *mut c_void, n: i32, c: i32, hw: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_nhwc_bf16_to_nchw(src_bf16: *const c_void, dst: *mut c_void, n: i32, c: i32, hw: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_groupnorm_silu_nhwc_bf16(x_bf16: *const c_void, w_f32: *const f32, b_f32: *const f32, out_bf16: *mut c_void, n: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void);
        fn dk_metal_k_dk_im2col_2d_slice_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, row_offset: i64, row_count: i64, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void);
        fn dk_metal_k_dk_im2col_2d_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void);
        fn dk_metal_k_dk_bias_add_residual_bf16(y_bf16: *mut c_void, bias_f32: *const f32, resid_bf16: *const c_void, rows: i64, cols: i32, resid_scale: f32, stream: *mut c_void);
        fn dk_metal_k_dk_add_emb_nhwc_bf16(h_bf16: *mut c_void, emb_bf16: *const c_void, n: i32, n_emb: i32, hw: i32, c: i32, is_scale_shift: i32, stream: *mut c_void);
        fn dk_metal_k_dk_upsample2x_nearest_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void);
        fn dk_metal_k_dk_avgpool2x_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void);
        fn dk_metal_k_dk_concat_last_dim_bf16(a_bf16: *const c_void, c_a: i32, b_bf16: *const c_void, c_b: i32, out_bf16: *mut c_void, rows: i64, stream: *mut c_void);
        fn dk_metal_k_dk_geglu_bf16(proj_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, dim: i32, stream: *mut c_void);
        fn dk_metal_k_dk_gelu_exact_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_scale_bf16(x_bf16: *mut c_void, scale: f32, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_ad_bfsc_to_bsfc_pe_bf16(src_bf16: *const c_void, pe_f32: *const f32, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, stream: *mut c_void);
        fn dk_metal_k_dk_ad_bsfc_to_bfsc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void);
        fn dk_metal_k_dk_ad_gather_window_bf16(src_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, dst_sub_bf16: *mut c_void, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void);
        fn dk_metal_k_dk_ad_scatter_add_window_f32(sub_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, weights_f32: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void);
        fn dk_metal_k_dk_ad_finalize_window_bf16(acc_val_f32: *const f32, acc_w_f32: *const f32, dst_bfsc_bf16: *mut c_void, b_cond: i32, full_f: i32, s_c: i64, stream: *mut c_void);
        fn dk_metal_k_dk_softmax_rows_bf16(x_bf16: *mut c_void, rows: i32, cols: i32, stream: *mut c_void);
        fn dk_metal_k_dk_patchify_3d_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_unpatchify_3d_from_bf16(src_bf16: *const c_void, src_b_stride: i64, dst: *mut c_void, b_count: i32, c_out: i32, f_out: i32, h_out: i32, w_out: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_scale_bypass_lora_lanes_bf16(mid_bf16: *mut c_void, d_hook_scales: *const f32, adapter_ids: *const i32, spatial_mask: *const f32, b_lanes: i32, s_tokens: i32, rank_sum: i32, num_adapters: i32, mask_has_lane_dim: i32, stream: *mut c_void);
        fn dk_metal_k_dk_window_gather_nd(src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_window_scatter_add_nd_f32(sub_src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, t_weights: *const f32, h_weights: *const f32, w_weights: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_t_raw: i32, t_skip_front: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_window_finalize_nd(acc_val_f32: *const f32, acc_w_f32: *const f32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_llm_embed_gather_fp8_bf16(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void);
        fn dk_metal_k_dk_fp8_dequant_tile(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        fn dk_metal_k_dk_nvfp4_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_act_out: *mut c_void, q_fp4_out: *mut u8, sfa_ue4m3_out: *mut u8, act_scale2_out: *mut f32, m_real: i64, m_pad: i64, k: i64, stream: *mut c_void);
        fn dk_metal_k_dk_nvfp4_dequant_tile(w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        fn dk_metal_k_dk_apply_prequant_or_smooth(x_in: *const c_void, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_out: *mut c_void, dtype_code: i32, rows: i64, k: i64, stream: *mut c_void);
        fn dk_metal_k_dk_nvfp4_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, pre_quant_scale_bf16: *const c_void, smooth_scale_bf16: *const c_void, x_act_out_bf16: *mut c_void, w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_metal_k_dk_fp8_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, d_static_input_scale: *const f32, act_cache_scratch: *mut c_void, q_fp8_out: *mut u8, d_scale_out: *mut f32, m: i64, k: i64, stream: *mut c_void);
        fn dk_metal_k_dk_fp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_metal_k_dk_w4a8_gemv_i8act_bf16(q_act_i8: *const i8, d_row_scale: *const f32, w_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, group_size: i32, stream: *mut c_void);
        fn dk_metal_k_dk_w4a8_unpack_i8_tile(w_q4: *const u8, s_rel_e4m3: *const u8, codebook16: *const f32, out_i8_tile: *mut i8, row_offset: i64, row_count: i64, k: i64, group_size: i32, stream: *mut c_void);
        fn dk_metal_k_dk_svd_residual_m1_bf16(x_act_bf16: *const c_void, down_bf16: *const c_void, up_bf16: *const c_void, mid_f32_scratch: *mut f32, y_inout_bf16: *mut c_void, n: i32, k: i32, r: i32, stream: *mut c_void);
        fn dk_metal_k_dk_quantize_f32_to_nvfp4_hi_first(w_f32: *const f32, per_tensor_scale: f32, q_hi_first_out: *mut u8, scale_unsw_out: *mut u8, n: i64, k: i64, stream: *mut c_void);
        fn dk_metal_k_dk_quantize_f32_to_w4a8_convrot256(w_f32: *const f32, codebook16: *const f32, q_w4_out: *mut u8, s_rel_e4m3_out: *mut u8, s_channel_out: *mut f32, w_rot_scratch: *mut f32, n: i64, k: i64, stream: *mut c_void);
        fn dk_metal_k_dk_pdd_head_combine_f32(raw_pdd: *const f32, out_f32: *mut f32, rows: i64, pdd_steps: i32, patch_dim: i32, host_weights8: *const f32, stream: *mut c_void);
        fn dk_metal_k_dk_patchify_3d_ex_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_negate_inplace_any(dst: *mut c_void, n: i64, dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_scaled_add_bf16(dst: *mut c_void, src: *const c_void, scale: f32, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_rms_modulate_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_rms_tanh_gated_residual_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_wan_rms_norm_nthwc_bf16(x_bf16: *const c_void, gamma_f32: *const f32, out_bf16: *mut c_void, rows: i64, c: i32, apply_silu: i32, stream: *mut c_void);
        fn dk_metal_k_dk_wan_causal_im2col_3d_slice_bf16(x_bf16: *const c_void, t_x: i32, cache_bf16: *const c_void, t_cache: i32, col_bf16: *mut c_void, row_offset: i64, row_count: i64, t_pad_zeros: i32, h_in: i32, w_in: i32, c_in: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void);
        fn dk_metal_k_dk_wan_time_upsample2x_interleave_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, hw: i32, c: i32, stream: *mut c_void);
        fn dk_metal_k_dk_wan_avg_down_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, add_to_dst: i32, stream: *mut c_void);
        fn dk_metal_k_dk_wan_dup_up_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, first_chunk: i32, add_to_dst: i32, stream: *mut c_void);
        fn dk_metal_k_dk_wan_ncthw_to_nthwc_patchify_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, t_len: i32, h_in: i32, w_in: i32, patch_size: i32, in_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_wan_nthwc_unpatchify_to_ncthw(src_bf16: *const c_void, dst: *mut c_void, b_count: i32, c_out: i32, t_len: i32, h_p: i32, w_p: i32, patch_size: i32, out_dtype_code: i32, stream: *mut c_void);
        fn dk_metal_k_dk_quick_gelu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_geglu_split_bf16(wi0_wi1_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, ff_dim: i32, act_mode: i32, stream: *mut c_void);
        fn dk_metal_k_dk_masked_biased_sdpa_bf16(q_bf16: *const c_void, q_s_stride: i64, k_bf16: *const c_void, k_s_stride: i64, v_bf16: *const c_void, v_s_stride: i64, bias_f32: *const f32, bias_heads: i32, valid_lens_dev: *const i32, out_bf16: *mut c_void, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void);
        fn dk_metal_k_dk_t5_rel_pos_bias_f32(rel_table_f32: *const f32, out_bias_f32: *mut f32, s_len: i32, heads: i32, num_buckets: i32, max_distance: i32, stream: *mut c_void);
        fn dk_metal_k_dk_zero_masked_tail_bf16(x_bf16: *mut c_void, valid_lens_dev: *const i32, b_count: i32, s_len: i32, dim: i32, stream: *mut c_void);
        fn dk_metal_k_dk_fused_qk_rms_rope_2x2_inplace_bf16(qkv_bf16: *mut c_void, qkv_b_stride: i64, qkv_s_stride: i64, k_elem_offset: i32, k_compact_out_bf16: *mut c_void, q_rms_w_bf16: *const c_void, k_rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, b_count: i32, s_count: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_rms_tanh_resid_rms_modulate_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, res_rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, mod_rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, mod_out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(txt_qkv_bf16: *const c_void, txt_b_stride: i64, txt_s_stride: i64, txt_q_w_bf16: *const c_void, txt_k_w_bf16: *const c_void, pe_txt: *const f32, img_qkv_bf16: *const c_void, img_b_stride: i64, img_s_stride: i64, img_q_w_bf16: *const c_void, img_k_w_bf16: *const c_void, pe_img: *const f32, freqs_b: i32, rot_pairs: i32, joint_q_bf16: *mut c_void, joint_k_bf16: *mut c_void, joint_v_bf16: *mut c_void, joint_b_stride: i64, b_count: i32, s_txt: i32, s_img: i32, num_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_ad_ln_bfsc_to_bsfc_pe_bf16(src_bfsc_bf16: *const c_void, ln_w_bf16: *const c_void, ln_b_bf16: *const c_void, pe_f32: *const f32, dst_bsfc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_ad_bsfc_to_bfsc_add_bf16(src_bsfc_bf16: *const c_void, dst_bfsc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void);
        fn dk_metal_k_dk_mxfp8_dequant_tile(w_e4m3: *const u8, scale_e8m0: *const u8, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        fn dk_metal_k_dk_mxfp8_quantize_act_swizzled(x_in: *const c_void, dtype_code: i32, act_mode: i32, q_fp8_out: *mut u8, scale_swiz_out: *mut u8, m_rows: i64, k_cols: i64, stream: *mut c_void);
        fn dk_metal_k_dk_mxfp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_e4m3: *const u8, scale_e8m0: *const u8, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        fn dk_metal_k_dk_gguf_dequant_tile(raw_blocks: *const u8, ggml_type: u32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) -> bool;
        fn dk_metal_k_dk_gguf_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool;
        fn dk_metal_k_dk_relu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        fn dk_metal_k_dk_accum_modulated_control_bf16(src_bf16: *const c_void, src_b_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_tok_offset: i64, d_lane_frame_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, src_b: i32, f: i32, h_dst: i32, w_dst: i32, c: i32, mask_f: i32, h_mask: i32, w_mask: i32, accumulate: i32, stream: *mut c_void);
        fn dk_metal_k_dk_adain_spatial_blend_bf16(x_bf16: *mut c_void, x_b_stride: i64, ref_bf16: *const c_void, ref_b_stride: i64, d_lane_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, ref_b: i32, h_dst: i32, w_dst: i32, s_ref: i32, c: i32, h_mask: i32, w_mask: i32, eps: f32, stream: *mut c_void);
        fn dk_metal_k_dk_patchify_2d_nchw_f32(src_nchw: *const f32, dst_patches: *mut f32, b_count: i32, c_in: i32, h_in: i32, w_in: i32, patch_size: i32, stream: *mut c_void);
        fn dk_metal_k_dk_vision_act_f32(x: *const f32, out: *mut f32, n: i64, act_mode: i32, stream: *mut c_void);
        fn dk_metal_k_dk_strided_sdpa_f32(q: *const f32, q_s_stride: i64, k: *const f32, k_s_stride: i64, v: *const f32, v_s_stride: i64, out: *mut f32, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void);
        fn dk_metal_k_dk_set_attention_workspace(ptr: *mut c_void, cap_bytes: usize);
        fn dk_metal_k_dk_get_attention_workspace(out_ptr: *mut *mut c_void, out_cap_bytes: *mut usize);
        fn dk_metal_k_dk_prewarm_cudnn_sdpa();
        fn dk_metal_k_dk_prewarm_fa_tma_ws();
        fn dk_metal_k_dk_prewarm_sage3_nvfp4();
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_cutlass_int8_selected_config(m: i64, n: i64, k: i64) -> i32 { dk_metal_k_cutlass_int8_selected_config(m, n, k) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_set_cutlass_workspace(ptr: *mut c_void, cap: usize) { dk_metal_k_dk_set_cutlass_workspace(ptr, cap) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_launch_quantize_int8_rowwise_convrot64_kernel(input: *const c_void, output: *mut c_void, scales: *mut c_void, num_rows: i64, num_cols: i64, group_size: i32, input_dtype_code: i32, stochastic: bool, act_code: i32, seed: u64, act_weight: *const c_void, act_eps: f32, stream: *mut c_void) { dk_metal_k_launch_quantize_int8_rowwise_convrot64_kernel(input, output, scales, num_rows, num_cols, group_size, input_dtype_code, stochastic, act_code, seed, act_weight, act_eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_sol_attn_plan(batch: i32, seq_len: i32, key_len: i32, num_heads: i32, n_tok: i32, out: *mut i64, cap: i32) -> i32 { dk_metal_k_sol_attn_plan(batch, seq_len, key_len, num_heads, n_tok, out, cap) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_prewarm_ck_int8() { dk_metal_k_dk_prewarm_ck_int8() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) { dk_metal_k_dk_cast_f32_to_bf16(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) { dk_metal_k_dk_cast_bf16_to_f32(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) { dk_metal_k_dk_cast_f32_to_f16(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) { dk_metal_k_dk_cast_f16_to_f32(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_cast_f16_to_bf16(src: *const c_void, dst: *mut c_void, n: i64, stream: *mut c_void) { dk_metal_k_dk_cast_f16_to_bf16(src, dst, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_transpose_to_f32(src: *const c_void, dst: *mut f32, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_transpose_to_f32(src, dst, rows, cols, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_transpose_to_bf16(src: *const c_void, dst: *mut c_void, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_transpose_to_bf16(src, dst, rows, cols, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_transpose_from_bf16(src_bf16: *const c_void, dst: *mut c_void, rows: i64, cols: i64, out_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_transpose_from_bf16(src_bf16, dst, rows, cols, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_strided_rms_split_rope_bf16(src: *const c_void, src_stride: i64, rms_w_bf16: *const c_void, cos_table: *const f32, sin_table: *const f32, dst: *mut c_void, rows: i64, dim: i64, heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) { dk_metal_k_dk_strided_rms_split_rope_bf16(src, src_stride, rms_w_bf16, cos_table, sin_table, dst, rows, dim, heads, head_dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_uniform_gated_residual_bf16(x: *mut c_void, branch: *const c_void, gate_bf16: *const c_void, rows: i64, dim: i64, stream: *mut c_void) { dk_metal_k_dk_uniform_gated_residual_bf16(x, branch, gate_bf16, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ltx_audio_patchify_to_bf16(src: *const c_void, dst_bf16: *mut c_void, aud_t: i64, in_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_ltx_audio_patchify_to_bf16(src, dst_bf16, aud_t, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ltx_audio_unpatchify_from_bf16(src_bf16: *const c_void, dst: *mut c_void, aud_t: i64, out_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_ltx_audio_unpatchify_from_bf16(src_bf16, dst, aud_t, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_patchify_video_to_f32(src: *const c_void, dst_f32: *mut f32, vid_t: i32, orig_h: i32, orig_w: i32, in_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_h3_patchify_video_to_f32(src, dst_f32, vid_t, orig_h, orig_w, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_unpatchify_neg_video_from_f32(src_f32: *const f32, dst: *mut c_void, vid_t: i32, orig_h: i32, orig_w: i32, out_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_h3_unpatchify_neg_video_from_f32(src_f32, dst, vid_t, orig_h, orig_w, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_pack_audio_to_f32(src: *const c_void, dst_f32: *mut f32, aud_t: i32, in_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_h3_pack_audio_to_f32(src, dst_f32, aud_t, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_h3_unpack_neg_audio_from_f32(src_f32: *const f32, dst: *mut c_void, aud_t: i32, out_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_h3_unpack_neg_audio_from_f32(src_f32, dst, aud_t, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void) { dk_metal_k_dk_silu_f32(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) { dk_metal_k_dk_silu_bf16(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) { dk_metal_k_dk_gelu_tanh_bf16(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gelu_tanh_f16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) { dk_metal_k_dk_gelu_tanh_f16(x, y, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scale_shift_segmented_bf16(x: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, stream: *mut c_void) { dk_metal_k_dk_scale_shift_segmented_bf16(x, shift_table, scale_table, seg_ids, out, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_apply_head_sigmoid_gate_bf16(out: *mut c_void, gate_logits: *const c_void, rows: i64, heads: i32, head_dim: i32, stream: *mut c_void) { dk_metal_k_dk_apply_head_sigmoid_gate_bf16(out, gate_logits, rows, heads, head_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rope_per_head_bf16(x: *mut c_void, cos_table: *const f32, sin_table: *const f32, rows: i64, heads: i32, head_dim: i32, split_pe: i32, stream: *mut c_void) { dk_metal_k_dk_rope_per_head_bf16(x, cos_table, sin_table, rows, heads, head_dim, split_pe, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_swiglu_bf16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void) { dk_metal_k_dk_swiglu_bf16(x, out, rows, half_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_swiglu_f16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void) { dk_metal_k_dk_swiglu_f16(x, out, rows, half_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_inplace_bf16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void) { dk_metal_k_dk_add_inplace_bf16(dst, src, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_inplace_f16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void) { dk_metal_k_dk_add_inplace_f16(dst, src, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void) { dk_metal_k_dk_add_inplace_f32(dst, src, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gated_residual_segmented_bf16(x: *mut c_void, branch: *const c_void, gate_table: *const f32, seg_ids: *const i32, rows: i64, dim: i64, stream: *mut c_void) { dk_metal_k_dk_gated_residual_segmented_bf16(x, branch, gate_table, seg_ids, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scaled_residual_f16(x: *mut c_void, branch: *const c_void, scale: *const f32, rows: i64, dim: i64, stream: *mut c_void) { dk_metal_k_dk_scaled_residual_f16(x, branch, scale, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_norm_bf16(x: *const c_void, w_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void) { dk_metal_k_dk_rms_norm_bf16(x, w_bf16, out, rows, dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_norm_f16(x: *const c_void, w_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void) { dk_metal_k_dk_rms_norm_f16(x, w_f16, out, rows, dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layer_norm_bf16(x: *const c_void, w_bf16: *const c_void, b_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void) { dk_metal_k_dk_layer_norm_bf16(x, w_bf16, b_bf16, out, rows, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layer_norm_f16(x: *const c_void, w_f16: *const c_void, b_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void) { dk_metal_k_dk_layer_norm_f16(x, w_f16, b_f16, out, rows, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layer_norm_f32(x: *const f32, w: *const f32, b: *const f32, out: *mut f32, rows: i64, dim: i64, eps: f32, stream: *mut c_void) { dk_metal_k_dk_layer_norm_f32(x, w, b, out, rows, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_adaln_segmented_bf16(x: *const c_void, norm_w_bf16: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, eps: f32, out_is_f32: i32, stream: *mut c_void) { dk_metal_k_dk_rms_adaln_segmented_bf16(x, norm_w_bf16, shift_table, scale_table, seg_ids, out, rows, dim, eps, out_is_f32, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_qk_rms_rope_split_half_bf16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_metal_k_dk_qk_rms_rope_split_half_bf16(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_qk_rms_rope_split_half_f16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_metal_k_dk_qk_rms_rope_split_half_f16(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream) }
    unsafe fn w_dk_qk_rms_rope_split_half_f32(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_metal_k_dk_qk_rms_rope_split_half_f32(q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_flash_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32 { dk_metal_k_dk_flash_attn_bf16(q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b, sq, skv, hq, hkv, head_dim, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_flash_attn_f16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32 { dk_metal_k_dk_flash_attn_f16(q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b, sq, skv, hq, hkv, head_dim, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_sdpa_f32(q: *const f32, k: *const f32, v: *const f32, out: *mut f32, b: i32, h: i32, s: i32, dh: i32, is_causal: i32, stream: *mut c_void) { dk_metal_k_dk_sdpa_f32(q, k, v, out, b, h, s, dh, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fa2_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool { dk_metal_k_dk_fa2_fwd(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, b, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_gemv_convrot_fused(input: *const c_void, input_dtype_code: i32, act_code: i32, act_weight: *const c_void, act_eps: f32, weight: *const c_void, weight_scales: *const c_void, bias: *const c_void, has_bias: bool, output: *mut c_void, output_dtype_code: i32, n: i64, k: i64, weight_scale_size: i64, residual: *const c_void, stream: *mut c_void) -> bool { dk_metal_k_dk_int8_gemv_convrot_fused(input, input_dtype_code, act_code, act_weight, act_eps, weight, weight_scales, bias, has_bias, output, output_dtype_code, n, k, weight_scale_size, residual, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_bf16_gemv_fused(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_metal_k_dk_bf16_gemv_fused(x_bf16, rms_w_bf16, rms_eps, weight_bf16, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_embed_gather_bf16(weight: *const c_void, w_scales: *const f32, w_scale_is_scalar: i32, is_int8: i32, convrot_group_size: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) { dk_metal_k_dk_llm_embed_gather_bf16(weight, w_scales, w_scale_is_scalar, is_int8, convrot_group_size, token_ids_dev, out_bf16, num_tokens, vocab_size, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_qk_rms_rope_decode_bf16(q_ptr: *mut c_void, k_ptr: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void) { dk_metal_k_dk_qk_rms_rope_decode_bf16(q_ptr, k_ptr, q_norm_w, k_norm_w, cos_table, sin_table, cache_pos_dev, h_q, h_k, head_dim, max_seq_len, eps, add_one, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_kv_cache_write_prefill_bf16(k_src: *const c_void, v_src: *const c_void, src_row_stride: i64, k_cache: *mut c_void, v_cache: *mut c_void, start_pos: i32, seq_len: i32, kv_width: i32, stream: *mut c_void) { dk_metal_k_dk_kv_cache_write_prefill_bf16(k_src, v_src, src_row_stride, k_cache, v_cache, start_pos, seq_len, kv_width, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gqa_decode_fallback_bf16(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void) { dk_metal_k_dk_gqa_decode_fallback_bf16(q, k_cache, v_cache, k_new, v_new, cache_pos_dev, out, max_kv_len, hq, hkv, head_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_sample_token_bf16(logits_bf16: *const c_void, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void) { dk_metal_k_dk_llm_sample_token_bf16(logits_bf16, sampler_scratch_dev, cur_tok_dev, gen_ids_dev, step_idx_dev, cache_pos_dev, rng_state_dev, vocab_size, max_steps, do_sample, temperature, top_k, top_p, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_hadamard_quant_int8_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void) { dk_metal_k_dk_hadamard_quant_int8_bf16(x_bf16, rms_w_bf16, q_out, row_scales, m, k, group_size, act_mode, rms_eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_hadamard_quant_int8_f16(x_f16: *const c_void, rms_w_f16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void) { dk_metal_k_dk_hadamard_quant_int8_f16(x_f16, rms_w_f16, q_out, row_scales, m, k, group_size, act_mode, rms_eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_dequant_epilogue_bf16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void) { dk_metal_k_dk_int8_dequant_epilogue_bf16(c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32, residual, gate_or_scale, seg_ids, out, m, n, epilogue_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_dequant_epilogue_f16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void) { dk_metal_k_dk_int8_dequant_epilogue_f16(c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32, residual, gate_or_scale, seg_ids, out, m, n, epilogue_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_int8_embedding_gather_bf16(weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids: *const i64, out_bf16: *mut c_void, num_tokens: i64, dim: i64, stream: *mut c_void) { dk_metal_k_dk_int8_embedding_gather_bf16(weight, w_scales, w_scale_is_scalar, token_ids, out_bf16, num_tokens, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_dequant_convrot_i8_to_f32(q_weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, out_f32: *mut f32, n: i64, k: i64, group_size: i32, stream: *mut c_void) { dk_metal_k_dk_dequant_convrot_i8_to_f32(q_weight, w_scales, w_scale_is_scalar, out_f32, n, k, group_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rotate_quant_f32_to_i8(w_f32: *const f32, q_out: *mut i8, w_scales: *mut f32, n: i64, k: i64, group_size: i32, sr_seed: u64, stream: *mut c_void) { dk_metal_k_dk_rotate_quant_f32_to_i8(w_f32, q_out, w_scales, n, k, group_size, sr_seed, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_conv1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad_left: i32, dilation: i32, groups: i32, pad_mode: i32, stream: *mut c_void) { dk_metal_k_dk_conv1d_f32(x, weight, bias, out, b, cin, lin, cout, lout, k, stride, pad_left, dilation, groups, pad_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_conv_transpose1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad: i32, groups: i32, scale_mul: f32, stream: *mut c_void) { dk_metal_k_dk_conv_transpose1d_f32(x, weight, bias, out, b, cin, lin, cout, lout, k, stride, pad, groups, scale_mul, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_snake_f32(x: *const f32, alpha: *const f32, beta: *const f32, out: *mut f32, b: i32, c: i32, l: i32, is_log: i32, stream: *mut c_void) { dk_metal_k_dk_snake_f32(x, alpha, beta, out, b, c, l, is_log, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_upsample1d_kaiser2x12_f32(x: *const f32, filter12: *const f32, out: *mut f32, b: i32, c: i32, lin: i32, stream: *mut c_void) { dk_metal_k_dk_upsample1d_kaiser2x12_f32(x, filter12, out, b, c, lin, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_clamp_scale_f32(x: *mut f32, scale: f32, lo: f32, hi: f32, n: i64, stream: *mut c_void) { dk_metal_k_dk_clamp_scale_f32(x, scale, lo, hi, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_conv3d_f16(x: *const c_void, weight: *const c_void, bias: *const c_void, out: *mut c_void, b: i32, cin: i32, tin: i32, hin: i32, win: i32, cout: i32, tout: i32, hout: i32, wout: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, front_pad_t: i32, pad_h_top: i32, pad_w_left: i32, reflect_spatial: i32, stream: *mut c_void) { dk_metal_k_dk_conv3d_f16(x, weight, bias, out, b, cin, tin, hin, win, cout, tout, hout, wout, kt, kh, kw, st, sh, sw, front_pad_t, pad_h_top, pad_w_left, reflect_spatial, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_rope_2x2_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, heads: i32, head_dim: i32, norm_mode: i32, eps: f32, stream: *mut c_void) { dk_metal_k_dk_rms_rope_2x2_strided_bf16(src_bf16, src_b_stride, src_s_stride, rms_w_bf16, freqs_2x2, freqs_b, rot_pairs, dst_bf16, dst_b_stride, dst_s_stride, b_count, s_count, heads, head_dim, norm_mode, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_layernorm_adaln_bf16(x_bf16: *const c_void, norm_w_bf16: *const c_void, norm_b_bf16: *const c_void, shift_bf16: *const c_void, shift_b_stride: i64, shift_s_stride: i64, scale_bf16: *const c_void, scale_b_stride: i64, scale_s_stride: i64, base_shift_bf16: *const c_void, base_scale_bf16: *const c_void, mod_s: i32, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_metal_k_dk_layernorm_adaln_bf16(x_bf16, norm_w_bf16, norm_b_bf16, shift_bf16, shift_b_stride, shift_s_stride, scale_bf16, scale_b_stride, scale_s_stride, base_shift_bf16, base_scale_bf16, mod_s, out_bf16, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gated_residual_adaln_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, branch_b_stride: i64, branch_s_stride: i64, gate_bf16: *const c_void, gate_b_stride: i64, gate_s_stride: i64, base_gate_bf16: *const c_void, mod_s: i32, b_count: i32, s_count: i32, dim: i32, stream: *mut c_void) { dk_metal_k_dk_gated_residual_adaln_bf16(x_bf16, branch_bf16, branch_b_stride, branch_s_stride, gate_bf16, gate_b_stride, gate_s_stride, base_gate_bf16, mod_s, b_count, s_count, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_flux_mlp_act_strided_bf16(src_bf16: *const c_void, src_row_stride: i64, dst_bf16: *mut c_void, dst_row_stride: i64, rows: i64, mlp_hidden_dim: i32, act_type: i32, stream: *mut c_void) { dk_metal_k_dk_flux_mlp_act_strided_bf16(src_bf16, src_row_stride, dst_bf16, dst_row_stride, rows, mlp_hidden_dim, act_type, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_copy_2d_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, cols: i32, stream: *mut c_void) { dk_metal_k_dk_copy_2d_strided_bf16(src_bf16, src_b_stride, src_s_stride, dst_bf16, dst_b_stride, dst_s_stride, b_count, s_count, cols, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nchw_to_nhwc_bf16(src: *const c_void, dst_bf16: *mut c_void, n: i32, c: i32, hw: i32, in_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_nchw_to_nhwc_bf16(src, dst_bf16, n, c, hw, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nhwc_bf16_to_nchw(src_bf16: *const c_void, dst: *mut c_void, n: i32, c: i32, hw: i32, out_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_nhwc_bf16_to_nchw(src_bf16, dst, n, c, hw, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_groupnorm_silu_nhwc_bf16(x_bf16: *const c_void, w_f32: *const f32, b_f32: *const f32, out_bf16: *mut c_void, n: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void) { dk_metal_k_dk_groupnorm_silu_nhwc_bf16(x_bf16, w_f32, b_f32, out_bf16, n, hw, c, num_groups, eps, apply_silu, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_im2col_2d_slice_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, row_offset: i64, row_count: i64, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) { dk_metal_k_dk_im2col_2d_slice_nhwc_bf16(x_bf16, col_bf16, row_offset, row_count, h_in, w_in, c_in, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_im2col_2d_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) { dk_metal_k_dk_im2col_2d_nhwc_bf16(x_bf16, col_bf16, n, h_in, w_in, c_in, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_bias_add_residual_bf16(y_bf16: *mut c_void, bias_f32: *const f32, resid_bf16: *const c_void, rows: i64, cols: i32, resid_scale: f32, stream: *mut c_void) { dk_metal_k_dk_bias_add_residual_bf16(y_bf16, bias_f32, resid_bf16, rows, cols, resid_scale, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_add_emb_nhwc_bf16(h_bf16: *mut c_void, emb_bf16: *const c_void, n: i32, n_emb: i32, hw: i32, c: i32, is_scale_shift: i32, stream: *mut c_void) { dk_metal_k_dk_add_emb_nhwc_bf16(h_bf16, emb_bf16, n, n_emb, hw, c, is_scale_shift, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_upsample2x_nearest_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void) { dk_metal_k_dk_upsample2x_nearest_nhwc_bf16(src_bf16, dst_bf16, n, h_in, w_in, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_avgpool2x_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void) { dk_metal_k_dk_avgpool2x_nhwc_bf16(src_bf16, dst_bf16, n, h_in, w_in, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_concat_last_dim_bf16(a_bf16: *const c_void, c_a: i32, b_bf16: *const c_void, c_b: i32, out_bf16: *mut c_void, rows: i64, stream: *mut c_void) { dk_metal_k_dk_concat_last_dim_bf16(a_bf16, c_a, b_bf16, c_b, out_bf16, rows, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_geglu_bf16(proj_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, dim: i32, stream: *mut c_void) { dk_metal_k_dk_geglu_bf16(proj_bf16, out_bf16, rows, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gelu_exact_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) { dk_metal_k_dk_gelu_exact_bf16(x_bf16, out_bf16, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scale_bf16(x_bf16: *mut c_void, scale: f32, n: i64, stream: *mut c_void) { dk_metal_k_dk_scale_bf16(x_bf16, scale, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_bfsc_to_bsfc_pe_bf16(src_bf16: *const c_void, pe_f32: *const f32, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, stream: *mut c_void) { dk_metal_k_dk_ad_bfsc_to_bsfc_pe_bf16(src_bf16, pe_f32, dst_bf16, b_cond, f, s, c, pe_len, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_bsfc_to_bfsc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void) { dk_metal_k_dk_ad_bsfc_to_bfsc_bf16(src_bf16, dst_bf16, b_cond, f, s, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_gather_window_bf16(src_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, dst_sub_bf16: *mut c_void, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void) { dk_metal_k_dk_ad_gather_window_bf16(src_bfsc_bf16, sub_idxs_dev, dst_sub_bf16, b_cond, full_f, sub_f, s_c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_scatter_add_window_f32(sub_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, weights_f32: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void) { dk_metal_k_dk_ad_scatter_add_window_f32(sub_bfsc_bf16, sub_idxs_dev, weights_f32, acc_val_f32, acc_w_f32, b_cond, full_f, sub_f, s_c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_finalize_window_bf16(acc_val_f32: *const f32, acc_w_f32: *const f32, dst_bfsc_bf16: *mut c_void, b_cond: i32, full_f: i32, s_c: i64, stream: *mut c_void) { dk_metal_k_dk_ad_finalize_window_bf16(acc_val_f32, acc_w_f32, dst_bfsc_bf16, b_cond, full_f, s_c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_softmax_rows_bf16(x_bf16: *mut c_void, rows: i32, cols: i32, stream: *mut c_void) { dk_metal_k_dk_softmax_rows_bf16(x_bf16, rows, cols, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_patchify_3d_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, in_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_patchify_3d_to_bf16(src, dst_bf16, b_count, c_in, f_in, h_in, w_in, pt, ph, pw, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_unpatchify_3d_from_bf16(src_bf16: *const c_void, src_b_stride: i64, dst: *mut c_void, b_count: i32, c_out: i32, f_out: i32, h_out: i32, w_out: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, out_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_unpatchify_3d_from_bf16(src_bf16, src_b_stride, dst, b_count, c_out, f_out, h_out, w_out, pt, ph, pw, c_innermost, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scale_bypass_lora_lanes_bf16(mid_bf16: *mut c_void, d_hook_scales: *const f32, adapter_ids: *const i32, spatial_mask: *const f32, b_lanes: i32, s_tokens: i32, rank_sum: i32, num_adapters: i32, mask_has_lane_dim: i32, stream: *mut c_void) { dk_metal_k_dk_scale_bypass_lora_lanes_bf16(mid_bf16, d_hook_scales, adapter_ids, spatial_mask, b_lanes, s_tokens, rank_sum, num_adapters, mask_has_lane_dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_window_gather_nd(src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_window_gather_nd(src, t_idxs, h_idxs, w_idxs, dst, outer, full_t, mid_c, full_h, full_w, sub_t, sub_h, sub_w, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_window_scatter_add_nd_f32(sub_src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, t_weights: *const f32, h_weights: *const f32, w_weights: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_t_raw: i32, t_skip_front: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_window_scatter_add_nd_f32(sub_src, t_idxs, h_idxs, w_idxs, t_weights, h_weights, w_weights, acc_val_f32, acc_w_f32, outer, full_t, mid_c, full_h, full_w, sub_t, sub_t_raw, t_skip_front, sub_h, sub_w, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_window_finalize_nd(acc_val_f32: *const f32, acc_w_f32: *const f32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_window_finalize_nd(acc_val_f32, acc_w_f32, dst, outer, full_t, mid_c, full_h, full_w, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_llm_embed_gather_fp8_bf16(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void) { dk_metal_k_dk_llm_embed_gather_fp8_bf16(w_fp8, w_scales, w_scale_is_scalar, token_ids_dev, out_bf16, num_tokens, vocab_size, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fp8_dequant_tile(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) { dk_metal_k_dk_fp8_dequant_tile(w_fp8, w_scales, w_scale_is_scalar, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_act_out: *mut c_void, q_fp4_out: *mut u8, sfa_ue4m3_out: *mut u8, act_scale2_out: *mut f32, m_real: i64, m_pad: i64, k: i64, stream: *mut c_void) { dk_metal_k_dk_nvfp4_quant_act(x, dtype_code, act_mode, rms_w, rms_eps, pre_quant_scale, smooth_scale, x_act_out, q_fp4_out, sfa_ue4m3_out, act_scale2_out, m_real, m_pad, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_dequant_tile(w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) { dk_metal_k_dk_nvfp4_dequant_tile(w_fp4, sfb_ue4m3, w_scale2, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_apply_prequant_or_smooth(x_in: *const c_void, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_out: *mut c_void, dtype_code: i32, rows: i64, k: i64, stream: *mut c_void) { dk_metal_k_dk_apply_prequant_or_smooth(x_in, pre_quant_scale, smooth_scale, x_out, dtype_code, rows, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_nvfp4_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, pre_quant_scale_bf16: *const c_void, smooth_scale_bf16: *const c_void, x_act_out_bf16: *mut c_void, w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_metal_k_dk_nvfp4_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, pre_quant_scale_bf16, smooth_scale_bf16, x_act_out_bf16, w_fp4, sfb_ue4m3, w_scale2, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fp8_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, d_static_input_scale: *const f32, act_cache_scratch: *mut c_void, q_fp8_out: *mut u8, d_scale_out: *mut f32, m: i64, k: i64, stream: *mut c_void) { dk_metal_k_dk_fp8_quant_act(x, dtype_code, act_mode, rms_w, rms_eps, d_static_input_scale, act_cache_scratch, q_fp8_out, d_scale_out, m, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_metal_k_dk_fp8_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, w_fp8, w_scales, w_scale_is_scalar, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_w4a8_gemv_i8act_bf16(q_act_i8: *const i8, d_row_scale: *const f32, w_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, group_size: i32, stream: *mut c_void) { dk_metal_k_dk_w4a8_gemv_i8act_bf16(q_act_i8, d_row_scale, w_q4, s_rel_e4m3, s_channel, codebook16, bias_bf16, residual_bf16, out_bf16, n, k, group_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_w4a8_unpack_i8_tile(w_q4: *const u8, s_rel_e4m3: *const u8, codebook16: *const f32, out_i8_tile: *mut i8, row_offset: i64, row_count: i64, k: i64, group_size: i32, stream: *mut c_void) { dk_metal_k_dk_w4a8_unpack_i8_tile(w_q4, s_rel_e4m3, codebook16, out_i8_tile, row_offset, row_count, k, group_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_svd_residual_m1_bf16(x_act_bf16: *const c_void, down_bf16: *const c_void, up_bf16: *const c_void, mid_f32_scratch: *mut f32, y_inout_bf16: *mut c_void, n: i32, k: i32, r: i32, stream: *mut c_void) { dk_metal_k_dk_svd_residual_m1_bf16(x_act_bf16, down_bf16, up_bf16, mid_f32_scratch, y_inout_bf16, n, k, r, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_quantize_f32_to_nvfp4_hi_first(w_f32: *const f32, per_tensor_scale: f32, q_hi_first_out: *mut u8, scale_unsw_out: *mut u8, n: i64, k: i64, stream: *mut c_void) { dk_metal_k_dk_quantize_f32_to_nvfp4_hi_first(w_f32, per_tensor_scale, q_hi_first_out, scale_unsw_out, n, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_quantize_f32_to_w4a8_convrot256(w_f32: *const f32, codebook16: *const f32, q_w4_out: *mut u8, s_rel_e4m3_out: *mut u8, s_channel_out: *mut f32, w_rot_scratch: *mut f32, n: i64, k: i64, stream: *mut c_void) { dk_metal_k_dk_quantize_f32_to_w4a8_convrot256(w_f32, codebook16, q_w4_out, s_rel_e4m3_out, s_channel_out, w_rot_scratch, n, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_pdd_head_combine_f32(raw_pdd: *const f32, out_f32: *mut f32, rows: i64, pdd_steps: i32, patch_dim: i32, host_weights8: *const f32, stream: *mut c_void) { dk_metal_k_dk_pdd_head_combine_f32(raw_pdd, out_f32, rows, pdd_steps, patch_dim, host_weights8, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_patchify_3d_ex_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, in_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_patchify_3d_ex_to_bf16(src, dst_bf16, b_count, c_in, f_in, h_in, w_in, pt, ph, pw, c_innermost, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_negate_inplace_any(dst: *mut c_void, n: i64, dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_negate_inplace_any(dst, n, dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_scaled_add_bf16(dst: *mut c_void, src: *const c_void, scale: f32, n: i64, stream: *mut c_void) { dk_metal_k_dk_scaled_add_bf16(dst, src, scale, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_modulate_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_metal_k_dk_rms_modulate_bf16(x_bf16, rms_w_bf16, scale_bf16, scale_b_stride, out_bf16, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_tanh_gated_residual_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_metal_k_dk_rms_tanh_gated_residual_bf16(x_bf16, branch_bf16, rms_w_bf16, gate_bf16, gate_b_stride, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_rms_norm_nthwc_bf16(x_bf16: *const c_void, gamma_f32: *const f32, out_bf16: *mut c_void, rows: i64, c: i32, apply_silu: i32, stream: *mut c_void) { dk_metal_k_dk_wan_rms_norm_nthwc_bf16(x_bf16, gamma_f32, out_bf16, rows, c, apply_silu, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_causal_im2col_3d_slice_bf16(x_bf16: *const c_void, t_x: i32, cache_bf16: *const c_void, t_cache: i32, col_bf16: *mut c_void, row_offset: i64, row_count: i64, t_pad_zeros: i32, h_in: i32, w_in: i32, c_in: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void) { dk_metal_k_dk_wan_causal_im2col_3d_slice_bf16(x_bf16, t_x, cache_bf16, t_cache, col_bf16, row_offset, row_count, t_pad_zeros, h_in, w_in, c_in, t_out, h_out, w_out, kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_time_upsample2x_interleave_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, hw: i32, c: i32, stream: *mut c_void) { dk_metal_k_dk_wan_time_upsample2x_interleave_bf16(src_bf16, dst_bf16, b_count, t_in, hw, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_avg_down_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, add_to_dst: i32, stream: *mut c_void) { dk_metal_k_dk_wan_avg_down_3d_bf16(src_bf16, dst_bf16, b_count, t_in, h_in, w_in, c_in, c_out, factor_t, factor_s, add_to_dst, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_dup_up_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, first_chunk: i32, add_to_dst: i32, stream: *mut c_void) { dk_metal_k_dk_wan_dup_up_3d_bf16(src_bf16, dst_bf16, b_count, t_in, h_in, w_in, c_in, c_out, factor_t, factor_s, first_chunk, add_to_dst, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_ncthw_to_nthwc_patchify_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, t_len: i32, h_in: i32, w_in: i32, patch_size: i32, in_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_wan_ncthw_to_nthwc_patchify_bf16(src, dst_bf16, b_count, c_in, t_len, h_in, w_in, patch_size, in_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_wan_nthwc_unpatchify_to_ncthw(src_bf16: *const c_void, dst: *mut c_void, b_count: i32, c_out: i32, t_len: i32, h_p: i32, w_p: i32, patch_size: i32, out_dtype_code: i32, stream: *mut c_void) { dk_metal_k_dk_wan_nthwc_unpatchify_to_ncthw(src_bf16, dst, b_count, c_out, t_len, h_p, w_p, patch_size, out_dtype_code, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_quick_gelu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) { dk_metal_k_dk_quick_gelu_bf16(x_bf16, out_bf16, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_geglu_split_bf16(wi0_wi1_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, ff_dim: i32, act_mode: i32, stream: *mut c_void) { dk_metal_k_dk_geglu_split_bf16(wi0_wi1_bf16, out_bf16, rows, ff_dim, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_masked_biased_sdpa_bf16(q_bf16: *const c_void, q_s_stride: i64, k_bf16: *const c_void, k_s_stride: i64, v_bf16: *const c_void, v_s_stride: i64, bias_f32: *const f32, bias_heads: i32, valid_lens_dev: *const i32, out_bf16: *mut c_void, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void) { dk_metal_k_dk_masked_biased_sdpa_bf16(q_bf16, q_s_stride, k_bf16, k_s_stride, v_bf16, v_s_stride, bias_f32, bias_heads, valid_lens_dev, out_bf16, b_count, s_len, heads, head_dim, sm_scale, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_t5_rel_pos_bias_f32(rel_table_f32: *const f32, out_bias_f32: *mut f32, s_len: i32, heads: i32, num_buckets: i32, max_distance: i32, stream: *mut c_void) { dk_metal_k_dk_t5_rel_pos_bias_f32(rel_table_f32, out_bias_f32, s_len, heads, num_buckets, max_distance, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_zero_masked_tail_bf16(x_bf16: *mut c_void, valid_lens_dev: *const i32, b_count: i32, s_len: i32, dim: i32, stream: *mut c_void) { dk_metal_k_dk_zero_masked_tail_bf16(x_bf16, valid_lens_dev, b_count, s_len, dim, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fused_qk_rms_rope_2x2_inplace_bf16(qkv_bf16: *mut c_void, qkv_b_stride: i64, qkv_s_stride: i64, k_elem_offset: i32, k_compact_out_bf16: *mut c_void, q_rms_w_bf16: *const c_void, k_rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, b_count: i32, s_count: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) { dk_metal_k_dk_fused_qk_rms_rope_2x2_inplace_bf16(qkv_bf16, qkv_b_stride, qkv_s_stride, k_elem_offset, k_compact_out_bf16, q_rms_w_bf16, k_rms_w_bf16, freqs_2x2, freqs_b, rot_pairs, b_count, s_count, n_q_heads, n_kv_heads, head_dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_rms_tanh_resid_rms_modulate_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, res_rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, mod_rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, mod_out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void) { dk_metal_k_dk_rms_tanh_resid_rms_modulate_bf16(x_bf16, branch_bf16, res_rms_w_bf16, gate_bf16, gate_b_stride, mod_rms_w_bf16, scale_bf16, scale_b_stride, mod_out_bf16, b_count, s_count, dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(txt_qkv_bf16: *const c_void, txt_b_stride: i64, txt_s_stride: i64, txt_q_w_bf16: *const c_void, txt_k_w_bf16: *const c_void, pe_txt: *const f32, img_qkv_bf16: *const c_void, img_b_stride: i64, img_s_stride: i64, img_q_w_bf16: *const c_void, img_k_w_bf16: *const c_void, pe_img: *const f32, freqs_b: i32, rot_pairs: i32, joint_q_bf16: *mut c_void, joint_k_bf16: *mut c_void, joint_v_bf16: *mut c_void, joint_b_stride: i64, b_count: i32, s_txt: i32, s_img: i32, num_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void) { dk_metal_k_dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(txt_qkv_bf16, txt_b_stride, txt_s_stride, txt_q_w_bf16, txt_k_w_bf16, pe_txt, img_qkv_bf16, img_b_stride, img_s_stride, img_q_w_bf16, img_k_w_bf16, pe_img, freqs_b, rot_pairs, joint_q_bf16, joint_k_bf16, joint_v_bf16, joint_b_stride, b_count, s_txt, s_img, num_heads, head_dim, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_ln_bfsc_to_bsfc_pe_bf16(src_bfsc_bf16: *const c_void, ln_w_bf16: *const c_void, ln_b_bf16: *const c_void, pe_f32: *const f32, dst_bsfc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, eps: f32, stream: *mut c_void) { dk_metal_k_dk_ad_ln_bfsc_to_bsfc_pe_bf16(src_bfsc_bf16, ln_w_bf16, ln_b_bf16, pe_f32, dst_bsfc_bf16, b_cond, f, s, c, pe_len, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_ad_bsfc_to_bfsc_add_bf16(src_bsfc_bf16: *const c_void, dst_bfsc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void) { dk_metal_k_dk_ad_bsfc_to_bfsc_add_bf16(src_bsfc_bf16, dst_bfsc_bf16, b_cond, f, s, c, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mxfp8_dequant_tile(w_e4m3: *const u8, scale_e8m0: *const u8, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) { dk_metal_k_dk_mxfp8_dequant_tile(w_e4m3, scale_e8m0, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mxfp8_quantize_act_swizzled(x_in: *const c_void, dtype_code: i32, act_mode: i32, q_fp8_out: *mut u8, scale_swiz_out: *mut u8, m_rows: i64, k_cols: i64, stream: *mut c_void) { dk_metal_k_dk_mxfp8_quantize_act_swizzled(x_in, dtype_code, act_mode, q_fp8_out, scale_swiz_out, m_rows, k_cols, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_mxfp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_e4m3: *const u8, scale_e8m0: *const u8, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) { dk_metal_k_dk_mxfp8_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, w_e4m3, scale_e8m0, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gguf_dequant_tile(raw_blocks: *const u8, ggml_type: u32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) -> bool { dk_metal_k_dk_gguf_dequant_tile(raw_blocks, ggml_type, out_tile, dtype_code, row_offset, row_count, k, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_gguf_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool { dk_metal_k_dk_gguf_gemv_fused_bf16(x_bf16, rms_w_bf16, rms_eps, raw_blocks, ggml_type, bias_bf16, residual_bf16, out_bf16, n, k, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_relu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void) { dk_metal_k_dk_relu_bf16(x_bf16, out_bf16, n, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_accum_modulated_control_bf16(src_bf16: *const c_void, src_b_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_tok_offset: i64, d_lane_frame_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, src_b: i32, f: i32, h_dst: i32, w_dst: i32, c: i32, mask_f: i32, h_mask: i32, w_mask: i32, accumulate: i32, stream: *mut c_void) { dk_metal_k_dk_accum_modulated_control_bf16(src_bf16, src_b_stride, dst_bf16, dst_b_stride, dst_tok_offset, d_lane_frame_scales, d_block_weights, block_idx, scalar_block_weight, d_mask_f32, b_lanes, src_b, f, h_dst, w_dst, c, mask_f, h_mask, w_mask, accumulate, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_adain_spatial_blend_bf16(x_bf16: *mut c_void, x_b_stride: i64, ref_bf16: *const c_void, ref_b_stride: i64, d_lane_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, ref_b: i32, h_dst: i32, w_dst: i32, s_ref: i32, c: i32, h_mask: i32, w_mask: i32, eps: f32, stream: *mut c_void) { dk_metal_k_dk_adain_spatial_blend_bf16(x_bf16, x_b_stride, ref_bf16, ref_b_stride, d_lane_scales, d_block_weights, block_idx, scalar_block_weight, d_mask_f32, b_lanes, ref_b, h_dst, w_dst, s_ref, c, h_mask, w_mask, eps, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_patchify_2d_nchw_f32(src_nchw: *const f32, dst_patches: *mut f32, b_count: i32, c_in: i32, h_in: i32, w_in: i32, patch_size: i32, stream: *mut c_void) { dk_metal_k_dk_patchify_2d_nchw_f32(src_nchw, dst_patches, b_count, c_in, h_in, w_in, patch_size, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_vision_act_f32(x: *const f32, out: *mut f32, n: i64, act_mode: i32, stream: *mut c_void) { dk_metal_k_dk_vision_act_f32(x, out, n, act_mode, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_strided_sdpa_f32(q: *const f32, q_s_stride: i64, k: *const f32, k_s_stride: i64, v: *const f32, v_s_stride: i64, out: *mut f32, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void) { dk_metal_k_dk_strided_sdpa_f32(q, q_s_stride, k, k_s_stride, v, v_s_stride, out, b_count, s_len, heads, head_dim, sm_scale, is_causal, stream) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_set_attention_workspace(ptr: *mut c_void, cap_bytes: usize) { dk_metal_k_dk_set_attention_workspace(ptr, cap_bytes) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_get_attention_workspace(out_ptr: *mut *mut c_void, out_cap_bytes: *mut usize) { dk_metal_k_dk_get_attention_workspace(out_ptr, out_cap_bytes) }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_prewarm_cudnn_sdpa() { dk_metal_k_dk_prewarm_cudnn_sdpa() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_prewarm_fa_tma_ws() { dk_metal_k_dk_prewarm_fa_tma_ws() }
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn w_dk_prewarm_sage3_nvfp4() { dk_metal_k_dk_prewarm_sage3_nvfp4() }

    pub static VTABLE: KernelVtable = KernelVtable {
        kind: BackendKind::Metal,
        supports_ck_int8_sdpa: false,
        supports_sol_spark_sparse: false,
        cutlass_int8_selected_config: w_cutlass_int8_selected_config,
        dk_set_cutlass_workspace: w_dk_set_cutlass_workspace,
        launch_quantize_int8_rowwise_convrot64_kernel: w_launch_quantize_int8_rowwise_convrot64_kernel,
        sol_attn_plan: w_sol_attn_plan,
        dk_prewarm_ck_int8: w_dk_prewarm_ck_int8,
        dk_cast_f32_to_bf16: w_dk_cast_f32_to_bf16,
        dk_cast_bf16_to_f32: w_dk_cast_bf16_to_f32,
        dk_cast_f32_to_f16: w_dk_cast_f32_to_f16,
        dk_cast_f16_to_f32: w_dk_cast_f16_to_f32,
        dk_cast_f16_to_bf16: w_dk_cast_f16_to_bf16,
        dk_transpose_to_f32: w_dk_transpose_to_f32,
        dk_transpose_to_bf16: w_dk_transpose_to_bf16,
        dk_transpose_from_bf16: w_dk_transpose_from_bf16,
        dk_strided_rms_split_rope_bf16: w_dk_strided_rms_split_rope_bf16,
        dk_uniform_gated_residual_bf16: w_dk_uniform_gated_residual_bf16,
        dk_ltx_audio_patchify_to_bf16: w_dk_ltx_audio_patchify_to_bf16,
        dk_ltx_audio_unpatchify_from_bf16: w_dk_ltx_audio_unpatchify_from_bf16,
        dk_h3_patchify_video_to_f32: w_dk_h3_patchify_video_to_f32,
        dk_h3_unpatchify_neg_video_from_f32: w_dk_h3_unpatchify_neg_video_from_f32,
        dk_h3_pack_audio_to_f32: w_dk_h3_pack_audio_to_f32,
        dk_h3_unpack_neg_audio_from_f32: w_dk_h3_unpack_neg_audio_from_f32,
        dk_silu_f32: w_dk_silu_f32,
        dk_silu_bf16: w_dk_silu_bf16,
        dk_gelu_tanh_bf16: w_dk_gelu_tanh_bf16,
        dk_gelu_tanh_f16: w_dk_gelu_tanh_f16,
        dk_scale_shift_segmented_bf16: w_dk_scale_shift_segmented_bf16,
        dk_apply_head_sigmoid_gate_bf16: w_dk_apply_head_sigmoid_gate_bf16,
        dk_rope_per_head_bf16: w_dk_rope_per_head_bf16,
        dk_swiglu_bf16: w_dk_swiglu_bf16,
        dk_swiglu_f16: w_dk_swiglu_f16,
        dk_add_inplace_bf16: w_dk_add_inplace_bf16,
        dk_add_inplace_f16: w_dk_add_inplace_f16,
        dk_add_inplace_f32: w_dk_add_inplace_f32,
        dk_gated_residual_segmented_bf16: w_dk_gated_residual_segmented_bf16,
        dk_scaled_residual_f16: w_dk_scaled_residual_f16,
        dk_rms_norm_bf16: w_dk_rms_norm_bf16,
        dk_rms_norm_f16: w_dk_rms_norm_f16,
        dk_layer_norm_bf16: w_dk_layer_norm_bf16,
        dk_layer_norm_f16: w_dk_layer_norm_f16,
        dk_layer_norm_f32: w_dk_layer_norm_f32,
        dk_rms_adaln_segmented_bf16: w_dk_rms_adaln_segmented_bf16,
        dk_qk_rms_rope_split_half_bf16: w_dk_qk_rms_rope_split_half_bf16,
        dk_qk_rms_rope_split_half_f16: w_dk_qk_rms_rope_split_half_f16,
        dk_qk_rms_rope_split_half_f32: w_dk_qk_rms_rope_split_half_f32,
        dk_flash_attn_bf16: w_dk_flash_attn_bf16,
        dk_flash_attn_f16: w_dk_flash_attn_f16,
        dk_sdpa_f32: w_dk_sdpa_f32,
        dk_fa2_fwd: w_dk_fa2_fwd,
        dk_int8_gemv_convrot_fused: w_dk_int8_gemv_convrot_fused,
        dk_bf16_gemv_fused: w_dk_bf16_gemv_fused,
        dk_llm_embed_gather_bf16: w_dk_llm_embed_gather_bf16,
        dk_qk_rms_rope_decode_bf16: w_dk_qk_rms_rope_decode_bf16,
        dk_kv_cache_write_prefill_bf16: w_dk_kv_cache_write_prefill_bf16,
        dk_gqa_decode_fallback_bf16: w_dk_gqa_decode_fallback_bf16,
        dk_llm_sample_token_bf16: w_dk_llm_sample_token_bf16,
        dk_hadamard_quant_int8_bf16: w_dk_hadamard_quant_int8_bf16,
        dk_hadamard_quant_int8_f16: w_dk_hadamard_quant_int8_f16,
        dk_int8_dequant_epilogue_bf16: w_dk_int8_dequant_epilogue_bf16,
        dk_int8_dequant_epilogue_f16: w_dk_int8_dequant_epilogue_f16,
        dk_int8_embedding_gather_bf16: w_dk_int8_embedding_gather_bf16,
        dk_dequant_convrot_i8_to_f32: w_dk_dequant_convrot_i8_to_f32,
        dk_rotate_quant_f32_to_i8: w_dk_rotate_quant_f32_to_i8,
        dk_conv1d_f32: w_dk_conv1d_f32,
        dk_conv_transpose1d_f32: w_dk_conv_transpose1d_f32,
        dk_snake_f32: w_dk_snake_f32,
        dk_upsample1d_kaiser2x12_f32: w_dk_upsample1d_kaiser2x12_f32,
        dk_clamp_scale_f32: w_dk_clamp_scale_f32,
        dk_conv3d_f16: w_dk_conv3d_f16,
        dk_rms_rope_2x2_strided_bf16: w_dk_rms_rope_2x2_strided_bf16,
        dk_layernorm_adaln_bf16: w_dk_layernorm_adaln_bf16,
        dk_gated_residual_adaln_bf16: w_dk_gated_residual_adaln_bf16,
        dk_flux_mlp_act_strided_bf16: w_dk_flux_mlp_act_strided_bf16,
        dk_copy_2d_strided_bf16: w_dk_copy_2d_strided_bf16,
        dk_nchw_to_nhwc_bf16: w_dk_nchw_to_nhwc_bf16,
        dk_nhwc_bf16_to_nchw: w_dk_nhwc_bf16_to_nchw,
        dk_groupnorm_silu_nhwc_bf16: w_dk_groupnorm_silu_nhwc_bf16,
        dk_im2col_2d_slice_nhwc_bf16: w_dk_im2col_2d_slice_nhwc_bf16,
        dk_im2col_2d_nhwc_bf16: w_dk_im2col_2d_nhwc_bf16,
        dk_bias_add_residual_bf16: w_dk_bias_add_residual_bf16,
        dk_add_emb_nhwc_bf16: w_dk_add_emb_nhwc_bf16,
        dk_upsample2x_nearest_nhwc_bf16: w_dk_upsample2x_nearest_nhwc_bf16,
        dk_avgpool2x_nhwc_bf16: w_dk_avgpool2x_nhwc_bf16,
        dk_concat_last_dim_bf16: w_dk_concat_last_dim_bf16,
        dk_geglu_bf16: w_dk_geglu_bf16,
        dk_gelu_exact_bf16: w_dk_gelu_exact_bf16,
        dk_scale_bf16: w_dk_scale_bf16,
        dk_ad_bfsc_to_bsfc_pe_bf16: w_dk_ad_bfsc_to_bsfc_pe_bf16,
        dk_ad_bsfc_to_bfsc_bf16: w_dk_ad_bsfc_to_bfsc_bf16,
        dk_ad_gather_window_bf16: w_dk_ad_gather_window_bf16,
        dk_ad_scatter_add_window_f32: w_dk_ad_scatter_add_window_f32,
        dk_ad_finalize_window_bf16: w_dk_ad_finalize_window_bf16,
        dk_softmax_rows_bf16: w_dk_softmax_rows_bf16,
        dk_patchify_3d_to_bf16: w_dk_patchify_3d_to_bf16,
        dk_unpatchify_3d_from_bf16: w_dk_unpatchify_3d_from_bf16,
        dk_scale_bypass_lora_lanes_bf16: w_dk_scale_bypass_lora_lanes_bf16,
        dk_window_gather_nd: w_dk_window_gather_nd,
        dk_window_scatter_add_nd_f32: w_dk_window_scatter_add_nd_f32,
        dk_window_finalize_nd: w_dk_window_finalize_nd,
        dk_llm_embed_gather_fp8_bf16: w_dk_llm_embed_gather_fp8_bf16,
        dk_fp8_dequant_tile: w_dk_fp8_dequant_tile,
        dk_nvfp4_quant_act: w_dk_nvfp4_quant_act,
        dk_nvfp4_dequant_tile: w_dk_nvfp4_dequant_tile,
        dk_apply_prequant_or_smooth: w_dk_apply_prequant_or_smooth,
        dk_nvfp4_gemv_fused_bf16: w_dk_nvfp4_gemv_fused_bf16,
        dk_fp8_quant_act: w_dk_fp8_quant_act,
        dk_fp8_gemv_fused_bf16: w_dk_fp8_gemv_fused_bf16,
        dk_w4a8_gemv_i8act_bf16: w_dk_w4a8_gemv_i8act_bf16,
        dk_w4a8_unpack_i8_tile: w_dk_w4a8_unpack_i8_tile,
        dk_svd_residual_m1_bf16: w_dk_svd_residual_m1_bf16,
        dk_quantize_f32_to_nvfp4_hi_first: w_dk_quantize_f32_to_nvfp4_hi_first,
        dk_quantize_f32_to_w4a8_convrot256: w_dk_quantize_f32_to_w4a8_convrot256,
        dk_pdd_head_combine_f32: w_dk_pdd_head_combine_f32,
        dk_patchify_3d_ex_to_bf16: w_dk_patchify_3d_ex_to_bf16,
        dk_negate_inplace_any: w_dk_negate_inplace_any,
        dk_scaled_add_bf16: w_dk_scaled_add_bf16,
        dk_rms_modulate_bf16: w_dk_rms_modulate_bf16,
        dk_rms_tanh_gated_residual_bf16: w_dk_rms_tanh_gated_residual_bf16,
        dk_wan_rms_norm_nthwc_bf16: w_dk_wan_rms_norm_nthwc_bf16,
        dk_wan_causal_im2col_3d_slice_bf16: w_dk_wan_causal_im2col_3d_slice_bf16,
        dk_wan_time_upsample2x_interleave_bf16: w_dk_wan_time_upsample2x_interleave_bf16,
        dk_wan_avg_down_3d_bf16: w_dk_wan_avg_down_3d_bf16,
        dk_wan_dup_up_3d_bf16: w_dk_wan_dup_up_3d_bf16,
        dk_wan_ncthw_to_nthwc_patchify_bf16: w_dk_wan_ncthw_to_nthwc_patchify_bf16,
        dk_wan_nthwc_unpatchify_to_ncthw: w_dk_wan_nthwc_unpatchify_to_ncthw,
        dk_quick_gelu_bf16: w_dk_quick_gelu_bf16,
        dk_geglu_split_bf16: w_dk_geglu_split_bf16,
        dk_masked_biased_sdpa_bf16: w_dk_masked_biased_sdpa_bf16,
        dk_t5_rel_pos_bias_f32: w_dk_t5_rel_pos_bias_f32,
        dk_zero_masked_tail_bf16: w_dk_zero_masked_tail_bf16,
        dk_fused_qk_rms_rope_2x2_inplace_bf16: w_dk_fused_qk_rms_rope_2x2_inplace_bf16,
        dk_rms_tanh_resid_rms_modulate_bf16: w_dk_rms_tanh_resid_rms_modulate_bf16,
        dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16: w_dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16,
        dk_ad_ln_bfsc_to_bsfc_pe_bf16: w_dk_ad_ln_bfsc_to_bsfc_pe_bf16,
        dk_ad_bsfc_to_bfsc_add_bf16: w_dk_ad_bsfc_to_bfsc_add_bf16,
        dk_mxfp8_dequant_tile: w_dk_mxfp8_dequant_tile,
        dk_mxfp8_quantize_act_swizzled: w_dk_mxfp8_quantize_act_swizzled,
        dk_mxfp8_gemv_fused_bf16: w_dk_mxfp8_gemv_fused_bf16,
        dk_gguf_dequant_tile: w_dk_gguf_dequant_tile,
        dk_gguf_gemv_fused_bf16: w_dk_gguf_gemv_fused_bf16,
        dk_relu_bf16: w_dk_relu_bf16,
        dk_accum_modulated_control_bf16: w_dk_accum_modulated_control_bf16,
        dk_adain_spatial_blend_bf16: w_dk_adain_spatial_blend_bf16,
        dk_patchify_2d_nchw_f32: w_dk_patchify_2d_nchw_f32,
        dk_vision_act_f32: w_dk_vision_act_f32,
        dk_strided_sdpa_f32: w_dk_strided_sdpa_f32,
        dk_set_attention_workspace: w_dk_set_attention_workspace,
        dk_get_attention_workspace: w_dk_get_attention_workspace,
        dk_prewarm_cudnn_sdpa: w_dk_prewarm_cudnn_sdpa,
        dk_prewarm_fa_tma_ws: w_dk_prewarm_fa_tma_ws,
        dk_prewarm_sage3_nvfp4: w_dk_prewarm_sage3_nvfp4,
        ..CPU_STUB_KERNEL_VTABLE
    };
}

#[cfg(feature = "xpu")]
mod xpu_vtable {
    use super::*;

    fn xpu_has_cutlass_int8() -> bool {
        true
    }

    pub static VTABLE: KernelVtable = KernelVtable {
        kind: BackendKind::Xpu,
        supports_ck_int8_sdpa: true,
        supports_sol_spark_sparse: true,
        has_cutlass_int8: xpu_has_cutlass_int8,
        ck_int8_sdpa_strided: crate::xpu::sage::ck_int8_sdpa_strided,
        sol_attn_workspace_bytes: crate::xpu::sol::sol_attn_workspace_bytes,
        dk_set_cutlass_workspace: crate::xpu::quant::dk_set_cutlass_workspace,
        launch_cutlass_int8_dequant: crate::xpu::quant::launch_cutlass_int8_dequant,
        launch_cutlass_int8_dequant_residual: crate::xpu::quant::launch_cutlass_int8_dequant_residual,
        launch_quantize_int8_rowwise_convrot64_kernel: crate::xpu::quant::launch_quantize_int8_rowwise_convrot64_kernel,
        spark_attn_workspace_bytes: crate::xpu::sol::spark_attn_workspace_bytes,
        launch_sol_attn: crate::xpu::sol::launch_sol_attn,
        launch_sol_attn_strided: crate::xpu::sol::launch_sol_attn_strided,
        launch_spark_attn_strided: crate::xpu::sol::launch_spark_attn_strided,
        dk_cast_f32_to_bf16: crate::xpu::basic::dk_cast_f32_to_bf16,
        dk_cast_bf16_to_f32: crate::xpu::basic::dk_cast_bf16_to_f32,
        dk_cast_f32_to_f16: crate::xpu::basic::dk_cast_f32_to_f16,
        dk_cast_f16_to_f32: crate::xpu::basic::dk_cast_f16_to_f32,
        dk_cast_f16_to_bf16: crate::xpu::basic::dk_cast_f16_to_bf16,
        dk_transpose_to_f32: crate::xpu::elementwise::dk_transpose_to_f32,
        dk_transpose_to_bf16: crate::xpu::elementwise::dk_transpose_to_bf16,
        dk_transpose_from_bf16: crate::xpu::elementwise::dk_transpose_from_bf16,
        dk_strided_rms_split_rope_bf16: crate::xpu::norm_rope::dk_strided_rms_split_rope_bf16,
        dk_uniform_gated_residual_bf16: crate::xpu::elementwise::dk_uniform_gated_residual_bf16,
        dk_ltx_audio_patchify_to_bf16: crate::xpu::control_window::dk_ltx_audio_patchify_to_bf16,
        dk_ltx_audio_unpatchify_from_bf16: crate::xpu::control_window::dk_ltx_audio_unpatchify_from_bf16,
        dk_h3_patchify_video_to_f32: crate::xpu::control_window::dk_h3_patchify_video_to_f32,
        dk_h3_unpatchify_neg_video_from_f32: crate::xpu::control_window::dk_h3_unpatchify_neg_video_from_f32,
        dk_h3_pack_audio_to_f32: crate::xpu::control_window::dk_h3_pack_audio_to_f32,
        dk_h3_unpack_neg_audio_from_f32: crate::xpu::control_window::dk_h3_unpack_neg_audio_from_f32,
        dk_silu_f32: crate::xpu::basic::dk_silu_f32,
        dk_silu_bf16: crate::xpu::basic::dk_silu_bf16,
        dk_gelu_tanh_bf16: crate::xpu::basic::dk_gelu_tanh_bf16,
        dk_gelu_tanh_f16: crate::xpu::basic::dk_gelu_tanh_f16,
        dk_scale_shift_segmented_bf16: crate::xpu::elementwise::dk_scale_shift_segmented_bf16,
        dk_rope_per_head_bf16: crate::xpu::norm_rope::dk_rope_per_head_bf16,
        dk_swiglu_bf16: crate::xpu::basic::dk_swiglu_bf16,
        dk_swiglu_f16: crate::xpu::basic::dk_swiglu_f16,
        dk_add_inplace_bf16: crate::xpu::basic::dk_add_inplace_bf16,
        dk_add_inplace_f16: crate::xpu::basic::dk_add_inplace_f16,
        dk_add_inplace_f32: crate::xpu::basic::dk_add_inplace_f32,
        dk_gated_residual_segmented_bf16: crate::xpu::elementwise::dk_gated_residual_segmented_bf16,
        dk_scaled_residual_f16: crate::xpu::elementwise::dk_scaled_residual_f16,
        dk_rms_norm_bf16: crate::xpu::basic::dk_rms_norm_bf16,
        dk_rms_norm_f16: crate::xpu::basic::dk_rms_norm_f16,
        dk_layer_norm_bf16: crate::xpu::basic::dk_layer_norm_bf16,
        dk_layer_norm_f16: crate::xpu::basic::dk_layer_norm_f16,
        dk_layer_norm_f32: crate::xpu::basic::dk_layer_norm_f32,
        dk_rms_adaln_segmented_bf16: crate::xpu::norm_rope::dk_rms_adaln_segmented_bf16,
        dk_qk_rms_rope_split_half_bf16: crate::xpu::norm_rope::dk_qk_rms_rope_split_half_bf16,
        dk_qk_rms_rope_split_half_f16: crate::xpu::norm_rope::dk_qk_rms_rope_split_half_f16,
        dk_qk_rms_rope_split_half_f32: crate::xpu::norm_rope::dk_qk_rms_rope_split_half_f32,
        dk_flash_attn_bf16: crate::xpu::attention::dk_flash_attn_bf16,
        dk_flash_attn_f16: crate::xpu::attention::dk_flash_attn_f16,
        dk_sdpa_f32: crate::xpu::attention::dk_sdpa_f32,
        dk_has_cute_fa2: crate::xpu::attention::dk_has_cute_fa2,
        dk_fa2_fwd: crate::xpu::attention::dk_fa2_fwd,
        dk_fa2_splitkv_scratch_bytes: crate::xpu::attention::dk_fa2_splitkv_scratch_bytes,
        dk_fa2_splitkv_decode: crate::xpu::attention::dk_fa2_splitkv_decode,
        dk_int8_gemv_convrot_fused: crate::xpu::quant::dk_int8_gemv_convrot_fused,
        dk_bf16_gemv_fused: crate::xpu::quant::dk_bf16_gemv_fused,
        dk_llm_embed_gather_bf16: crate::xpu::quant::dk_llm_embed_gather_bf16,
        dk_qk_rms_rope_decode_bf16: crate::xpu::norm_rope::dk_qk_rms_rope_decode_bf16,
        dk_kv_cache_write_prefill_bf16: crate::xpu::attention::dk_kv_cache_write_prefill_bf16,
        dk_gqa_decode_fallback_bf16: crate::xpu::attention::dk_gqa_decode_fallback_bf16,
        dk_llm_sample_token_bf16: crate::xpu::attention::dk_llm_sample_token_bf16,
        dk_hadamard_quant_int8_bf16: crate::xpu::quant::dk_hadamard_quant_int8_bf16,
        dk_hadamard_quant_int8_f16: crate::xpu::quant::dk_hadamard_quant_int8_f16,
        dk_int8_dequant_epilogue_bf16: crate::xpu::quant::dk_int8_dequant_epilogue_bf16,
        dk_int8_dequant_epilogue_f16: crate::xpu::quant::dk_int8_dequant_epilogue_f16,
        dk_int8_embedding_gather_bf16: crate::xpu::quant::dk_int8_embedding_gather_bf16,
        dk_dequant_convrot_i8_to_f32: crate::xpu::quant::dk_dequant_convrot_i8_to_f32,
        dk_rotate_quant_f32_to_i8: crate::xpu::quant::dk_rotate_quant_f32_to_i8,
        dk_conv1d_f32: crate::xpu::control_window::dk_conv1d_f32,
        dk_conv_transpose1d_f32: crate::xpu::control_window::dk_conv_transpose1d_f32,
        dk_snake_f32: crate::xpu::control_window::dk_snake_f32,
        dk_upsample1d_kaiser2x12_f32: crate::xpu::control_window::dk_upsample1d_kaiser2x12_f32,
        dk_clamp_scale_f32: crate::xpu::elementwise::dk_clamp_scale_f32,
        dk_rms_rope_2x2_strided_bf16: crate::xpu::norm_rope::dk_rms_rope_2x2_strided_bf16,
        dk_layernorm_adaln_bf16: crate::xpu::norm_rope::dk_layernorm_adaln_bf16,
        dk_gated_residual_adaln_bf16: crate::xpu::norm_rope::dk_gated_residual_adaln_bf16,
        dk_flux_mlp_act_strided_bf16: crate::xpu::elementwise::dk_flux_mlp_act_strided_bf16,
        dk_copy_2d_strided_bf16: crate::xpu::elementwise::dk_copy_2d_strided_bf16,
        dk_groupnorm_silu_nhwc_bf16: crate::xpu::norm_rope::dk_groupnorm_silu_nhwc_bf16,
        dk_bias_add_residual_bf16: crate::xpu::elementwise::dk_bias_add_residual_bf16,
        dk_concat_last_dim_bf16: crate::xpu::elementwise::dk_concat_last_dim_bf16,
        dk_geglu_bf16: crate::xpu::elementwise::dk_geglu_bf16,
        dk_gelu_exact_bf16: crate::xpu::elementwise::dk_gelu_exact_bf16,
        dk_scale_bf16: crate::xpu::basic::dk_scale_bf16,
        dk_ad_bfsc_to_bsfc_pe_bf16: crate::xpu::control_window::dk_ad_bfsc_to_bsfc_pe_bf16,
        dk_ad_bsfc_to_bfsc_bf16: crate::xpu::control_window::dk_ad_bsfc_to_bfsc_bf16,
        dk_ad_gather_window_bf16: crate::xpu::control_window::dk_ad_gather_window_bf16,
        dk_ad_scatter_add_window_f32: crate::xpu::control_window::dk_ad_scatter_add_window_f32,
        dk_ad_finalize_window_bf16: crate::xpu::control_window::dk_ad_finalize_window_bf16,
        dk_softmax_rows_bf16: crate::xpu::attention::dk_softmax_rows_bf16,
        dk_scale_bypass_lora_lanes_bf16: crate::xpu::control_window::dk_scale_bypass_lora_lanes_bf16,
        dk_window_gather_nd: crate::xpu::control_window::dk_window_gather_nd,
        dk_window_scatter_add_nd_f32: crate::xpu::control_window::dk_window_scatter_add_nd_f32,
        dk_window_finalize_nd: crate::xpu::control_window::dk_window_finalize_nd,
        dk_llm_embed_gather_fp8_bf16: crate::xpu::quant::dk_llm_embed_gather_fp8_bf16,
        dk_fp8_dequant_tile: crate::xpu::quant::dk_fp8_dequant_tile,
        dk_nvfp4_quant_act: crate::xpu::quant::dk_nvfp4_quant_act,
        dk_nvfp4_gemm: crate::xpu::quant::dk_nvfp4_gemm,
        dk_nvfp4_dequant_tile: crate::xpu::quant::dk_nvfp4_dequant_tile,
        dk_apply_prequant_or_smooth: crate::xpu::quant::dk_apply_prequant_or_smooth,
        dk_nvfp4_gemv_fused_bf16: crate::xpu::quant::dk_nvfp4_gemv_fused_bf16,
        dk_fp8_quant_act: crate::xpu::quant::dk_fp8_quant_act,
        dk_fp8_gemv_fused_bf16: crate::xpu::quant::dk_fp8_gemv_fused_bf16,
        dk_w4a8_gemv_i8act_bf16: crate::xpu::quant::dk_w4a8_gemv_i8act_bf16,
        dk_w4a8_unpack_i8_tile: crate::xpu::quant::dk_w4a8_unpack_i8_tile,
        dk_w4a8_mma_gemm: crate::xpu::quant::dk_w4a8_mma_gemm,
        dk_svd_residual_m1_bf16: crate::xpu::quant::dk_svd_residual_m1_bf16,
        dk_fp8_pvskip_attn_bf16: crate::xpu::attention::dk_fp8_pvskip_attn_bf16,
        dk_nvfp4_w4a16_mma_gemm: crate::xpu::quant::dk_nvfp4_w4a16_mma_gemm,
        dk_quantize_f32_to_nvfp4_hi_first: crate::xpu::quant::dk_quantize_f32_to_nvfp4_hi_first,
        dk_quantize_f32_to_w4a8_convrot256: crate::xpu::quant::dk_quantize_f32_to_w4a8_convrot256,
        dk_pdd_head_combine_f32: crate::xpu::control_window::dk_pdd_head_combine_f32,
        dk_negate_inplace_any: crate::xpu::elementwise::dk_negate_inplace_any,
        dk_scaled_add_bf16: crate::xpu::elementwise::dk_scaled_add_bf16,
        dk_rms_modulate_bf16: crate::xpu::norm_rope::dk_rms_modulate_bf16,
        dk_rms_tanh_gated_residual_bf16: crate::xpu::norm_rope::dk_rms_tanh_gated_residual_bf16,
        dk_wan_rms_norm_nthwc_bf16: crate::xpu::norm_rope::dk_wan_rms_norm_nthwc_bf16,
        dk_quick_gelu_bf16: crate::xpu::elementwise::dk_quick_gelu_bf16,
        dk_geglu_split_bf16: crate::xpu::elementwise::dk_geglu_split_bf16,
        dk_masked_biased_sdpa_bf16: crate::xpu::attention::dk_masked_biased_sdpa_bf16,
        dk_t5_rel_pos_bias_f32: crate::xpu::attention::dk_t5_rel_pos_bias_f32,
        dk_zero_masked_tail_bf16: crate::xpu::elementwise::dk_zero_masked_tail_bf16,
        dk_fused_qk_rms_rope_2x2_inplace_bf16: crate::xpu::norm_rope::dk_fused_qk_rms_rope_2x2_inplace_bf16,
        dk_rms_tanh_resid_rms_modulate_bf16: crate::xpu::norm_rope::dk_rms_tanh_resid_rms_modulate_bf16,
        dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16: crate::xpu::norm_rope::dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16,
        dk_ad_ln_bfsc_to_bsfc_pe_bf16: crate::xpu::control_window::dk_ad_ln_bfsc_to_bsfc_pe_bf16,
        dk_ad_bsfc_to_bfsc_add_bf16: crate::xpu::control_window::dk_ad_bsfc_to_bfsc_add_bf16,
        dk_mxfp8_dequant_tile: crate::xpu::quant::dk_mxfp8_dequant_tile,
        dk_mxfp8_quantize_act_swizzled: crate::xpu::quant::dk_mxfp8_quantize_act_swizzled,
        dk_mxfp8_gemv_fused_bf16: crate::xpu::quant::dk_mxfp8_gemv_fused_bf16,
        dk_gguf_dequant_tile: crate::xpu::quant::dk_gguf_dequant_tile,
        dk_gguf_gemv_fused_bf16: crate::xpu::quant::dk_gguf_gemv_fused_bf16,
        dk_relu_bf16: crate::xpu::elementwise::dk_relu_bf16,
        dk_accum_modulated_control_bf16: crate::xpu::control_window::dk_accum_modulated_control_bf16,
        dk_adain_spatial_blend_bf16: crate::xpu::control_window::dk_adain_spatial_blend_bf16,
        dk_vision_act_f32: crate::xpu::elementwise::dk_vision_act_f32,
        dk_strided_sdpa_f32: crate::xpu::attention::dk_strided_sdpa_f32,
        dk_set_attention_workspace: crate::xpu::attention::dk_set_attention_workspace,
        dk_get_attention_workspace: crate::xpu::attention::dk_get_attention_workspace,
        dk_cudnn_sdpa_fwd: crate::xpu::attention::dk_cudnn_sdpa_fwd,
        dk_fa_tma_ws_fwd: crate::xpu::attention::dk_fa_tma_ws_fwd,
        dk_sage3_nvfp4_attn_fwd: crate::xpu::attention::dk_sage3_nvfp4_attn_fwd,
        dk_add_emb_nhwc_bf16: crate::xpu::conv_layout::dk_add_emb_nhwc_bf16,
        dk_apply_head_sigmoid_gate_bf16: crate::xpu::conv_layout::dk_apply_head_sigmoid_gate_bf16,
        dk_avgpool2x_nhwc_bf16: crate::xpu::conv_layout::dk_avgpool2x_nhwc_bf16,
        dk_conv3d_f16: crate::xpu::conv_layout::dk_conv3d_f16,
        dk_im2col_2d_nhwc_bf16: crate::xpu::conv_layout::dk_im2col_2d_nhwc_bf16,
        dk_im2col_2d_slice_nhwc_bf16: crate::xpu::conv_layout::dk_im2col_2d_slice_nhwc_bf16,
        dk_implicit_gemm_conv2d_nhwc_bf16: crate::xpu::conv_layout::dk_implicit_gemm_conv2d_nhwc_bf16,
        dk_implicit_gemm_conv3d_causal_bf16: crate::xpu::conv_layout::dk_implicit_gemm_conv3d_causal_bf16,
        dk_nchw_to_nhwc_bf16: crate::xpu::conv_layout::dk_nchw_to_nhwc_bf16,
        dk_nhwc_bf16_to_nchw: crate::xpu::conv_layout::dk_nhwc_bf16_to_nchw,
        dk_patchify_2d_nchw_f32: crate::xpu::conv_layout::dk_patchify_2d_nchw_f32,
        dk_patchify_3d_ex_to_bf16: crate::xpu::conv_layout::dk_patchify_3d_ex_to_bf16,
        dk_patchify_3d_to_bf16: crate::xpu::conv_layout::dk_patchify_3d_to_bf16,
        dk_unpatchify_3d_from_bf16: crate::xpu::conv_layout::dk_unpatchify_3d_from_bf16,
        dk_upsample2x_nearest_nhwc_bf16: crate::xpu::conv_layout::dk_upsample2x_nearest_nhwc_bf16,
        dk_wan_avg_down_3d_bf16: crate::xpu::conv_layout::dk_wan_avg_down_3d_bf16,
        dk_wan_causal_im2col_3d_slice_bf16: crate::xpu::conv_layout::dk_wan_causal_im2col_3d_slice_bf16,
        dk_wan_dup_up_3d_bf16: crate::xpu::conv_layout::dk_wan_dup_up_3d_bf16,
        dk_wan_ncthw_to_nthwc_patchify_bf16: crate::xpu::conv_layout::dk_wan_ncthw_to_nthwc_patchify_bf16,
        dk_wan_nthwc_unpatchify_to_ncthw: crate::xpu::conv_layout::dk_wan_nthwc_unpatchify_to_ncthw,
        dk_wan_time_upsample2x_interleave_bf16: crate::xpu::conv_layout::dk_wan_time_upsample2x_interleave_bf16,
        ..CPU_STUB_KERNEL_VTABLE
    };
}

#[cfg(feature = "vulkan")]
mod vulkan_vtable {
    use super::*;

    pub static VTABLE: KernelVtable = KernelVtable {
        kind: BackendKind::Vulkan,
        ..CPU_STUB_KERNEL_VTABLE
    };
}

/// The CPU backend's kernels: the entries in `crate::cpu::IMPLEMENTED`, and the stub for
/// every other entry.
pub static CPU_KERNEL_VTABLE: KernelVtable = KernelVtable {
    kind: BackendKind::Cpu,
    sample_sorted: Some(crate::cpu::sample_sorted),
    dk_gguf_gemm_f32: crate::cpu::dk_gguf_gemm_f32,
    dk_llm_embed_gather_gguf_f32: crate::cpu::dk_llm_embed_gather_gguf_f32,
    dk_llm_embed_gather_bf16_table_f32: crate::cpu::dk_llm_embed_gather_bf16_table_f32,
    dk_llm_sample_token_f32: crate::cpu::dk_llm_sample_token_f32,
    dk_gqa_decode_fallback_f16: crate::cpu::dk_gqa_decode_fallback_f16,
    dk_qkv_rms_rope_decode_f32_to_f16: crate::cpu::dk_qkv_rms_rope_decode_f32_to_f16,
    dk_gguf_gemv_fused_f32: crate::cpu::dk_gguf_gemv_fused_f32,
    dk_gemv_fused_f32: crate::cpu::dk_gemv_fused_f32,
    dk_cast_f32_to_f16: crate::cpu::dk_cast_f32_to_f16,
    dk_cast_f16_to_bf16: crate::cpu::dk_cast_f16_to_bf16,
    dk_cast_f16_to_f32: crate::cpu::dk_cast_f16_to_f32,
    dk_add_inplace_f32: crate::cpu::dk_add_inplace_f32,
    dk_act_f32_split: crate::cpu::dk_act_f32_split,
    dk_qk_rms_rope_split_half_f32_w16: crate::cpu::dk_qk_rms_rope_split_half_f32_w16,
    dk_swiglu_bf16: crate::cpu::dk_swiglu_bf16,
    dk_add_inplace_bf16: crate::cpu::dk_add_inplace_bf16,
    dk_scaled_add_bf16: crate::cpu::dk_scaled_add_bf16,
    dk_rms_norm_bf16: crate::cpu::dk_rms_norm_bf16,
    dk_qk_rms_rope_split_half_bf16: crate::cpu::dk_qk_rms_rope_split_half_bf16,
    dk_fa2_fwd: crate::cpu::dk_fa2_fwd,
    dk_bf16_gemv_fused: crate::cpu::dk_bf16_gemv_fused,
    dk_llm_embed_gather_bf16: crate::cpu::dk_llm_embed_gather_bf16,
    dk_qk_rms_rope_decode_bf16: crate::cpu::dk_qk_rms_rope_decode_bf16,
    dk_kv_cache_write_prefill_bf16: crate::cpu::dk_kv_cache_write_prefill_bf16,
    dk_gqa_decode_fallback_bf16: crate::cpu::dk_gqa_decode_fallback_bf16,
    dk_llm_sample_token_bf16: crate::cpu::dk_llm_sample_token_bf16,
    dk_copy_2d_strided_bf16: crate::cpu::dk_copy_2d_strided_bf16,
    dk_gguf_dequant_tile: crate::cpu::dk_gguf_dequant_tile,
    dk_gguf_gemv_fused_bf16: crate::cpu::dk_gguf_gemv_fused_bf16,
    dk_llm_embed_gather_gguf_bf16: crate::cpu::dk_llm_embed_gather_gguf_bf16,
    dk_accum_modulated_control_bf16: crate::cpu::dk_accum_modulated_control_bf16,
    dk_add_emb_nhwc_bf16: crate::cpu::dk_add_emb_nhwc_bf16,
    dk_avgpool2x_nhwc_bf16: crate::cpu::dk_avgpool2x_nhwc_bf16,
    dk_bias_add_residual_bf16: crate::cpu::dk_bias_add_residual_bf16,
    dk_cast_bf16_to_f32: crate::cpu::dk_cast_bf16_to_f32,
    dk_concat_last_dim_bf16: crate::cpu::dk_concat_last_dim_bf16,
    dk_gated_residual_adaln_bf16: crate::cpu::dk_gated_residual_adaln_bf16,
    dk_geglu_bf16: crate::cpu::dk_geglu_bf16,
    dk_groupnorm_silu_nhwc_bf16: crate::cpu::dk_groupnorm_silu_nhwc_bf16,
    dk_im2col_2d_slice_nhwc_bf16: crate::cpu::dk_im2col_2d_slice_nhwc_bf16,
    dk_wan_causal_im2col_3d_slice_bf16: crate::cpu::dk_wan_causal_im2col_3d_slice_bf16,
    dk_layer_norm_bf16: crate::cpu::dk_layer_norm_bf16,
    dk_layernorm_adaln_bf16: crate::cpu::dk_layernorm_adaln_bf16,
    dk_masked_biased_sdpa_bf16: crate::cpu::dk_masked_biased_sdpa_bf16,
    dk_nchw_to_nhwc_bf16: crate::cpu::dk_nchw_to_nhwc_bf16,
    dk_nhwc_bf16_to_nchw: crate::cpu::dk_nhwc_bf16_to_nchw,
    dk_flux_mlp_act_strided_bf16: crate::cpu::dk_flux_mlp_act_strided_bf16,
    dk_gelu_exact_bf16: crate::cpu::dk_gelu_exact_bf16,
    dk_gelu_tanh_bf16: crate::cpu::dk_gelu_tanh_bf16,
    dk_quick_gelu_bf16: crate::cpu::dk_quick_gelu_bf16,
    dk_relu_bf16: crate::cpu::dk_relu_bf16,
    dk_rms_rope_2x2_strided_bf16: crate::cpu::dk_rms_rope_2x2_strided_bf16,
    dk_silu_bf16: crate::cpu::dk_silu_bf16,
    dk_softmax_rows_bf16: crate::cpu::dk_softmax_rows_bf16,
    dk_transpose_to_bf16: crate::cpu::dk_transpose_to_bf16,
    dk_upsample2x_nearest_nhwc_bf16: crate::cpu::dk_upsample2x_nearest_nhwc_bf16,
    ..CPU_STUB_KERNEL_VTABLE
};

static KERNEL_VTABLES: [AtomicPtr<KernelVtable>; 6] = [
    // 0: Cuda
    {
        #[cfg(dk_has_cuda_kernels)]
        {
            AtomicPtr::new((&cuda_ffi::VTABLE as *const KernelVtable).cast_mut())
        }
        #[cfg(not(dk_has_cuda_kernels))]
        {
            AtomicPtr::new((&CPU_STUB_KERNEL_VTABLE as *const KernelVtable).cast_mut())
        }
    },
    // 1: Rocm
    {
        #[cfg(dk_rocm_kernels)]
        {
            AtomicPtr::new((&rocm_ffi::VTABLE as *const KernelVtable).cast_mut())
        }
        #[cfg(not(dk_rocm_kernels))]
        {
            AtomicPtr::new((&CPU_STUB_KERNEL_VTABLE as *const KernelVtable).cast_mut())
        }
    },
    // 2: Xpu
    {
        #[cfg(feature = "xpu")]
        {
            AtomicPtr::new((&xpu_vtable::VTABLE as *const KernelVtable).cast_mut())
        }
        #[cfg(not(feature = "xpu"))]
        {
            AtomicPtr::new((&CPU_STUB_KERNEL_VTABLE as *const KernelVtable).cast_mut())
        }
    },
    // 3: Metal
    {
        #[cfg(dk_has_metal_kernels)]
        {
            AtomicPtr::new((&metal_ffi::VTABLE as *const KernelVtable).cast_mut())
        }
        #[cfg(not(dk_has_metal_kernels))]
        {
            AtomicPtr::new((&CPU_STUB_KERNEL_VTABLE as *const KernelVtable).cast_mut())
        }
    },
    // 4: Vulkan
    {
        #[cfg(feature = "vulkan")]
        {
            AtomicPtr::new((&vulkan_vtable::VTABLE as *const KernelVtable).cast_mut())
        }
        #[cfg(not(feature = "vulkan"))]
        {
            AtomicPtr::new((&CPU_STUB_KERNEL_VTABLE as *const KernelVtable).cast_mut())
        }
    },
    // 5: Cpu
    AtomicPtr::new((&CPU_KERNEL_VTABLE as *const KernelVtable).cast_mut()),
];

pub unsafe fn install_external_kernel_vtable(kind: BackendKind, vtable: &'static KernelVtable) {
    KERNEL_VTABLES[kind as usize].store(
        (vtable as *const KernelVtable).cast_mut(),
        Ordering::Release,
    );
    if kind == BackendKind::Cuda {
        crate::dispatch::register_kernel_dispatch(&crate::dispatch::DYNAMIC_CUDA_KERNEL_DISPATCH);
    }
}

#[cold]
fn try_adopt_external_kernel_vtable(kind: BackendKind) -> &'static KernelVtable {
    let ext = dinkster_hal::vtable::external_kernel_vtable_ptr(
        kind,
        std::mem::size_of::<KernelVtable>(),
    ) as *const KernelVtable;
    if !ext.is_null() && unsafe { (*ext).kind == kind } {
        unsafe { install_external_kernel_vtable(kind, &*ext) };
        return unsafe { &*ext };
    }
    &CPU_STUB_KERNEL_VTABLE
}

/// Returns `true` when `kind` has a compiled or dynamically loaded [`KernelVtable`].
#[inline]
pub fn has_loaded_kernel_vtable(kind: BackendKind) -> bool {
    match kind {
        BackendKind::Cpu => true,
        other => kernel_vtable_for(other).kind == other,
    }
}

/// Returns the static [`KernelVtable`] for `kind` (`CPU_STUB_KERNEL_VTABLE` when uncompiled).
#[inline(always)]
pub fn kernel_vtable_for(kind: BackendKind) -> &'static KernelVtable {
    let ptr = KERNEL_VTABLES[kind as usize].load(Ordering::Relaxed);
    if kind != BackendKind::Cpu && unsafe { (*ptr).kind } == BackendKind::Cpu {
        return try_adopt_external_kernel_vtable(kind);
    }
    unsafe { &*ptr }
}

/// Returns the [`KernelVtable`] bound to the current OS thread in `O(1)` (`~0.3 ns`).
#[inline(always)]
pub fn active_kernel_vtable() -> &'static KernelVtable {
    kernel_vtable_for(dinkster_hal::active_thread_backend_kind())
}
