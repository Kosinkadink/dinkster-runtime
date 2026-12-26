//! Kernel entries of the CPU backend.
//!
//! Each entry does the arithmetic its CUDA counterpart does, with the same points at which a
//! value is rounded to its storage type, and runs to completion before it returns: the
//! `stream` argument is ignored. Rows of a matrix are shared out over the CPU backend's
//! threads (`dinkster_hal::cpu::parallel_for`) once the work is large enough to pay for it.
//!
//! `IMPLEMENTED` lists the entries the CPU table fills. Every other entry of
//! `CPU_KERNEL_VTABLE` is the stub, so a model that calls one outside this list is not
//! supported on the CPU yet; `DK_KERNEL_TRACE` shows which entries a run called.

use std::ffi::c_void;

mod attention;
mod f32act;
mod gguf;
#[cfg(target_arch = "x86_64")]
mod gguf_gemm;
mod image;
mod llm;
mod llm_f32;
mod simd;

pub(crate) use attention::*;
pub(crate) use f32act::*;
pub(crate) use gguf::*;
pub(crate) use image::*;
pub(crate) use llm::*;
pub(crate) use llm_f32::*;

/// The kernel entries `CPU_KERNEL_VTABLE` implements. Prewarm and workspace entries, which
/// have nothing to do on a CPU, are not listed.
pub const IMPLEMENTED: &[&str] = &[
    "dk_accum_modulated_control_bf16",
    "dk_act_f32_split",
    "dk_add_emb_nhwc_bf16",
    "dk_add_inplace_bf16",
    "dk_add_inplace_f32",
    "dk_avgpool2x_nhwc_bf16",
    "dk_bf16_gemv_fused",
    "dk_bias_add_residual_bf16",
    "dk_cast_bf16_to_f32",
    "dk_cast_f16_to_bf16",
    "dk_cast_f16_to_f32",
    "dk_cast_f32_to_f16",
    "dk_concat_last_dim_bf16",
    "dk_copy_2d_strided_bf16",
    "dk_fa2_fwd",
    "dk_flux_mlp_act_strided_bf16",
    "dk_gated_residual_adaln_bf16",
    "dk_geglu_bf16",
    "dk_gelu_exact_bf16",
    "dk_gelu_tanh_bf16",
    "dk_gemv_fused_f32",
    "dk_gguf_dequant_tile",
    "dk_gguf_gemm_f32",
    "dk_gguf_gemv_fused_bf16",
    "dk_gguf_gemv_fused_f32",
    "dk_gqa_decode_fallback_bf16",
    "dk_gqa_decode_fallback_f16",
    "dk_groupnorm_silu_nhwc_bf16",
    "dk_im2col_2d_slice_nhwc_bf16",
    "dk_kv_cache_write_prefill_bf16",
    "dk_layer_norm_bf16",
    "dk_layernorm_adaln_bf16",
    "dk_llm_embed_gather_bf16",
    "dk_llm_embed_gather_bf16_table_f32",
    "dk_llm_embed_gather_gguf_bf16",
    "dk_llm_embed_gather_gguf_f32",
    "dk_llm_sample_token_bf16",
    "dk_llm_sample_token_f32",
    "dk_llm_sample_sorted",
    "dk_masked_biased_sdpa_bf16",
    "dk_nchw_to_nhwc_bf16",
    "dk_nhwc_bf16_to_nchw",
    "dk_qk_rms_rope_decode_bf16",
    "dk_qk_rms_rope_split_half_bf16",
    "dk_qk_rms_rope_split_half_f32_w16",
    "dk_qkv_rms_rope_decode_f32_to_f16",
    "dk_quick_gelu_bf16",
    "dk_relu_bf16",
    "dk_rms_norm_bf16",
    "dk_rms_rope_2x2_strided_bf16",
    "dk_scaled_add_bf16",
    "dk_silu_bf16",
    "dk_softmax_rows_bf16",
    "dk_swiglu_bf16",
    "dk_transpose_to_bf16",
    "dk_upsample2x_nearest_nhwc_bf16",
    "dk_wan_causal_im2col_3d_slice_bf16",
];

/// Entries that are called on the CPU and rightly do nothing or answer "no": warm-ups,
/// workspaces a GPU kernel would use, and probes for GPU-only kernels whose callers fall back
/// to an entry in `IMPLEMENTED`.
pub const NOTHING_TO_DO: &[&str] = &[
    "dk_fa2_splitkv_decode",
    "dk_fa2_splitkv_scratch_bytes",
    "dk_get_attention_workspace",
    "dk_has_cudnn_sdpa",
    "dk_groupnorm_silu_inplace_nhwc_bf16",
    "dk_has_sage3_nvfp4",
    "dk_implicit_gemm_conv2d_nhwc_bf16",
    "dk_implicit_gemm_conv2d_takes_nhwc_bf16",
    "dk_implicit_gemm_conv2d_up2x_nhwc_bf16",
    "dk_groupnorm_rows_sums_nhwc_bf16",
    "dk_groupnorm_silu_rows_nhwc_bf16",
    "dk_implicit_gemm_conv2d_rows_nhwc_bf16",
    "dk_implicit_gemm_conv3d_causal_bf16",
    "dk_llm_decode_attn_f32",
    "dk_prewarm_ck_int8",
    "dk_prewarm_cudnn_sdpa",
    "dk_prewarm_fa_tma_ws",
    "dk_prewarm_sage3_nvfp4",
    "dk_set_attention_workspace",
];

/// The entries in `called` (as `DK_KERNEL_TRACE` records them) that the CPU backend neither
/// implements nor may ignore.
pub fn unsupported_entries<'a>(called: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    called
        .into_iter()
        .filter(|name| !IMPLEMENTED.contains(name) && !NOTHING_TO_DO.contains(name))
        .collect()
}

/// A BF16 value as FP32.
#[inline(always)]
pub(crate) fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// `x` as BF16 bits, rounded to nearest even.
#[inline(always)]
pub(crate) fn to_bf(x: f32) -> u16 {
    dinkster_hal::cpu::f32_to_bf16_bits(x)
}

/// `x` after a round trip through BF16, where the CUDA kernel stores an intermediate.
#[inline(always)]
pub(crate) fn round_bf(x: f32) -> f32 {
    bf(to_bf(x))
}

#[inline(always)]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    const K0: f32 = 0.797_884_560_802_865_4;
    const K1: f32 = 0.044715;
    0.5 * x * (1.0 + (K0 * (x + K1 * x * x * x)).tanh())
}

/// An address handed to tasks that each write a part of it nobody else writes.
#[derive(Clone, Copy)]
pub(crate) struct Shared<T>(pub *mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

#[derive(Clone, Copy)]
pub(crate) struct SharedConst<T>(pub *const T);
unsafe impl<T> Send for SharedConst<T> {}
unsafe impl<T> Sync for SharedConst<T> {}

/// Multiply-adds below which an entry stays on the calling thread: handing rows to the other
/// threads costs more than this much arithmetic.
pub(crate) const PARALLEL_MIN_WORK: usize = 1 << 18;

/// Runs of rows an entry makes for each thread. The threads take runs as they come free, so
/// with several each a thread the scheduler holds up delays the entry by a part of its share
/// and not all of it.
const RUNS_PER_THREAD: usize = 4;

/// Runs `body(first, count)` over `0..items` in runs of at least `min_run`, on the CPU
/// backend's threads when `work` is large enough and there is more than one run, else on the
/// calling thread.
pub(crate) fn for_each_run(
    items: usize,
    min_run: usize,
    work: usize,
    body: impl Fn(usize, usize) + Sync + Send,
) {
    if items == 0 {
        return;
    }
    let threads = dinkster_hal::cpu::num_threads();
    let min_run = min_run.max(1);
    if work < PARALLEL_MIN_WORK || threads == 1 || items <= min_run {
        body(0, items);
        return;
    }
    let run = items.div_ceil(threads * RUNS_PER_THREAD).max(min_run);
    let runs = items.div_ceil(run);
    dinkster_hal::cpu::parallel_for(runs, &|r| {
        let first = r * run;
        body(first, run.min(items - first));
    });
}

/// `dst[i] = round(dst[i] + src[i])` over `n` elements.
pub(crate) unsafe fn dk_add_inplace_bf16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void) {
    dk_scaled_add_bf16(dst, src, 1.0, n, stream);
}

#[inline]
pub(crate) unsafe fn dk_scaled_add_bf16(dst: *mut c_void, src: *const c_void, scale: f32, n: i64, _stream: *mut c_void) {
    if n <= 0 || scale == 0.0 {
        return;
    }
    let n = n as usize;
    let (dst, src) = (Shared(dst as *mut u16), SharedConst(src as *const u16));
    for_each_run(n, 4096, n, move |first, count| {
        let (dst, src) = (dst, src);
        let d = std::slice::from_raw_parts_mut(dst.0.add(first), count);
        let s = std::slice::from_raw_parts(src.0.add(first), count);
        for (o, &v) in d.iter_mut().zip(s) {
            *o = to_bf(bf(*o) + scale * bf(v));
        }
    });
}

/// Copies `cols` elements of each of `b_count * s_count` rows: row `(b, s)` starts
/// `b * b_stride + s * s_stride` elements into its tensor.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_copy_2d_strided_bf16(
    src_bf16: *const c_void,
    src_b_stride: i64,
    src_s_stride: i64,
    dst_bf16: *mut c_void,
    dst_b_stride: i64,
    dst_s_stride: i64,
    b_count: i32,
    s_count: i32,
    cols: i32,
    _stream: *mut c_void,
) {
    if b_count <= 0 || s_count <= 0 || cols <= 0 {
        return;
    }
    let (src, dst) = (src_bf16 as *const u16, dst_bf16 as *mut u16);
    for b in 0..b_count as isize {
        for s in 0..s_count as isize {
            std::ptr::copy(
                src.offset(b * src_b_stride as isize + s * src_s_stride as isize),
                dst.offset(b * dst_b_stride as isize + s * dst_s_stride as isize),
                cols as usize,
            );
        }
    }
}

/// `out[r, :] = x[r, :] / rms(x[r, :]) * (w (+ 1))`, rounded once.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_rms_norm_bf16(
    x: *const c_void,
    w_bf16: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    add_one: i32,
    _stream: *mut c_void,
) {
    if rows <= 0 || dim <= 0 {
        return;
    }
    let (rows, dim) = (rows as usize, dim as usize);
    let (x, w, out) = (
        SharedConst(x as *const u16),
        SharedConst(w_bf16 as *const u16),
        Shared(out as *mut u16),
    );
    let bump = if add_one != 0 { 1.0f32 } else { 0.0 };
    for_each_run(rows, 1, rows * dim, move |first, count| {
        let (x, w, out) = (x, w, out);
        let mut row_f32 = vec![0f32; dim];
        for r in first..first + count {
            let x_row = std::slice::from_raw_parts(x.0.add(r * dim), dim);
            let mut sum_sq = 0f32;
            for (d, &v) in row_f32.iter_mut().zip(x_row) {
                *d = bf(v);
                sum_sq += *d * *d;
            }
            let inv_rms = 1.0 / (sum_sq / dim as f32 + eps).sqrt();
            // `out` may be `x`: the row was read whole above.
            let out_row = std::slice::from_raw_parts_mut(out.0.add(r * dim), dim);
            if w.0.is_null() {
                for (o, &v) in out_row.iter_mut().zip(&row_f32) {
                    *o = to_bf(v * inv_rms * (1.0 + bump));
                }
            } else {
                let w_row = std::slice::from_raw_parts(w.0, dim);
                for ((o, &v), &wv) in out_row.iter_mut().zip(&row_f32).zip(w_row) {
                    *o = to_bf(v * inv_rms * (bf(wv) + bump));
                }
            }
        }
    });
}

/// `out[r, c] = silu(x[r, c]) * x[r, half_dim + c]`.
pub(crate) unsafe fn dk_swiglu_bf16(
    x: *const c_void,
    out: *mut c_void,
    rows: i64,
    half_dim: i64,
    _stream: *mut c_void,
) {
    if rows <= 0 || half_dim <= 0 {
        return;
    }
    let (rows, half) = (rows as usize, half_dim as usize);
    let (x, out) = (SharedConst(x as *const u16), Shared(out as *mut u16));
    // An `exp` per element is worth about eight multiply-adds.
    for_each_run(rows, 1, rows * half * 8, move |first, count| {
        let (x, out) = (x, out);
        for r in first..first + count {
            let gate = std::slice::from_raw_parts(x.0.add(r * 2 * half), half);
            let up = std::slice::from_raw_parts(x.0.add(r * 2 * half + half), half);
            let out_row = std::slice::from_raw_parts_mut(out.0.add(r * half), half);
            for ((o, &g), &u) in out_row.iter_mut().zip(gate).zip(up) {
                *o = to_bf(silu(bf(g)) * bf(u));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn pattern(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).max(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    /// Gives every `bytes`-byte block of `raw` finite scales that differ from block to block:
    /// FP16 scales at `scales_at`, and IQ1_M's, which is spread over the top four bits of four
    /// words. Any bytes are then a block of any GGUF block type.
    pub(crate) fn finite_scales(raw: &mut [u8], ggml_type: u32, bytes: usize, scales_at: &[usize]) {
        for (b, blk) in raw.chunks_exact_mut(bytes).enumerate() {
            for (i, &at) in scales_at.iter().enumerate() {
                let d = half::f16::from_f32(0.004 + 0.0001 * ((b + i) % 50) as f32);
                blk[at..at + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            }
            if ggml_type == dinkster_safetensors::gguf::GGML_TYPE_IQ1_M {
                let d = half::f16::from_f32(0.004 + 0.0001 * (b % 50) as f32).to_bits();
                for word in 0..4 {
                    let high = &mut blk[48 + 2 * word + 1];
                    *high = (*high & 0x0F) | ((((d >> (4 * word)) & 0x0F) as u8) << 4);
                }
            }
        }
    }

    pub(crate) fn as_bf16(v: &[f32]) -> Vec<u16> {
        v.iter().map(|&x| to_bf(x)).collect()
    }

    /// Each row comes out with a root mean square of one times its weight, whatever the
    /// row's scale going in.
    #[test]
    fn rms_norm_gives_each_row_unit_rms_times_the_weight() {
        let (rows, dim) = (3usize, 64usize);
        let mut x = pattern(rows * dim, 5);
        for (r, row) in x.chunks_mut(dim).enumerate() {
            for v in row {
                *v *= 10f32.powi(r as i32);
            }
        }
        let x = as_bf16(&x);
        let w = as_bf16(&vec![2.0f32; dim]);
        let mut out = vec![0u16; rows * dim];
        unsafe {
            dk_rms_norm_bf16(
                x.as_ptr() as *const c_void,
                w.as_ptr() as *const c_void,
                out.as_mut_ptr() as *mut c_void,
                rows as i64,
                dim as i64,
                1e-6,
                0,
                std::ptr::null_mut(),
            );
        }
        for row in out.chunks(dim) {
            let ms: f32 = row.iter().map(|&v| bf(v) * bf(v)).sum::<f32>() / dim as f32;
            assert!((ms.sqrt() - 2.0).abs() < 0.02, "rms {}", ms.sqrt());
        }
    }

    #[test]
    fn swiglu_multiplies_the_gated_half_by_the_other_half() {
        let half = 5usize;
        let gate = [-2.0f32, -0.5, 0.0, 0.5, 2.0];
        let up = [1.0f32, 2.0, 3.0, -1.0, 0.25];
        let x: Vec<u16> = gate.iter().chain(&up).map(|&v| to_bf(v)).collect();
        let mut out = vec![0u16; half];
        unsafe {
            dk_swiglu_bf16(
                x.as_ptr() as *const c_void,
                out.as_mut_ptr() as *mut c_void,
                1,
                half as i64,
                std::ptr::null_mut(),
            );
        }
        for i in 0..half {
            let want = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
            assert!((bf(out[i]) - want).abs() <= 0.01 * (1.0 + want.abs()), "{i}");
        }
    }

    /// A strided copy moves each row's columns and leaves the padding between rows alone,
    /// and an in-place add rounds each sum once.
    #[test]
    fn strided_copy_and_in_place_add_touch_only_what_they_name() {
        let (b, s, cols) = (2usize, 3usize, 4usize);
        let (src_s, dst_s) = (cols + 2, cols + 1);
        let src: Vec<u16> = (0..b * s * src_s).map(|i| 100 + i as u16).collect();
        let mut dst = vec![7u16; b * s * dst_s];
        unsafe {
            dk_copy_2d_strided_bf16(
                src.as_ptr() as *const c_void,
                (s * src_s) as i64,
                src_s as i64,
                dst.as_mut_ptr() as *mut c_void,
                (s * dst_s) as i64,
                dst_s as i64,
                b as i32,
                s as i32,
                cols as i32,
                std::ptr::null_mut(),
            );
        }
        for row in 0..b * s {
            assert_eq!(dst[row * dst_s..row * dst_s + cols], src[row * src_s..row * src_s + cols]);
            assert_eq!(dst[row * dst_s + cols], 7);
        }

        let a = pattern(5000, 91);
        let c = pattern(5000, 92);
        let mut sum = as_bf16(&a);
        let add = as_bf16(&c);
        let want: Vec<u16> = sum.iter().zip(&add).map(|(&x, &y)| to_bf(bf(x) + bf(y))).collect();
        unsafe {
            dk_add_inplace_bf16(
                sum.as_mut_ptr() as *mut c_void,
                add.as_ptr() as *const c_void,
                5000,
                std::ptr::null_mut(),
            );
        }
        assert_eq!(sum, want);
        let mut dst = as_bf16(&[1.0, -2.0, 7.0]);
        let src = as_bf16(&[4.0, -3.0, f32::NAN]);
        unsafe {
            let add = crate::vtable::CPU_KERNEL_VTABLE.dk_scaled_add_bf16;
            add(dst.as_mut_ptr().cast(), src.as_ptr().cast(), -0.5, 2, std::ptr::null_mut());
            add(dst.as_mut_ptr().cast(), src.as_ptr().cast(), 0.0, 3, std::ptr::null_mut());
        }
        assert_eq!(dst, as_bf16(&[-1.0, -0.5, 7.0]));
    }

    #[test]
    fn rotary_pairs_use_the_selected_rms_width_and_preserve_padding() {
        let rotate = crate::vtable::CPU_KERNEL_VTABLE.dk_rms_rope_2x2_strided_bf16;
        let freq = [0.0f32, -1., 1., 0., 1., 0., 0., -1.];
        let w = as_bf16(&[2., 3., 4., 5.]);
        for (mode, expected) in [
            (0, [-1., 1., -7., 7., 99., 1., -1., 7., -7., 99.]),
            (1, [-3., 2., -3., 2., 99., 2., -3., 2., -3., 99.]),
            (2, [-0.6, 0.4, -7., 5.6, 99., 0.4, -0.6, 5.6, -7., 99.]),
        ] {
            let mut x = as_bf16(&[1., 1., 7., 7., 99., 1., 1., 7., 7., 99.]);
            unsafe {
                rotate(
                    x.as_ptr().cast(), 5, 5, w.as_ptr().cast(), freq.as_ptr(), 2, 1,
                    x.as_mut_ptr().cast(), 5, 5, 2, 1, 2, 2, mode, 0., std::ptr::null_mut(),
                );
            }
            assert_eq!(x, as_bf16(&expected));
        }
    }

    #[test]
    fn residual_gate_repeats_within_each_batch() {
        let gate = as_bf16(&[1., 2., 3., 4.]);
        let base = as_bf16(&[-1.]);
        let branch = as_bf16(&[2., 9., 3., 9., 4., 9., 5., 9., 6., 9., 7.]);
        let mut dst = [to_bf(1.); 6];
        unsafe {
            (crate::vtable::CPU_KERNEL_VTABLE.dk_gated_residual_adaln_bf16)(
                dst.as_mut_ptr().cast(), branch.as_ptr().cast(), 6, 2, gate.as_ptr().cast(),
                2, 1, base.as_ptr().cast(), 2, 2, 3, 1, std::ptr::null_mut(),
            );
        }
        assert_eq!(dst.map(bf), [1., 4., 1., 11., 19., 15.]);
    }

    #[test]
    fn adapter_pooling_and_masked_control_preserve_batch_boundaries() {
        let k = &crate::vtable::CPU_KERNEL_VTABLE;
        let stream = std::ptr::null_mut();
        let mut x = as_bf16(&[-1., 2., 9., 4., 6., 9., 9., 9., 9., 8., 2., 9., 4., 6., 9., 9., 9., 9.]);
        let mut pool = [0u16; 2];
        unsafe {
            (k.dk_relu_bf16)(x.as_ptr().cast(), x.as_mut_ptr().cast(), 18, stream);
            (k.dk_avgpool2x_nhwc_bf16)(x.as_ptr().cast(), pool.as_mut_ptr().cast(), 2, 3, 3, 1, stream);
        }
        assert_eq!(pool.map(bf), [3., 5.]);

        let src = as_bf16(&[2., 4., 6., 8., 10., 12.]);
        let mut dst = [to_bf(1.); 16];
        unsafe {
            (k.dk_accum_modulated_control_bf16)(
                src.as_ptr().cast(), 6, dst.as_mut_ptr().cast(), 8, 1,
                [1., 0., -0.5, 0.5].as_ptr(), [3., 2.].as_ptr(), 1, 9., [0., 1.].as_ptr(),
                2, 1, 2, 1, 3, 1, 1, 1, 2, 1, stream,
            );
        }
        assert_eq!(dst.map(bf), [1., 1., 5., 13., 1., 1., 1., 1., 1., 1., -1., -5., 1., 6., 13., 1.]);
    }

    #[test]
    fn strided_mlp_preserves_padding_and_gate_order() {
        let src = as_bf16(&[-1., 2., 3., -2., 99., 1., -3., -2., 1.]);
        for (mode, expected) in [
            (0, [-0.158808, 1.954598, 9., 0.841192, -0.00363739]),
            (1, [-0.806824, -3.523188, 9., -1.462117, -0.142278]),
            (2, [-2.857722, -0.476812, 9., -0.238406, -2.193176]),
        ] {
            let mut dst = as_bf16(&[9.; 5]);
            unsafe {
                (crate::vtable::CPU_KERNEL_VTABLE.dk_flux_mlp_act_strided_bf16)(
                    src.as_ptr().cast(), 5, dst.as_mut_ptr().cast(), 3, 2, 2, mode, std::ptr::null_mut(),
                );
            }
            assert_eq!(dst, as_bf16(&expected));
        }
    }

    #[test]
    fn gelu_variants_run_in_place_on_bf16_projections() {
        let table = &crate::vtable::CPU_KERNEL_VTABLE;
        for (kernel, expected) in [
            (table.dk_gelu_tanh_bf16, [-0.00363739, -0.158808, 0., 0.841192, 2.996363]),
            (table.dk_gelu_exact_bf16, [-0.00404969, -0.158655, 0., 0.841345, 2.995950]),
        ] {
            let mut x = as_bf16(&[-3., -1., 0., 1., 3.]);
            unsafe {
                kernel(x.as_ptr().cast(), x.as_mut_ptr().cast(), 5, std::ptr::null_mut());
            }
            assert_eq!(x, as_bf16(&expected));
        }
    }

    #[test]
    fn entries_outside_the_cpu_table_are_named() {
        let called = ["dk_bf16_gemv_fused", "dk_prewarm_ck_int8", "dk_entry_of_no_backend"];
        assert_eq!(unsupported_entries(called), vec!["dk_entry_of_no_backend"]);
    }
}
