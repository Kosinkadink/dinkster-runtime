//! Per-head RMSNorm and RoPE (split-half, interleaved pairs and the 2x2 rotation-matrix layout),
//! AdaLN modulation, gated residuals, NHWC GroupNorm and the Wan channel RMSNorm.

use super::runtime::Arg;
use super::{groups_for, program, run, run_1d, run_rows, BF16, F16, F32};
use std::ffi::c_void;

program!(NORM_ROPE, "norm_rope.cl");

/// Heads handled by one 64-item work-group, one 16-wide subgroup each.
const HEADS_PER_GROUP: u32 = 4;

/// Per-head kernels: groups (rows, heads / 4), 64 work-items each.
#[track_caller]
fn run_heads(stream: *mut c_void, kernel: &'static str, rows: i64, heads: i64, args: &[Arg]) {
    if rows > 0 && heads > 0 {
        let rows = u32::try_from(rows).expect("XPU per-head launch exceeds 2^32 rows");
        run(
            stream,
            &NORM_ROPE,
            kernel,
            [rows, groups_for(heads, HEADS_PER_GROUP), 1],
            [64, 1, 1],
            args,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_rope_per_head_bf16(
    x: *mut c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    rows: i64,
    heads: i32,
    head_dim: i32,
    split_pe: i32,
    stream: *mut c_void,
) {
    let total_pairs = rows * heads as i64 * (head_dim / 2) as i64;
    run_1d(
        stream,
        &NORM_ROPE,
        "rope_per_head_bf16",
        total_pairs,
        &[
            Arg::ptr_mut(x),
            Arg::ptr(cos_table),
            Arg::ptr(sin_table),
            Arg::I64(total_pairs),
            Arg::I32(head_dim),
            Arg::I32(split_pe),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_rms_adaln_segmented_bf16(
    x: *const c_void,
    norm_w_bf16: *const c_void,
    shift_table: *const f32,
    scale_table: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    out_is_f32: i32,
    stream: *mut c_void,
) {
    run_rows(
        stream,
        &NORM_ROPE,
        "rms_adaln_segmented_bf16",
        rows,
        &[
            Arg::Ptr(x),
            Arg::Ptr(norm_w_bf16),
            Arg::ptr(shift_table),
            Arg::ptr(scale_table),
            Arg::ptr(seg_ids),
            Arg::ptr_mut(out),
            Arg::I64(dim),
            Arg::F32(eps),
            Arg::I32(out_is_f32),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn qk_rms_rope_split_half(
    q_base: *mut c_void,
    q_stride_s: i64,
    k_base: *mut c_void,
    k_stride_s: i64,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    seq_len: i64,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    rot_dim: i32,
    eps: f32,
    add_one: i32,
    code: i32,
    stream: *mut c_void,
) {
    run_heads(
        stream,
        "qk_rms_rope_split_half",
        seq_len,
        h_q as i64 + h_k as i64,
        &[
            Arg::ptr_mut(q_base),
            Arg::I64(q_stride_s),
            Arg::ptr_mut(k_base),
            Arg::I64(k_stride_s),
            Arg::Ptr(q_norm_w),
            Arg::Ptr(k_norm_w),
            Arg::ptr(cos_table),
            Arg::ptr(sin_table),
            Arg::I32(h_q),
            Arg::I32(h_k),
            Arg::I32(head_dim),
            Arg::I32(rot_dim),
            Arg::F32(eps),
            Arg::I32(add_one),
            Arg::I32(code),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_qk_rms_rope_split_half_bf16(
    q_base: *mut c_void,
    q_stride_s: i64,
    k_base: *mut c_void,
    k_stride_s: i64,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    seq_len: i64,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    rot_dim: i32,
    eps: f32,
    add_one: i32,
    stream: *mut c_void,
) {
    qk_rms_rope_split_half(
        q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len,
        h_q, h_k, head_dim, rot_dim, eps, add_one, BF16, stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_qk_rms_rope_split_half_f16(
    q_base: *mut c_void,
    q_stride_s: i64,
    k_base: *mut c_void,
    k_stride_s: i64,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    seq_len: i64,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    rot_dim: i32,
    eps: f32,
    add_one: i32,
    stream: *mut c_void,
) {
    qk_rms_rope_split_half(
        q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len,
        h_q, h_k, head_dim, rot_dim, eps, add_one, F16, stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_qk_rms_rope_split_half_f32(
    q_base: *mut c_void,
    q_stride_s: i64,
    k_base: *mut c_void,
    k_stride_s: i64,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    seq_len: i64,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    rot_dim: i32,
    eps: f32,
    add_one: i32,
    stream: *mut c_void,
) {
    qk_rms_rope_split_half(
        q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len,
        h_q, h_k, head_dim, rot_dim, eps, add_one, F32, stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_strided_rms_split_rope_bf16(
    src: *const c_void,
    src_stride: i64,
    rms_w_bf16: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    dst: *mut c_void,
    rows: i64,
    dim: i64,
    heads: i32,
    head_dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if dim <= 0 {
        return;
    }
    run_rows(
        stream,
        &NORM_ROPE,
        "strided_rms_split_rope_bf16",
        rows,
        &[
            Arg::Ptr(src),
            Arg::I64(src_stride),
            Arg::Ptr(rms_w_bf16),
            Arg::ptr(cos_table),
            Arg::ptr(sin_table),
            Arg::ptr_mut(dst),
            Arg::I64(dim),
            Arg::I32(heads),
            Arg::I32(head_dim),
            Arg::F32(eps),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_qk_rms_rope_decode_bf16(
    q_ptr: *mut c_void,
    k_ptr: *mut c_void,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    cache_pos_dev: *const i32,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    max_seq_len: i32,
    eps: f32,
    add_one: i32,
    stream: *mut c_void,
) {
    run_heads(
        stream,
        "qk_rms_rope_decode_bf16",
        1,
        h_q as i64 + h_k as i64,
        &[
            Arg::ptr_mut(q_ptr),
            Arg::ptr_mut(k_ptr),
            Arg::Ptr(q_norm_w),
            Arg::Ptr(k_norm_w),
            Arg::ptr(cos_table),
            Arg::ptr(sin_table),
            Arg::ptr(cache_pos_dev),
            Arg::I32(h_q),
            Arg::I32(h_k),
            Arg::I32(head_dim),
            Arg::I32(max_seq_len),
            Arg::F32(eps),
            Arg::I32(add_one),
        ],
    );
}

/// `norm_mode` 1 normalizes each head, 2 the whole `heads * head_dim` row, anything else skips
/// the norm; every mode then applies the `[freqs_b, s_count, rot_pairs, 2, 2]` rotation.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_rms_rope_2x2_strided_bf16(
    src_bf16: *const c_void,
    src_b_stride: i64,
    src_s_stride: i64,
    rms_w_bf16: *const c_void,
    freqs_2x2: *const f32,
    freqs_b: i32,
    rot_pairs: i32,
    dst_bf16: *mut c_void,
    dst_b_stride: i64,
    dst_s_stride: i64,
    b_count: i32,
    s_count: i32,
    heads: i32,
    head_dim: i32,
    norm_mode: i32,
    eps: f32,
    stream: *mut c_void,
) {
    let rows = b_count as i64 * s_count as i64;
    if rows <= 0 || heads <= 0 || head_dim <= 0 {
        return;
    }
    let mut args = vec![
        Arg::Ptr(src_bf16),
        Arg::I64(src_b_stride),
        Arg::I64(src_s_stride),
        Arg::Ptr(rms_w_bf16),
        Arg::ptr(freqs_2x2),
        Arg::I32(freqs_b),
        Arg::I32(rot_pairs),
        Arg::ptr_mut(dst_bf16),
        Arg::I64(dst_b_stride),
        Arg::I64(dst_s_stride),
        Arg::I32(s_count),
        Arg::I32(heads),
        Arg::I32(head_dim),
    ];
    if norm_mode == 1 {
        args.push(Arg::F32(eps));
        run_heads(
            stream,
            "rms_rope_2x2_per_head_bf16",
            rows,
            heads as i64,
            &args,
        );
    } else {
        args.push(Arg::I32((norm_mode == 2) as i32));
        args.push(Arg::F32(eps));
        run_rows(
            stream,
            &NORM_ROPE,
            "rms_rope_2x2_full_or_none_bf16",
            rows,
            &args,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_fused_qk_rms_rope_2x2_inplace_bf16(
    qkv_bf16: *mut c_void,
    qkv_b_stride: i64,
    qkv_s_stride: i64,
    k_elem_offset: i32,
    k_compact_out_bf16: *mut c_void,
    q_rms_w_bf16: *const c_void,
    k_rms_w_bf16: *const c_void,
    freqs_2x2: *const f32,
    freqs_b: i32,
    rot_pairs: i32,
    b_count: i32,
    s_count: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if head_dim <= 0 {
        return;
    }
    run_heads(
        stream,
        "fused_qk_rms_rope_2x2_inplace_bf16",
        b_count as i64 * s_count as i64,
        n_q_heads as i64 + n_kv_heads as i64,
        &[
            Arg::ptr_mut(qkv_bf16),
            Arg::I64(qkv_b_stride),
            Arg::I64(qkv_s_stride),
            Arg::I32(k_elem_offset),
            Arg::ptr_mut(k_compact_out_bf16),
            Arg::Ptr(q_rms_w_bf16),
            Arg::Ptr(k_rms_w_bf16),
            Arg::ptr(freqs_2x2),
            Arg::I32(freqs_b),
            Arg::I32(rot_pairs),
            Arg::I32(s_count),
            Arg::I32(n_q_heads),
            Arg::I32(n_kv_heads),
            Arg::I32(head_dim),
            Arg::F32(eps),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(
    txt_qkv_bf16: *const c_void,
    txt_b_stride: i64,
    txt_s_stride: i64,
    txt_q_w_bf16: *const c_void,
    txt_k_w_bf16: *const c_void,
    pe_txt: *const f32,
    img_qkv_bf16: *const c_void,
    img_b_stride: i64,
    img_s_stride: i64,
    img_q_w_bf16: *const c_void,
    img_k_w_bf16: *const c_void,
    pe_img: *const f32,
    freqs_b: i32,
    rot_pairs: i32,
    joint_q_bf16: *mut c_void,
    joint_k_bf16: *mut c_void,
    joint_v_bf16: *mut c_void,
    joint_b_stride: i64,
    b_count: i32,
    s_txt: i32,
    s_img: i32,
    num_heads: i32,
    head_dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if num_heads <= 0 || head_dim <= 0 {
        return;
    }
    run_heads(
        stream,
        "fused_dual_qkv_joint_pack_bf16",
        b_count as i64 * (s_txt as i64 + s_img as i64),
        3 * num_heads as i64,
        &[
            Arg::Ptr(txt_qkv_bf16),
            Arg::I64(txt_b_stride),
            Arg::I64(txt_s_stride),
            Arg::Ptr(txt_q_w_bf16),
            Arg::Ptr(txt_k_w_bf16),
            Arg::ptr(pe_txt),
            Arg::Ptr(img_qkv_bf16),
            Arg::I64(img_b_stride),
            Arg::I64(img_s_stride),
            Arg::Ptr(img_q_w_bf16),
            Arg::Ptr(img_k_w_bf16),
            Arg::ptr(pe_img),
            Arg::I32(freqs_b),
            Arg::I32(rot_pairs),
            Arg::ptr_mut(joint_q_bf16),
            Arg::ptr_mut(joint_k_bf16),
            Arg::ptr_mut(joint_v_bf16),
            Arg::I64(joint_b_stride),
            Arg::I32(s_txt),
            Arg::I32(s_img),
            Arg::I32(num_heads),
            Arg::I32(head_dim),
            Arg::F32(eps),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_layernorm_adaln_bf16(
    x_bf16: *const c_void,
    norm_w_bf16: *const c_void,
    norm_b_bf16: *const c_void,
    shift_bf16: *const c_void,
    shift_b_stride: i64,
    shift_s_stride: i64,
    scale_bf16: *const c_void,
    scale_b_stride: i64,
    scale_s_stride: i64,
    base_shift_bf16: *const c_void,
    base_scale_bf16: *const c_void,
    mod_s: i32,
    out_bf16: *mut c_void,
    b_count: i32,
    s_count: i32,
    dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if dim <= 0 {
        return;
    }
    run_rows(
        stream,
        &NORM_ROPE,
        "layernorm_adaln_bf16",
        b_count as i64 * s_count as i64,
        &[
            Arg::Ptr(x_bf16),
            Arg::Ptr(norm_w_bf16),
            Arg::Ptr(norm_b_bf16),
            Arg::Ptr(shift_bf16),
            Arg::I64(shift_b_stride),
            Arg::I64(shift_s_stride),
            Arg::Ptr(scale_bf16),
            Arg::I64(scale_b_stride),
            Arg::I64(scale_s_stride),
            Arg::Ptr(base_shift_bf16),
            Arg::Ptr(base_scale_bf16),
            Arg::I32(mod_s),
            Arg::ptr_mut(out_bf16),
            Arg::I32(s_count),
            Arg::I32(dim),
            Arg::F32(eps),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_gated_residual_adaln_bf16(
    x_bf16: *mut c_void,
    branch_bf16: *const c_void,
    branch_b_stride: i64,
    branch_s_stride: i64,
    gate_bf16: *const c_void,
    gate_b_stride: i64,
    gate_s_stride: i64,
    base_gate_bf16: *const c_void,
    mod_s: i32,
    b_count: i32,
    s_count: i32,
    dim: i32,
    stream: *mut c_void,
) {
    let total = b_count as i64 * s_count as i64 * dim as i64;
    if b_count <= 0 || s_count <= 0 || dim <= 0 {
        return;
    }
    run_1d(
        stream,
        &NORM_ROPE,
        "gated_residual_adaln_bf16",
        total,
        &[
            Arg::ptr_mut(x_bf16),
            Arg::Ptr(branch_bf16),
            Arg::I64(branch_b_stride),
            Arg::I64(branch_s_stride),
            Arg::Ptr(gate_bf16),
            Arg::I64(gate_b_stride),
            Arg::I64(gate_s_stride),
            Arg::Ptr(base_gate_bf16),
            Arg::I32(mod_s),
            Arg::I32(s_count),
            Arg::I32(dim),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_groupnorm_silu_nhwc_bf16(
    x_bf16: *const c_void,
    w_f32: *const f32,
    b_f32: *const f32,
    out_bf16: *mut c_void,
    n: i32,
    hw: i32,
    c: i32,
    num_groups: i32,
    eps: f32,
    apply_silu: i32,
    stream: *mut c_void,
) {
    if n <= 0 || num_groups <= 0 || hw <= 0 || c <= 0 {
        return;
    }
    run_rows(
        stream,
        &NORM_ROPE,
        "groupnorm_silu_nhwc_bf16",
        n as i64 * num_groups as i64,
        &[
            Arg::Ptr(x_bf16),
            Arg::ptr(w_f32),
            Arg::ptr(b_f32),
            Arg::ptr_mut(out_bf16),
            Arg::I32(hw),
            Arg::I32(c),
            Arg::I32(num_groups),
            Arg::F32(eps),
            Arg::I32(apply_silu),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_rms_modulate_bf16(
    x_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    scale_bf16: *const c_void,
    scale_b_stride: i64,
    out_bf16: *mut c_void,
    b_count: i32,
    s_count: i32,
    dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if dim <= 0 {
        return;
    }
    run_rows(
        stream,
        &NORM_ROPE,
        "rms_modulate_bf16",
        b_count as i64 * s_count as i64,
        &[
            Arg::Ptr(x_bf16),
            Arg::Ptr(rms_w_bf16),
            Arg::Ptr(scale_bf16),
            Arg::I64(scale_b_stride),
            Arg::ptr_mut(out_bf16),
            Arg::I32(s_count),
            Arg::I32(dim),
            Arg::F32(eps),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_rms_tanh_gated_residual_bf16(
    x_bf16: *mut c_void,
    branch_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    gate_bf16: *const c_void,
    gate_b_stride: i64,
    b_count: i32,
    s_count: i32,
    dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if dim <= 0 {
        return;
    }
    run_rows(
        stream,
        &NORM_ROPE,
        "rms_tanh_gated_residual_bf16",
        b_count as i64 * s_count as i64,
        &[
            Arg::ptr_mut(x_bf16),
            Arg::Ptr(branch_bf16),
            Arg::Ptr(rms_w_bf16),
            Arg::Ptr(gate_bf16),
            Arg::I64(gate_b_stride),
            Arg::I32(s_count),
            Arg::I32(dim),
            Arg::F32(eps),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_rms_tanh_resid_rms_modulate_bf16(
    x_bf16: *mut c_void,
    branch_bf16: *const c_void,
    res_rms_w_bf16: *const c_void,
    gate_bf16: *const c_void,
    gate_b_stride: i64,
    mod_rms_w_bf16: *const c_void,
    scale_bf16: *const c_void,
    scale_b_stride: i64,
    mod_out_bf16: *mut c_void,
    b_count: i32,
    s_count: i32,
    dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if dim <= 0 {
        return;
    }
    run_rows(
        stream,
        &NORM_ROPE,
        "rms_tanh_resid_rms_modulate_bf16",
        b_count as i64 * s_count as i64,
        &[
            Arg::ptr_mut(x_bf16),
            Arg::Ptr(branch_bf16),
            Arg::Ptr(res_rms_w_bf16),
            Arg::Ptr(gate_bf16),
            Arg::I64(gate_b_stride),
            Arg::Ptr(mod_rms_w_bf16),
            Arg::Ptr(scale_bf16),
            Arg::I64(scale_b_stride),
            Arg::ptr_mut(mod_out_bf16),
            Arg::I32(s_count),
            Arg::I32(dim),
            Arg::F32(eps),
        ],
    );
}

pub unsafe fn dk_wan_rms_norm_nthwc_bf16(
    x_bf16: *const c_void,
    gamma_f32: *const f32,
    out_bf16: *mut c_void,
    rows: i64,
    c: i32,
    apply_silu: i32,
    stream: *mut c_void,
) {
    if c <= 0 {
        return;
    }
    run_rows(
        stream,
        &NORM_ROPE,
        "wan_rms_norm_nthwc_bf16",
        rows,
        &[
            Arg::Ptr(x_bf16),
            Arg::ptr(gamma_f32),
            Arg::ptr_mut(out_bf16),
            Arg::I32(c),
            Arg::I32(apply_silu),
        ],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xpu::testutil::{bf16_bits, bf16_val, close, f16_bits, f16_val, signed, Gpu};
    use std::ptr::{null, null_mut};

    const BF: f64 = 1.0 / 128.0;

    fn rb(v: f32) -> f32 {
        bf16_val(bf16_bits(v))
    }

    /// BF16 bits of `signed(len, seed, scale) + offset` and their exact values.
    fn bf(len: usize, seed: u32, scale: f32, offset: f32) -> (Vec<u16>, Vec<f32>) {
        let bits: Vec<u16> = signed(len, seed, scale)
            .iter()
            .map(|&v| bf16_bits(v + offset))
            .collect();
        let vals = bits.iter().map(|&h| bf16_val(h)).collect();
        (bits, vals)
    }

    fn inv_rms(v: &[f32], eps: f32) -> f32 {
        let ms = v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / v.len() as f64;
        (1.0 / (ms + eps as f64).sqrt()) as f32
    }

    /// Counts outputs equal to the reference rounded to BF16. Kernels that round intermediates
    /// at the CUDA points agree bit for bit on nearly every output; a missing or extra rounding
    /// moves a large share of them by one BF16 ulp while staying inside the tolerance.
    #[derive(Default)]
    struct Exact {
        hit: usize,
        total: usize,
    }

    impl Exact {
        fn add(&mut self, got: f32, want: f64) {
            self.total += 1;
            self.hit += (got == rb(want as f32)) as usize;
        }

        #[track_caller]
        fn check(&self, what: &str) {
            assert!(
                self.hit * 100 >= self.total * 99,
                "{what}: {} of {} outputs match the reference bit for bit",
                self.hit,
                self.total
            );
        }
    }

    /// The `[.., rot_pairs, 2, 2]` rotation of interleaved pairs; pairs past rot_pairs pass through.
    fn rot_2x2(x: &mut [f32], f: Option<&[f32]>, rot_pairs: usize) {
        if let Some(f) = f {
            for p in 0..(x.len() / 2).min(rot_pairs) {
                let (x0, x1) = (x[2 * p], x[2 * p + 1]);
                x[2 * p] = f[4 * p] * x0 + f[4 * p + 1] * x1;
                x[2 * p + 1] = f[4 * p + 2] * x0 + f[4 * p + 3] * x1;
            }
        }
    }

    #[test]
    fn test_xpu_split_half_rope_kernels_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let st = gpu.stream();

        // Per-head RoPE on [rows, heads, head_dim] in both pair layouts.
        let (rows, heads, hd) = (3usize, 5usize, 22usize);
        let pairs = hd / 2;
        let n = rows * heads * hd;
        let (xb, xv) = bf(n, 1, 2.0, 0.0);
        let cos = signed(rows * heads * pairs, 2, 1.0);
        let sin = signed(rows * heads * pairs, 3, 1.0);
        let (dc, ds) = (gpu.upload(&cos), gpu.upload(&sin));
        for split_pe in [0, 1] {
            let dx = gpu.upload(&xb);
            unsafe {
                dk_rope_per_head_bf16(
                    dx.ptr_mut(),
                    dc.ptr().cast(),
                    ds.ptr().cast(),
                    rows as i64,
                    heads as i32,
                    hd as i32,
                    split_pe,
                    st,
                )
            };
            let got = gpu.download_bf16(&dx);
            for rh in 0..rows * heads {
                for p in 0..pairs {
                    let (i0, i1) = if split_pe == 1 {
                        (p, p + pairs)
                    } else {
                        (2 * p, 2 * p + 1)
                    };
                    let (c, s) = (cos[rh * pairs + p] as f64, sin[rh * pairs + p] as f64);
                    let (x0, x1) = (xv[rh * hd + i0] as f64, xv[rh * hd + i1] as f64);
                    close(
                        got[rh * hd + i0] as f64,
                        c * x0 - s * x1,
                        BF,
                        1e-2,
                        "rope_per_head x0",
                    );
                    close(
                        got[rh * hd + i1] as f64,
                        s * x0 + c * x1,
                        BF,
                        1e-2,
                        "rope_per_head x1",
                    );
                }
            }
        }

        // Strided full-row RMSNorm + per-head split-half RoPE into a contiguous output, then
        // plain RMSNorm without tables or weight.
        let (rows, heads, hd, stride) = (3usize, 4usize, 20usize, 93usize);
        let (dim, half) = (heads * hd, hd / 2);
        let (sb, sv) = bf(rows * stride, 4, 2.0, 0.3);
        let (wb, wv) = bf(dim, 5, 0.5, 1.0);
        let cos = signed(rows * heads * half, 6, 1.0);
        let sin = signed(rows * heads * half, 7, 1.0);
        let (dsrc, dw) = (gpu.upload(&sb), gpu.upload(&wb));
        let (dc, ds) = (gpu.upload(&cos), gpu.upload(&sin));
        let out = gpu.alloc::<u16>(rows * dim);
        let mut exact = Exact::default();
        for with_tables in [true, false] {
            unsafe {
                dk_strided_rms_split_rope_bf16(
                    dsrc.ptr(),
                    stride as i64,
                    if with_tables { dw.ptr() } else { null() },
                    if with_tables { dc.ptr().cast() } else { null() },
                    if with_tables { ds.ptr().cast() } else { null() },
                    out.ptr_mut(),
                    rows as i64,
                    dim as i64,
                    heads as i32,
                    hd as i32,
                    1e-6,
                    st,
                )
            };
            let got = gpu.download_bf16(&out);
            for r in 0..rows {
                let x = &sv[r * stride..r * stride + dim];
                let inv = inv_rms(x, 1e-6);
                for h in 0..heads {
                    for p in 0..half {
                        let (i0, i1) = (h * hd + p, h * hd + p + half);
                        if with_tables {
                            let x0 = rb(x[i0] * inv * wv[i0]) as f64;
                            let x1 = rb(x[i1] * inv * wv[i1]) as f64;
                            let t = (r * heads + h) * half + p;
                            let (c, s) = (cos[t] as f64, sin[t] as f64);
                            exact.add(got[r * dim + i0], c * x0 - s * x1);
                            exact.add(got[r * dim + i1], c * x1 + s * x0);
                            close(
                                got[r * dim + i0] as f64,
                                c * x0 - s * x1,
                                BF,
                                1e-2,
                                "srsr x0",
                            );
                            close(
                                got[r * dim + i1] as f64,
                                c * x1 + s * x0,
                                BF,
                                1e-2,
                                "srsr x1",
                            );
                        } else {
                            for i in [i0, i1] {
                                let want = (x[i] * inv) as f64;
                                close(got[r * dim + i] as f64, want, BF, 1e-6, "srsr plain");
                            }
                        }
                    }
                }
            }
        }
        exact.check("strided_rms_split_rope");
    }

    /// Reference for one head of `qk_rms_rope_split_half_inplace_kernel` with rounding `rt`.
    #[allow(clippy::too_many_arguments)]
    fn qk_split_half_ref(
        x: &[f32],
        w: Option<&[f32]>,
        cs: Option<(&[f32], &[f32])>,
        rot_dim: usize,
        eps: f32,
        add_one: bool,
        rt: fn(f32) -> f32,
    ) -> Vec<f32> {
        let hd = x.len();
        let do_norm = w.is_some() || eps > 0.0;
        let inv = inv_rms(x, eps);
        let nx: Vec<f32> = (0..hd)
            .map(|d| {
                if do_norm {
                    let wv = w.map_or(1.0, |w| w[d]) + if add_one { 1.0 } else { 0.0 };
                    rt(x[d] * inv * wv)
                } else {
                    x[d]
                }
            })
            .collect();
        let mut out = x.to_vec();
        let pairs = rot_dim / 2;
        match cs {
            Some((c, s)) if pairs > 0 => {
                for p in 0..pairs {
                    out[p] = c[p] * nx[p] - s[p] * nx[p + pairs];
                    out[p + pairs] = s[p] * nx[p] + c[p] * nx[p + pairs];
                }
                out[rot_dim..].copy_from_slice(&nx[rot_dim..]);
            }
            _ => out.copy_from_slice(&nx),
        }
        out
    }

    #[test]
    fn test_xpu_qk_rms_rope_split_half_and_decode_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let st = gpu.stream();
        let (seq, h_q, h_k, hd, rot) = (3usize, 5usize, 2usize, 40usize, 24usize);
        let (q_stride, k_stride) = (h_q * hd + 9, h_k * hd + 3);
        let pairs = rot / 2;
        let cos = signed(seq * pairs, 10, 1.0);
        let sin = signed(seq * pairs, 11, 1.0);
        let (dc, ds) = (gpu.upload(&cos), gpu.upload(&sin));
        let (qwb, qwv) = bf(hd, 12, 0.5, 0.2);

        // BF16: Q with weight and add_one, K without weight (eps > 0 still normalizes), partial
        // rotation; then add_one 0 without tables, and no norm at all (no weight, eps 0).
        let (qb, qv) = bf(seq * q_stride, 13, 2.0, 0.0);
        let (kb, kv) = bf(seq * k_stride, 14, 3.0, 0.5);
        let cases: [(bool, bool, f32, i32); 3] = [
            (true, true, 1e-6, 1),
            (true, false, 1e-6, 0),
            (false, true, 0.0, 1),
        ];
        let mut exact = Exact::default();
        for (q_w, tables, eps, add_one) in cases {
            let (dq, dk) = (gpu.upload(&qb), gpu.upload(&kb));
            let dqw = gpu.upload(&qwb);
            unsafe {
                dk_qk_rms_rope_split_half_bf16(
                    dq.ptr_mut(),
                    q_stride as i64,
                    dk.ptr_mut(),
                    k_stride as i64,
                    if q_w { dqw.ptr() } else { null() },
                    null(),
                    if tables { dc.ptr().cast() } else { null() },
                    if tables { ds.ptr().cast() } else { null() },
                    seq as i64,
                    h_q as i32,
                    h_k as i32,
                    hd as i32,
                    rot as i32,
                    eps,
                    add_one,
                    st,
                )
            };
            let (gq, gk) = (gpu.download_bf16(&dq), gpu.download_bf16(&dk));
            for s in 0..seq {
                let cs = tables.then(|| {
                    (
                        &cos[s * pairs..(s + 1) * pairs],
                        &sin[s * pairs..(s + 1) * pairs],
                    )
                });
                for (got, src, stride, heads, w) in [
                    (&gq, &qv, q_stride, h_q, q_w.then_some(&qwv[..])),
                    (&gk, &kv, k_stride, h_k, None),
                ] {
                    for h in 0..heads {
                        let o = s * stride + h * hd;
                        let want =
                            qk_split_half_ref(&src[o..o + hd], w, cs, rot, eps, add_one == 1, rb);
                        for d in 0..hd {
                            exact.add(got[o + d], want[d] as f64);
                            close(got[o + d] as f64, want[d] as f64, BF, 1e-2, "qk split bf16");
                        }
                    }
                    // Padding between rows stays untouched.
                    for d in heads * hd..stride {
                        assert_eq!(got[s * stride + d], src[s * stride + d], "qk split padding");
                    }
                }
            }
        }

        exact.check("qk split bf16");

        // FP16 with weights on both and add_one.
        let (seq, h_q, h_k, hd, rot) = (2usize, 2usize, 1usize, 24usize, 24usize);
        let pairs = rot / 2;
        let to16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| f16_bits(x)).collect() };
        let qh = to16(&signed(seq * h_q * hd, 20, 2.0));
        let kh = to16(&signed(seq * h_k * hd, 21, 2.0));
        let wh = to16(&signed(hd, 22, 0.3));
        let (qf, kf, wf): (Vec<f32>, Vec<f32>, Vec<f32>) = (
            qh.iter().map(|&h| f16_val(h)).collect(),
            kh.iter().map(|&h| f16_val(h)).collect(),
            wh.iter().map(|&h| f16_val(h)).collect(),
        );
        let (dq, dk, dw) = (gpu.upload(&qh), gpu.upload(&kh), gpu.upload(&wh));
        unsafe {
            dk_qk_rms_rope_split_half_f16(
                dq.ptr_mut(),
                (h_q * hd) as i64,
                dk.ptr_mut(),
                (h_k * hd) as i64,
                dw.ptr(),
                dw.ptr(),
                dc.ptr().cast(),
                ds.ptr().cast(),
                seq as i64,
                h_q as i32,
                h_k as i32,
                hd as i32,
                rot as i32,
                1e-5,
                1,
                st,
            )
        };
        let r16 = |v: f32| f16_val(f16_bits(v));
        for (got, src, heads) in [
            (gpu.download_f16(&dq), &qf, h_q),
            (gpu.download_f16(&dk), &kf, h_k),
        ] {
            for s in 0..seq {
                let cs = Some((
                    &cos[s * pairs..(s + 1) * pairs],
                    &sin[s * pairs..(s + 1) * pairs],
                ));
                for h in 0..heads {
                    let o = (s * heads + h) * hd;
                    let want =
                        qk_split_half_ref(&src[o..o + hd], Some(&wf), cs, rot, 1e-5, true, r16);
                    for d in 0..hd {
                        close(
                            got[o + d] as f64,
                            want[d] as f64,
                            1.0 / 1024.0,
                            2e-3,
                            "qk split f16",
                        );
                    }
                }
            }
        }

        // Decode: the position comes from device memory and is clamped to max_seq_len - 1.
        let (h_q, h_k, hd, max_seq) = (6usize, 3usize, 36usize, 4usize);
        let half = hd / 2;
        let cos = signed(max_seq * half, 30, 1.0);
        let sin = signed(max_seq * half, 31, 1.0);
        let (dc, ds) = (gpu.upload(&cos), gpu.upload(&sin));
        let (qb, qv) = bf(h_q * hd, 32, 2.0, 0.0);
        let (kb, kv) = bf(h_k * hd, 33, 2.0, 0.4);
        let (wb, wv) = bf(hd, 34, 0.5, 0.1);
        let dw = gpu.upload(&wb);
        let mut exact = Exact::default();
        for (pos_in, add_one) in [(2i32, 1i32), (9, 0)] {
            let pos = (pos_in.max(0) as usize).min(max_seq - 1);
            let dpos = gpu.upload(&[pos_in]);
            let (dq, dk) = (gpu.upload(&qb), gpu.upload(&kb));
            unsafe {
                dk_qk_rms_rope_decode_bf16(
                    dq.ptr_mut(),
                    dk.ptr_mut(),
                    dw.ptr(),
                    null(),
                    dc.ptr().cast(),
                    ds.ptr().cast(),
                    dpos.ptr().cast(),
                    h_q as i32,
                    h_k as i32,
                    hd as i32,
                    max_seq as i32,
                    1e-6,
                    add_one,
                    st,
                )
            };
            let one = add_one as f32;
            for (got, src, heads, normed) in [
                (gpu.download_bf16(&dq), &qv, h_q, true),
                (gpu.download_bf16(&dk), &kv, h_k, false),
            ] {
                for h in 0..heads {
                    let x = &src[h * hd..(h + 1) * hd];
                    let rstd = inv_rms(x, 1e-6);
                    for p in 0..half {
                        let (mut x0, mut x1) = (x[p], x[half + p]);
                        if normed {
                            x0 = rb(rb(x0 * rstd) * (wv[p] + one));
                            x1 = rb(rb(x1 * rstd) * (wv[half + p] + one));
                        }
                        let (c, s) = (cos[pos * half + p] as f64, sin[pos * half + p] as f64);
                        let (x0, x1) = (x0 as f64, x1 as f64);
                        exact.add(got[h * hd + p], x0 * c - x1 * s);
                        exact.add(got[h * hd + half + p], x1 * c + x0 * s);
                        close(
                            got[h * hd + p] as f64,
                            x0 * c - x1 * s,
                            BF,
                            1e-2,
                            "decode x0",
                        );
                        close(
                            got[h * hd + half + p] as f64,
                            x1 * c + x0 * s,
                            BF,
                            1e-2,
                            "decode x1",
                        );
                    }
                }
            }
        }
        exact.check("qk_rms_rope_decode");
    }

    #[test]
    fn test_xpu_rope_2x2_kernels_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let st = gpu.stream();

        // Strided source and destination rows; freqs_b 1 broadcasts one table over the batch.
        let (b_count, s_count, heads, hd, rot_pairs) = (2usize, 3usize, 5usize, 20usize, 8usize);
        let dim = heads * hd;
        let (src_s, src_b) = (dim + 7, s_count * (dim + 7) + 5);
        let (dst_s, dst_b) = (dim + 4, s_count * (dim + 4) + 3);
        let (sb, sv) = bf(b_count * src_b, 40, 2.0, 0.2);
        let (wb, wv) = bf(dim, 41, 0.5, 1.0);
        let freqs = signed(2 * s_count * rot_pairs * 4, 42, 1.0);
        let (dsrc, dw, df) = (gpu.upload(&sb), gpu.upload(&wb), gpu.upload(&freqs));
        let sentinel = bf16_bits(-7.0);
        // (norm_mode, weight, freqs present, freqs_b)
        let cases = [
            (1, true, true, 1usize),
            (2, true, true, 2),
            (2, false, false, 2),
            (0, true, true, 2),
        ];
        for (mode, with_w, with_f, freqs_b) in cases {
            let dst = gpu.upload(&vec![sentinel; b_count * dst_b]);
            unsafe {
                dk_rms_rope_2x2_strided_bf16(
                    dsrc.ptr(),
                    src_b as i64,
                    src_s as i64,
                    if with_w { dw.ptr() } else { null() },
                    if with_f { df.ptr().cast() } else { null() },
                    freqs_b as i32,
                    rot_pairs as i32,
                    dst.ptr_mut(),
                    dst_b as i64,
                    dst_s as i64,
                    b_count as i32,
                    s_count as i32,
                    heads as i32,
                    hd as i32,
                    mode,
                    1e-6,
                    st,
                )
            };
            let got = gpu.download(&dst);
            for b in 0..b_count {
                for s in 0..s_count {
                    let x = &sv[b * src_b + s * src_s..b * src_b + s * src_s + dim];
                    let fb = if freqs_b <= 1 { 0 } else { b % freqs_b };
                    let fo = (fb * s_count + s) * rot_pairs * 4;
                    let f = with_f.then(|| &freqs[fo..fo + rot_pairs * 4]);
                    let row_inv = inv_rms(x, 1e-6);
                    let o = b * dst_b + s * dst_s;
                    for h in 0..heads {
                        let xh = &x[h * hd..(h + 1) * hd];
                        let inv = match mode {
                            1 => inv_rms(xh, 1e-6),
                            2 => row_inv,
                            _ => 1.0,
                        };
                        let mut y: Vec<f32> = (0..hd)
                            .map(|d| {
                                // The per-head norm takes a [head_dim] weight, the full norm a
                                // [heads * head_dim] one.
                                let wt = if with_w && mode == 1 {
                                    wv[d]
                                } else if with_w && mode == 2 {
                                    wv[h * hd + d]
                                } else {
                                    1.0
                                };
                                xh[d] * inv * wt
                            })
                            .collect();
                        rot_2x2(&mut y, f, rot_pairs);
                        for d in 0..hd {
                            let g = bf16_val(got[o + h * hd + d]) as f64;
                            close(g, y[d] as f64, BF, 1e-2, "rope 2x2 strided");
                        }
                    }
                    for d in dim..dst_s {
                        assert_eq!(got[o + d], sentinel, "rope 2x2 dst padding");
                    }
                }
            }
        }

        // In-place Q / K per-head norm + rotation on a packed QKV row, K optionally to a compact
        // buffer; V and the row padding are untouched.
        let (b_count, s_count, nq, nkv, hd, rot_pairs) =
            (2usize, 3usize, 3usize, 2usize, 24usize, 10usize);
        let qkv_s = (nq + 2 * nkv) * hd + 6;
        let qkv_b = s_count * qkv_s;
        let (qb, qv) = bf(b_count * qkv_b, 50, 2.0, 0.0);
        let (qwb, qwv) = bf(hd, 51, 0.5, 1.0);
        let (kwb, kwv) = bf(hd, 52, 0.5, 1.0);
        let freqs = signed(2 * s_count * rot_pairs * 4, 53, 1.0);
        let (dqw, dkw, df) = (gpu.upload(&qwb), gpu.upload(&kwb), gpu.upload(&freqs));
        for compact in [false, true] {
            let dqkv = gpu.upload(&qb);
            let dkc = gpu.alloc::<u16>(b_count * s_count * nkv * hd);
            unsafe {
                dk_fused_qk_rms_rope_2x2_inplace_bf16(
                    dqkv.ptr_mut(),
                    qkv_b as i64,
                    qkv_s as i64,
                    (nq * hd) as i32,
                    if compact { dkc.ptr_mut() } else { null_mut() },
                    dqw.ptr(),
                    dkw.ptr(),
                    df.ptr().cast(),
                    2,
                    rot_pairs as i32,
                    b_count as i32,
                    s_count as i32,
                    nq as i32,
                    nkv as i32,
                    hd as i32,
                    1e-6,
                    st,
                )
            };
            let got = gpu.download(&dqkv);
            let gk = gpu.download(&dkc);
            for b in 0..b_count {
                for s in 0..s_count {
                    let row = b * s_count + s;
                    let base = b * qkv_b + s * qkv_s;
                    let fo = (b * s_count + s) * rot_pairs * 4;
                    let f = Some(&freqs[fo..fo + rot_pairs * 4]);
                    for h in 0..nq + nkv {
                        let is_k = h >= nq;
                        let o = base + h * hd;
                        let x = &qv[o..o + hd];
                        let w = if is_k { &kwv } else { &qwv };
                        let inv = inv_rms(x, 1e-6);
                        let mut y: Vec<f32> = (0..hd).map(|d| x[d] * inv * w[d]).collect();
                        rot_2x2(&mut y, f, rot_pairs);
                        for d in 0..hd {
                            let g = if is_k && compact {
                                assert_eq!(got[o + d], qb[o + d], "qkv K kept with compact out");
                                gk[(row * nkv + h - nq) * hd + d]
                            } else {
                                got[o + d]
                            };
                            close(bf16_val(g) as f64, y[d] as f64, BF, 1e-2, "fused qk 2x2");
                        }
                    }
                    for d in (nq + nkv) * hd..qkv_s {
                        assert_eq!(got[base + d], qb[base + d], "qkv V and padding");
                    }
                }
            }
        }

        // Text + image QKV streams into joint Q, K, V with a padded joint batch stride.
        let (b_count, s_txt, s_img, nh, hd, rot_pairs) =
            (2usize, 2usize, 3usize, 3usize, 16usize, 6usize);
        let d = nh * hd;
        let s_tot = s_txt + s_img;
        let (txt_s, img_s) = (3 * d + 4, 3 * d + 2);
        let (txt_b, img_b, joint_b) = (s_txt * txt_s + 1, s_img * img_s, s_tot * d + 8);
        let (tb, tv) = bf(b_count * txt_b, 60, 2.0, 0.0);
        let (ib, iv) = bf(b_count * img_b, 61, 2.0, 0.3);
        let (tqb, tqv) = bf(hd, 62, 0.5, 1.0);
        let (iqb, iqv) = bf(hd, 63, 0.5, 1.0);
        let (ikb, ikv) = bf(hd, 64, 0.5, 1.0);
        let pe_img = signed(s_img * rot_pairs * 4, 65, 1.0);
        let (dt, di) = (gpu.upload(&tb), gpu.upload(&ib));
        let (dtq, diq, dik, dpe) = (
            gpu.upload(&tqb),
            gpu.upload(&iqb),
            gpu.upload(&ikb),
            gpu.upload(&pe_img),
        );
        let jq = gpu.alloc::<u16>(b_count * joint_b);
        let jk = gpu.alloc::<u16>(b_count * joint_b);
        let jv = gpu.alloc::<u16>(b_count * joint_b);
        unsafe {
            dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(
                dt.ptr(),
                txt_b as i64,
                txt_s as i64,
                dtq.ptr(),
                null(),
                null(),
                di.ptr(),
                img_b as i64,
                img_s as i64,
                diq.ptr(),
                dik.ptr(),
                dpe.ptr().cast(),
                1,
                rot_pairs as i32,
                jq.ptr_mut(),
                jk.ptr_mut(),
                jv.ptr_mut(),
                joint_b as i64,
                b_count as i32,
                s_txt as i32,
                s_img as i32,
                nh as i32,
                hd as i32,
                1e-6,
                st,
            )
        };
        let (gq, gk, gv) = (gpu.download(&jq), gpu.download(&jk), gpu.download(&jv));
        for b in 0..b_count {
            for sj in 0..s_tot {
                let is_img = sj >= s_txt;
                let sl = if is_img { sj - s_txt } else { sj };
                let (src, so) = if is_img {
                    (&iv, b * img_b + sl * img_s)
                } else {
                    (&tv, b * txt_b + sl * txt_s)
                };
                let f = is_img.then(|| &pe_img[sl * rot_pairs * 4..(sl + 1) * rot_pairs * 4]);
                for comp in 0..3 {
                    let w: Option<&[f32]> = match (comp, is_img) {
                        (0, false) => Some(&tqv),
                        (0, true) => Some(&iqv),
                        (1, true) => Some(&ikv),
                        _ => None,
                    };
                    let got = [&gq, &gk, &gv][comp];
                    let in_bits = if is_img { &ib } else { &tb };
                    for h in 0..nh {
                        let x = &src[so + comp * d + h * hd..so + comp * d + (h + 1) * hd];
                        let o = b * joint_b + sj * d + h * hd;
                        if comp == 2 {
                            for e in 0..hd {
                                assert_eq!(
                                    got[o + e],
                                    in_bits[so + 2 * d + h * hd + e],
                                    "joint V copy"
                                );
                            }
                            continue;
                        }
                        let inv = inv_rms(x, 1e-6);
                        let mut y: Vec<f32> = (0..hd)
                            .map(|e| x[e] * inv * w.map_or(1.0, |w| w[e]))
                            .collect();
                        rot_2x2(&mut y, f, rot_pairs);
                        for e in 0..hd {
                            close(
                                bf16_val(got[o + e]) as f64,
                                y[e] as f64,
                                BF,
                                1e-2,
                                "joint q / k",
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_xpu_adaln_modulation_matches_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let st = gpu.stream();
        let (b_count, s_count, dim) = (2usize, 3usize, 300usize);
        let rows = b_count * s_count;
        let (xb, xv) = bf(rows * dim, 70, 2.0, 0.5);
        let (wb, wv) = bf(dim, 71, 0.5, 1.0);
        let (nbb, nbv) = bf(dim, 72, 0.5, 0.0);
        let dx = gpu.upload(&xb);
        let (dw, dnb) = (gpu.upload(&wb), gpu.upload(&nbb));
        let out = gpu.alloc::<u16>(rows * dim);

        // LayerNorm + AdaLN: no modulation and no affine; per-token modulation (mod_s = s_count)
        // with padded strides and base terms; broadcast shift only (mod_s 1, s stride 0) plus
        // base_scale.
        let (mod_s_stride, mod_b_stride) = (dim + 3, s_count * (dim + 3) + 2);
        let (shb, shv) = bf(b_count * mod_b_stride, 73, 0.5, 0.0);
        let (scb, scv) = bf(b_count * mod_b_stride, 74, 0.5, 0.0);
        let (bshb, bshv) = bf(dim, 75, 0.3, 0.0);
        let (bscb, bscv) = bf(dim, 76, 0.3, 0.0);
        let (dsh, dsc, dbsh, dbsc) = (
            gpu.upload(&shb),
            gpu.upload(&scb),
            gpu.upload(&bshb),
            gpu.upload(&bscb),
        );
        // (affine, shift, scale, base_shift, base_scale, mod_s, s stride)
        let cases = [
            (false, false, false, false, false, 0, 0),
            (true, true, true, true, true, s_count as i32, mod_s_stride),
            (true, true, false, false, true, 1, 0),
        ];
        for (aff, sh, sc, bsh, bsc, mod_s, s_stride) in cases {
            let p =
                |on: bool, b: &crate::xpu::testutil::DevBuf<u16>| if on { b.ptr() } else { null() };
            unsafe {
                dk_layernorm_adaln_bf16(
                    dx.ptr(),
                    p(aff, &dw),
                    p(aff, &dnb),
                    p(sh, &dsh),
                    mod_b_stride as i64,
                    s_stride as i64,
                    p(sc, &dsc),
                    mod_b_stride as i64,
                    s_stride as i64,
                    p(bsh, &dbsh),
                    p(bsc, &dbsc),
                    mod_s,
                    out.ptr_mut(),
                    b_count as i32,
                    s_count as i32,
                    dim as i32,
                    1e-6,
                    st,
                )
            };
            let got = gpu.download_bf16(&out);
            for b in 0..b_count {
                for s in 0..s_count {
                    let r = b * s_count + s;
                    let x = &xv[r * dim..(r + 1) * dim];
                    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
                    let var =
                        x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / dim as f64;
                    let ms = if mod_s <= 1 { 0 } else { s % mod_s as usize };
                    let mo = b * mod_b_stride + ms * s_stride;
                    for c in 0..dim {
                        let mut y = (x[c] as f64 - mean) / (var + 1e-6).sqrt();
                        if aff {
                            y = y * wv[c] as f64 + nbv[c] as f64;
                        }
                        if sh || sc || bsh || bsc {
                            let scale = if sc { scv[mo + c] as f64 } else { 0.0 }
                                + if bsc { bscv[c] as f64 } else { 0.0 };
                            let shift = if sh { shv[mo + c] as f64 } else { 0.0 }
                                + if bsh { bshv[c] as f64 } else { 0.0 };
                            y = y * (1.0 + scale) + shift;
                        }
                        close(got[r * dim + c] as f64, y, BF, 1e-2, "layernorm_adaln");
                    }
                }
            }
        }

        // Gated residual: strided branch, gate broadcast over the sequence (mod_s 1) plus
        // base_gate; then no gate at all (gate 1). dim is not a multiple of 8.
        let gdim = 37usize;
        let (br_s, br_b) = (gdim + 3, s_count * (gdim + 3) + 1);
        let (xg_b, xg_v) = bf(rows * gdim, 80, 2.0, 0.0);
        let (brb, brv) = bf(b_count * br_b, 81, 2.0, 0.0);
        let (gb, gv) = bf(b_count * gdim, 82, 1.0, 0.0);
        let (bgb, bgv) = bf(gdim, 83, 0.5, 0.0);
        let (dbr, dg, dbg) = (gpu.upload(&brb), gpu.upload(&gb), gpu.upload(&bgb));
        for gated in [true, false] {
            let dxg = gpu.upload(&xg_b);
            unsafe {
                dk_gated_residual_adaln_bf16(
                    dxg.ptr_mut(),
                    dbr.ptr(),
                    br_b as i64,
                    br_s as i64,
                    if gated { dg.ptr() } else { null() },
                    gdim as i64,
                    0,
                    if gated { dbg.ptr() } else { null() },
                    1,
                    b_count as i32,
                    s_count as i32,
                    gdim as i32,
                    st,
                )
            };
            let got = gpu.download_bf16(&dxg);
            for b in 0..b_count {
                for s in 0..s_count {
                    for c in 0..gdim {
                        let i = (b * s_count + s) * gdim + c;
                        let g = if gated {
                            gv[b * gdim + c] as f64 + bgv[c] as f64
                        } else {
                            1.0
                        };
                        let want = xg_v[i] as f64 + brv[b * br_b + s * br_s + c] as f64 * g;
                        close(got[i] as f64, want, BF, 1e-2, "gated_residual_adaln");
                    }
                }
            }
        }

        // Segmented RMS-AdaLN: FP32 output with weight, BF16 output (which rounds scale, shift
        // and the product) without weight.
        let seg_ids = [0i32, 1, 1, 0, 1, 0];
        let shift_t = signed(2 * dim, 90, 0.5);
        let scale_t = signed(2 * dim, 91, 0.5);
        let (dseg, dsh_t, dsc_t) = (
            gpu.upload(&seg_ids),
            gpu.upload(&shift_t),
            gpu.upload(&scale_t),
        );
        let out32 = gpu.alloc::<f32>(rows * dim);
        let mut exact = Exact::default();
        for out_is_f32 in [1, 0] {
            unsafe {
                dk_rms_adaln_segmented_bf16(
                    dx.ptr(),
                    if out_is_f32 == 1 { dw.ptr() } else { null() },
                    dsh_t.ptr().cast(),
                    dsc_t.ptr().cast(),
                    dseg.ptr().cast(),
                    if out_is_f32 == 1 {
                        out32.ptr_mut()
                    } else {
                        out.ptr_mut()
                    },
                    rows as i64,
                    dim as i64,
                    1e-6,
                    out_is_f32,
                    st,
                )
            };
            let got: Vec<f32> = if out_is_f32 == 1 {
                gpu.download(&out32)
            } else {
                gpu.download_bf16(&out)
            };
            for r in 0..rows {
                let x = &xv[r * dim..(r + 1) * dim];
                let inv = inv_rms(x, 1e-6);
                let t = seg_ids[r] as usize * dim;
                for d in 0..dim {
                    let w = if out_is_f32 == 1 { wv[d] } else { 1.0 };
                    let h = rb(x[d] * inv * w);
                    if out_is_f32 == 1 {
                        let want = h as f64 * (1.0 + scale_t[t + d] as f64) + shift_t[t + d] as f64;
                        close(got[r * dim + d] as f64, want, 1e-5, 1e-5, "rms_adaln f32");
                    } else {
                        let m1 = rb(h * (1.0 + rb(scale_t[t + d])));
                        let want = m1 as f64 + rb(shift_t[t + d]) as f64;
                        exact.add(got[r * dim + d], want);
                        close(got[r * dim + d] as f64, want, BF, 1e-2, "rms_adaln bf16");
                    }
                }
            }
        }
        exact.check("rms_adaln_segmented bf16");
    }

    #[test]
    fn test_xpu_rms_modulate_and_tanh_residuals_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let st = gpu.stream();
        let (b_count, s_count, dim) = (2usize, 3usize, 300usize);
        let rows = b_count * s_count;
        let sc_stride = dim + 5;
        let (xb, xv) = bf(rows * dim, 100, 2.0, 0.3);
        let (brb, brv) = bf(rows * dim, 101, 3.0, 0.0);
        let (wb, wv) = bf(dim, 102, 0.5, 1.0);
        let (w2b, w2v) = bf(dim, 103, 0.5, 1.0);
        let (scb, scv) = bf(b_count * sc_stride, 104, 0.5, 0.0);
        let (gb, gv) = bf(b_count * sc_stride, 105, 2.0, 0.0);
        let (dx, dbr, dw, dw2) = (
            gpu.upload(&xb),
            gpu.upload(&brb),
            gpu.upload(&wb),
            gpu.upload(&w2b),
        );
        let (dsc, dg) = (gpu.upload(&scb), gpu.upload(&gb));
        let out = gpu.alloc::<u16>(rows * dim);

        // RMSNorm * w * (1 + scale[b]) with the scale broadcast over the sequence, then neither.
        for with in [true, false] {
            unsafe {
                dk_rms_modulate_bf16(
                    dx.ptr(),
                    if with { dw.ptr() } else { null() },
                    if with { dsc.ptr() } else { null() },
                    sc_stride as i64,
                    out.ptr_mut(),
                    b_count as i32,
                    s_count as i32,
                    dim as i32,
                    1e-6,
                    st,
                )
            };
            let got = gpu.download_bf16(&out);
            for r in 0..rows {
                let b = r / s_count;
                let x = &xv[r * dim..(r + 1) * dim];
                let inv = inv_rms(x, 1e-6) as f64;
                for d in 0..dim {
                    let (w, m) = if with {
                        (wv[d] as f64, 1.0 + scv[b * sc_stride + d] as f64)
                    } else {
                        (1.0, 1.0)
                    };
                    close(
                        got[r * dim + d] as f64,
                        x[d] as f64 * inv * w * m,
                        BF,
                        1e-6,
                        "rms_modulate",
                    );
                }
            }
        }

        // x += tanh(gate[b]) * RMSNorm(branch) * w, then with no gate or weight.
        let mut x_after = vec![vec![0f32; rows * dim]; 2];
        for (ci, with) in [true, false].into_iter().enumerate() {
            let dxr = gpu.upload(&xb);
            unsafe {
                dk_rms_tanh_gated_residual_bf16(
                    dxr.ptr_mut(),
                    dbr.ptr(),
                    if with { dw.ptr() } else { null() },
                    if with { dg.ptr() } else { null() },
                    sc_stride as i64,
                    b_count as i32,
                    s_count as i32,
                    dim as i32,
                    1e-6,
                    st,
                )
            };
            let got = gpu.download_bf16(&dxr);
            for r in 0..rows {
                let b = r / s_count;
                let br = &brv[r * dim..(r + 1) * dim];
                let inv = inv_rms(br, 1e-6);
                for d in 0..dim {
                    let (w, g) = if with {
                        (wv[d], gv[b * sc_stride + d].tanh())
                    } else {
                        (1.0, 1.0)
                    };
                    let want = rb(xv[r * dim + d] + g * (br[d] * inv * w));
                    x_after[ci][r * dim + d] = want;
                    close(
                        got[r * dim + d] as f64,
                        want as f64,
                        BF,
                        1e-2,
                        "rms_tanh_gated_residual",
                    );
                }
            }
        }

        // The same residual fused with RMSNorm of the new x * mod_w * (1 + scale[b]).
        for (ci, with) in [true, false].into_iter().enumerate() {
            let dxr = gpu.upload(&xb);
            unsafe {
                dk_rms_tanh_resid_rms_modulate_bf16(
                    dxr.ptr_mut(),
                    dbr.ptr(),
                    if with { dw.ptr() } else { null() },
                    if with { dg.ptr() } else { null() },
                    sc_stride as i64,
                    if with { dw2.ptr() } else { null() },
                    if with { dsc.ptr() } else { null() },
                    sc_stride as i64,
                    out.ptr_mut(),
                    b_count as i32,
                    s_count as i32,
                    dim as i32,
                    1e-6,
                    st,
                )
            };
            let gx = gpu.download_bf16(&dxr);
            let go = gpu.download_bf16(&out);
            for r in 0..rows {
                let b = r / s_count;
                let xn = &x_after[ci][r * dim..(r + 1) * dim];
                let inv = inv_rms(xn, 1e-6) as f64;
                for d in 0..dim {
                    close(gx[r * dim + d] as f64, xn[d] as f64, BF, 1e-2, "resid x");
                    let (w, m) = if with {
                        (w2v[d] as f64, 1.0 + scv[b * sc_stride + d] as f64)
                    } else {
                        (1.0, 1.0)
                    };
                    close(
                        go[r * dim + d] as f64,
                        xn[d] as f64 * inv * w * m,
                        BF,
                        1e-2,
                        "resid modulate",
                    );
                }
            }
        }
    }

    #[test]
    fn test_xpu_groupnorm_and_wan_rms_norm_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let st = gpu.stream();

        // NHWC GroupNorm with affine + SiLU, then without either; a nonzero mean exercises the
        // E[x^2] - mean^2 variance.
        let (n, hw, c, groups) = (2usize, 37usize, 12usize, 3usize);
        let cpg = c / groups;
        let (xb, xv) = bf(n * hw * c, 110, 2.0, 3.0);
        let w = signed(c, 111, 1.0);
        let bias = signed(c, 112, 0.5);
        let (dx, dw, db) = (gpu.upload(&xb), gpu.upload(&w), gpu.upload(&bias));
        let out = gpu.alloc::<u16>(n * hw * c);
        for apply in [1, 0] {
            unsafe {
                dk_groupnorm_silu_nhwc_bf16(
                    dx.ptr(),
                    if apply == 1 { dw.ptr().cast() } else { null() },
                    if apply == 1 { db.ptr().cast() } else { null() },
                    out.ptr_mut(),
                    n as i32,
                    hw as i32,
                    c as i32,
                    groups as i32,
                    1e-5,
                    apply,
                    st,
                )
            };
            let got = gpu.download_bf16(&out);
            for b in 0..n {
                for g in 0..groups {
                    let vals: Vec<f64> = (0..hw)
                        .flat_map(|sp| (0..cpg).map(move |k| (sp, k)))
                        .map(|(sp, k)| xv[(b * hw + sp) * c + g * cpg + k] as f64)
                        .collect();
                    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                    let var =
                        vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
                    for sp in 0..hw {
                        for k in 0..cpg {
                            let ch = g * cpg + k;
                            let i = (b * hw + sp) * c + ch;
                            let mut y = (xv[i] as f64 - mean) / (var + 1e-5).sqrt();
                            if apply == 1 {
                                y = y * w[ch] as f64 + bias[ch] as f64;
                                y /= 1.0 + (-y).exp();
                            }
                            close(got[i] as f64, y, BF, 1e-3, "groupnorm_silu");
                        }
                    }
                }
            }
        }

        // Wan channel RMSNorm: x / max(||x||, 1e-12) * sqrt(C) * gamma, with and without SiLU.
        let (rows, c) = (5usize, 300usize);
        let (xb, xv) = bf(rows * c, 120, 2.0, 0.2);
        let gamma = signed(c, 121, 1.0);
        let (dx, dg) = (gpu.upload(&xb), gpu.upload(&gamma));
        let out = gpu.alloc::<u16>(rows * c);
        for apply in [0, 1] {
            unsafe {
                dk_wan_rms_norm_nthwc_bf16(
                    dx.ptr(),
                    dg.ptr().cast(),
                    out.ptr_mut(),
                    rows as i64,
                    c as i32,
                    apply,
                    st,
                )
            };
            let got = gpu.download_bf16(&out);
            for r in 0..rows {
                let x = &xv[r * c..(r + 1) * c];
                let l2 = x
                    .iter()
                    .map(|&v| (v as f64).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-12);
                for i in 0..c {
                    let mut y = x[i] as f64 * (c as f64).sqrt() / l2 * gamma[i] as f64;
                    if apply == 1 {
                        y /= 1.0 + (-y).exp();
                    }
                    close(got[r * c + i] as f64, y, BF, 1e-4, "wan_rms_norm");
                }
            }
        }
    }
}
