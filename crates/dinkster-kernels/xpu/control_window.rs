//! Control-slot accumulation, AdaIN blending, bypass-LoRA lane scaling, N-D and AnimateDiff
//! sliding-window merges, AnimateDiff motion-module layouts, 1D audio convolutions and the
//! audio / video packing kernels.

use super::runtime::Arg;
use super::{program, run, run_1d, run_rows, BF16, F16, F32};
use std::ffi::c_void;

program!(CONTROL_WINDOW, "control_window.cl");

/// Element code for the window kernels' `dtype_code` (0 = F32, 1 = BF16, 2 = F16, else F32).
fn window_code(dtype_code: i32) -> i32 {
    match dtype_code {
        1 => BF16,
        2 => F16,
        _ => F32,
    }
}

/// Element code for the audio / video packing kernels' dtype codes (0 = F32, 1 = F16, else BF16).
fn packing_code(dtype_code: i32) -> i32 {
    match dtype_code {
        0 => F32,
        1 => F16,
        _ => BF16,
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_accum_modulated_control_bf16(
    src_bf16: *const c_void,
    src_b_stride: i64,
    dst_bf16: *mut c_void,
    dst_b_stride: i64,
    dst_tok_offset: i64,
    d_lane_frame_scales: *const f32,
    d_block_weights: *const f32,
    block_idx: i32,
    scalar_block_weight: f32,
    d_mask_f32: *const f32,
    b_lanes: i32,
    src_b: i32,
    f: i32,
    h_dst: i32,
    w_dst: i32,
    c: i32,
    mask_f: i32,
    h_mask: i32,
    w_mask: i32,
    accumulate: i32,
    stream: *mut c_void,
) {
    let total = b_lanes as i64 * f as i64 * h_dst as i64 * w_dst as i64 * c as i64;
    if b_lanes <= 0 || f <= 0 || h_dst <= 0 || w_dst <= 0 || c <= 0 {
        return;
    }
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "accum_modulated_control_bf16",
        total,
        &[
            Arg::Ptr(src_bf16),
            Arg::I64(src_b_stride),
            Arg::ptr_mut(dst_bf16),
            Arg::I64(dst_b_stride),
            Arg::I64(dst_tok_offset),
            Arg::ptr(d_lane_frame_scales),
            Arg::ptr(d_block_weights),
            Arg::I32(block_idx),
            Arg::F32(scalar_block_weight),
            Arg::ptr(d_mask_f32),
            Arg::I32(src_b),
            Arg::I32(f),
            Arg::I32(h_dst),
            Arg::I32(w_dst),
            Arg::I32(c),
            Arg::I32(mask_f),
            Arg::I32(h_mask),
            Arg::I32(w_mask),
            Arg::I32(accumulate),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_adain_spatial_blend_bf16(
    x_bf16: *mut c_void,
    x_b_stride: i64,
    ref_bf16: *const c_void,
    ref_b_stride: i64,
    d_lane_scales: *const f32,
    d_block_weights: *const f32,
    block_idx: i32,
    scalar_block_weight: f32,
    d_mask_f32: *const f32,
    b_lanes: i32,
    ref_b: i32,
    h_dst: i32,
    w_dst: i32,
    s_ref: i32,
    c: i32,
    h_mask: i32,
    w_mask: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if b_lanes <= 0 || c <= 0 || h_dst <= 0 || w_dst <= 0 || s_ref <= 0 {
        return;
    }
    run(
        stream,
        &CONTROL_WINDOW,
        "adain_spatial_blend_bf16",
        [b_lanes as u32, c as u32, 1],
        [256, 1, 1],
        &[
            Arg::ptr_mut(x_bf16),
            Arg::I64(x_b_stride),
            Arg::Ptr(ref_bf16),
            Arg::I64(ref_b_stride),
            Arg::ptr(d_lane_scales),
            Arg::ptr(d_block_weights),
            Arg::I32(block_idx),
            Arg::F32(scalar_block_weight),
            Arg::ptr(d_mask_f32),
            Arg::I32(ref_b),
            Arg::I32(h_dst),
            Arg::I32(w_dst),
            Arg::I32(s_ref),
            Arg::I32(c),
            Arg::I32(h_mask),
            Arg::I32(w_mask),
            Arg::F32(eps),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_scale_bypass_lora_lanes_bf16(
    mid_bf16: *mut c_void,
    d_hook_scales: *const f32,
    adapter_ids: *const i32,
    spatial_mask: *const f32,
    b_lanes: i32,
    s_tokens: i32,
    rank_sum: i32,
    num_adapters: i32,
    mask_has_lane_dim: i32,
    stream: *mut c_void,
) {
    if b_lanes <= 0 || s_tokens <= 0 || rank_sum <= 0 {
        return;
    }
    let total = b_lanes as i64 * s_tokens as i64 * rank_sum as i64;
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "scale_bypass_lora_lanes_bf16",
        total,
        &[
            Arg::ptr_mut(mid_bf16),
            Arg::ptr(d_hook_scales),
            Arg::ptr(adapter_ids),
            Arg::ptr(spatial_mask),
            Arg::I32(s_tokens),
            Arg::I32(rank_sum),
            Arg::I32(num_adapters),
            Arg::I32(mask_has_lane_dim),
            Arg::I64(total),
        ],
    );
}

/// Element count of an `[outer, t, mid_c, h, w]` volume, or 0 if any extent is not positive.
fn volume(dims: [i32; 5]) -> i64 {
    if dims.iter().any(|&d| d <= 0) {
        return 0;
    }
    dims.iter().map(|&d| d as i64).product()
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_window_gather_nd(
    src: *const c_void,
    t_idxs: *const i32,
    h_idxs: *const i32,
    w_idxs: *const i32,
    dst: *mut c_void,
    outer: i32,
    full_t: i32,
    mid_c: i32,
    full_h: i32,
    full_w: i32,
    sub_t: i32,
    sub_h: i32,
    sub_w: i32,
    dtype_code: i32,
    stream: *mut c_void,
) {
    let total = volume([outer, sub_t, mid_c, sub_h, sub_w]);
    let wide = (window_code(dtype_code) == F32) as i32;
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "window_gather_nd",
        total,
        &[
            Arg::Ptr(src),
            Arg::ptr(t_idxs),
            Arg::ptr(h_idxs),
            Arg::ptr(w_idxs),
            Arg::ptr_mut(dst),
            Arg::I32(full_t),
            Arg::I32(mid_c),
            Arg::I32(full_h),
            Arg::I32(full_w),
            Arg::I32(sub_t),
            Arg::I32(sub_h),
            Arg::I32(sub_w),
            Arg::I32(wide),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_window_scatter_add_nd_f32(
    sub_src: *const c_void,
    t_idxs: *const i32,
    h_idxs: *const i32,
    w_idxs: *const i32,
    t_weights: *const f32,
    h_weights: *const f32,
    w_weights: *const f32,
    acc_val_f32: *mut f32,
    acc_w_f32: *mut f32,
    outer: i32,
    full_t: i32,
    mid_c: i32,
    full_h: i32,
    full_w: i32,
    sub_t: i32,
    sub_t_raw: i32,
    t_skip_front: i32,
    sub_h: i32,
    sub_w: i32,
    dtype_code: i32,
    stream: *mut c_void,
) {
    let total = volume([outer, sub_t, mid_c, sub_h, sub_w]);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "window_scatter_add_nd_f32",
        total,
        &[
            Arg::Ptr(sub_src),
            Arg::ptr(t_idxs),
            Arg::ptr(h_idxs),
            Arg::ptr(w_idxs),
            Arg::ptr(t_weights),
            Arg::ptr(h_weights),
            Arg::ptr(w_weights),
            Arg::ptr_mut(acc_val_f32),
            Arg::ptr_mut(acc_w_f32),
            Arg::I32(full_t),
            Arg::I32(mid_c),
            Arg::I32(full_h),
            Arg::I32(full_w),
            Arg::I32(sub_t),
            Arg::I32(sub_t_raw),
            Arg::I32(t_skip_front),
            Arg::I32(sub_h),
            Arg::I32(sub_w),
            Arg::I32(window_code(dtype_code)),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_window_finalize_nd(
    acc_val_f32: *const f32,
    acc_w_f32: *const f32,
    dst: *mut c_void,
    outer: i32,
    full_t: i32,
    mid_c: i32,
    full_h: i32,
    full_w: i32,
    dtype_code: i32,
    stream: *mut c_void,
) {
    let total = volume([outer, full_t, mid_c, full_h, full_w]);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "window_finalize_nd",
        total,
        &[
            Arg::ptr(acc_val_f32),
            Arg::ptr(acc_w_f32),
            Arg::ptr_mut(dst),
            Arg::I32(full_t),
            Arg::I32(mid_c),
            Arg::I32(full_h),
            Arg::I32(full_w),
            Arg::I32(window_code(dtype_code)),
            Arg::I64(total),
        ],
    );
}

/// Element count of a `[b_cond, f, s, c]` tensor, or 0 if any extent is not positive.
fn bfsc(b_cond: i32, f: i32, s: i32, c: i32) -> i64 {
    volume([b_cond, f, s, c, 1])
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_ad_bfsc_to_bsfc_pe_bf16(
    src_bf16: *const c_void,
    pe_f32: *const f32,
    dst_bf16: *mut c_void,
    b_cond: i32,
    f: i32,
    s: i32,
    c: i32,
    pe_len: i32,
    stream: *mut c_void,
) {
    let total = bfsc(b_cond, f, s, c);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "ad_bfsc_to_bsfc_pe_bf16",
        total,
        &[
            Arg::Ptr(src_bf16),
            Arg::ptr(pe_f32),
            Arg::ptr_mut(dst_bf16),
            Arg::I32(f),
            Arg::I32(s),
            Arg::I32(c),
            Arg::I32(pe_len),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn ad_bsfc_to_bfsc(
    src: *const c_void,
    dst: *mut c_void,
    b_cond: i32,
    f: i32,
    s: i32,
    c: i32,
    add: i32,
    stream: *mut c_void,
) {
    let total = bfsc(b_cond, f, s, c);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "ad_bsfc_to_bfsc_bf16",
        total,
        &[
            Arg::Ptr(src),
            Arg::ptr_mut(dst),
            Arg::I32(f),
            Arg::I32(s),
            Arg::I32(c),
            Arg::I32(add),
            Arg::I64(total),
        ],
    );
}

pub unsafe fn dk_ad_bsfc_to_bfsc_bf16(
    src_bf16: *const c_void,
    dst_bf16: *mut c_void,
    b_cond: i32,
    f: i32,
    s: i32,
    c: i32,
    stream: *mut c_void,
) {
    ad_bsfc_to_bfsc(src_bf16, dst_bf16, b_cond, f, s, c, 0, stream);
}

pub unsafe fn dk_ad_bsfc_to_bfsc_add_bf16(
    src_bsfc_bf16: *const c_void,
    dst_bfsc_bf16: *mut c_void,
    b_cond: i32,
    f: i32,
    s: i32,
    c: i32,
    stream: *mut c_void,
) {
    ad_bsfc_to_bfsc(src_bsfc_bf16, dst_bfsc_bf16, b_cond, f, s, c, 1, stream);
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_ad_ln_bfsc_to_bsfc_pe_bf16(
    src_bfsc_bf16: *const c_void,
    ln_w_bf16: *const c_void,
    ln_b_bf16: *const c_void,
    pe_f32: *const f32,
    dst_bsfc_bf16: *mut c_void,
    b_cond: i32,
    f: i32,
    s: i32,
    c: i32,
    pe_len: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if bfsc(b_cond, f, s, c) == 0 {
        return;
    }
    run_rows(
        stream,
        &CONTROL_WINDOW,
        "ad_ln_bfsc_to_bsfc_pe_bf16",
        b_cond as i64 * f as i64 * s as i64,
        &[
            Arg::Ptr(src_bfsc_bf16),
            Arg::Ptr(ln_w_bf16),
            Arg::Ptr(ln_b_bf16),
            Arg::ptr(pe_f32),
            Arg::ptr_mut(dst_bsfc_bf16),
            Arg::I32(f),
            Arg::I32(s),
            Arg::I32(c),
            Arg::I32(pe_len),
            Arg::F32(eps),
        ],
    );
}

/// Element count of `[b_cond, frames, s_c]`, or 0 if any extent is not positive.
fn frames_volume(b_cond: i32, frames: i32, s_c: i64) -> i64 {
    if b_cond <= 0 || frames <= 0 || s_c <= 0 {
        return 0;
    }
    b_cond as i64 * frames as i64 * s_c
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_ad_gather_window_bf16(
    src_bfsc_bf16: *const c_void,
    sub_idxs_dev: *const i32,
    dst_sub_bf16: *mut c_void,
    b_cond: i32,
    full_f: i32,
    sub_f: i32,
    s_c: i64,
    stream: *mut c_void,
) {
    let total = frames_volume(b_cond, sub_f, s_c);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "ad_gather_window_bf16",
        total,
        &[
            Arg::Ptr(src_bfsc_bf16),
            Arg::ptr(sub_idxs_dev),
            Arg::ptr_mut(dst_sub_bf16),
            Arg::I32(full_f),
            Arg::I32(sub_f),
            Arg::I64(s_c),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_ad_scatter_add_window_f32(
    sub_bfsc_bf16: *const c_void,
    sub_idxs_dev: *const i32,
    weights_f32: *const f32,
    acc_val_f32: *mut f32,
    acc_w_f32: *mut f32,
    b_cond: i32,
    full_f: i32,
    sub_f: i32,
    s_c: i64,
    stream: *mut c_void,
) {
    let total = frames_volume(b_cond, sub_f, s_c);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "ad_scatter_add_window_f32",
        total,
        &[
            Arg::Ptr(sub_bfsc_bf16),
            Arg::ptr(sub_idxs_dev),
            Arg::ptr(weights_f32),
            Arg::ptr_mut(acc_val_f32),
            Arg::ptr_mut(acc_w_f32),
            Arg::I32(full_f),
            Arg::I32(sub_f),
            Arg::I64(s_c),
            Arg::I64(total),
        ],
    );
}

pub unsafe fn dk_ad_finalize_window_bf16(
    acc_val_f32: *const f32,
    acc_w_f32: *const f32,
    dst_bfsc_bf16: *mut c_void,
    b_cond: i32,
    full_f: i32,
    s_c: i64,
    stream: *mut c_void,
) {
    let total = frames_volume(b_cond, full_f, s_c);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "ad_finalize_window_bf16",
        total,
        &[
            Arg::ptr(acc_val_f32),
            Arg::ptr(acc_w_f32),
            Arg::ptr_mut(dst_bfsc_bf16),
            Arg::I32(full_f),
            Arg::I64(s_c),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_conv1d_f32(
    x: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    b: i32,
    cin: i32,
    lin: i32,
    cout: i32,
    lout: i32,
    k: i32,
    stride: i32,
    pad_left: i32,
    dilation: i32,
    groups: i32,
    pad_mode: i32,
    stream: *mut c_void,
) {
    let total = volume([b, cout, lout, 1, 1]);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "conv1d_f32",
        total,
        &[
            Arg::ptr(x),
            Arg::ptr(weight),
            Arg::ptr(bias),
            Arg::ptr_mut(out),
            Arg::I32(cin),
            Arg::I32(lin),
            Arg::I32(cout),
            Arg::I32(lout),
            Arg::I32(k),
            Arg::I32(stride),
            Arg::I32(pad_left),
            Arg::I32(dilation),
            Arg::I32(groups),
            Arg::I32(pad_mode),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_conv_transpose1d_f32(
    x: *const f32,
    weight: *const f32,
    bias: *const f32,
    out: *mut f32,
    b: i32,
    cin: i32,
    lin: i32,
    cout: i32,
    lout: i32,
    k: i32,
    stride: i32,
    pad: i32,
    groups: i32,
    scale_mul: f32,
    stream: *mut c_void,
) {
    let total = volume([b, cout, lout, 1, 1]);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "conv_transpose1d_f32",
        total,
        &[
            Arg::ptr(x),
            Arg::ptr(weight),
            Arg::ptr(bias),
            Arg::ptr_mut(out),
            Arg::I32(cin),
            Arg::I32(lin),
            Arg::I32(cout),
            Arg::I32(lout),
            Arg::I32(k),
            Arg::I32(stride),
            Arg::I32(pad),
            Arg::I32(groups),
            Arg::F32(scale_mul),
            Arg::I64(total),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_snake_f32(
    x: *const f32,
    alpha: *const f32,
    beta: *const f32,
    out: *mut f32,
    b: i32,
    c: i32,
    l: i32,
    is_log: i32,
    stream: *mut c_void,
) {
    let total = volume([b, c, l, 1, 1]);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "snake_f32",
        total,
        &[
            Arg::ptr(x),
            Arg::ptr(alpha),
            Arg::ptr(beta),
            Arg::ptr_mut(out),
            Arg::I32(c),
            Arg::I32(l),
            Arg::I32(is_log),
            Arg::I64(total),
        ],
    );
}

pub unsafe fn dk_upsample1d_kaiser2x12_f32(
    x: *const f32,
    filter12: *const f32,
    out: *mut f32,
    b: i32,
    c: i32,
    lin: i32,
    stream: *mut c_void,
) {
    let total = volume([b, c, lin, 2, 1]);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "upsample1d_kaiser2x12_f32",
        total,
        &[
            Arg::ptr(x),
            Arg::ptr(filter12),
            Arg::ptr_mut(out),
            Arg::I32(lin),
            Arg::I64(total),
        ],
    );
}

pub unsafe fn dk_ltx_audio_patchify_to_bf16(
    src: *const c_void,
    dst_bf16: *mut c_void,
    aud_t: i64,
    in_dtype_code: i32,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "ltx_audio_patchify_to_bf16",
        aud_t.max(0) * 128,
        &[
            Arg::Ptr(src),
            Arg::ptr_mut(dst_bf16),
            Arg::I64(aud_t),
            Arg::I32(packing_code(in_dtype_code)),
        ],
    );
}

pub unsafe fn dk_ltx_audio_unpatchify_from_bf16(
    src_bf16: *const c_void,
    dst: *mut c_void,
    aud_t: i64,
    out_dtype_code: i32,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "ltx_audio_unpatchify_from_bf16",
        aud_t.max(0) * 128,
        &[
            Arg::Ptr(src_bf16),
            Arg::ptr_mut(dst),
            Arg::I64(aud_t),
            Arg::I32(packing_code(out_dtype_code)),
        ],
    );
}

pub unsafe fn dk_h3_patchify_video_to_f32(
    src: *const c_void,
    dst_f32: *mut f32,
    vid_t: i32,
    orig_h: i32,
    orig_w: i32,
    in_dtype_code: i32,
    stream: *mut c_void,
) {
    let (hp, wp) = ((orig_h + 1) / 2, (orig_w + 1) / 2);
    let total = volume([vid_t, hp, wp, 96, 1]);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "h3_patchify_video_to_f32",
        total,
        &[
            Arg::Ptr(src),
            Arg::ptr_mut(dst_f32),
            Arg::I32(vid_t),
            Arg::I32(orig_h),
            Arg::I32(orig_w),
            Arg::I32(hp),
            Arg::I32(wp),
            Arg::I32(packing_code(in_dtype_code)),
            Arg::I64(total),
        ],
    );
}

pub unsafe fn dk_h3_unpatchify_neg_video_from_f32(
    src_f32: *const f32,
    dst: *mut c_void,
    vid_t: i32,
    orig_h: i32,
    orig_w: i32,
    out_dtype_code: i32,
    stream: *mut c_void,
) {
    let (hp, wp) = ((orig_h + 1) / 2, (orig_w + 1) / 2);
    let total = volume([24, vid_t, orig_h, orig_w, 1]);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "h3_unpatchify_neg_video_from_f32",
        total,
        &[
            Arg::ptr(src_f32),
            Arg::ptr_mut(dst),
            Arg::I32(vid_t),
            Arg::I32(orig_h),
            Arg::I32(orig_w),
            Arg::I32(hp),
            Arg::I32(wp),
            Arg::I32(packing_code(out_dtype_code)),
            Arg::I64(total),
        ],
    );
}

pub unsafe fn dk_h3_pack_audio_to_f32(
    src: *const c_void,
    dst_f32: *mut f32,
    aud_t: i32,
    in_dtype_code: i32,
    stream: *mut c_void,
) {
    let total = volume([2, aud_t, 32, 1, 1]);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "h3_pack_audio_to_f32",
        total,
        &[
            Arg::Ptr(src),
            Arg::ptr_mut(dst_f32),
            Arg::I32(aud_t),
            Arg::I32(packing_code(in_dtype_code)),
            Arg::I64(total),
        ],
    );
}

pub unsafe fn dk_h3_unpack_neg_audio_from_f32(
    src_f32: *const f32,
    dst: *mut c_void,
    aud_t: i32,
    out_dtype_code: i32,
    stream: *mut c_void,
) {
    let total = volume([2, aud_t, 32, 1, 1]);
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "h3_unpack_neg_audio_from_f32",
        total,
        &[
            Arg::ptr(src_f32),
            Arg::ptr_mut(dst),
            Arg::I32(aud_t),
            Arg::I32(packing_code(out_dtype_code)),
            Arg::I64(total),
        ],
    );
}

/// `host_weights8` is a host array of 8 step weights, or null for `[1, 0, ..., 0]`.
pub unsafe fn dk_pdd_head_combine_f32(
    raw_pdd: *const f32,
    out_f32: *mut f32,
    rows: i64,
    pdd_steps: i32,
    patch_dim: i32,
    host_weights8: *const f32,
    stream: *mut c_void,
) {
    if rows <= 0 || patch_dim <= 0 {
        return;
    }
    let mut w = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    if !host_weights8.is_null() {
        w.copy_from_slice(std::slice::from_raw_parts(host_weights8, 8));
    }
    let total = rows * patch_dim as i64;
    let mut args = vec![
        Arg::ptr(raw_pdd),
        Arg::ptr_mut(out_f32),
        Arg::I32(pdd_steps),
        Arg::I32(patch_dim),
    ];
    args.extend(w.iter().map(|&v| Arg::F32(v)));
    args.push(Arg::I64(total));
    run_1d(
        stream,
        &CONTROL_WINDOW,
        "pdd_head_combine_f32",
        total,
        &args,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xpu::testutil::{bf16_bits, bf16_val, close, f16_val, signed, Gpu};
    use std::ptr::null;

    const BF: f64 = 1.0 / 128.0;

    /// BF16 bits of `v` and the values they hold.
    fn bf(v: &[f32]) -> (Vec<u16>, Vec<f32>) {
        let bits: Vec<u16> = v.iter().map(|&x| bf16_bits(x)).collect();
        let vals = bits.iter().map(|&h| bf16_val(h)).collect();
        (bits, vals)
    }

    /// Bilinear sample of an [h_m, w_m] plane at destination pixel (y, x) of an [h_d, w_d] grid,
    /// half-pixel centers, edges clamped.
    fn bilinear(
        plane: &[f32],
        h_m: usize,
        w_m: usize,
        h_d: usize,
        w_d: usize,
        y: usize,
        x: usize,
    ) -> f64 {
        let src = |d: usize, m: usize, n: usize| (d as f64 + 0.5) * m as f64 / n as f64 - 0.5;
        let (fy, fx) = (src(y, h_m, h_d), src(x, w_m, w_d));
        let (y0, x0) = (fy.floor(), fx.floor());
        let (wy, wx) = (fy - y0, fx - x0);
        let at = |yy: f64, xx: f64| {
            let yy = yy.clamp(0.0, h_m as f64 - 1.0) as usize;
            let xx = xx.clamp(0.0, w_m as f64 - 1.0) as usize;
            plane[yy * w_m + xx] as f64
        };
        let top = at(y0, x0) * (1.0 - wx) + at(y0, x0 + 1.0) * wx;
        let bot = at(y0 + 1.0, x0) * (1.0 - wx) + at(y0 + 1.0, x0 + 1.0) * wx;
        top * (1.0 - wy) + bot * wy
    }

    #[test]
    fn test_xpu_control_adain_and_lora_scales_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();

        // Control accumulation: 3 lanes over 2 source lanes, a resampled mask, per-lane frame
        // scales with a zero entry, device block weights, a token offset and padded strides.
        let (lanes, src_b, f, h, w, c) = (3usize, 2usize, 2usize, 3usize, 5usize, 6usize);
        let tokens = f * h * w;
        let (src_stride, dst_stride, tok_off) = (tokens * c + 4, (tokens + 2) * c, 1usize);
        let (srcb, srcv) = bf(&signed(src_b * src_stride, 1, 2.0));
        let (dstb, dstv) = bf(&signed(lanes * dst_stride, 2, 4.0));
        let lfs = [1.0f32, 0.5, 0.0, 2.0, -1.0, 0.25];
        let bw = [0.7f32, 1.5];
        let (h_m, w_m) = (2usize, 3usize);
        let mask = [1.0f32, 0.0, 0.5, 0.25, 0.75, 1.0];
        let (dsrc, ddst) = (gpu.upload(&srcb), gpu.upload(&dstb));
        let (dlfs, dbw, dmask) = (gpu.upload(&lfs), gpu.upload(&bw), gpu.upload(&mask));
        unsafe {
            dk_accum_modulated_control_bf16(
                dsrc.ptr(),
                src_stride as i64,
                ddst.ptr_mut(),
                dst_stride as i64,
                tok_off as i64,
                dlfs.ptr().cast(),
                dbw.ptr().cast(),
                1,
                9.0,
                dmask.ptr().cast(),
                lanes as i32,
                src_b as i32,
                f as i32,
                h as i32,
                w as i32,
                c as i32,
                1,
                h_m as i32,
                w_m as i32,
                1,
                s,
            )
        };
        let got = gpu.download_bf16(&ddst);
        let mut want: Vec<f64> = dstv.iter().map(|&v| v as f64).collect();
        for l in 0..lanes {
            for t in 0..tokens {
                let (fi, sp) = (t / (h * w), t % (h * w));
                let sc = lfs[l * f + fi] as f64
                    * bw[1] as f64
                    * bilinear(&mask, h_m, w_m, h, w, sp / w, sp % w);
                for ch in 0..c {
                    let d = l * dst_stride + (tok_off + t) * c + ch;
                    want[d] += sc * srcv[(l % src_b) * src_stride + t * c + ch] as f64;
                }
            }
        }
        for (i, (&g, &v)) in got.iter().zip(&want).enumerate() {
            close(g as f64, v, BF, 1e-2, &format!("accum control [{i}]"));
        }

        // Without accumulation, scales, block weights or mask: dst = scalar weight * src,
        // and elements outside the written tokens keep their contents.
        gpu.write(&ddst, &dstb);
        unsafe {
            dk_accum_modulated_control_bf16(
                dsrc.ptr(),
                0,
                ddst.ptr_mut(),
                dst_stride as i64,
                0,
                null(),
                null(),
                0,
                0.5,
                null(),
                lanes as i32,
                1,
                f as i32,
                h as i32,
                w as i32,
                c as i32,
                0,
                0,
                0,
                0,
                s,
            )
        };
        let got = gpu.download_bf16(&ddst);
        for l in 0..lanes {
            for i in 0..dst_stride {
                let d = l * dst_stride + i;
                let v = if i < tokens * c {
                    bf16_val(bf16_bits(0.5 * srcv[i]))
                } else {
                    dstv[d]
                };
                assert_eq!(got[d], v, "control store [{d}]");
            }
        }

        // AdaIN over 17 x 19 tokens (more than one pass of the group), lane 1 disabled by a
        // zero lane scale, with and without a resampled mask.
        let (lanes, ref_b, h, w, s_ref, c) = (3usize, 2usize, 17usize, 19usize, 300usize, 3usize);
        let (h_m, w_m) = (5usize, 4usize);
        let s_x = h * w;
        let x0: Vec<f32> = signed(lanes * s_x * c, 3, 1.5)
            .iter()
            .map(|v| v + 0.5)
            .collect();
        let r0: Vec<f32> = signed(ref_b * s_ref * c, 4, 3.0)
            .iter()
            .map(|v| v - 1.0)
            .collect();
        let (xb, xv) = bf(&x0);
        let (rb, rv) = bf(&r0);
        let amask: Vec<f32> = signed(h_m * w_m, 5, 0.5).iter().map(|v| v + 0.5).collect();
        let lane_sc = [0.8f32, 0.0, 1.0];
        let (dx, dr) = (gpu.upload(&xb), gpu.upload(&rb));
        let (dls, dam) = (gpu.upload(&lane_sc), gpu.upload(&amask));
        for with_mask in [true, false] {
            gpu.write(&dx, &xb);
            unsafe {
                dk_adain_spatial_blend_bf16(
                    dx.ptr_mut(),
                    (s_x * c) as i64,
                    dr.ptr(),
                    (s_ref * c) as i64,
                    dls.ptr().cast(),
                    null(),
                    0,
                    0.9,
                    if with_mask { dam.ptr().cast() } else { null() },
                    lanes as i32,
                    ref_b as i32,
                    h as i32,
                    w as i32,
                    s_ref as i32,
                    c as i32,
                    h_m as i32,
                    w_m as i32,
                    1e-5,
                    s,
                )
            };
            let got = gpu.download_bf16(&dx);
            let stats = |v: &[f32], base: usize, n: usize, ch: usize| {
                let it = (0..n).map(|i| v[base + i * c + ch] as f64);
                let mu = it.clone().sum::<f64>() / n as f64;
                let var = (it.map(|x| x * x).sum::<f64>() / n as f64 - mu * mu).max(0.0);
                (mu, (var + 1e-5).sqrt())
            };
            for l in 0..lanes {
                for ch in 0..c {
                    let (mx, sx) = stats(&xv, l * s_x * c, s_x, ch);
                    let (mr, sr) = stats(&rv, (l % ref_b) * s_ref * c, s_ref, ch);
                    for sp in 0..s_x {
                        let i = l * s_x * c + sp * c + ch;
                        let mut a = lane_sc[l] as f64 * 0.9;
                        if with_mask {
                            a *= bilinear(&amask, h_m, w_m, h, w, sp / w, sp % w);
                        }
                        let x = xv[i] as f64;
                        let want = x + a * ((x - mx) / sx * sr + mr - x);
                        if l == 1 {
                            assert_eq!(got[i], xv[i], "adain disabled lane [{i}]");
                        }
                        close(
                            got[i] as f64,
                            want,
                            BF,
                            2e-3,
                            &format!("adain mask={with_mask} [{i}]"),
                        );
                    }
                }
            }
        }

        // Bypass-LoRA lane scales with a per-lane mask and without a mask.
        let (lanes, s_tok, rank, n_ad) = (2usize, 7usize, 5usize, 3usize);
        let ids = [0i32, 2, 1, 2, 0];
        let hook = [1.0f32, 0.5, -2.0, 0.0, 1.5, 0.25];
        let lmask = signed(lanes * s_tok, 6, 1.0);
        let (mb, mv) = bf(&signed(lanes * s_tok * rank, 7, 3.0));
        let (dm, dids, dh, dlm) = (
            gpu.upload(&mb),
            gpu.upload(&ids),
            gpu.upload(&hook),
            gpu.upload(&lmask),
        );
        for (with_mask, lane_dim) in [(true, 1), (true, 0), (false, 0)] {
            gpu.write(&dm, &mb);
            unsafe {
                dk_scale_bypass_lora_lanes_bf16(
                    dm.ptr_mut(),
                    dh.ptr().cast(),
                    dids.ptr().cast(),
                    if with_mask { dlm.ptr().cast() } else { null() },
                    lanes as i32,
                    s_tok as i32,
                    rank as i32,
                    n_ad as i32,
                    lane_dim,
                    s,
                )
            };
            let got = gpu.download_bf16(&dm);
            for l in 0..lanes {
                for t in 0..s_tok {
                    for r in 0..rank {
                        let i = (l * s_tok + t) * rank + r;
                        let mut sc = hook[l * n_ad + ids[r] as usize] as f64;
                        if with_mask {
                            sc *= lmask[if lane_dim == 1 { l * s_tok + t } else { t }] as f64;
                        }
                        close(
                            got[i] as f64,
                            mv[i] as f64 * sc,
                            BF,
                            1e-6,
                            "bypass lora scale",
                        );
                    }
                }
            }
        }
    }

    /// One N-D window for the scatter-add reference.
    struct Window<'a> {
        t: &'a [i32],
        h: Option<&'a [i32]>,
        w: &'a [i32],
        tw: Option<&'a [f32]>,
        ww: Option<&'a [f32]>,
        sub_h: usize,
        t_raw: usize,
        skip: usize,
    }

    #[test]
    fn test_xpu_window_nd_gather_scatter_finalize_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let (outer, ft, mc, fh, fw) = (2usize, 5usize, 3usize, 4usize, 6usize);
        let full = outer * ft * mc * fh * fw;
        let at = |o: usize, t: usize, m: usize, y: usize, x: usize| {
            (((o * ft + t) * mc + m) * fh + y) * fw + x
        };

        // Gather with a wrapped T index list, identity H and a duplicate W index, bit for bit
        // for BF16 (code 1) and F32 (code 0).
        let (t_idx, w_idx) = ([4i32, 0, 1], [5i32, 2, 2, 0]);
        let (st, sh, sw) = (3usize, 2usize, 4usize);
        let src = signed(full, 11, 2.0);
        let (srcb, _) = bf(&src);
        let (dti, dwi) = (gpu.upload(&t_idx), gpu.upload(&w_idx));
        let (dsb, dsf) = (gpu.upload(&srcb), gpu.upload(&src));
        let sub = outer * st * mc * sh * sw;
        let (gb, gf) = (gpu.alloc::<u16>(sub), gpu.alloc::<f32>(sub));
        unsafe {
            for (code, from, to) in [(1, dsb.ptr(), gb.ptr_mut()), (0, dsf.ptr(), gf.ptr_mut())] {
                dk_window_gather_nd(
                    from,
                    dti.ptr().cast(),
                    null(),
                    dwi.ptr().cast(),
                    to,
                    outer as i32,
                    ft as i32,
                    mc as i32,
                    fh as i32,
                    fw as i32,
                    st as i32,
                    sh as i32,
                    sw as i32,
                    code,
                    s,
                );
            }
        }
        let (got_b, got_f) = (gpu.download(&gb), gpu.download(&gf));
        let mut i = 0;
        for o in 0..outer {
            for &t in &t_idx {
                for m in 0..mc {
                    for y in 0..sh {
                        for &x in &w_idx {
                            let j = at(o, t as usize, m, y, x as usize);
                            assert_eq!(got_b[i], srcb[j], "gather bf16 [{i}]");
                            assert_eq!(got_f[i].to_bits(), src[j].to_bits(), "gather f32 [{i}]");
                            i += 1;
                        }
                    }
                }
            }
        }

        // Two overlapping windows: A is BF16 with one causal anchor row in front and one
        // trailing guide row, full H and weighted T / W; B is F32 without weights, covers
        // H rows 0..3 only (so H row 3 of frames 3 and 4 stays empty) and repeats W index 5.
        let ta = [0i32, 1, 2];
        let wa = [0i32, 1, 2, 3];
        let (twa, wwa) = ([0.5f32, 1.0, 0.75], [1.0f32, 0.25, 1.0, 0.5]);
        let tb = [2i32, 3, 4];
        let hb = [0i32, 1, 2];
        let wb = [2i32, 3, 4, 5, 5];
        let wins = [
            Window {
                t: &ta,
                h: None,
                w: &wa,
                tw: Some(&twa),
                ww: Some(&wwa),
                sub_h: 4,
                t_raw: 5,
                skip: 1,
            },
            Window {
                t: &tb,
                h: Some(&hb),
                w: &wb,
                tw: None,
                ww: None,
                sub_h: 3,
                t_raw: 3,
                skip: 0,
            },
        ];
        let acc_v = gpu.upload(&vec![0.0f32; full]);
        let acc_w = gpu.upload(&vec![0.0f32; ft * fh * fw]);
        let mut want_v = vec![0.0f64; full];
        let mut want_w = vec![0.0f64; ft * fh * fw];
        for (n, win) in wins.iter().enumerate() {
            let (st, sh, sw) = (win.t.len(), win.sub_h, win.w.len());
            let raw = signed(outer * win.t_raw * mc * sh * sw, 20 + n as u32, 3.0);
            let (rawb, rawv) = bf(&raw);
            let (dt, dw) = (gpu.upload(win.t), gpu.upload(win.w));
            let dh = win.h.map(|h| gpu.upload(h));
            let dtw = win.tw.map(|v| gpu.upload(v));
            let dww = win.ww.map(|v| gpu.upload(v));
            let (draw_b, draw_f) = (gpu.upload(&rawb), gpu.upload(&raw));
            let (code, vals, dsrc) = if n == 0 {
                (1, rawv, draw_b.ptr())
            } else {
                (0, raw.clone(), draw_f.ptr())
            };
            unsafe {
                dk_window_scatter_add_nd_f32(
                    dsrc,
                    dt.ptr().cast(),
                    dh.as_ref().map_or(null(), |d| d.ptr().cast()),
                    dw.ptr().cast(),
                    dtw.as_ref().map_or(null(), |d| d.ptr().cast()),
                    null(),
                    dww.as_ref().map_or(null(), |d| d.ptr().cast()),
                    acc_v.ptr_mut().cast(),
                    acc_w.ptr_mut().cast(),
                    outer as i32,
                    ft as i32,
                    mc as i32,
                    fh as i32,
                    fw as i32,
                    st as i32,
                    win.t_raw as i32,
                    win.skip as i32,
                    sh as i32,
                    sw as i32,
                    code,
                    s,
                );
            }
            gpu.sync();
            for o in 0..outer {
                for (ti, &t) in win.t.iter().enumerate() {
                    for m in 0..mc {
                        for y in 0..sh {
                            for (xi, &x) in win.w.iter().enumerate() {
                                let wt = win.tw.map_or(1.0, |v| v[ti]) as f64;
                                let wx = win.ww.map_or(1.0, |v| v[xi]) as f64;
                                let fy = win.h.map_or(y, |h| h[y] as usize);
                                let r =
                                    (((o * win.t_raw + ti + win.skip) * mc + m) * sh + y) * sw + xi;
                                want_v[at(o, t as usize, m, fy, x as usize)] +=
                                    vals[r] as f64 * wt * wx;
                                if o == 0 && m == 0 {
                                    want_w[(t as usize * fh + fy) * fw + x as usize] += wt * wx;
                                }
                            }
                        }
                    }
                }
            }
        }
        let got_w = gpu.download(&acc_w);
        for (i, (&g, &v)) in got_w.iter().zip(&want_w).enumerate() {
            close(g as f64, v, 1e-6, 1e-6, &format!("window weight [{i}]"));
        }
        assert_eq!(got_w[(3 * fh + 3) * fw], 0.0, "uncovered position");

        // Finalize to F16 (code 2) and F32 (code 0); empty positions become 0.
        let (out16, out32) = (gpu.alloc::<u16>(full), gpu.alloc::<f32>(full));
        unsafe {
            for (code, dst) in [(2, out16.ptr_mut()), (0, out32.ptr_mut())] {
                dk_window_finalize_nd(
                    acc_v.ptr().cast(),
                    acc_w.ptr().cast(),
                    dst,
                    outer as i32,
                    ft as i32,
                    mc as i32,
                    fh as i32,
                    fw as i32,
                    code,
                    s,
                );
            }
        }
        let (g16, g32) = (gpu.download_f16(&out16), gpu.download(&out32));
        for i in 0..full {
            let pos = (i / (fh * fw * mc)) % ft * fh * fw + i % (fh * fw);
            let want = if want_w[pos] > 0.0 {
                want_v[i] / want_w[pos]
            } else {
                0.0
            };
            close(
                g32[i] as f64,
                want,
                1e-5,
                1e-6,
                &format!("finalize f32 [{i}]"),
            );
            close(
                g16[i] as f64,
                want,
                1.0 / 1024.0,
                1e-4,
                &format!("finalize f16 [{i}]"),
            );
        }
    }

    #[test]
    fn test_xpu_animatediff_layouts_and_windows_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let st = gpu.stream();
        let (b, f, s, c, pe_len) = (2usize, 5usize, 3usize, 300usize, 3usize);
        let n = b * f * s * c;
        let bfsc = |bi: usize, fr: usize, sp: usize, ch: usize| ((bi * f + fr) * s + sp) * c + ch;
        let bsfc = |bi: usize, fr: usize, sp: usize, ch: usize| ((bi * s + sp) * f + fr) * c + ch;
        let x: Vec<f32> = signed(n, 30, 2.0).iter().map(|v| v + 0.75).collect();
        let (xb, xv) = bf(&x);
        let pe = signed(pe_len * c, 31, 1.0);
        let (dx, dpe) = (gpu.upload(&xb), gpu.upload(&pe));
        let (t1, t2) = (gpu.alloc::<u16>(n), gpu.alloc::<u16>(n));

        // BFSC -> BSFC adding pe to the first pe_len frames, then back to BFSC.
        unsafe {
            dk_ad_bfsc_to_bsfc_pe_bf16(
                dx.ptr(),
                dpe.ptr().cast(),
                t1.ptr_mut(),
                b as i32,
                f as i32,
                s as i32,
                c as i32,
                pe_len as i32,
                st,
            );
            dk_ad_bsfc_to_bfsc_bf16(
                t1.ptr(),
                t2.ptr_mut(),
                b as i32,
                f as i32,
                s as i32,
                c as i32,
                st,
            );
        }
        let (g1, g2) = (gpu.download(&t1), gpu.download(&t2));
        for bi in 0..b {
            for fr in 0..f {
                for sp in 0..s {
                    for ch in 0..c {
                        let v = xv[bfsc(bi, fr, sp, ch)]
                            + if fr < pe_len { pe[fr * c + ch] } else { 0.0 };
                        assert_eq!(g1[bsfc(bi, fr, sp, ch)], bf16_bits(v), "bfsc->bsfc+pe");
                        assert_eq!(
                            g2[bfsc(bi, fr, sp, ch)],
                            g1[bsfc(bi, fr, sp, ch)],
                            "bsfc->bfsc"
                        );
                    }
                }
            }
        }

        // BSFC -> BFSC added onto x in BF16.
        gpu.write(&t2, &xb);
        unsafe {
            dk_ad_bsfc_to_bfsc_add_bf16(
                t1.ptr(),
                t2.ptr_mut(),
                b as i32,
                f as i32,
                s as i32,
                c as i32,
                st,
            )
        };
        let g = gpu.download(&t2);
        for bi in 0..b {
            for fr in 0..f {
                for sp in 0..s {
                    for ch in 0..c {
                        let i = bfsc(bi, fr, sp, ch);
                        let want = xv[i] + bf16_val(g1[bsfc(bi, fr, sp, ch)]);
                        assert_eq!(g[i], bf16_bits(want), "bsfc->bfsc add [{i}]");
                    }
                }
            }
        }

        // LayerNorm over C (300, more than one pass of the group) fused with BFSC -> BSFC,
        // first with bias and pe, then with neither.
        let (lwb, lwv) = bf(&signed(c, 32, 1.0));
        let (lbb, lbv) = bf(&signed(c, 33, 0.5));
        let (dlw, dlb) = (gpu.upload(&lwb), gpu.upload(&lbb));
        for with_extras in [true, false] {
            unsafe {
                dk_ad_ln_bfsc_to_bsfc_pe_bf16(
                    dx.ptr(),
                    dlw.ptr(),
                    if with_extras { dlb.ptr() } else { null() },
                    if with_extras {
                        dpe.ptr().cast()
                    } else {
                        null()
                    },
                    t1.ptr_mut(),
                    b as i32,
                    f as i32,
                    s as i32,
                    c as i32,
                    pe_len as i32,
                    1e-5,
                    st,
                )
            };
            let g = gpu.download_bf16(&t1);
            for bi in 0..b {
                for fr in 0..f {
                    for sp in 0..s {
                        let row: Vec<f64> =
                            (0..c).map(|ch| xv[bfsc(bi, fr, sp, ch)] as f64).collect();
                        let mean = row.iter().sum::<f64>() / c as f64;
                        let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / c as f64;
                        for ch in 0..c {
                            let mut want = (row[ch] - mean) / (var + 1e-5).sqrt() * lwv[ch] as f64;
                            if with_extras {
                                want += lbv[ch] as f64;
                                if fr < pe_len {
                                    want += pe[fr * c + ch] as f64;
                                }
                            }
                            close(
                                g[bsfc(bi, fr, sp, ch)] as f64,
                                want,
                                BF,
                                1e-2,
                                "ad layer norm",
                            );
                        }
                    }
                }
            }
        }

        // Context windows over frames: gather a wrapped window bit for bit, then scatter two
        // overlapping weighted windows of different lengths and finalize.
        let s_c = s * c;
        let idx_a = [3i32, 4, 0];
        let dia = gpu.upload(&idx_a);
        let sub = gpu.alloc::<u16>(b * idx_a.len() * s_c);
        unsafe {
            dk_ad_gather_window_bf16(
                dx.ptr(),
                dia.ptr().cast(),
                sub.ptr_mut(),
                b as i32,
                f as i32,
                3,
                s_c as i64,
                st,
            )
        };
        let g = gpu.download(&sub);
        for bi in 0..b {
            for (k, &fr) in idx_a.iter().enumerate() {
                for j in 0..s_c {
                    assert_eq!(
                        g[(bi * 3 + k) * s_c + j],
                        xb[(bi * f + fr as usize) * s_c + j],
                        "ad gather"
                    );
                }
            }
        }
        let acc_v = gpu.upload(&vec![0.0f32; n]);
        let acc_w = gpu.upload(&vec![0.0f32; f]);
        let mut want_v = vec![0.0f64; n];
        let mut want_w = vec![0.0f64; f];
        let wins: [(&[i32], &[f32]); 2] = [
            (&[0, 1, 2], &[0.5, 1.0, 0.5]),
            (&[2, 3, 4, 0], &[0.25, 1.0, 1.0, 0.75]),
        ];
        for (k, (idx, wts)) in wins.iter().enumerate() {
            let sf = idx.len();
            let (wb, wv) = bf(&signed(b * sf * s_c, 40 + k as u32, 2.0));
            let (dw, di, dwt) = (gpu.upload(&wb), gpu.upload(idx), gpu.upload(wts));
            unsafe {
                dk_ad_scatter_add_window_f32(
                    dw.ptr(),
                    di.ptr().cast(),
                    dwt.ptr().cast(),
                    acc_v.ptr_mut().cast(),
                    acc_w.ptr_mut().cast(),
                    b as i32,
                    f as i32,
                    sf as i32,
                    s_c as i64,
                    st,
                )
            };
            gpu.sync();
            for bi in 0..b {
                for (q, &fr) in idx.iter().enumerate() {
                    for j in 0..s_c {
                        want_v[(bi * f + fr as usize) * s_c + j] +=
                            wv[(bi * sf + q) * s_c + j] as f64 * wts[q] as f64;
                    }
                }
            }
            for (q, &fr) in idx.iter().enumerate() {
                want_w[fr as usize] += wts[q] as f64;
            }
        }
        let got_w = gpu.download(&acc_w);
        for fr in 0..f {
            close(got_w[fr] as f64, want_w[fr], 1e-6, 1e-7, "ad window weight");
        }
        unsafe {
            dk_ad_finalize_window_bf16(
                acc_v.ptr().cast(),
                acc_w.ptr().cast(),
                t1.ptr_mut(),
                b as i32,
                f as i32,
                s_c as i64,
                st,
            )
        };
        let g = gpu.download_bf16(&t1);
        for i in 0..n {
            let want = want_v[i] / want_w[(i / s_c) % f];
            close(g[i] as f64, want, BF, 1e-5, &format!("ad finalize [{i}]"));
        }
    }

    #[test]
    fn test_xpu_audio_conv_snake_upsample_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let st = gpu.stream();

        // Grouped, strided, dilated conv1d with zero padding and bias, then replicate padding
        // without bias.
        let (b, cin, lin, cout, k, stride, pad, dil, groups) = (2usize, 4, 37, 6, 5, 2, 3, 2, 2);
        let lout = 19usize;
        let (cig, cog) = (cin / groups, cout / groups);
        let x = signed(b * cin * lin, 50, 1.0);
        let wt = signed(cout * cig * k, 51, 0.5);
        let bias = signed(cout, 52, 0.25);
        let (dx, dw, db) = (gpu.upload(&x), gpu.upload(&wt), gpu.upload(&bias));
        let out = gpu.alloc::<f32>(b * cout * lout);
        for pad_mode in [0, 1] {
            unsafe {
                dk_conv1d_f32(
                    dx.ptr().cast(),
                    dw.ptr().cast(),
                    if pad_mode == 0 {
                        db.ptr().cast()
                    } else {
                        null()
                    },
                    out.ptr_mut().cast(),
                    b as i32,
                    cin as i32,
                    lin as i32,
                    cout as i32,
                    lout as i32,
                    k as i32,
                    stride as i32,
                    pad as i32,
                    dil as i32,
                    groups as i32,
                    pad_mode,
                    st,
                )
            };
            let got = gpu.download(&out);
            for bi in 0..b {
                for co in 0..cout {
                    for lo in 0..lout {
                        let mut want = if pad_mode == 0 { bias[co] as f64 } else { 0.0 };
                        for ci in 0..cig {
                            let row = &x[(bi * cin + co / cog * cig + ci) * lin..][..lin];
                            for kk in 0..k {
                                let p = (lo * stride + kk * dil) as i64 - pad as i64;
                                let xv = if (0..lin as i64).contains(&p) {
                                    row[p as usize]
                                } else if pad_mode == 1 {
                                    row[p.clamp(0, lin as i64 - 1) as usize]
                                } else {
                                    0.0
                                };
                                want += xv as f64 * wt[(co * cig + ci) * k + kk] as f64;
                            }
                        }
                        close(
                            got[(bi * cout + co) * lout + lo] as f64,
                            want,
                            1e-5,
                            1e-5,
                            "conv1d",
                        );
                    }
                }
            }
        }

        // Grouped transposed conv1d: scatter every input tap, crop `pad` from the front, scale.
        let (lin, k, stride, pad) = (11usize, 7usize, 3usize, 2usize);
        let lout = (lin - 1) * stride - 2 * pad + k;
        let x = signed(b * cin * lin, 53, 1.0);
        let wt = signed(cin * cog * k, 54, 0.5);
        let (dx, dw) = (gpu.upload(&x), gpu.upload(&wt));
        let out = gpu.alloc::<f32>(b * cout * lout);
        unsafe {
            dk_conv_transpose1d_f32(
                dx.ptr().cast(),
                dw.ptr().cast(),
                db.ptr().cast(),
                out.ptr_mut().cast(),
                b as i32,
                cin as i32,
                lin as i32,
                cout as i32,
                lout as i32,
                k as i32,
                stride as i32,
                pad as i32,
                groups as i32,
                1.5,
                st,
            )
        };
        let got = gpu.download(&out);
        let mut want = vec![0.0f64; b * cout * lout];
        for bi in 0..b {
            for co in 0..cout {
                for lo in 0..lout {
                    want[(bi * cout + co) * lout + lo] = bias[co] as f64;
                }
            }
            for ci in 0..cin {
                let g = ci / cig;
                for li in 0..lin {
                    for col in 0..cog {
                        for kk in 0..k {
                            let t = (li * stride + kk) as i64 - pad as i64;
                            if (0..lout as i64).contains(&t) {
                                let co = g * cog + col;
                                want[(bi * cout + co) * lout + t as usize] +=
                                    x[(bi * cin + ci) * lin + li] as f64
                                        * wt[(ci * cog + col) * k + kk] as f64;
                            }
                        }
                    }
                }
            }
        }
        for (i, (&g, &v)) in got.iter().zip(&want).enumerate() {
            close(
                g as f64,
                v * 1.5,
                1e-5,
                1e-5,
                &format!("conv_transpose1d [{i}]"),
            );
        }

        // Snake with direct and log-domain alpha / beta.
        let (c, l) = (3usize, 50usize);
        let x = signed(b * c * l, 55, 3.0);
        let alpha = [0.5f32, 1.25, 2.0];
        let beta = [0.75f32, -0.5, 1.5];
        let (dx, da, dbt) = (gpu.upload(&x), gpu.upload(&alpha), gpu.upload(&beta));
        let out = gpu.alloc::<f32>(x.len());
        for is_log in [0, 1] {
            unsafe {
                dk_snake_f32(
                    dx.ptr().cast(),
                    da.ptr().cast(),
                    dbt.ptr().cast(),
                    out.ptr_mut().cast(),
                    b as i32,
                    c as i32,
                    l as i32,
                    is_log,
                    st,
                )
            };
            let got = gpu.download(&out);
            for (i, &xv) in x.iter().enumerate() {
                let ch = (i / l) % c;
                let (a, bb) = if is_log == 1 {
                    ((alpha[ch] as f64).exp(), (beta[ch] as f64).exp())
                } else {
                    (alpha[ch] as f64, beta[ch] as f64)
                };
                let sn = (a * xv as f64).sin();
                close(
                    got[i] as f64,
                    xv as f64 + sn * sn / (bb + 1e-9),
                    1e-5,
                    1e-5,
                    "snake",
                );
            }
        }

        // 2x upsample: replicate pad 5 per side, stride-2 transposed conv with 12 taps, times 2,
        // keeping samples [15, 15 + 2 * Lin) of the full output.
        let lin = 23usize;
        let x = signed(b * c * lin, 56, 1.0);
        let filt = signed(12, 57, 0.5);
        let (dx, dfl) = (gpu.upload(&x), gpu.upload(&filt));
        let out = gpu.alloc::<f32>(b * c * 2 * lin);
        unsafe {
            dk_upsample1d_kaiser2x12_f32(
                dx.ptr().cast(),
                dfl.ptr().cast(),
                out.ptr_mut().cast(),
                b as i32,
                c as i32,
                lin as i32,
                st,
            )
        };
        let got = gpu.download(&out);
        for bc in 0..b * c {
            let row = &x[bc * lin..][..lin];
            let mut full = vec![0.0f64; (lin + 10 - 1) * 2 + 12];
            for j in 0..lin + 10 {
                let xv = row[(j as i64 - 5).clamp(0, lin as i64 - 1) as usize] as f64;
                for (kk, &fv) in filt.iter().enumerate() {
                    full[2 * j + kk] += xv * fv as f64;
                }
            }
            for i in 0..2 * lin {
                close(
                    got[bc * 2 * lin + i] as f64,
                    2.0 * full[i + 15],
                    1e-5,
                    1e-6,
                    "upsample1d",
                );
            }
        }
    }

    #[test]
    fn test_xpu_audio_video_packing_and_pdd_combine_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let st = gpu.stream();

        // LTX audio [8, T, 16] -> [T, 128] BF16 from F32 (code 0) and F16 (code 1), and back to
        // F32 (code 0) and BF16 (code 2).
        let t = 13usize;
        let a = signed(8 * t * 16, 60, 2.0);
        let ah: Vec<u16> = a
            .iter()
            .map(|&v| crate::xpu::testutil::f16_bits(v))
            .collect();
        let (da, dah) = (gpu.upload(&a), gpu.upload(&ah));
        let (p32, p16) = (gpu.alloc::<u16>(t * 128), gpu.alloc::<u16>(t * 128));
        let (u32o, ubf) = (gpu.alloc::<f32>(a.len()), gpu.alloc::<u16>(a.len()));
        unsafe {
            dk_ltx_audio_patchify_to_bf16(da.ptr(), p32.ptr_mut(), t as i64, 0, st);
            dk_ltx_audio_patchify_to_bf16(dah.ptr(), p16.ptr_mut(), t as i64, 1, st);
            dk_ltx_audio_unpatchify_from_bf16(p32.ptr(), u32o.ptr_mut(), t as i64, 0, st);
            dk_ltx_audio_unpatchify_from_bf16(p32.ptr(), ubf.ptr_mut(), t as i64, 2, st);
        }
        let (g32, g16, gu, gub) = (
            gpu.download(&p32),
            gpu.download(&p16),
            gpu.download(&u32o),
            gpu.download(&ubf),
        );
        for ti in 0..t {
            for ch in 0..8 {
                for fq in 0..16 {
                    let (si, di) = ((ch * t + ti) * 16 + fq, ti * 128 + ch * 16 + fq);
                    assert_eq!(g32[di], bf16_bits(a[si]), "ltx patchify f32");
                    assert_eq!(g16[di], bf16_bits(f16_val(ah[si])), "ltx patchify f16");
                    assert_eq!(gu[si], bf16_val(g32[di]), "ltx unpatchify f32");
                    assert_eq!(gub[si], g32[di], "ltx unpatchify bf16");
                }
            }
        }

        // H3 video [24, T, H, W] BF16 (code 2) with odd H and W -> zero-padded 2x2 patches
        // [T * Hp * Wp, 96] F32, and the negated inverse into F16 (code 1).
        let (vt, h, w) = (2usize, 5usize, 7usize);
        let (hp, wp) = (h.div_ceil(2), w.div_ceil(2));
        let (vb, vv) = bf(&signed(24 * vt * h * w, 61, 2.0));
        let dv = gpu.upload(&vb);
        let patches = gpu.alloc::<f32>(vt * hp * wp * 96);
        let back = gpu.alloc::<u16>(vb.len());
        unsafe {
            dk_h3_patchify_video_to_f32(
                dv.ptr(),
                patches.ptr_mut().cast(),
                vt as i32,
                h as i32,
                w as i32,
                2,
                st,
            );
            dk_h3_unpatchify_neg_video_from_f32(
                patches.ptr().cast(),
                back.ptr_mut(),
                vt as i32,
                h as i32,
                w as i32,
                1,
                st,
            );
        }
        let (gp, gb) = (gpu.download(&patches), gpu.download_f16(&back));
        for ti in 0..vt {
            for y in 0..2 * hp {
                for x in 0..2 * wp {
                    for ch in 0..24 {
                        let col = (ch * 2 + y % 2) * 2 + x % 2;
                        let got = gp[((ti * hp + y / 2) * wp + x / 2) * 96 + col];
                        if y < h && x < w {
                            let si = ((ch * vt + ti) * h + y) * w + x;
                            assert_eq!(got, vv[si], "h3 patchify");
                            close(
                                gb[si] as f64,
                                -vv[si] as f64,
                                1.0 / 2048.0,
                                6e-8,
                                "h3 unpatchify neg",
                            );
                        } else {
                            assert_eq!(got, 0.0, "h3 patch padding");
                        }
                    }
                }
            }
        }

        // H3 audio [32, 2, T] F32 (code 0) -> [2 * T, 32] F32, and the negated inverse in BF16.
        let t = 9usize;
        let au = signed(32 * 2 * t, 62, 2.0);
        let dau = gpu.upload(&au);
        let packed = gpu.alloc::<f32>(au.len());
        let unpacked = gpu.alloc::<u16>(au.len());
        unsafe {
            dk_h3_pack_audio_to_f32(dau.ptr(), packed.ptr_mut().cast(), t as i32, 0, st);
            dk_h3_unpack_neg_audio_from_f32(
                packed.ptr().cast(),
                unpacked.ptr_mut(),
                t as i32,
                2,
                st,
            );
        }
        let (gp, gu) = (gpu.download(&packed), gpu.download(&unpacked));
        for ch in 0..32 {
            for side in 0..2 {
                for ti in 0..t {
                    let si = (ch * 2 + side) * t + ti;
                    assert_eq!(gp[(side * t + ti) * 32 + ch], au[si], "h3 pack audio");
                    assert_eq!(gu[si], bf16_bits(-au[si]), "h3 unpack neg audio");
                }
            }
        }

        // PDD head combine with explicit weights (3 steps, then 10 steps of which 8 count) and
        // with null weights (step 0 only).
        let (rows, pd) = (5usize, 37usize);
        let wts = [0.5f32, -1.25, 2.0, 0.75, 1.0, -0.5, 0.25, 3.0];
        let out = gpu.alloc::<f32>(rows * pd);
        for (steps, weights) in [(3usize, Some(&wts)), (10, Some(&wts)), (3, None)] {
            let raw = signed(rows * steps * pd, 63 + steps as u32, 1.0);
            let draw = gpu.upload(&raw);
            unsafe {
                dk_pdd_head_combine_f32(
                    draw.ptr().cast(),
                    out.ptr_mut().cast(),
                    rows as i64,
                    steps as i32,
                    pd as i32,
                    weights.map_or(null(), |w| w.as_ptr()),
                    st,
                )
            };
            let got = gpu.download(&out);
            for r in 0..rows {
                for d in 0..pd {
                    let want: f64 = match weights {
                        Some(w) => (0..steps.min(8))
                            .map(|k| w[k] as f64 * raw[(r * steps + k) * pd + d] as f64)
                            .sum(),
                        None => raw[r * steps * pd + d] as f64,
                    };
                    close(got[r * pd + d] as f64, want, 1e-5, 1e-6, "pdd combine");
                }
            }
        }
    }
}
