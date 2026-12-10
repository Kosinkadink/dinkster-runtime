//! Convolutions, im2col, NCHW / NHWC layout conversions, patchify and resampling for the
//! SD1.5 / SDXL UNet and VAE, the Wan causal 3D VAE and the video patchify paths.

use super::runtime::{self, Arg};
use super::{groups_for, program, run, run_1d, BF16, F16, F32};
use std::ffi::c_void;

program!(CONV_LAYOUT, "conv_layout.cl");

/// The 2D-block-read XMX convolution, with 256 registers per thread for its 64 x 32 tiles.
static CONV_XMX: runtime::Program = runtime::Program {
    name: "conv_xmx.cl",
    source: concat!(include_str!("common.cl"), "\n", include_str!("conv_xmx.cl")),
    options: "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread",
};

/// The layout entry points take `in_dtype_code` / `out_dtype_code` as 1 = BF16, 2 = F16,
/// anything else = F32; maps that to the element codes of `common.cl`.
fn layout_code(code: i32) -> i32 {
    match code {
        1 => BF16,
        2 => F16,
        _ => F32,
    }
}

pub unsafe fn dk_apply_head_sigmoid_gate_bf16(
    out: *mut c_void,
    gate_logits: *const c_void,
    rows: i64,
    heads: i32,
    head_dim: i32,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &CONV_LAYOUT,
        "apply_head_sigmoid_gate",
        rows * heads as i64 * head_dim as i64,
        &[
            Arg::ptr_mut(out),
            Arg::Ptr(gate_logits),
            Arg::I64(rows),
            Arg::I32(heads),
            Arg::I32(head_dim),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_conv3d_f16(
    x: *const c_void,
    weight: *const c_void,
    bias: *const c_void,
    out: *mut c_void,
    b: i32,
    cin: i32,
    tin: i32,
    hin: i32,
    win: i32,
    cout: i32,
    tout: i32,
    hout: i32,
    wout: i32,
    kt: i32,
    kh: i32,
    kw: i32,
    st: i32,
    sh: i32,
    sw: i32,
    front_pad_t: i32,
    pad_h_top: i32,
    pad_w_left: i32,
    reflect_spatial: i32,
    stream: *mut c_void,
) {
    let total = b as i64 * cout as i64 * tout as i64 * hout as i64 * wout as i64;
    if b <= 0 || cout <= 0 || tout <= 0 || hout <= 0 || wout <= 0 {
        return;
    }
    run_1d(
        stream,
        &CONV_LAYOUT,
        "conv3d_direct",
        total,
        &[
            Arg::Ptr(x),
            Arg::Ptr(weight),
            Arg::Ptr(bias),
            Arg::ptr_mut(out),
            Arg::I32(b),
            Arg::I32(cin),
            Arg::I32(tin),
            Arg::I32(hin),
            Arg::I32(win),
            Arg::I32(cout),
            Arg::I32(tout),
            Arg::I32(hout),
            Arg::I32(wout),
            Arg::I32(kt),
            Arg::I32(kh),
            Arg::I32(kw),
            Arg::I32(st),
            Arg::I32(sh),
            Arg::I32(sw),
            Arg::I32(front_pad_t),
            Arg::I32(pad_h_top),
            Arg::I32(pad_w_left),
            Arg::I32(reflect_spatial),
            Arg::I32(F16),
        ],
    );
}

pub unsafe fn dk_nchw_to_nhwc_bf16(
    src: *const c_void,
    dst_bf16: *mut c_void,
    n: i32,
    c: i32,
    hw: i32,
    in_dtype_code: i32,
    stream: *mut c_void,
) {
    if n <= 0 || c <= 0 || hw <= 0 {
        return;
    }
    run_1d(
        stream,
        &CONV_LAYOUT,
        "nchw_to_nhwc",
        n as i64 * c as i64 * hw as i64,
        &[
            Arg::Ptr(src),
            Arg::ptr_mut(dst_bf16),
            Arg::I32(n),
            Arg::I32(c),
            Arg::I32(hw),
            Arg::I32(layout_code(in_dtype_code)),
        ],
    );
}

pub unsafe fn dk_nhwc_bf16_to_nchw(
    src_bf16: *const c_void,
    dst: *mut c_void,
    n: i32,
    c: i32,
    hw: i32,
    out_dtype_code: i32,
    stream: *mut c_void,
) {
    if n <= 0 || c <= 0 || hw <= 0 {
        return;
    }
    run_1d(
        stream,
        &CONV_LAYOUT,
        "nhwc_to_nchw",
        n as i64 * c as i64 * hw as i64,
        &[
            Arg::Ptr(src_bf16),
            Arg::ptr_mut(dst),
            Arg::I32(n),
            Arg::I32(c),
            Arg::I32(hw),
            Arg::I32(layout_code(out_dtype_code)),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_wan_causal_im2col_3d_slice_bf16(
    x_bf16: *const c_void,
    t_x: i32,
    cache_bf16: *const c_void,
    t_cache: i32,
    col_bf16: *mut c_void,
    row_offset: i64,
    row_count: i64,
    t_pad_zeros: i32,
    h_in: i32,
    w_in: i32,
    c_in: i32,
    t_out: i32,
    h_out: i32,
    w_out: i32,
    kt: i32,
    kh: i32,
    kw: i32,
    st: i32,
    sh: i32,
    sw: i32,
    pad_h_top: i32,
    pad_w_left: i32,
    stream: *mut c_void,
) {
    if row_count <= 0
        || c_in <= 0
        || kt <= 0
        || kh <= 0
        || kw <= 0
        || t_out <= 0
        || h_out <= 0
        || w_out <= 0
    {
        return;
    }
    let k_col = kt as i64 * kh as i64 * kw as i64 * c_in as i64;
    run_1d(
        stream,
        &CONV_LAYOUT,
        "causal_im2col_3d",
        row_count * k_col,
        &[
            Arg::Ptr(x_bf16),
            Arg::I32(t_x),
            Arg::Ptr(cache_bf16),
            Arg::I32(t_cache),
            Arg::ptr_mut(col_bf16),
            Arg::I64(row_offset),
            Arg::I64(row_count),
            Arg::I32(t_pad_zeros),
            Arg::I32(h_in),
            Arg::I32(w_in),
            Arg::I32(c_in),
            Arg::I32(t_out),
            Arg::I32(h_out),
            Arg::I32(w_out),
            Arg::I32(kt),
            Arg::I32(kh),
            Arg::I32(kw),
            Arg::I32(st),
            Arg::I32(sh),
            Arg::I32(sw),
            Arg::I32(pad_h_top),
            Arg::I32(pad_w_left),
        ],
    );
}

/// The 2D NHWC im2col is the causal 3D one with a single frame and no temporal kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_im2col_2d_slice_nhwc_bf16(
    x_bf16: *const c_void,
    col_bf16: *mut c_void,
    row_offset: i64,
    row_count: i64,
    h_in: i32,
    w_in: i32,
    c_in: i32,
    h_out: i32,
    w_out: i32,
    kh: i32,
    kw: i32,
    stride_h: i32,
    stride_w: i32,
    pad_top: i32,
    pad_left: i32,
    stream: *mut c_void,
) {
    dk_wan_causal_im2col_3d_slice_bf16(
        x_bf16,
        1,
        std::ptr::null(),
        0,
        col_bf16,
        row_offset,
        row_count,
        0,
        h_in,
        w_in,
        c_in,
        1,
        h_out,
        w_out,
        1,
        kh,
        kw,
        1,
        stride_h,
        stride_w,
        pad_top,
        pad_left,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_im2col_2d_nhwc_bf16(
    x_bf16: *const c_void,
    col_bf16: *mut c_void,
    n: i32,
    h_in: i32,
    w_in: i32,
    c_in: i32,
    h_out: i32,
    w_out: i32,
    kh: i32,
    kw: i32,
    stride_h: i32,
    stride_w: i32,
    pad_top: i32,
    pad_left: i32,
    stream: *mut c_void,
) {
    dk_im2col_2d_slice_nhwc_bf16(
        x_bf16,
        col_bf16,
        0,
        n as i64 * h_out as i64 * w_out as i64,
        h_in,
        w_in,
        c_in,
        h_out,
        w_out,
        kh,
        kw,
        stride_h,
        stride_w,
        pad_top,
        pad_left,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_add_emb_nhwc_bf16(
    h_bf16: *mut c_void,
    emb_bf16: *const c_void,
    n: i32,
    n_emb: i32,
    hw: i32,
    c: i32,
    is_scale_shift: i32,
    stream: *mut c_void,
) {
    if n <= 0 || hw <= 0 || c <= 0 {
        return;
    }
    run_1d(
        stream,
        &CONV_LAYOUT,
        "add_emb_nhwc",
        n as i64 * hw as i64 * c as i64,
        &[
            Arg::ptr_mut(h_bf16),
            Arg::Ptr(emb_bf16),
            Arg::I32(n),
            Arg::I32(n_emb),
            Arg::I32(hw),
            Arg::I32(c),
            Arg::I32(is_scale_shift),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn resample_nhwc(
    kernel: &'static str,
    src: *const c_void,
    dst: *mut c_void,
    n: i32,
    h_in: i32,
    w_in: i32,
    c: i32,
    total: i64,
    stream: *mut c_void,
) {
    if n <= 0 || c <= 0 || total <= 0 {
        return;
    }
    run_1d(
        stream,
        &CONV_LAYOUT,
        kernel,
        total,
        &[
            Arg::Ptr(src),
            Arg::ptr_mut(dst),
            Arg::I32(n),
            Arg::I32(h_in),
            Arg::I32(w_in),
            Arg::I32(c),
        ],
    );
}

pub unsafe fn dk_upsample2x_nearest_nhwc_bf16(
    src_bf16: *const c_void,
    dst_bf16: *mut c_void,
    n: i32,
    h_in: i32,
    w_in: i32,
    c: i32,
    stream: *mut c_void,
) {
    let total = n as i64 * (h_in as i64 * 2) * (w_in as i64 * 2) * c as i64;
    resample_nhwc(
        "upsample2x_nearest_nhwc",
        src_bf16,
        dst_bf16,
        n,
        h_in,
        w_in,
        c,
        total,
        stream,
    );
}

pub unsafe fn dk_avgpool2x_nhwc_bf16(
    src_bf16: *const c_void,
    dst_bf16: *mut c_void,
    n: i32,
    h_in: i32,
    w_in: i32,
    c: i32,
    stream: *mut c_void,
) {
    let total = n as i64 * (h_in >> 1) as i64 * (w_in >> 1) as i64 * c as i64;
    resample_nhwc(
        "avgpool2x_nhwc",
        src_bf16,
        dst_bf16,
        n,
        h_in,
        w_in,
        c,
        total,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn patchify_3d(
    src: *const c_void,
    dst_bf16: *mut c_void,
    b_count: i32,
    c_in: i32,
    f_in: i32,
    h_in: i32,
    w_in: i32,
    pt: i32,
    ph: i32,
    pw: i32,
    c_innermost: i32,
    in_dtype_code: i32,
    stream: *mut c_void,
) {
    if b_count <= 0
        || c_in <= 0
        || f_in <= 0
        || h_in <= 0
        || w_in <= 0
        || pt <= 0
        || ph <= 0
        || pw <= 0
    {
        return;
    }
    let f_p = (f_in + pt - 1) / pt;
    let h_p = (h_in + ph - 1) / ph;
    let w_p = (w_in + pw - 1) / pw;
    let total = b_count as i64
        * f_p as i64
        * h_p as i64
        * w_p as i64
        * c_in as i64
        * pt as i64
        * ph as i64
        * pw as i64;
    run_1d(
        stream,
        &CONV_LAYOUT,
        "patchify_3d",
        total,
        &[
            Arg::Ptr(src),
            Arg::ptr_mut(dst_bf16),
            Arg::I32(b_count),
            Arg::I32(c_in),
            Arg::I32(f_in),
            Arg::I32(h_in),
            Arg::I32(w_in),
            Arg::I32(f_p),
            Arg::I32(h_p),
            Arg::I32(w_p),
            Arg::I32(pt),
            Arg::I32(ph),
            Arg::I32(pw),
            Arg::I32(c_innermost),
            Arg::I32(layout_code(in_dtype_code)),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_patchify_3d_to_bf16(
    src: *const c_void,
    dst_bf16: *mut c_void,
    b_count: i32,
    c_in: i32,
    f_in: i32,
    h_in: i32,
    w_in: i32,
    pt: i32,
    ph: i32,
    pw: i32,
    in_dtype_code: i32,
    stream: *mut c_void,
) {
    patchify_3d(
        src,
        dst_bf16,
        b_count,
        c_in,
        f_in,
        h_in,
        w_in,
        pt,
        ph,
        pw,
        0,
        in_dtype_code,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_patchify_3d_ex_to_bf16(
    src: *const c_void,
    dst_bf16: *mut c_void,
    b_count: i32,
    c_in: i32,
    f_in: i32,
    h_in: i32,
    w_in: i32,
    pt: i32,
    ph: i32,
    pw: i32,
    c_innermost: i32,
    in_dtype_code: i32,
    stream: *mut c_void,
) {
    patchify_3d(
        src,
        dst_bf16,
        b_count,
        c_in,
        f_in,
        h_in,
        w_in,
        pt,
        ph,
        pw,
        c_innermost,
        in_dtype_code,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_unpatchify_3d_from_bf16(
    src_bf16: *const c_void,
    src_b_stride: i64,
    dst: *mut c_void,
    b_count: i32,
    c_out: i32,
    f_out: i32,
    h_out: i32,
    w_out: i32,
    pt: i32,
    ph: i32,
    pw: i32,
    c_innermost: i32,
    out_dtype_code: i32,
    stream: *mut c_void,
) {
    if b_count <= 0
        || c_out <= 0
        || f_out <= 0
        || h_out <= 0
        || w_out <= 0
        || pt <= 0
        || ph <= 0
        || pw <= 0
    {
        return;
    }
    let h_p = (h_out + ph - 1) / ph;
    let w_p = (w_out + pw - 1) / pw;
    let total = b_count as i64 * c_out as i64 * f_out as i64 * h_out as i64 * w_out as i64;
    run_1d(
        stream,
        &CONV_LAYOUT,
        "unpatchify_3d",
        total,
        &[
            Arg::Ptr(src_bf16),
            Arg::I64(src_b_stride),
            Arg::ptr_mut(dst),
            Arg::I32(b_count),
            Arg::I32(c_out),
            Arg::I32(f_out),
            Arg::I32(h_out),
            Arg::I32(w_out),
            Arg::I32(h_p),
            Arg::I32(w_p),
            Arg::I32(pt),
            Arg::I32(ph),
            Arg::I32(pw),
            Arg::I32(c_innermost),
            Arg::I32(layout_code(out_dtype_code)),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_patchify_2d_nchw_f32(
    src_nchw: *const f32,
    dst_patches: *mut f32,
    b_count: i32,
    c_in: i32,
    h_in: i32,
    w_in: i32,
    patch_size: i32,
    stream: *mut c_void,
) {
    if b_count <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || patch_size <= 0 {
        return;
    }
    let h_p = (h_in / patch_size) as i64;
    let w_p = (w_in / patch_size) as i64;
    let p = patch_size as i64;
    run_1d(
        stream,
        &CONV_LAYOUT,
        "patchify_2d_nchw_f32",
        b_count as i64 * h_p * w_p * c_in as i64 * p * p,
        &[
            Arg::ptr(src_nchw),
            Arg::ptr_mut(dst_patches),
            Arg::I32(b_count),
            Arg::I32(c_in),
            Arg::I32(h_in),
            Arg::I32(w_in),
            Arg::I32(patch_size),
        ],
    );
}

pub unsafe fn dk_wan_time_upsample2x_interleave_bf16(
    src_bf16: *const c_void,
    dst_bf16: *mut c_void,
    b_count: i32,
    t_in: i32,
    hw: i32,
    c: i32,
    stream: *mut c_void,
) {
    if b_count <= 0 || t_in <= 0 || hw <= 0 || c <= 0 {
        return;
    }
    run_1d(
        stream,
        &CONV_LAYOUT,
        "wan_time_upsample2x_interleave",
        b_count as i64 * (2 * t_in as i64) * hw as i64 * c as i64,
        &[
            Arg::Ptr(src_bf16),
            Arg::ptr_mut(dst_bf16),
            Arg::I32(b_count),
            Arg::I32(t_in),
            Arg::I32(hw),
            Arg::I32(c),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_wan_avg_down_3d_bf16(
    src_bf16: *const c_void,
    dst_bf16: *mut c_void,
    b_count: i32,
    t_in: i32,
    h_in: i32,
    w_in: i32,
    c_in: i32,
    c_out: i32,
    factor_t: i32,
    factor_s: i32,
    add_to_dst: i32,
    stream: *mut c_void,
) {
    if b_count <= 0 || t_in <= 0 || c_out <= 0 || factor_t <= 0 || factor_s <= 0 {
        return;
    }
    let pad_t = (factor_t - (t_in % factor_t)) % factor_t;
    let t_out = (t_in + pad_t) / factor_t;
    let h_out = h_in / factor_s;
    let w_out = w_in / factor_s;
    let total = b_count as i64 * t_out as i64 * h_out as i64 * w_out as i64 * c_out as i64;
    run_1d(
        stream,
        &CONV_LAYOUT,
        "wan_avg_down_3d",
        total,
        &[
            Arg::Ptr(src_bf16),
            Arg::ptr_mut(dst_bf16),
            Arg::I32(b_count),
            Arg::I32(t_in),
            Arg::I32(h_in),
            Arg::I32(w_in),
            Arg::I32(c_in),
            Arg::I32(c_out),
            Arg::I32(factor_t),
            Arg::I32(factor_s),
            Arg::I32(add_to_dst),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_wan_dup_up_3d_bf16(
    src_bf16: *const c_void,
    dst_bf16: *mut c_void,
    b_count: i32,
    t_in: i32,
    h_in: i32,
    w_in: i32,
    c_in: i32,
    c_out: i32,
    factor_t: i32,
    factor_s: i32,
    first_chunk: i32,
    add_to_dst: i32,
    stream: *mut c_void,
) {
    if b_count <= 0 || c_in <= 0 || c_out <= 0 || factor_t <= 0 || factor_s <= 0 {
        return;
    }
    let t_skip = if first_chunk != 0 { factor_t - 1 } else { 0 };
    let t_out = t_in * factor_t - t_skip;
    let h_out = h_in * factor_s;
    let w_out = w_in * factor_s;
    if t_out <= 0 || h_out <= 0 || w_out <= 0 {
        return;
    }
    let total = b_count as i64 * t_out as i64 * h_out as i64 * w_out as i64 * c_out as i64;
    run_1d(
        stream,
        &CONV_LAYOUT,
        "wan_dup_up_3d",
        total,
        &[
            Arg::Ptr(src_bf16),
            Arg::ptr_mut(dst_bf16),
            Arg::I32(b_count),
            Arg::I32(t_in),
            Arg::I32(h_in),
            Arg::I32(w_in),
            Arg::I32(c_in),
            Arg::I32(c_out),
            Arg::I32(factor_t),
            Arg::I32(factor_s),
            Arg::I32(first_chunk),
            Arg::I32(add_to_dst),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_wan_ncthw_to_nthwc_patchify_bf16(
    src: *const c_void,
    dst_bf16: *mut c_void,
    b_count: i32,
    c_in: i32,
    t_len: i32,
    h_in: i32,
    w_in: i32,
    patch_size: i32,
    in_dtype_code: i32,
    stream: *mut c_void,
) {
    if b_count <= 0 || c_in <= 0 || t_len <= 0 || patch_size <= 0 {
        return;
    }
    let h_p = (h_in / patch_size) as i64;
    let w_p = (w_in / patch_size) as i64;
    let c_out = c_in as i64 * patch_size as i64 * patch_size as i64;
    run_1d(
        stream,
        &CONV_LAYOUT,
        "wan_ncthw_to_nthwc_patchify",
        b_count as i64 * t_len as i64 * h_p * w_p * c_out,
        &[
            Arg::Ptr(src),
            Arg::ptr_mut(dst_bf16),
            Arg::I32(b_count),
            Arg::I32(c_in),
            Arg::I32(t_len),
            Arg::I32(h_in),
            Arg::I32(w_in),
            Arg::I32(patch_size),
            Arg::I32(layout_code(in_dtype_code)),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_wan_nthwc_unpatchify_to_ncthw(
    src_bf16: *const c_void,
    dst: *mut c_void,
    b_count: i32,
    c_out: i32,
    t_len: i32,
    h_p: i32,
    w_p: i32,
    patch_size: i32,
    out_dtype_code: i32,
    stream: *mut c_void,
) {
    if b_count <= 0 || c_out <= 0 || t_len <= 0 || h_p <= 0 || w_p <= 0 || patch_size <= 0 {
        return;
    }
    let p = patch_size as i64;
    run_1d(
        stream,
        &CONV_LAYOUT,
        "wan_nthwc_unpatchify_to_ncthw",
        b_count as i64 * c_out as i64 * t_len as i64 * (h_p as i64 * p) * (w_p as i64 * p),
        &[
            Arg::Ptr(src_bf16),
            Arg::ptr_mut(dst),
            Arg::I32(b_count),
            Arg::I32(c_out),
            Arg::I32(t_len),
            Arg::I32(h_p),
            Arg::I32(w_p),
            Arg::I32(patch_size),
            Arg::I32(layout_code(out_dtype_code)),
        ],
    );
}

/// Launches `conv_xmx.cl` when the shape and alignment allow its 2D block reads (c_in a multiple
/// of 32, w_out a multiple of 8, 64-byte aligned input, cache and weights, 32-bit surfaces) on a
/// device with 16-wide DPAS and 256-register mode; returns `None` to leave the call to the other
/// kernels.
#[allow(clippy::too_many_arguments)]
unsafe fn conv_xmx2d(
    x: *const c_void,
    t_x: i32,
    cache: *const c_void,
    t_cache: i32,
    t_pad_zeros: i32,
    w: *const c_void,
    bias: *const f32,
    resid: *const c_void,
    resid_scale: f32,
    out: *mut c_void,
    m_total: i64,
    [h_in, w_in, c_in, c_out, t_out, h_out, w_out]: [i32; 7],
    [kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left]: [i32; 8],
    stream: *mut c_void,
) -> Option<i32> {
    let k_total = kt as i64 * kh as i64 * kw as i64 * c_in as i64;
    if !runtime::stream_supports_xmx16(stream)
        || c_in % 32 != 0
        || w_out % 8 != 0
        || sw <= 0
        || (x as usize | cache as usize | w as usize) % 64 != 0
        || m_total >= 1 << 31
        || k_total * 2 >= 1 << 24
        || sw as i64 * c_in as i64 * 2 >= 1 << 24
        || c_out >= 1 << 24
    {
        return None;
    }
    let rows = if w_out % 32 == 0 {
        32
    } else if w_out % 16 == 0 {
        16
    } else {
        8
    };
    // Work-groups of 4 x 4 sub-groups (256 x 128 outputs, two per Xe-core) measured fastest in
    // general; 4 x 5 (256 x 160, one per Xe-core) wins for small images whose c_out is a
    // multiple of 160 (SD's 320 / 640 / 1280 channels at 32 x 32 and below), where it leaves no
    // partial column tile and runs fewer, longer work-groups.
    let wide = c_out % 160 == 0 && m_total <= 4096;
    let name = match (rows, wide) {
        (32, false) => "conv_xmx2d_r32_4x4",
        (16, false) => "conv_xmx2d_r16_4x4",
        (_, false) => "conv_xmx2d_r8_4x4",
        (32, true) => "conv_xmx2d_r32_4x5",
        (16, true) => "conv_xmx2d_r16_4x5",
        (_, true) => "conv_xmx2d_r8_4x5",
    };
    let (wg_m, wg_n) = if wide { (4u32, 5u32) } else { (4, 4) };
    // The epilogue writes whole 8 x 16 blocks with 2D block writes when the output (and the
    // residual, read the same way) allows them.
    let block_store = (out as usize | resid as usize) % 64 == 0
        && c_out % 8 == 0
        && c_out >= 32
        && m_total < 1 << 24;
    let tiles = groups_for(m_total, 64 * wg_m) as i64 * groups_for(c_out as i64, 32 * wg_n) as i64;
    let tiles = u32::try_from(tiles).ok()?;
    Some(runtime::launch(
        stream,
        &CONV_XMX,
        name,
        [tiles, 1, 1],
        [16 * wg_m * wg_n, 1, 1],
        &[
            Arg::Ptr(x),
            Arg::I32(t_x),
            Arg::Ptr(cache),
            Arg::I32(t_cache),
            Arg::I32(t_pad_zeros),
            Arg::Ptr(w),
            Arg::ptr(bias),
            Arg::Ptr(resid),
            Arg::F32(resid_scale),
            Arg::ptr_mut(out),
            Arg::I32(m_total as i32),
            Arg::I32(h_in),
            Arg::I32(w_in),
            Arg::I32(c_in),
            Arg::I32(c_out),
            Arg::I32(t_out),
            Arg::I32(h_out),
            Arg::I32(w_out),
            Arg::I32(kt),
            Arg::I32(kh),
            Arg::I32(kw),
            Arg::I32(st),
            Arg::I32(sh),
            Arg::I32(sw),
            Arg::I32(pad_h_top),
            Arg::I32(pad_w_left),
            Arg::I32(i32::from(block_store)),
        ],
    ))
}

/// Implicit-GEMM convolution covering every shape, so it returns `true` whenever there is an
/// output to compute and the kernel volume is positive (the CUDA version also declines shapes
/// its tensor-core tiles or its im2col cost model do not cover, which the XPU kernel has no
/// need to).
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_implicit_gemm_conv3d_causal_bf16(
    x_bf16: *const c_void,
    b_count: i32,
    t_x: i32,
    cache_bf16: *const c_void,
    t_cache: i32,
    t_pad_zeros: i32,
    w_bf16: *const c_void,
    bias_f32: *const f32,
    resid_bf16: *const c_void,
    resid_scale: f32,
    out_bf16: *mut c_void,
    h_in: i32,
    w_in: i32,
    c_in: i32,
    c_out: i32,
    t_out: i32,
    h_out: i32,
    w_out: i32,
    kt: i32,
    kh: i32,
    kw: i32,
    st: i32,
    sh: i32,
    sw: i32,
    pad_h_top: i32,
    pad_w_left: i32,
    stream: *mut c_void,
) -> bool {
    if b_count <= 0
        || t_out <= 0
        || h_out <= 0
        || w_out <= 0
        || c_in <= 0
        || c_out <= 0
        || kt <= 0
        || kh <= 0
        || kw <= 0
    {
        return false;
    }
    let m_total = b_count as i64 * t_out as i64 * h_out as i64 * w_out as i64;
    let args = [
        Arg::Ptr(x_bf16),
        Arg::I32(t_x),
        Arg::Ptr(cache_bf16),
        Arg::I32(t_cache),
        Arg::I32(t_pad_zeros),
        Arg::Ptr(w_bf16),
        Arg::ptr(bias_f32),
        Arg::Ptr(resid_bf16),
        Arg::F32(resid_scale),
        Arg::ptr_mut(out_bf16),
        Arg::I64(m_total),
        Arg::I32(h_in),
        Arg::I32(w_in),
        Arg::I32(c_in),
        Arg::I32(c_out),
        Arg::I32(t_out),
        Arg::I32(h_out),
        Arg::I32(w_out),
        Arg::I32(kt),
        Arg::I32(kh),
        Arg::I32(kw),
        Arg::I32(st),
        Arg::I32(sh),
        Arg::I32(sw),
        Arg::I32(pad_h_top),
        Arg::I32(pad_w_left),
    ];
    if let Some(rc) = conv_xmx2d(
        x_bf16,
        t_x,
        cache_bf16,
        t_cache,
        t_pad_zeros,
        w_bf16,
        bias_f32,
        resid_bf16,
        resid_scale,
        out_bf16,
        m_total,
        [h_in, w_in, c_in, c_out, t_out, h_out, w_out],
        [kt, kh, kw, st, sh, sw, pad_h_top, pad_w_left],
        stream,
    ) {
        if rc == 0 {
            return true;
        }
    }
    // The XMX kernel needs whole 16-channel K steps and 16-wide DPAS; elsewhere, or if its launch
    // fails, the portable FP32-accumulating kernel runs.
    if c_in % 16 == 0
        && runtime::stream_supports_xmx16(stream)
        && runtime::launch(
            stream,
            &CONV_LAYOUT,
            "implicit_conv_xmx_bf16",
            [groups_for(c_out as i64, 64), groups_for(m_total, 128), 1],
            [128, 1, 1],
            &args,
        ) == 0
    {
        return true;
    }
    run(
        stream,
        &CONV_LAYOUT,
        "implicit_conv_bf16",
        [groups_for(c_out as i64, 64), groups_for(m_total, 64), 1],
        [16, 16, 1],
        &args,
    );
    true
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_implicit_gemm_conv2d_nhwc_bf16(
    x_bf16: *const c_void,
    w_bf16: *const c_void,
    bias_f32: *const f32,
    resid_bf16: *const c_void,
    resid_scale: f32,
    out_bf16: *mut c_void,
    n: i32,
    h_in: i32,
    w_in: i32,
    c_in: i32,
    c_out: i32,
    h_out: i32,
    w_out: i32,
    kh: i32,
    kw: i32,
    stride_h: i32,
    stride_w: i32,
    pad_top: i32,
    pad_left: i32,
    stream: *mut c_void,
) -> bool {
    dk_implicit_gemm_conv3d_causal_bf16(
        x_bf16,
        n,
        1,
        std::ptr::null(),
        0,
        0,
        w_bf16,
        bias_f32,
        resid_bf16,
        resid_scale,
        out_bf16,
        h_in,
        w_in,
        c_in,
        c_out,
        1,
        h_out,
        w_out,
        1,
        kh,
        kw,
        1,
        stride_h,
        stride_w,
        pad_top,
        pad_left,
        stream,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xpu::testutil::{bf16_bits, bf16_val, close, f16_bits, f16_val, signed, Gpu};

    const BF16_REL: f64 = 1.0 / 128.0;

    /// BF16 bits of `v` and the values they hold.
    fn bf(v: &[f32]) -> (Vec<u16>, Vec<f32>) {
        let bits: Vec<u16> = v.iter().map(|&x| bf16_bits(x)).collect();
        let vals = bits.iter().map(|&h| bf16_val(h)).collect();
        (bits, vals)
    }

    fn check(got: &[f32], want: &[f64], rel: f64, abs: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            close(g as f64, w, rel, abs, &format!("{what}[{i}]"));
        }
    }

    /// Convolution geometry over virtual frames `[b, t_virt, h_in, w_in, c_in]`.
    #[derive(Clone, Copy)]
    struct Geo {
        b: usize,
        t_virt: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        t_out: usize,
        h_out: usize,
        w_out: usize,
        kt: usize,
        kh: usize,
        kw: usize,
        st: usize,
        sh: usize,
        sw: usize,
        ph: i64,
        pw: i64,
    }

    /// Column matrix `[b * t_out * h_out * w_out, kt * kh * kw * c_in]` (`c_in` innermost) of the
    /// virtual frames, zero where a tap falls outside them.
    fn ref_cols(seq: &[f32], g: Geo) -> Vec<f64> {
        let mut cols = Vec::new();
        for b in 0..g.b {
            for ot in 0..g.t_out {
                for oh in 0..g.h_out {
                    for ow in 0..g.w_out {
                        for kti in 0..g.kt {
                            for khi in 0..g.kh {
                                for kwi in 0..g.kw {
                                    for ci in 0..g.c_in {
                                        let it = ot * g.st + kti;
                                        let ih = (oh * g.sh + khi) as i64 - g.ph;
                                        let iw = (ow * g.sw + kwi) as i64 - g.pw;
                                        let inside = it < g.t_virt
                                            && (0..g.h_in as i64).contains(&ih)
                                            && (0..g.w_in as i64).contains(&iw);
                                        cols.push(if inside {
                                            let (ih, iw) = (ih as usize, iw as usize);
                                            seq[(((b * g.t_virt + it) * g.h_in + ih) * g.w_in + iw)
                                                * g.c_in
                                                + ci]
                                                as f64
                                        } else {
                                            0.0
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cols
    }

    /// `cols * w^T + bias + scale * resid`.
    fn ref_conv(
        cols: &[f64],
        k: usize,
        w: &[f32],
        c_out: usize,
        bias: Option<&[f32]>,
        resid: Option<(&[f32], f64)>,
    ) -> Vec<f64> {
        let m = cols.len() / k;
        let mut out = vec![0.0; m * c_out];
        for r in 0..m {
            for n in 0..c_out {
                let mut acc: f64 = (0..k).map(|i| cols[r * k + i] * w[n * k + i] as f64).sum();
                if let Some(bias) = bias {
                    acc += bias[n] as f64;
                }
                if let Some((res, scale)) = resid {
                    acc += scale * res[r * c_out + n] as f64;
                }
                out[r * c_out + n] = acc;
            }
        }
        out
    }

    #[test]
    fn test_xpu_im2col_2d_and_implicit_conv2d_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        // 3x3 taps, stride 2 x 1, padding 1 on top and left; the last output row and column also
        // read past the bottom and right edges.
        let g = Geo {
            b: 3,
            t_virt: 1,
            h_in: 13,
            w_in: 11,
            c_in: 5,
            t_out: 1,
            h_out: 7,
            w_out: 11,
            kt: 1,
            kh: 3,
            kw: 3,
            st: 1,
            sh: 2,
            sw: 1,
            ph: 1,
            pw: 1,
        };
        let (m, k, c_out) = (3 * 7 * 11, 9 * 5, 70);
        let (xb, xr) = bf(&signed(g.b * g.h_in * g.w_in * g.c_in, 11, 1.0));
        let (wb, wr) = bf(&signed(c_out * k, 12, 0.5));
        let (rb, rr) = bf(&signed(m * c_out, 13, 2.0));
        let bias = signed(c_out, 14, 1.0);
        let cols = ref_cols(&xr, g);
        let want_cols: Vec<u16> = cols.iter().map(|&v| bf16_bits(v as f32)).collect();
        let dx = gpu.upload(&xb);

        let full = gpu.alloc::<u16>(m * k);
        unsafe {
            dk_im2col_2d_nhwc_bf16(
                dx.ptr(),
                full.ptr_mut(),
                3,
                13,
                11,
                5,
                7,
                11,
                3,
                3,
                2,
                1,
                1,
                1,
                s,
            )
        };
        assert_eq!(gpu.download(&full), want_cols, "im2col_2d");

        // Rows 7..27 land at the start of the workspace; the rows after them stay untouched.
        let (off, cnt) = (7usize, 20usize);
        let ws = gpu.upload(&vec![0x7fc1u16; (cnt + 2) * k]);
        unsafe {
            dk_im2col_2d_slice_nhwc_bf16(
                dx.ptr(),
                ws.ptr_mut(),
                off as i64,
                cnt as i64,
                13,
                11,
                5,
                7,
                11,
                3,
                3,
                2,
                1,
                1,
                1,
                s,
            )
        };
        let got = gpu.download(&ws);
        assert_eq!(&got[..cnt * k], &want_cols[off * k..(off + cnt) * k]);
        assert!(got[cnt * k..].iter().all(|&h| h == 0x7fc1), "slice overran");

        let dw = gpu.upload(&wb);
        let dbias = gpu.upload(&bias);
        let dr = gpu.upload(&rb);
        let out = gpu.alloc::<u16>(m * c_out);
        let conv = |bias: *const f32, resid: *const c_void, scale: f32, n: i32| unsafe {
            dk_implicit_gemm_conv2d_nhwc_bf16(
                dx.ptr(),
                dw.ptr(),
                bias,
                resid,
                scale,
                out.ptr_mut(),
                n,
                13,
                11,
                5,
                c_out as i32,
                7,
                11,
                3,
                3,
                2,
                1,
                1,
                1,
                s,
            )
        };
        let null = std::ptr::null::<f32>();

        assert!(conv(dbias.ptr().cast(), dr.ptr(), 0.5, 3));
        let want = ref_conv(&cols, k, &wr, c_out, Some(&bias), Some((&rr, 0.5)));
        check(
            &gpu.download_bf16(&out),
            &want,
            BF16_REL,
            1e-3,
            "conv2d bias+resid",
        );

        // Residual read from the output buffer itself.
        gpu.write(&out, &rb);
        assert!(conv(null, out.ptr(), -1.25, 3));
        let want = ref_conv(&cols, k, &wr, c_out, None, Some((&rr, -1.25)));
        check(
            &gpu.download_bf16(&out),
            &want,
            BF16_REL,
            1e-3,
            "conv2d in-place resid",
        );

        // A zero residual scale ignores the residual.
        assert!(conv(null, dr.ptr(), 0.0, 3));
        let want = ref_conv(&cols, k, &wr, c_out, None, None);
        check(
            &gpu.download_bf16(&out),
            &want,
            BF16_REL,
            1e-3,
            "conv2d plain",
        );

        assert!(!conv(null, dr.ptr(), 0.0, 0), "empty batch must decline");
    }

    #[test]
    fn test_xpu_implicit_conv2d_xmx_matches_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        // 48 channels (three K steps per tap), 442 or 221 output pixels (several 128-row work-groups
        // and a partial one) and 70 output channels (a partial 32-column tile).
        for (sh, h_out) in [(1usize, 17usize), (2, 9)] {
            let g = Geo {
                b: 2,
                t_virt: 1,
                h_in: 17,
                w_in: 13,
                c_in: 48,
                t_out: 1,
                h_out,
                w_out: 13,
                kt: 1,
                kh: 3,
                kw: 3,
                st: 1,
                sh,
                sw: 1,
                ph: 1,
                pw: 1,
            };
            let (k, c_out) = (9 * 48, 70);
            let m = 2 * h_out * 13;
            let (xb, xr) = bf(&signed(2 * 17 * 13 * 48, 31, 1.0));
            let (wb, wr) = bf(&signed(c_out * k, 32, 0.25));
            let (rb, rr) = bf(&signed(m * c_out, 33, 2.0));
            let bias = signed(c_out, 34, 1.0);
            let cols = ref_cols(&xr, g);
            let (dx, dw, dr, dbias) = (
                gpu.upload(&xb),
                gpu.upload(&wb),
                gpu.upload(&rb),
                gpu.upload(&bias),
            );
            let out = gpu.alloc::<u16>(m * c_out);
            let ok = unsafe {
                dk_implicit_gemm_conv2d_nhwc_bf16(
                    dx.ptr(),
                    dw.ptr(),
                    dbias.ptr().cast(),
                    dr.ptr(),
                    0.5,
                    out.ptr_mut(),
                    2,
                    17,
                    13,
                    48,
                    c_out as i32,
                    h_out as i32,
                    13,
                    3,
                    3,
                    sh as i32,
                    1,
                    1,
                    1,
                    s,
                )
            };
            assert!(ok);
            let want = ref_conv(&cols, k, &wr, c_out, Some(&bias), Some((&rr, 0.5)));
            check(
                &gpu.download_bf16(&out),
                &want,
                BF16_REL,
                1e-3,
                &format!("xmx conv2d sh {sh}"),
            );
        }
    }

    /// Inputs of one `check_conv_case` run besides the geometry.
    #[derive(Clone, Copy)]
    struct ConvCase {
        t_x: usize,
        t_cache: usize,
        with_cache: bool,
        c_out: usize,
        with_bias: bool,
        /// Residual scale, and whether the residual is read from the output buffer itself.
        resid: Option<(f32, bool)>,
        /// Elements the input starts into its buffer; nonzero breaks its 64-byte alignment.
        x_off: usize,
    }

    /// A 2D case: one frame, no cache.
    fn conv2d_case(c_out: usize, with_bias: bool, resid: Option<(f32, bool)>) -> ConvCase {
        ConvCase {
            t_x: 1,
            t_cache: 0,
            with_cache: false,
            c_out,
            with_bias,
            resid,
            x_off: 0,
        }
    }

    /// Runs `dk_implicit_gemm_conv3d_causal_bf16` on frames `[zeros(t_pad), cache, x]` per batch
    /// item (`g.t_virt = t_pad + t_cache + t_x`) and checks it against the FP64 reference, and
    /// that the 512 elements after the output stay untouched.
    fn check_conv_case(gpu: &Gpu, g: Geo, case: ConvCase, what: &str) {
        let ConvCase {
            t_x,
            t_cache,
            with_cache,
            c_out,
            with_bias,
            resid,
            x_off,
        } = case;
        let t_pad = g.t_virt - t_cache - t_x;
        let frame = g.h_in * g.w_in * g.c_in;
        let k = g.kt * g.kh * g.kw * g.c_in;
        let m = g.b * g.t_out * g.h_out * g.w_out;
        let (xb, xr) = bf(&signed(g.b * t_x * frame, 51, 1.0));
        let (cb, cr) = bf(&signed(g.b * t_cache.max(1) * frame, 52, 1.0));
        let (wb, wr) = bf(&signed(c_out * k, 53, 0.25));
        let (rb, rr) = bf(&signed(m * c_out, 54, 2.0));
        let bias = signed(c_out, 55, 1.0);
        let mut seq = Vec::new();
        for bi in 0..g.b {
            seq.extend(std::iter::repeat_n(0.0f32, t_pad * frame));
            if with_cache {
                seq.extend_from_slice(&cr[bi * t_cache * frame..(bi + 1) * t_cache * frame]);
            } else {
                seq.extend(std::iter::repeat_n(0.0f32, t_cache * frame));
            }
            seq.extend_from_slice(&xr[bi * t_x * frame..(bi + 1) * t_x * frame]);
        }
        let cols = ref_cols(&seq, g);
        let mut xpad = vec![0u16; x_off];
        xpad.extend_from_slice(&xb);
        let (dx, dc, dw, dbias, dr) = (
            gpu.upload(&xpad),
            gpu.upload(&cb),
            gpu.upload(&wb),
            gpu.upload(&bias),
            gpu.upload(&rb),
        );
        let out = gpu.upload(&vec![0x7fc1u16; m * c_out + 512]);
        let (resid_ptr, scale) = match resid {
            Some((scale, true)) => {
                let mut init = rb.clone();
                init.extend_from_slice(&[0x7fc1u16; 512]);
                gpu.write(&out, &init);
                (out.ptr(), scale)
            }
            Some((scale, false)) => (dr.ptr(), scale),
            None => (std::ptr::null(), 0.0),
        };
        let ok = unsafe {
            dk_implicit_gemm_conv3d_causal_bf16(
                dx.ptr().byte_add(2 * x_off),
                g.b as i32,
                t_x as i32,
                if with_cache {
                    dc.ptr()
                } else {
                    std::ptr::null()
                },
                t_cache as i32,
                t_pad as i32,
                dw.ptr(),
                if with_bias {
                    dbias.ptr().cast()
                } else {
                    std::ptr::null()
                },
                resid_ptr,
                scale,
                out.ptr_mut(),
                g.h_in as i32,
                g.w_in as i32,
                g.c_in as i32,
                c_out as i32,
                g.t_out as i32,
                g.h_out as i32,
                g.w_out as i32,
                g.kt as i32,
                g.kh as i32,
                g.kw as i32,
                g.st as i32,
                g.sh as i32,
                g.sw as i32,
                g.ph as i32,
                g.pw as i32,
                gpu.stream(),
            )
        };
        assert!(ok, "{what}: declined");
        let want = ref_conv(
            &cols,
            k,
            &wr,
            c_out,
            with_bias.then_some(&bias[..]),
            resid.map(|(scale, _)| (&rr[..], scale as f64)),
        );
        let got = gpu.download(&out);
        assert!(
            got[m * c_out..].iter().all(|&h| h == 0x7fc1),
            "{what}: wrote past the output"
        );
        let got: Vec<f32> = got[..m * c_out].iter().map(|&h| bf16_val(h)).collect();
        check(&got, &want, BF16_REL, 1e-3, what);
    }

    /// The 2D-block-read XMX convolution (c_in a multiple of 32, w_out a multiple of 8) with 32-,
    /// 16- and 8-pixel row groups, strides 1 and 2, symmetric, one-sided and no padding, 1x1, 3x3
    /// and 5x5 taps, M and N tails, bias and (in-place) residual epilogues through block writes
    /// (c_out a multiple of 8) and per-element stores, causal 3D taps over a cache, and a
    /// misaligned input that must take the fallback kernel.
    #[test]
    fn test_xpu_implicit_conv_xmx2d_matches_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let geo2d = |b, h_in, w_in, c_in, h_out, w_out, k: usize, s: usize, p: i64| Geo {
            b,
            t_virt: 1,
            h_in,
            w_in,
            c_in,
            t_out: 1,
            h_out,
            w_out,
            kt: 1,
            kh: k,
            kw: k,
            st: 1,
            sh: s,
            sw: s,
            ph: p,
            pw: p,
        };
        // 32-pixel groups, 320 rows (a partial 256-row tile), 200 output channels.
        let g = geo2d(2, 5, 32, 64, 5, 32, 3, 1, 1);
        let case = conv2d_case(200, true, Some((0.5, false)));
        check_conv_case(&gpu, g, case, "r32 3x3");
        // The same with an input 32 bytes off alignment, which the fallback kernel computes.
        let case = ConvCase {
            x_off: 16,
            ..conv2d_case(200, true, None)
        };
        check_conv_case(&gpu, g, case, "misaligned");
        // Stride 2, padding 1: 31 input columns -> 16 output columns; in-place residual.
        let g = geo2d(3, 9, 31, 32, 5, 16, 3, 2, 1);
        let case = conv2d_case(70, false, Some((-1.25, true)));
        check_conv_case(&gpu, g, case, "r16 s2");
        // Stride 2 without left / top padding (the bottom / right edge reads past the input),
        // 8-pixel groups and 160 output channels.
        let g = geo2d(2, 16, 16, 96, 8, 8, 3, 2, 0);
        check_conv_case(&gpu, g, conv2d_case(160, true, None), "r8 s2 pad0");
        // 5x5 taps with padding 2, 8-pixel groups over 24 columns.
        let g = geo2d(1, 7, 24, 32, 7, 24, 5, 1, 2);
        let case = conv2d_case(48, true, Some((0.75, false)));
        check_conv_case(&gpu, g, case, "r8 5x5");
        // 1x1 taps.
        let g = geo2d(2, 6, 16, 64, 6, 16, 1, 1, 0);
        check_conv_case(&gpu, g, conv2d_case(96, true, None), "1x1");
        // Causal 3x3x3 over [zeros(1), cache(2), x(3)], with and without the cache.
        for (with_cache, st) in [(true, 1usize), (false, 2)] {
            let t_out = if st == 1 { 4 } else { 2 };
            let g = Geo {
                b: 2,
                t_virt: 6,
                h_in: 4,
                w_in: 8,
                c_in: 32,
                t_out,
                h_out: 4,
                w_out: 8,
                kt: 3,
                kh: 3,
                kw: 3,
                st,
                sh: 1,
                sw: 1,
                ph: 1,
                pw: 1,
            };
            let case = ConvCase {
                t_x: 3,
                t_cache: 2,
                with_cache,
                ..conv2d_case(67, true, Some((0.5, false)))
            };
            let what = if with_cache {
                "3d cached"
            } else {
                "3d no cache"
            };
            check_conv_case(&gpu, g, case, what);
        }
    }

    #[test]
    fn test_xpu_wan_causal_im2col_and_implicit_conv3d_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let (b, t_x, t_cache, t_pad) = (2usize, 3usize, 2usize, 1usize);
        // 3 input channels run the FP32 kernel; 32 run the XMX kernel (two K steps per tap).
        for c_in in [3usize, 32] {
            let (h_in, w_in, c_out) = (5usize, 4usize, 67usize);
            let (kt, kh, kw) = (3usize, 3usize, 3usize);
            let k = kt * kh * kw * c_in;
            let frame = h_in * w_in * c_in;
            let (xb, xr) = bf(&signed(b * t_x * frame, 21, 1.0));
            let (cb, cr) = bf(&signed(b * t_cache * frame, 22, 1.0));
            let (wb, wr) = bf(&signed(c_out * k, 23, 0.5));
            let bias = signed(c_out, 24, 1.0);
            let dx = gpu.upload(&xb);
            let dc = gpu.upload(&cb);
            let dw = gpu.upload(&wb);
            let dbias = gpu.upload(&bias);
            // Per batch item: [zeros(t_pad), cache (zeros without one), x].
            let seq = |with_cache: bool| {
                let mut v = Vec::new();
                for bi in 0..b {
                    v.extend(std::iter::repeat_n(0.0f32, t_pad * frame));
                    if with_cache {
                        v.extend_from_slice(&cr[bi * t_cache * frame..(bi + 1) * t_cache * frame]);
                    } else {
                        v.extend(std::iter::repeat_n(0.0f32, t_cache * frame));
                    }
                    v.extend_from_slice(&xr[bi * t_x * frame..(bi + 1) * t_x * frame]);
                }
                v
            };
            let t_virt = t_pad + t_cache + t_x;

            // (cache present, st, sh, sw, t_out, h_out, w_out, slice offset, slice rows)
            for (with_cache, st, sh, sw, t_out, h_out, w_out, off, cnt) in [
                (
                    true, 1usize, 1usize, 2usize, 4usize, 5usize, 2usize, 13usize, 50usize,
                ),
                (false, 2, 2, 1, 2, 3, 4, 5, 40),
            ] {
                let g = Geo {
                    b,
                    t_virt,
                    h_in,
                    w_in,
                    c_in,
                    t_out,
                    h_out,
                    w_out,
                    kt,
                    kh,
                    kw,
                    st,
                    sh,
                    sw,
                    ph: 1,
                    pw: 1,
                };
                let m = b * t_out * h_out * w_out;
                let what = if with_cache { "cached" } else { "no cache" };
                let cols = ref_cols(&seq(with_cache), g);
                let cache_ptr = if with_cache {
                    dc.ptr()
                } else {
                    std::ptr::null()
                };

                let ws = gpu.upload(&vec![0x7fc1u16; (cnt + 2) * k]);
                unsafe {
                    dk_wan_causal_im2col_3d_slice_bf16(
                        dx.ptr(),
                        t_x as i32,
                        cache_ptr,
                        t_cache as i32,
                        ws.ptr_mut(),
                        off as i64,
                        cnt as i64,
                        t_pad as i32,
                        h_in as i32,
                        w_in as i32,
                        c_in as i32,
                        t_out as i32,
                        h_out as i32,
                        w_out as i32,
                        kt as i32,
                        kh as i32,
                        kw as i32,
                        st as i32,
                        sh as i32,
                        sw as i32,
                        1,
                        1,
                        s,
                    )
                };
                let got = gpu.download(&ws);
                let want: Vec<u16> = cols[off * k..(off + cnt) * k]
                    .iter()
                    .map(|&v| bf16_bits(v as f32))
                    .collect();
                assert_eq!(&got[..cnt * k], &want[..], "im2col {what}");
                assert!(got[cnt * k..].iter().all(|&h| h == 0x7fc1), "slice overran");

                // Bias plus residual with the cache; neither without it.
                let (rb, rr) = bf(&signed(m * c_out, 25, 1.0));
                let dr = gpu.upload(&rb);
                let out = gpu.alloc::<u16>(m * c_out);
                let (bias_ptr, resid_ptr) = if with_cache {
                    (dbias.ptr().cast::<f32>(), dr.ptr())
                } else {
                    (std::ptr::null(), std::ptr::null())
                };
                let ok = unsafe {
                    dk_implicit_gemm_conv3d_causal_bf16(
                        dx.ptr(),
                        b as i32,
                        t_x as i32,
                        cache_ptr,
                        t_cache as i32,
                        t_pad as i32,
                        dw.ptr(),
                        bias_ptr,
                        resid_ptr,
                        0.75,
                        out.ptr_mut(),
                        h_in as i32,
                        w_in as i32,
                        c_in as i32,
                        c_out as i32,
                        t_out as i32,
                        h_out as i32,
                        w_out as i32,
                        kt as i32,
                        kh as i32,
                        kw as i32,
                        st as i32,
                        sh as i32,
                        sw as i32,
                        1,
                        1,
                        s,
                    )
                };
                assert!(ok);
                let want = if with_cache {
                    ref_conv(&cols, k, &wr, c_out, Some(&bias), Some((&rr, 0.75)))
                } else {
                    ref_conv(&cols, k, &wr, c_out, None, None)
                };
                check(&gpu.download_bf16(&out), &want, BF16_REL, 1e-3, what);
            }
        }
    }

    #[test]
    fn test_xpu_conv3d_f16_matches_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let (b, cin, tin, hin, win) = (2usize, 3usize, 3usize, 5usize, 6usize);
        let (cout, kt, kh, kw) = (4usize, 2usize, 3usize, 3usize);
        let (st, sh, sw, front, pad_h, pad_w) = (1usize, 2usize, 1usize, 1usize, 1i64, 1i64);
        let (tout, hout, wout) = (3usize, 3usize, 6usize);
        let to_f16 = |v: Vec<f32>| -> (Vec<u16>, Vec<f32>) {
            let bits: Vec<u16> = v.iter().map(|&x| f16_bits(x)).collect();
            let vals = bits.iter().map(|&h| f16_val(h)).collect();
            (bits, vals)
        };
        let (xb, xr) = to_f16(signed(b * cin * tin * hin * win, 31, 1.0));
        let (wb, wr) = to_f16(signed(cout * cin * kt * kh * kw, 32, 0.5));
        let (bb, br) = to_f16(signed(cout, 33, 1.0));
        let dx = gpu.upload(&xb);
        let dw = gpu.upload(&wb);
        let db = gpu.upload(&bb);
        let out = gpu.alloc::<u16>(b * cout * tout * hout * wout);
        for (reflect, with_bias) in [(0, true), (1, false)] {
            unsafe {
                dk_conv3d_f16(
                    dx.ptr(),
                    dw.ptr(),
                    if with_bias {
                        db.ptr()
                    } else {
                        std::ptr::null()
                    },
                    out.ptr_mut(),
                    b as i32,
                    cin as i32,
                    tin as i32,
                    hin as i32,
                    win as i32,
                    cout as i32,
                    tout as i32,
                    hout as i32,
                    wout as i32,
                    kt as i32,
                    kh as i32,
                    kw as i32,
                    st as i32,
                    sh as i32,
                    sw as i32,
                    front as i32,
                    pad_h as i32,
                    pad_w as i32,
                    reflect,
                    s,
                )
            };
            // Spatial taps past an edge mirror (reflect) or drop out; temporal ones drop out.
            let tap = |i: i64, n: usize| -> Option<usize> {
                let n = n as i64;
                if reflect != 0 {
                    let i = if i < 0 { -i } else { i };
                    Some(if i >= n { 2 * n - 2 - i } else { i } as usize)
                } else {
                    (0..n).contains(&i).then_some(i as usize)
                }
            };
            let mut want = Vec::new();
            for bi in 0..b {
                for co in 0..cout {
                    for to in 0..tout {
                        for ho in 0..hout {
                            for wo in 0..wout {
                                let mut acc = if with_bias { br[co] as f64 } else { 0.0 };
                                for ci in 0..cin {
                                    for a in 0..kt {
                                        let ti = (to * st + a) as i64 - front as i64;
                                        if !(0..tin as i64).contains(&ti) {
                                            continue;
                                        }
                                        for c in 0..kh {
                                            let Some(hi) = tap((ho * sh + c) as i64 - pad_h, hin)
                                            else {
                                                continue;
                                            };
                                            for d in 0..kw {
                                                let Some(wi) =
                                                    tap((wo * sw + d) as i64 - pad_w, win)
                                                else {
                                                    continue;
                                                };
                                                let xv = xr[(((bi * cin + ci) * tin
                                                    + ti as usize)
                                                    * hin
                                                    + hi)
                                                    * win
                                                    + wi];
                                                let wv = wr[(((co * cin + ci) * kt + a) * kh + c)
                                                    * kw
                                                    + d];
                                                acc += xv as f64 * wv as f64;
                                            }
                                        }
                                    }
                                }
                                want.push(acc);
                            }
                        }
                    }
                }
            }
            check(
                &gpu.download_f16(&out),
                &want,
                1.0 / 1024.0,
                1e-3,
                "conv3d_f16",
            );
        }
    }

    #[test]
    fn test_xpu_layout_and_patchify_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();

        // NCHW -> NHWC BF16 from F32 (code 0), BF16 (code 1) and F16 (code 2).
        let (n, c, hw) = (2usize, 3usize, 7usize);
        let x = signed(n * c * hw, 41, 3.0);
        let (xb, xr) = bf(&x);
        let xh: Vec<u16> = x.iter().map(|&v| f16_bits(v)).collect();
        let nhwc = |b: usize, sp: usize, ch: usize| (b * hw + sp) * c + ch;
        let nchw = |b: usize, sp: usize, ch: usize| (b * c + ch) * hw + sp;
        let out = gpu.alloc::<u16>(n * c * hw);
        let (dx32, dxb, dxh) = (gpu.upload(&x), gpu.upload(&xb), gpu.upload(&xh));
        for code in [0, 1, 2] {
            let src = match code {
                0 => dx32.ptr(),
                1 => dxb.ptr(),
                _ => dxh.ptr(),
            };
            unsafe { dk_nchw_to_nhwc_bf16(src, out.ptr_mut(), 2, 3, 7, code, s) };
            let got = gpu.download(&out);
            for b in 0..n {
                for sp in 0..hw {
                    for ch in 0..c {
                        let i = nchw(b, sp, ch);
                        let want = match code {
                            0 => bf16_bits(x[i]),
                            1 => xb[i],
                            _ => bf16_bits(f16_val(xh[i])),
                        };
                        assert_eq!(got[nhwc(b, sp, ch)], want, "nchw_to_nhwc code {code}");
                    }
                }
            }
        }

        // NHWC BF16 -> NCHW F32, BF16 and F16 (the BF16 source read as NHWC).
        let src = gpu.upload(&xb);
        let out32 = gpu.alloc::<f32>(n * c * hw);
        unsafe { dk_nhwc_bf16_to_nchw(src.ptr(), out32.ptr_mut(), 2, 3, 7, 0, s) };
        let got32 = gpu.download(&out32);
        unsafe { dk_nhwc_bf16_to_nchw(src.ptr(), out.ptr_mut(), 2, 3, 7, 1, s) };
        let got_bf = gpu.download(&out);
        unsafe { dk_nhwc_bf16_to_nchw(src.ptr(), out.ptr_mut(), 2, 3, 7, 2, s) };
        let got_h = gpu.download(&out);
        for b in 0..n {
            for sp in 0..hw {
                for ch in 0..c {
                    let (o, i) = (nchw(b, sp, ch), nhwc(b, sp, ch));
                    assert_eq!(got32[o], xr[i], "nhwc_to_nchw f32");
                    assert_eq!(got_bf[o], xb[i], "nhwc_to_nchw bf16");
                    assert_eq!(got_h[o], f16_bits(xr[i]), "nhwc_to_nchw f16");
                }
            }
        }

        // 2D F32 patchify; rows past the last whole patch are dropped.
        let (b, ci, h, w, p) = (2usize, 3usize, 7usize, 9usize, 3usize);
        let img = signed(b * ci * h * w, 42, 1.0);
        let dimg = gpu.upload(&img);
        let patches = gpu.alloc::<f32>(b * 2 * 3 * ci * p * p);
        unsafe {
            dk_patchify_2d_nchw_f32(
                dimg.ptr().cast(),
                patches.ptr_mut().cast(),
                2,
                3,
                7,
                9,
                3,
                s,
            )
        };
        let mut want = Vec::new();
        for bi in 0..b {
            for hp in 0..2 {
                for wp in 0..3 {
                    for c in 0..ci {
                        for qh in 0..p {
                            for qw in 0..p {
                                want.push(img[((bi * ci + c) * h + hp * p + qh) * w + wp * p + qw]);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(gpu.download(&patches), want, "patchify_2d");

        // 3D patchify with wrap-around past odd extents: F32 input in (c, qt, qh, qw) order,
        // BF16 input in (qt, qh, qw, c) order.
        let (b, ci, f, h, w, pt, ph, pw) = (2usize, 3usize, 3usize, 5usize, 4usize, 2, 2, 2);
        let (fp_n, hp_n, wp_n) = (2usize, 3usize, 2usize);
        let vol = b * ci * f * h * w;
        let v = signed(vol, 43, 2.0);
        let (vb, _) = bf(&v);
        let tok_feat = b * fp_n * hp_n * wp_n * ci * pt * ph * pw;
        let dst = gpu.alloc::<u16>(tok_feat);
        let (dv32, dvb) = (gpu.upload(&v), gpu.upload(&vb));
        for c_inner in [0, 1] {
            let src = if c_inner == 0 { dv32.ptr() } else { dvb.ptr() };
            unsafe {
                if c_inner == 0 {
                    dk_patchify_3d_to_bf16(src, dst.ptr_mut(), 2, 3, 3, 5, 4, 2, 2, 2, 0, s);
                } else {
                    dk_patchify_3d_ex_to_bf16(src, dst.ptr_mut(), 2, 3, 3, 5, 4, 2, 2, 2, 1, 1, s);
                }
            }
            let mut want = Vec::new();
            for bi in 0..b {
                for fp in 0..fp_n {
                    for hp in 0..hp_n {
                        for wp in 0..wp_n {
                            let mut feats = Vec::new();
                            for c in 0..ci {
                                for qt in 0..pt {
                                    for qh in 0..ph {
                                        for qw in 0..pw {
                                            let fi = (fp * pt + qt) % f;
                                            let hi = (hp * ph + qh) % h;
                                            let wi = (wp * pw + qw) % w;
                                            let pv = (qt * ph + qh) * pw + qw;
                                            let i = (((bi * ci + c) * f + fi) * h + hi) * w + wi;
                                            feats.push((c, pv, vb[i]));
                                        }
                                    }
                                }
                            }
                            if c_inner == 1 {
                                feats.sort_by_key(|&(c, pv, _)| (pv, c));
                            }
                            want.extend(feats.into_iter().map(|(_, _, h)| h));
                        }
                    }
                }
            }
            assert_eq!(
                gpu.download(&dst),
                want,
                "patchify_3d c_innermost {c_inner}"
            );
        }

        // 3D unpatchify from a batch-strided token buffer, to F32 (c, qt, qh, qw) and to BF16
        // (qt, qh, qw, c).
        let (b, co, f, h, w) = (2usize, 3usize, 4usize, 5usize, 4usize);
        let (pt, ph, pw, hp_n, wp_n) = (2usize, 2usize, 2usize, 3usize, 2usize);
        let feat_dim = co * pt * ph * pw;
        let stride = 2 * hp_n * wp_n * feat_dim + 10;
        let (tb, tr) = bf(&signed(b * stride, 44, 1.0));
        let dtok = gpu.upload(&tb);
        let out32 = gpu.alloc::<f32>(b * co * f * h * w);
        let out_bf = gpu.alloc::<u16>(b * co * f * h * w);
        unsafe {
            dk_unpatchify_3d_from_bf16(
                dtok.ptr(),
                stride as i64,
                out32.ptr_mut(),
                2,
                3,
                4,
                5,
                4,
                2,
                2,
                2,
                0,
                0,
                s,
            );
            dk_unpatchify_3d_from_bf16(
                dtok.ptr(),
                stride as i64,
                out_bf.ptr_mut(),
                2,
                3,
                4,
                5,
                4,
                2,
                2,
                2,
                1,
                1,
                s,
            );
        }
        let (got32, got_bf) = (gpu.download(&out32), gpu.download(&out_bf));
        let mut i = 0;
        for bi in 0..b {
            for c in 0..co {
                for fi in 0..f {
                    for hi in 0..h {
                        for wi in 0..w {
                            let tok = ((fi / pt) * hp_n + hi / ph) * wp_n + wi / pw;
                            let pv = ((fi % pt) * ph + hi % ph) * pw + wi % pw;
                            let base = bi * stride + tok * feat_dim;
                            assert_eq!(
                                got32[i],
                                tr[base + c * pt * ph * pw + pv],
                                "unpatchify f32"
                            );
                            assert_eq!(got_bf[i], tb[base + pv * co + c], "unpatchify bf16");
                            i += 1;
                        }
                    }
                }
            }
        }

        // Wan patchify `b c f (h q) (w r) -> b f h w (c r q)` from F32 and its inverse to F16.
        let (b, ci, t, h, w, p) = (2usize, 3usize, 2usize, 6usize, 4usize, 2usize);
        let (hp_n, wp_n) = (h / p, w / p);
        let v = signed(b * ci * t * h * w, 45, 2.0);
        let dv = gpu.upload(&v);
        let packed = gpu.alloc::<u16>(v.len());
        unsafe {
            dk_wan_ncthw_to_nthwc_patchify_bf16(dv.ptr(), packed.ptr_mut(), 2, 3, 2, 6, 4, 2, 0, s)
        };
        let mut want = Vec::new();
        for bi in 0..b {
            for ti in 0..t {
                for hp in 0..hp_n {
                    for wp in 0..wp_n {
                        for c in 0..ci {
                            for r in 0..p {
                                for q in 0..p {
                                    let i = (((bi * ci + c) * t + ti) * h + hp * p + q) * w
                                        + wp * p
                                        + r;
                                    want.push(bf16_bits(v[i]));
                                }
                            }
                        }
                    }
                }
            }
        }
        let got = gpu.download(&packed);
        assert_eq!(got, want, "wan patchify");
        let back = gpu.alloc::<u16>(v.len());
        unsafe {
            dk_wan_nthwc_unpatchify_to_ncthw(packed.ptr(), back.ptr_mut(), 2, 3, 2, 3, 2, 2, 2, s)
        };
        let back = gpu.download_f16(&back);
        let mut i = 0;
        for bi in 0..b {
            for c in 0..ci {
                for ti in 0..t {
                    for hi in 0..h {
                        for wi in 0..w {
                            let ch = (c * p + wi % p) * p + hi % p;
                            let src =
                                (((bi * t + ti) * hp_n + hi / p) * wp_n + wi / p) * ci * p * p + ch;
                            let want = bf16_val(got[src]) as f64;
                            close(
                                back[i] as f64,
                                want,
                                1.0 / 2048.0,
                                0.0,
                                "wan unpatchify f16",
                            );
                            i += 1;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_xpu_resample_and_embedding_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let silu = |v: f64| v / (1.0 + (-v).exp());

        // Embedding broadcast: shared, per-item and grouped (n_emb = 2 of n = 4) rows.
        let (n, hw, c) = (4usize, 5usize, 6usize);
        let (hb, hr) = bf(&signed(n * hw * c, 51, 2.0));
        let dh = gpu.upload(&hb);
        for (n_emb, scale_shift) in [(1usize, 0), (4, 1), (2, 1), (2, 0)] {
            let width = if scale_shift != 0 { 2 * c } else { c };
            let (eb, er) = bf(&signed(n_emb * width, 52 + n_emb as u32, 1.0));
            let de = gpu.upload(&eb);
            gpu.write(&dh, &hb);
            unsafe {
                dk_add_emb_nhwc_bf16(
                    dh.ptr_mut(),
                    de.ptr(),
                    n as i32,
                    n_emb as i32,
                    hw as i32,
                    c as i32,
                    scale_shift,
                    s,
                )
            };
            let mut want = Vec::new();
            for b in 0..n {
                let e = if n_emb <= 1 {
                    0
                } else if n_emb == n {
                    b
                } else {
                    b * n_emb / n
                };
                for sp in 0..hw {
                    for ch in 0..c {
                        let h = hr[(b * hw + sp) * c + ch] as f64;
                        want.push(if scale_shift != 0 {
                            let sc = er[e * 2 * c + ch] as f64;
                            let sh = er[e * 2 * c + c + ch] as f64;
                            silu(h * (1.0 + sc) + sh)
                        } else {
                            h + er[e * c + ch] as f64
                        });
                    }
                }
            }
            check(&gpu.download_bf16(&dh), &want, BF16_REL, 1e-6, "add_emb");
        }

        // 2x nearest upsample and 2x2 average pool (odd height drops the last row).
        let (n, h, w, c) = (2usize, 5usize, 6usize, 3usize);
        let (xb, xr) = bf(&signed(n * h * w * c, 53, 2.0));
        let dx = gpu.upload(&xb);
        let up = gpu.alloc::<u16>(n * 4 * h * w * c);
        unsafe { dk_upsample2x_nearest_nhwc_bf16(dx.ptr(), up.ptr_mut(), 2, 5, 6, 3, s) };
        let got = gpu.download(&up);
        let at = |b: usize, y: usize, x: usize, ch: usize| ((b * h + y) * w + x) * c + ch;
        let mut i = 0;
        for b in 0..n {
            for y in 0..2 * h {
                for x in 0..2 * w {
                    for ch in 0..c {
                        assert_eq!(got[i], xb[at(b, y / 2, x / 2, ch)], "upsample2x");
                        i += 1;
                    }
                }
            }
        }
        let pool = gpu.alloc::<u16>(n * (h / 2) * (w / 2) * c);
        unsafe { dk_avgpool2x_nhwc_bf16(dx.ptr(), pool.ptr_mut(), 2, 5, 6, 3, s) };
        let mut want = Vec::new();
        for b in 0..n {
            for y in 0..h / 2 {
                for x in 0..w / 2 {
                    for ch in 0..c {
                        let sum: f64 = [(0, 0), (0, 1), (1, 0), (1, 1)]
                            .iter()
                            .map(|&(dy, dx)| xr[at(b, 2 * y + dy, 2 * x + dx, ch)] as f64)
                            .sum();
                        want.push(sum / 4.0);
                    }
                }
            }
        }
        check(
            &gpu.download_bf16(&pool),
            &want,
            BF16_REL,
            1e-6,
            "avgpool2x",
        );

        // Per-head gate 2 * sigmoid(logit), rounded to BF16 before scaling.
        let (rows, heads, hd) = (5usize, 3usize, 7usize);
        let (ob, or) = bf(&signed(rows * heads * hd, 54, 2.0));
        let (gb, gr) = bf(&signed(rows * heads, 55, 4.0));
        let dout = gpu.upload(&ob);
        let dg = gpu.upload(&gb);
        unsafe { dk_apply_head_sigmoid_gate_bf16(dout.ptr_mut(), dg.ptr(), 5, 3, 7, s) };
        let want: Vec<f64> = (0..rows * heads * hd)
            .map(|i| {
                let gate = 2.0 / (1.0 + (-(gr[i / hd] as f64)).exp());
                or[i] as f64 * bf16_val(bf16_bits(gate as f32)) as f64
            })
            .collect();
        check(
            &gpu.download_bf16(&dout),
            &want,
            BF16_REL,
            1e-6,
            "head gate",
        );

        // Wan time upsample: frame 2t + s takes channel half s of frame t.
        let (b, t, hw, c) = (2usize, 3usize, 5usize, 4usize);
        let (sb, _) = bf(&signed(b * t * hw * 2 * c, 56, 1.0));
        let dsrc = gpu.upload(&sb);
        let dst = gpu.alloc::<u16>(sb.len());
        unsafe { dk_wan_time_upsample2x_interleave_bf16(dsrc.ptr(), dst.ptr_mut(), 2, 3, 5, 4, s) };
        let got = gpu.download(&dst);
        let mut i = 0;
        for bi in 0..b {
            for to in 0..2 * t {
                for p in 0..hw {
                    for ch in 0..c {
                        let src = ((bi * t + to / 2) * hw + p) * 2 * c + (to % 2) * c + ch;
                        assert_eq!(got[i], sb[src], "time upsample");
                        i += 1;
                    }
                }
            }
        }

        // AvgDown3D: one zero frame pads 3 frames to 4, 2x2 space, 3 -> 6 channels (groups of 4).
        let (b, t_in, h, w, ci, co, ft, fs) = (
            2usize, 3usize, 4usize, 6usize, 3usize, 6usize, 2usize, 2usize,
        );
        let (t_out, h_out, w_out, pad_t) = (2usize, h / fs, w / fs, 1usize);
        let factor = ft * fs * fs;
        let gs = ci * factor / co;
        let (ab, ar) = bf(&signed(b * t_in * h * w * ci, 57, 2.0));
        let (pb, pr) = bf(&signed(b * t_out * h_out * w_out * co, 58, 1.0));
        let dsrc = gpu.upload(&ab);
        let dst = gpu.alloc::<u16>(pb.len());
        for add in [0, 1] {
            gpu.write(&dst, &pb);
            unsafe {
                dk_wan_avg_down_3d_bf16(dsrc.ptr(), dst.ptr_mut(), 2, 3, 4, 6, 3, 6, 2, 2, add, s)
            };
            let mut want = Vec::new();
            let mut i = 0;
            for bi in 0..b {
                for ot in 0..t_out {
                    for oh in 0..h_out {
                        for ow in 0..w_out {
                            for c in 0..co {
                                let mut sum = 0.0;
                                for flat in c * gs..(c + 1) * gs {
                                    let (cc, r) = (flat / factor, flat % factor);
                                    let (a, fh, fw) = (r / (fs * fs), (r / fs) % fs, r % fs);
                                    let tp = ot * ft + a;
                                    if tp >= pad_t {
                                        let it = tp - pad_t;
                                        let src = (((bi * t_in + it) * h + oh * fs + fh) * w
                                            + ow * fs
                                            + fw)
                                            * ci
                                            + cc;
                                        sum += ar[src] as f64;
                                    }
                                }
                                let mut v = sum / gs as f64;
                                if add != 0 {
                                    v += pr[i] as f64;
                                }
                                want.push(v);
                                i += 1;
                            }
                        }
                    }
                }
            }
            check(&gpu.download_bf16(&dst), &want, BF16_REL, 1e-6, "avg_down");
        }

        // DupUp3D: 6 -> 3 channels (repeats 4), 2x time and space, first chunk drops a frame.
        let (b, t_in, h, w, ci, co, ft, fs) = (
            2usize, 2usize, 3usize, 2usize, 6usize, 3usize, 2usize, 2usize,
        );
        let repeats = co * ft * fs * fs / ci;
        let (ub, ur) = bf(&signed(b * t_in * h * w * ci, 59, 2.0));
        let dsrc = gpu.upload(&ub);
        for (first, add) in [(1, 0), (0, 1)] {
            let skip = if first != 0 { ft - 1 } else { 0 };
            let t_out = t_in * ft - skip;
            let (h_out, w_out) = (h * fs, w * fs);
            let (pb, pr) = bf(&signed(b * t_out * h_out * w_out * co, 60, 1.0));
            let dst = gpu.upload(&pb);
            unsafe {
                dk_wan_dup_up_3d_bf16(
                    dsrc.ptr(),
                    dst.ptr_mut(),
                    2,
                    2,
                    3,
                    2,
                    6,
                    3,
                    2,
                    2,
                    first,
                    add,
                    s,
                )
            };
            let mut want = Vec::new();
            let mut i = 0;
            for bi in 0..b {
                for ot in 0..t_out {
                    for oh in 0..h_out {
                        for ow in 0..w_out {
                            for c in 0..co {
                                let of = ot + skip;
                                let flat = ((c * ft + of % ft) * fs + oh % fs) * fs + ow % fs;
                                let src = (((bi * t_in + of / ft) * h + oh / fs) * w + ow / fs)
                                    * ci
                                    + flat / repeats;
                                let mut v = ur[src] as f64;
                                if add != 0 {
                                    v += pr[i] as f64;
                                }
                                want.push(v);
                                i += 1;
                            }
                        }
                    }
                }
            }
            check(&gpu.download_bf16(&dst), &want, BF16_REL, 1e-6, "dup_up");
        }
    }
}
