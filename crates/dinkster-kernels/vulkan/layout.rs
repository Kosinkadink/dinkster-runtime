//! Convolutions, im2col, NCHW/NHWC conversions, pooling and upsampling, patchify/unpatchify and
//! the Wan/LTX/HunyuanVideo VAE layout kernels (`kernels.cu`, `vae3d_dit_te.cu`).
//!
//! The implicit-GEMM convolutions return `false`, which their callers already handle with
//! im2col + GEMM + `dk_bias_add_residual_bf16` (the CUDA versions also decline many shapes).

use super::shaders::{
    LAYOUT_ADD_EMB, LAYOUT_AVGPOOL2X, LAYOUT_CONCAT, LAYOUT_CONV1D, LAYOUT_CONV3D_F16,
    LAYOUT_CONVT1D, LAYOUT_COPY2D, LAYOUT_GROUPNORM, LAYOUT_H3_PACK_AUDIO,
    LAYOUT_H3_PATCHIFY_VIDEO, LAYOUT_H3_UNPACK_NEG_AUDIO, LAYOUT_H3_UNPATCHIFY_NEG_VIDEO,
    LAYOUT_IM2COL, LAYOUT_KAISER_UP2X, LAYOUT_LTX_AUDIO_PATCHIFY, LAYOUT_LTX_AUDIO_UNPATCHIFY,
    LAYOUT_NCHW_TO_NHWC, LAYOUT_NHWC_TO_NCHW, LAYOUT_PATCHIFY3D, LAYOUT_SNAKE, LAYOUT_UNPATCHIFY3D,
    LAYOUT_UPSAMPLE2X, LAYOUT_WAN_AVG_DOWN, LAYOUT_WAN_DUP_UP, LAYOUT_WAN_PATCHIFY,
    LAYOUT_WAN_TIME_UP2X, LAYOUT_WAN_UNPATCHIFY,
};
use super::{addr, dt_kernels, dt_vae3d, elems, launch, rows, stream, DT_BF16, DT_F32};
use dinkster_hal::vulkan::Kernel;
use std::ffi::c_void;

/// Arguments of `layout_conv.comp`; `p` is the per-variant integer list documented there.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ConvArgs {
    x: u64,
    w: u64,
    bias: u64,
    y: u64,
    total: u64,
    scale: f32,
    p: [i32; 19],
}

/// Arguments of `layout_map.comp`; `l` and `p` are the per-variant lists documented there.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MapArgs {
    src: u64,
    src2: u64,
    dst: u64,
    total: u64,
    l: [i64; 4],
    dt_in: i32,
    dt_out: i32,
    p: [i32; 12],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Im2colArgs {
    x: u64,
    cache: u64,
    col: u64,
    total: u64,
    row_offset: u64,
    t_x: i32,
    t_cache: i32,
    t_pad: i32,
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
    pad_h: i32,
    pad_w: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GroupNormArgs {
    x: u64,
    w: u64,
    b: u64,
    y: u64,
    hw: i32,
    c: i32,
    num_groups: i32,
    total_groups: i32,
    eps: f32,
    apply_silu: i32,
}

fn ints<const N: usize>(v: &[i32]) -> [i32; N] {
    let mut p = [0; N];
    p[..v.len()].copy_from_slice(v);
    p
}

unsafe fn conv(
    k: &'static Kernel,
    x: u64,
    w: u64,
    bias: u64,
    y: u64,
    total: i64,
    scale: f32,
    p: &[i32],
    st: *mut c_void,
) {
    if total <= 0 {
        return;
    }
    let args = ConvArgs {
        x,
        w,
        bias,
        y,
        total: total as u64,
        scale,
        p: ints(p),
    };
    launch(stream(st), k, &args, elems(total as u64));
}

/// One output element per invocation of `layout_map.comp` variant `k`.
unsafe fn map(
    k: &'static Kernel,
    src: u64,
    src2: u64,
    dst: u64,
    total: i64,
    dt_in: i32,
    dt_out: i32,
    l: [i64; 4],
    p: &[i32],
    st: *mut c_void,
) {
    if total <= 0 {
        return;
    }
    let args = MapArgs {
        src,
        src2,
        dst,
        total: total as u64,
        l,
        dt_in,
        dt_out,
        p: ints(p),
    };
    launch(stream(st), k, &args, elems(total as u64));
}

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
    let p = [
        cin, lin, cout, lout, k, stride, pad_left, dilation, groups, pad_mode,
    ];
    let total = b as i64 * cout as i64 * lout as i64;
    conv(
        &LAYOUT_CONV1D,
        addr(x),
        addr(weight),
        addr(bias),
        addr(out),
        total,
        1.0,
        &p,
        stream,
    );
}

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
    let p = [cin, lin, cout, lout, k, stride, pad, groups];
    let total = b as i64 * cout as i64 * lout as i64;
    conv(
        &LAYOUT_CONVT1D,
        addr(x),
        addr(weight),
        addr(bias),
        addr(out),
        total,
        scale_mul,
        &p,
        stream,
    );
}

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
    let total = b as i64 * c as i64 * l as i64;
    conv(
        &LAYOUT_SNAKE,
        addr(x),
        addr(alpha),
        addr(beta),
        addr(out),
        total,
        1.0,
        &[c, l, is_log],
        stream,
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
    let total = b as i64 * c as i64 * 2 * lin as i64;
    conv(
        &LAYOUT_KAISER_UP2X,
        addr(x),
        addr(filter12),
        0,
        addr(out),
        total,
        1.0,
        &[lin],
        stream,
    );
}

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
    let p = [
        cin,
        tin,
        hin,
        win,
        cout,
        tout,
        hout,
        wout,
        kt,
        kh,
        kw,
        st,
        sh,
        sw,
        front_pad_t,
        pad_h_top,
        pad_w_left,
        reflect_spatial,
    ];
    let total = b as i64 * cout as i64 * tout as i64 * hout as i64 * wout as i64;
    conv(
        &LAYOUT_CONV3D_F16,
        addr(x),
        addr(weight),
        addr(bias),
        addr(out),
        total,
        1.0,
        &p,
        stream,
    );
}

pub unsafe fn dk_copy_2d_strided_bf16(
    src_bf16: *const c_void,
    src_b_stride: i64,
    src_s_stride: i64,
    dst_bf16: *mut c_void,
    dst_b_stride: i64,
    dst_s_stride: i64,
    b_count: i32,
    s_count: i32,
    cols: i32,
    stream: *mut c_void,
) {
    let total = b_count as i64 * s_count as i64 * cols as i64;
    let l = [src_b_stride, src_s_stride, dst_b_stride, dst_s_stride];
    map(
        &LAYOUT_COPY2D,
        addr(src_bf16),
        0,
        addr(dst_bf16),
        total,
        DT_BF16,
        DT_BF16,
        l,
        &[s_count, cols],
        stream,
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
    let total = n as i64 * c as i64 * hw as i64;
    map(
        &LAYOUT_NCHW_TO_NHWC,
        addr(src),
        0,
        addr(dst_bf16),
        total,
        dt_vae3d(in_dtype_code),
        DT_BF16,
        [0; 4],
        &[c, hw],
        stream,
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
    let total = n as i64 * c as i64 * hw as i64;
    map(
        &LAYOUT_NHWC_TO_NCHW,
        addr(src_bf16),
        0,
        addr(dst),
        total,
        DT_BF16,
        dt_vae3d(out_dtype_code),
        [0; 4],
        &[c, hw],
        stream,
    );
}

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
    let total_groups = n * num_groups;
    if total_groups <= 0 || hw <= 0 || c <= 0 {
        return;
    }
    assert!(
        hw as u64 * (c / num_groups) as u64 <= u32::MAX as u64,
        "GroupNorm group of {hw} x {} elements exceeds the 32-bit element index",
        c / num_groups
    );
    let args = GroupNormArgs {
        x: addr(x_bf16),
        w: addr(w_f32),
        b: addr(b_f32),
        y: addr(out_bf16),
        hw,
        c,
        num_groups,
        total_groups,
        eps,
        apply_silu,
    };
    launch(
        self::stream(stream),
        &LAYOUT_GROUPNORM,
        &args,
        rows(total_groups as u64),
    );
}

/// Causal 3-D im2col of `layout_im2col.comp` for `row_count` rows starting at `row_offset`.
unsafe fn im2col(args: Im2colArgs, row_count: i64, st: *mut c_void) {
    let k_col = args.kt as i64 * args.kh as i64 * args.kw as i64 * args.c_in as i64;
    let total = row_count * k_col;
    if total <= 0 {
        return;
    }
    let args = Im2colArgs {
        total: total as u64,
        ..args
    };
    launch(stream(st), &LAYOUT_IM2COL, &args, elems(total as u64));
}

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
    if row_count <= 0 || h_out <= 0 || w_out <= 0 || c_in <= 0 || kh <= 0 || kw <= 0 {
        return;
    }
    let args = Im2colArgs {
        x: addr(x_bf16),
        cache: 0,
        col: addr(col_bf16),
        total: 0,
        row_offset: row_offset as u64,
        t_x: 1,
        t_cache: 0,
        t_pad: 0,
        h_in,
        w_in,
        c_in,
        t_out: 1,
        h_out,
        w_out,
        kt: 1,
        kh,
        kw,
        st: 1,
        sh: stride_h,
        sw: stride_w,
        pad_h: pad_top,
        pad_w: pad_left,
        pad: 0,
    };
    im2col(args, row_count, stream);
}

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
    let args = Im2colArgs {
        x: addr(x_bf16),
        cache: addr(cache_bf16),
        col: addr(col_bf16),
        total: 0,
        row_offset: row_offset as u64,
        t_x,
        t_cache,
        t_pad: t_pad_zeros,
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
        pad_h: pad_h_top,
        pad_w: pad_w_left,
        pad: 0,
    };
    im2col(args, row_count, stream);
}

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
    let total = n as i64 * hw as i64 * c as i64;
    map(
        &LAYOUT_ADD_EMB,
        addr(emb_bf16),
        0,
        addr(h_bf16),
        total,
        DT_BF16,
        DT_BF16,
        [0; 4],
        &[n, n_emb, hw, c, is_scale_shift],
        stream,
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
    let total = n as i64 * (2 * h_in as i64) * (2 * w_in as i64) * c as i64;
    map(
        &LAYOUT_UPSAMPLE2X,
        addr(src_bf16),
        0,
        addr(dst_bf16),
        total,
        DT_BF16,
        DT_BF16,
        [0; 4],
        &[h_in, w_in, c],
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
    map(
        &LAYOUT_AVGPOOL2X,
        addr(src_bf16),
        0,
        addr(dst_bf16),
        total,
        DT_BF16,
        DT_BF16,
        [0; 4],
        &[h_in, w_in, c],
        stream,
    );
}

pub unsafe fn dk_concat_last_dim_bf16(
    a_bf16: *const c_void,
    c_a: i32,
    b_bf16: *const c_void,
    c_b: i32,
    out_bf16: *mut c_void,
    rows: i64,
    stream: *mut c_void,
) {
    map(
        &LAYOUT_CONCAT,
        addr(a_bf16),
        addr(b_bf16),
        addr(out_bf16),
        rows * (c_a as i64 + c_b as i64),
        DT_BF16,
        DT_BF16,
        [0; 4],
        &[c_a, c_b],
        stream,
    );
}

/// Patchify of `layout_map.comp` SHAPE 6 with `f_p/h_p/w_p` rounded up (wrapping source reads).
unsafe fn patchify(
    src: u64,
    dst: u64,
    b_count: i32,
    dims: [i32; 7],
    c_innermost: i32,
    dt_in: i32,
    dt_out: i32,
    st: *mut c_void,
) {
    let [c_in, f_in, h_in, w_in, pt, ph, pw] = dims;
    let f_p = (f_in + pt - 1) / pt;
    let h_p = (h_in + ph - 1) / ph;
    let w_p = (w_in + pw - 1) / pw;
    patchify_tokens(
        src,
        dst,
        b_count,
        [
            c_in,
            f_in,
            h_in,
            w_in,
            f_p,
            h_p,
            w_p,
            pt,
            ph,
            pw,
            c_innermost,
        ],
        dt_in,
        dt_out,
        st,
    );
}

unsafe fn patchify_tokens(
    src: u64,
    dst: u64,
    b_count: i32,
    p: [i32; 11],
    dt_in: i32,
    dt_out: i32,
    st: *mut c_void,
) {
    let [c_in, _, _, _, f_p, h_p, w_p, pt, ph, pw, _] = p.map(|v| v as i64);
    let total = b_count as i64 * f_p * h_p * w_p * c_in * pt * ph * pw;
    map(
        &LAYOUT_PATCHIFY3D,
        src,
        0,
        dst,
        total,
        dt_in,
        dt_out,
        [0; 4],
        &p,
        st,
    );
}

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
    patchify(
        addr(src),
        addr(dst_bf16),
        b_count,
        [c_in, f_in, h_in, w_in, pt, ph, pw],
        0,
        dt_vae3d(in_dtype_code),
        DT_BF16,
        stream,
    );
}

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
    patchify(
        addr(src),
        addr(dst_bf16),
        b_count,
        [c_in, f_in, h_in, w_in, pt, ph, pw],
        c_innermost,
        dt_vae3d(in_dtype_code),
        DT_BF16,
        stream,
    );
}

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
    // Trailing rows and columns that do not fill a patch are dropped.
    let (h_p, w_p) = (h_in / patch_size, w_in / patch_size);
    let p = [
        c_in, 1, h_in, w_in, 1, h_p, w_p, 1, patch_size, patch_size, 0,
    ];
    patchify_tokens(
        addr(src_nchw),
        addr(dst_patches),
        b_count,
        p,
        DT_F32,
        DT_F32,
        stream,
    );
}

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
    let h_p = (h_out + ph - 1) / ph;
    let w_p = (w_out + pw - 1) / pw;
    let total = b_count as i64 * c_out as i64 * f_out as i64 * h_out as i64 * w_out as i64;
    map(
        &LAYOUT_UNPATCHIFY3D,
        addr(src_bf16),
        0,
        addr(dst),
        total,
        DT_BF16,
        dt_vae3d(out_dtype_code),
        [src_b_stride, 0, 0, 0],
        &[
            c_out,
            f_out,
            h_out,
            w_out,
            h_p,
            w_p,
            pt,
            ph,
            pw,
            c_innermost,
        ],
        stream,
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
    let total = b_count as i64 * 2 * t_in as i64 * hw as i64 * c as i64;
    map(
        &LAYOUT_WAN_TIME_UP2X,
        addr(src_bf16),
        0,
        addr(dst_bf16),
        total,
        DT_BF16,
        DT_BF16,
        [0; 4],
        &[t_in, hw, c],
        stream,
    );
}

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
    let pad_t = (factor_t - (t_in % factor_t)) % factor_t;
    let t_out = (t_in + pad_t) / factor_t;
    let (h_out, w_out) = (h_in / factor_s, w_in / factor_s);
    let total = b_count as i64 * t_out as i64 * h_out as i64 * w_out as i64 * c_out as i64;
    map(
        &LAYOUT_WAN_AVG_DOWN,
        addr(src_bf16),
        0,
        addr(dst_bf16),
        total,
        DT_BF16,
        DT_BF16,
        [0; 4],
        &[
            t_in, h_in, w_in, c_in, c_out, factor_t, factor_s, 0, add_to_dst,
        ],
        stream,
    );
}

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
    let t_skip = if first_chunk != 0 { factor_t - 1 } else { 0 };
    let t_out = t_in * factor_t - t_skip;
    let (h_out, w_out) = (h_in * factor_s, w_in * factor_s);
    let total = b_count as i64 * t_out as i64 * h_out as i64 * w_out as i64 * c_out as i64;
    map(
        &LAYOUT_WAN_DUP_UP,
        addr(src_bf16),
        0,
        addr(dst_bf16),
        total,
        DT_BF16,
        DT_BF16,
        [0; 4],
        &[
            t_in,
            h_in,
            w_in,
            c_in,
            c_out,
            factor_t,
            factor_s,
            first_chunk,
            add_to_dst,
        ],
        stream,
    );
}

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
    let (h_p, w_p) = (h_in / patch_size, w_in / patch_size);
    let c_out = c_in as i64 * patch_size as i64 * patch_size as i64;
    let total = b_count as i64 * t_len as i64 * h_p as i64 * w_p as i64 * c_out;
    map(
        &LAYOUT_WAN_PATCHIFY,
        addr(src),
        0,
        addr(dst_bf16),
        total,
        dt_vae3d(in_dtype_code),
        DT_BF16,
        [0; 4],
        &[c_in, t_len, h_in, w_in, patch_size],
        stream,
    );
}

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
    let total = b_count as i64
        * c_out as i64
        * t_len as i64
        * (h_p as i64 * patch_size as i64)
        * (w_p as i64 * patch_size as i64);
    map(
        &LAYOUT_WAN_UNPATCHIFY,
        addr(src_bf16),
        0,
        addr(dst),
        total,
        DT_BF16,
        dt_vae3d(out_dtype_code),
        [0; 4],
        &[c_out, t_len, h_p, w_p, patch_size],
        stream,
    );
}

pub unsafe fn dk_ltx_audio_patchify_to_bf16(
    src: *const c_void,
    dst_bf16: *mut c_void,
    aud_t: i64,
    in_dtype_code: i32,
    stream: *mut c_void,
) {
    map(
        &LAYOUT_LTX_AUDIO_PATCHIFY,
        addr(src),
        0,
        addr(dst_bf16),
        aud_t * 128,
        dt_kernels(in_dtype_code),
        DT_BF16,
        [aud_t, 0, 0, 0],
        &[],
        stream,
    );
}

pub unsafe fn dk_ltx_audio_unpatchify_from_bf16(
    src_bf16: *const c_void,
    dst: *mut c_void,
    aud_t: i64,
    out_dtype_code: i32,
    stream: *mut c_void,
) {
    map(
        &LAYOUT_LTX_AUDIO_UNPATCHIFY,
        addr(src_bf16),
        0,
        addr(dst),
        aud_t * 128,
        DT_BF16,
        dt_kernels(out_dtype_code),
        [aud_t, 0, 0, 0],
        &[],
        stream,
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
    let total = vid_t as i64 * hp as i64 * wp as i64 * 96;
    map(
        &LAYOUT_H3_PATCHIFY_VIDEO,
        addr(src),
        0,
        addr(dst_f32),
        total,
        dt_kernels(in_dtype_code),
        DT_F32,
        [0; 4],
        &[vid_t, orig_h, orig_w, hp, wp],
        stream,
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
    let total = 24 * vid_t as i64 * orig_h as i64 * orig_w as i64;
    map(
        &LAYOUT_H3_UNPATCHIFY_NEG_VIDEO,
        addr(src_f32),
        0,
        addr(dst),
        total,
        DT_F32,
        dt_kernels(out_dtype_code),
        [0; 4],
        &[vid_t, orig_h, orig_w, hp, wp],
        stream,
    );
}

pub unsafe fn dk_h3_pack_audio_to_f32(
    src: *const c_void,
    dst_f32: *mut f32,
    aud_t: i32,
    in_dtype_code: i32,
    stream: *mut c_void,
) {
    map(
        &LAYOUT_H3_PACK_AUDIO,
        addr(src),
        0,
        addr(dst_f32),
        64 * aud_t as i64,
        dt_kernels(in_dtype_code),
        DT_F32,
        [0; 4],
        &[aud_t],
        stream,
    );
}

pub unsafe fn dk_h3_unpack_neg_audio_from_f32(
    src_f32: *const f32,
    dst: *mut c_void,
    aud_t: i32,
    out_dtype_code: i32,
    stream: *mut c_void,
) {
    map(
        &LAYOUT_H3_UNPACK_NEG_AUDIO,
        addr(src_f32),
        0,
        addr(dst),
        64 * aud_t as i64,
        DT_F32,
        dt_kernels(out_dtype_code),
        [0; 4],
        &[aud_t],
        stream,
    );
}

/// Declines every shape; `exec_causal_conv3d` in `dinkster-models/src/wan_vae.rs` then runs
/// `dk_wan_causal_im2col_3d_slice_bf16` + GEMM + `dk_bias_add_residual_bf16`.
#[allow(unused_variables)]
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
    false
}

/// Declines every shape; `exec_conv2d_nhwc_bf16` in `dinkster-models/src/autoencoder_kl.rs`
/// then runs `dk_im2col_2d_slice_nhwc_bf16` + GEMM + `dk_bias_add_residual_bf16`.
#[allow(unused_variables)]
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
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::testutil::*;
    use crate::vulkan::DT_F16;
    use std::ptr::null;

    /// `dtype_code` -> element type for the `vae3d_dit_te.cu`-style wrappers.
    const VAE3D_CODES: [(i32, i32); 3] = [(0, DT_F32), (1, DT_BF16), (2, DT_F16)];
    /// `dtype_code` -> element type for the `kernels.cu`-style wrappers.
    const KERNEL_CODES: [(i32, i32); 3] = [(0, DT_F32), (1, DT_F16), (2, DT_BF16)];

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    /// Conv1d (zero and replicate padding, groups, dilation, stride), grouped ConvTranspose1d,
    /// Snake/SnakeBeta and the BigVGAN 2x Kaiser upsampler against direct FP32 loops.
    #[test]
    fn conv1d_family_matches_reference() {
        let Some(dev) = Dev::open() else { return };
        let s = dev.stream();

        let (b, cin, lin, cout, k, stride, pad, dil, groups) = (2, 6, 137, 4, 5, 2, 3i64, 3, 2);
        let lout = 72;
        let (cg, og) = (cin / groups, cout / groups);
        let x = values(b * cin * lin, 11, 1.0);
        let w = values(cout * cg * k, 12, 0.5);
        let bias = values(cout, 13, 0.5);
        let (px, pw, pb) = (
            dev.upload(&x, DT_F32),
            dev.upload(&w, DT_F32),
            dev.upload(&bias, DT_F32),
        );
        let py = dev.alloc(b * cout * lout * 4);
        for (pad_mode, with_bias) in [(0, true), (1, false)] {
            let pbias = if with_bias { pb as *const f32 } else { null() };
            unsafe {
                dk_conv1d_f32(
                    px as _,
                    pw as _,
                    pbias,
                    py as _,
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
                    s,
                )
            };
            let mut want = Vec::new();
            for bi in 0..b {
                for co in 0..cout {
                    for l in 0..lout {
                        let mut acc = if with_bias { bias[co] } else { 0.0 };
                        let g = co / og;
                        for ci in 0..cg {
                            for kk in 0..k {
                                let pos = (l * stride + kk * dil) as i64 - pad;
                                let src = if (0..lin as i64).contains(&pos) {
                                    Some(pos as usize)
                                } else if pad_mode == 1 {
                                    Some(pos.clamp(0, lin as i64 - 1) as usize)
                                } else {
                                    None
                                };
                                if let Some(p) = src {
                                    acc += x[(bi * cin + g * cg + ci) * lin + p]
                                        * w[(co * cg + ci) * k + kk];
                                }
                            }
                        }
                        want.push(acc);
                    }
                }
            }
            assert_close(&dev.download(py, want.len(), DT_F32), &want, DT_F32, 1e-5);
        }

        // Transposed conv by scattering every input sample into the outputs it reaches.
        let (cin, lin, cout, k, stride, pad, groups, scale) = (4, 29, 6, 7, 3, 2, 2, 1.5f32);
        let lout = (lin - 1) * stride + k - 2 * pad;
        let (cg, og) = (cin / groups, cout / groups);
        let x = values(b * cin * lin, 14, 1.0);
        let w = values(cin * og * k, 15, 0.5);
        let bias = values(cout, 16, 0.5);
        let (px, pw, pb) = (
            dev.upload(&x, DT_F32),
            dev.upload(&w, DT_F32),
            dev.upload(&bias, DT_F32),
        );
        let py = dev.alloc(b * cout * lout * 4);
        for with_bias in [true, false] {
            let pbias = if with_bias { pb as *const f32 } else { null() };
            unsafe {
                dk_conv_transpose1d_f32(
                    px as _,
                    pw as _,
                    pbias,
                    py as _,
                    b as i32,
                    cin as i32,
                    lin as i32,
                    cout as i32,
                    lout as i32,
                    k as i32,
                    stride as i32,
                    pad as i32,
                    groups as i32,
                    scale,
                    s,
                )
            };
            let mut acc = vec![0f32; b * cout * lout];
            for bi in 0..b {
                for ci in 0..cin {
                    for li in 0..lin {
                        for kk in 0..k {
                            let t = (li * stride + kk) as i64 - pad as i64;
                            if !(0..lout as i64).contains(&t) {
                                continue;
                            }
                            for o in 0..og {
                                let co = (ci / cg) * og + o;
                                acc[(bi * cout + co) * lout + t as usize] +=
                                    x[(bi * cin + ci) * lin + li] * w[(ci * og + o) * k + kk];
                            }
                        }
                    }
                }
            }
            let want: Vec<f32> = acc
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    (v + if with_bias {
                        bias[(i / lout) % cout]
                    } else {
                        0.0
                    }) * scale
                })
                .collect();
            assert_close(&dev.download(py, want.len(), DT_F32), &want, DT_F32, 1e-5);
        }

        let (c, l) = (5, 101);
        let x = values(b * c * l, 17, 3.0);
        let alpha = values(c, 18, 1.0);
        let beta: Vec<f32> = values(c, 19, 0.5).iter().map(|v| v.abs() + 0.5).collect();
        let (px, pa, pbt) = (
            dev.upload(&x, DT_F32),
            dev.upload(&alpha, DT_F32),
            dev.upload(&beta, DT_F32),
        );
        let py = dev.alloc(x.len() * 4);
        for is_log in [0, 1] {
            unsafe {
                dk_snake_f32(
                    px as _, pa as _, pbt as _, py as _, b as i32, c as i32, l as i32, is_log, s,
                )
            };
            let want: Vec<f32> = x
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let ch = (i / l) % c;
                    let (a, bb) = if is_log != 0 {
                        (alpha[ch].exp(), beta[ch].exp())
                    } else {
                        (alpha[ch], beta[ch])
                    };
                    v + (a * v).sin().powi(2) / (bb + 1e-9)
                })
                .collect();
            assert_close(&dev.download(py, want.len(), DT_F32), &want, DT_F32, 2e-5);
        }

        // Replicate-pad by 5, stride-2 transposed conv with 12 taps, times 2, crop 15 per side.
        let (c, lin) = (3, 50);
        let x = values(b * c * lin, 20, 1.0);
        let f = values(12, 21, 0.5);
        let (px, pf) = (dev.upload(&x, DT_F32), dev.upload(&f, DT_F32));
        let py = dev.alloc(b * c * 2 * lin * 4);
        unsafe {
            dk_upsample1d_kaiser2x12_f32(
                px as _, pf as _, py as _, b as i32, c as i32, lin as i32, s,
            )
        };
        let mut want = Vec::new();
        for row in x.chunks(lin) {
            let padded: Vec<f32> = (0..lin + 10)
                .map(|m| row[m.saturating_sub(5).min(lin - 1)])
                .collect();
            let mut full = vec![0f32; 2 * lin + 30];
            for (m, &v) in padded.iter().enumerate() {
                for (kk, &fk) in f.iter().enumerate() {
                    full[2 * m + kk] += v * fk;
                }
            }
            want.extend(full[15..15 + 2 * lin].iter().map(|v| 2.0 * v));
        }
        assert_close(&dev.download(py, want.len(), DT_F32), &want, DT_F32, 1e-5);
    }

    /// FP16 Conv3d with causal front padding, zero or reflect spatial padding, strides and an
    /// optional bias against a direct loop over padded taps.
    #[test]
    fn conv3d_f16_matches_reference() {
        let Some(dev) = Dev::open() else { return };
        let (b, cin, tin, hin, win, cout, kt, kh, kw) = (2, 3, 4, 7, 6, 2, 3, 3, 3);
        let (front, ph, pw, sh, sw) = (2, 1, 1, 2, 1);
        let x = round(&values(b * cin * tin * hin * win, 31, 1.0), DT_F16);
        let w = round(&values(cout * cin * kt * kh * kw, 32, 0.5), DT_F16);
        let bias = round(&values(cout, 33, 1.0), DT_F16);
        let (px, pw_, pb) = (
            dev.upload(&x, DT_F16),
            dev.upload(&w, DT_F16),
            dev.upload(&bias, DT_F16),
        );
        let hout = (hin + 2 * ph - kh) / sh + 1;
        let wout = (win + 2 * pw - kw) / sw + 1;
        for (reflect, st, with_bias) in [(0, 1, false), (1, 2, true)] {
            let tout = (tin + front - kt) / st + 1;
            let n = b * cout * tout * hout * wout;
            let py = dev.alloc(n * 2);
            let pbias = if with_bias {
                pb as *const c_void
            } else {
                null()
            };
            unsafe {
                dk_conv3d_f16(
                    px as _,
                    pw_ as _,
                    pbias,
                    py as _,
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
                    ph as i32,
                    pw as i32,
                    reflect,
                    dev.stream(),
                )
            };
            // Spatial index after padding, or None for a zero tap.
            let spatial = |i: i64, len: usize| -> Option<usize> {
                let len = len as i64;
                if (0..len).contains(&i) {
                    Some(i as usize)
                } else if reflect != 0 {
                    Some(if i < 0 { -i } else { 2 * (len - 1) - i } as usize)
                } else {
                    None
                }
            };
            let mut want = Vec::new();
            for bi in 0..b {
                for co in 0..cout {
                    for to in 0..tout {
                        for ho in 0..hout {
                            for wo in 0..wout {
                                let mut acc = if with_bias { bias[co] } else { 0.0 };
                                for ci in 0..cin {
                                    for a in 0..kt {
                                        let ti = (to * st + a) as i64 - front as i64;
                                        if !(0..tin as i64).contains(&ti) {
                                            continue;
                                        }
                                        for r in 0..kh {
                                            let Some(hi) =
                                                spatial((ho * sh + r) as i64 - ph as i64, hin)
                                            else {
                                                continue;
                                            };
                                            for q in 0..kw {
                                                let Some(wi) =
                                                    spatial((wo * sw + q) as i64 - pw as i64, win)
                                                else {
                                                    continue;
                                                };
                                                let xi = (((bi * cin + ci) * tin + ti as usize)
                                                    * hin
                                                    + hi)
                                                    * win
                                                    + wi;
                                                let wi_ =
                                                    (((co * cin + ci) * kt + a) * kh + r) * kw + q;
                                                acc += x[xi] * w[wi_];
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
            assert_close(&dev.download(py, n, DT_F16), &want, DT_F16, 1e-3);
        }
    }

    /// NHWC GroupNorm statistics and the affine/SiLU epilogue against an FP64 reference, for
    /// groups larger and smaller than one workgroup, with and without weight/bias, on inputs
    /// with a large common offset.
    #[test]
    fn groupnorm_silu_matches_fp64_reference() {
        let Some(dev) = Dev::open() else { return };
        for (n, hw, c, groups, affine, act, offset) in [
            (2usize, 300usize, 12usize, 3usize, true, 1, 50.0f32),
            (3, 37, 15, 5, false, 0, 0.0),
        ] {
            let x: Vec<f32> = values(n * hw * c, 41, 2.0)
                .iter()
                .map(|v| v + offset)
                .collect();
            let x = round(&x, DT_BF16);
            let gw = values(c, 42, 1.0);
            let gb = values(c, 43, 1.0);
            let px = dev.upload(&x, DT_BF16);
            let (pw, pb) = (dev.upload(&gw, DT_F32), dev.upload(&gb, DT_F32));
            let py = dev.alloc(x.len() * 2);
            let (wp, bp) = if affine {
                (pw as *const f32, pb as *const f32)
            } else {
                (null(), null())
            };
            let eps = 1e-5f32;
            unsafe {
                dk_groupnorm_silu_nhwc_bf16(
                    px as _,
                    wp,
                    bp,
                    py as _,
                    n as i32,
                    hw as i32,
                    c as i32,
                    groups as i32,
                    eps,
                    act,
                    dev.stream(),
                )
            };
            let cpg = c / groups;
            let mut want = vec![0f32; x.len()];
            for bi in 0..n {
                for g in 0..groups {
                    let idx: Vec<usize> = (0..hw)
                        .flat_map(|sp| (0..cpg).map(move |j| (bi * hw + sp) * c + g * cpg + j))
                        .collect();
                    let cnt = idx.len() as f64;
                    let mean = idx.iter().map(|&i| x[i] as f64).sum::<f64>() / cnt;
                    let var = idx
                        .iter()
                        .map(|&i| (x[i] as f64 - mean).powi(2))
                        .sum::<f64>()
                        / cnt;
                    for &i in &idx {
                        let ch = i % c;
                        let mut v = ((x[i] as f64 - mean) / (var + eps as f64).sqrt()) as f32;
                        if affine {
                            v = v * gw[ch] + gb[ch];
                        }
                        want[i] = if act != 0 { silu(v) } else { v };
                    }
                }
            }
            assert_close(&dev.download(py, x.len(), DT_BF16), &want, DT_BF16, 1e-4);
        }
    }

    /// NHWC 2-D im2col (full and row slice) and the Wan causal 3-D im2col (zero frames, cache
    /// frames, x frames, absent cache) against gathers from explicitly padded inputs.
    #[test]
    fn im2col_2d_and_causal_3d_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let s = dev.stream();

        let (n, h, w, c, kh, kw, sh, sw, pt, pl) = (2, 7, 5, 3, 3, 2, 2, 1, 1, 0);
        let (h_out, w_out) = (4, 5);
        let x = round(&values(n * h * w * c, 51, 2.0), DT_BF16);
        let px = dev.upload(&x, DT_BF16);
        let width = kh * kw * c;
        let mut want = Vec::new();
        for b in 0..n {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    for r in 0..kh {
                        for q in 0..kw {
                            let ih = (oh * sh + r) as i64 - pt as i64;
                            let iw = (ow * sw + q) as i64 - pl as i64;
                            for ch in 0..c {
                                let inside =
                                    (0..h as i64).contains(&ih) && (0..w as i64).contains(&iw);
                                want.push(if inside {
                                    x[((b * h + ih as usize) * w + iw as usize) * c + ch]
                                } else {
                                    0.0
                                });
                            }
                        }
                    }
                }
            }
        }
        let rows_total = n * h_out * w_out;
        let pcol = dev.alloc(rows_total * width * 2);
        unsafe {
            dk_im2col_2d_nhwc_bf16(
                px as _,
                pcol as _,
                n as i32,
                h as i32,
                w as i32,
                c as i32,
                h_out as i32,
                w_out as i32,
                kh as i32,
                kw as i32,
                sh as i32,
                sw as i32,
                pt as i32,
                pl as i32,
                s,
            )
        };
        assert_eq!(dev.download(pcol, rows_total * width, DT_BF16), want);
        let (off, cnt) = (7, 23);
        let pslice = dev.alloc(cnt * width * 2);
        unsafe {
            dk_im2col_2d_slice_nhwc_bf16(
                px as _,
                pslice as _,
                off as i64,
                cnt as i64,
                h as i32,
                w as i32,
                c as i32,
                h_out as i32,
                w_out as i32,
                kh as i32,
                kw as i32,
                sh as i32,
                sw as i32,
                pt as i32,
                pl as i32,
                s,
            )
        };
        assert_eq!(
            dev.download(pslice, cnt * width, DT_BF16),
            want[off * width..(off + cnt) * width]
        );

        let (b, t_x, t_cache, t_pad, h, w, c) = (2, 3, 2, 1, 5, 4, 3);
        let (kt, kh, kw, st, sh, sw, ph, pw) = (3, 3, 3, 1, 1, 2, 1, 1);
        let t_out = (t_pad + t_cache + t_x - kt) / st + 1;
        let (h_out, w_out) = (h, (w + 2 * pw - kw) / sw + 1);
        let frame = h * w * c;
        let x = round(&values(b * t_x * frame, 52, 2.0), DT_BF16);
        let cache = round(&values(b * t_cache * frame, 53, 2.0), DT_BF16);
        let (px, pc) = (dev.upload(&x, DT_BF16), dev.upload(&cache, DT_BF16));
        let width = kt * kh * kw * c;
        let (off, cnt) = (5, 60);
        let pcol = dev.alloc(cnt * width * 2);
        for with_cache in [true, false] {
            // Virtual frames per batch item: zeros, then cache (or zeros without one), then x.
            let virt = |bi: usize, tv: usize, ih: usize, iw: usize, ch: usize| -> f32 {
                let sp = (ih * w + iw) * c + ch;
                if tv < t_pad {
                    0.0
                } else if tv < t_pad + t_cache {
                    if with_cache {
                        cache[(bi * t_cache + tv - t_pad) * frame + sp]
                    } else {
                        0.0
                    }
                } else {
                    x[(bi * t_x + tv - t_pad - t_cache) * frame + sp]
                }
            };
            let mut want = Vec::new();
            for bi in 0..b {
                for ot in 0..t_out {
                    for oh in 0..h_out {
                        for ow in 0..w_out {
                            for a in 0..kt {
                                for r in 0..kh {
                                    for q in 0..kw {
                                        let ih = (oh * sh + r) as i64 - ph as i64;
                                        let iw = (ow * sw + q) as i64 - pw as i64;
                                        for ch in 0..c {
                                            let inside = (0..h as i64).contains(&ih)
                                                && (0..w as i64).contains(&iw);
                                            want.push(if inside {
                                                virt(bi, ot * st + a, ih as usize, iw as usize, ch)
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
            let pcache = if with_cache {
                pc as *const c_void
            } else {
                null()
            };
            unsafe {
                dk_wan_causal_im2col_3d_slice_bf16(
                    px as _,
                    t_x as i32,
                    pcache,
                    t_cache as i32,
                    pcol as _,
                    off as i64,
                    cnt as i64,
                    t_pad as i32,
                    h as i32,
                    w as i32,
                    c as i32,
                    t_out as i32,
                    h_out as i32,
                    w_out as i32,
                    kt as i32,
                    kh as i32,
                    kw as i32,
                    st as i32,
                    sh as i32,
                    sw as i32,
                    ph as i32,
                    pw as i32,
                    s,
                )
            };
            assert_eq!(
                dev.download(pcol, cnt * width, DT_BF16),
                want[off * width..(off + cnt) * width]
            );
        }
    }

    /// NCHW <-> NHWC in every dtype code, strided 2-D copies that leave the gaps untouched,
    /// nearest 2x upsampling, 2x2 average pooling with odd sizes, concatenation and both
    /// embedding broadcast modes with one, per-batch and repeated embedding rows.
    #[test]
    fn nhwc_conversions_pooling_and_embedding_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let s = dev.stream();

        let (n, c, hw) = (2, 5, 67);
        let x = values(n * c * hw, 61, 3.0);
        let py = dev.alloc(x.len() * 4);
        for (code, dt) in VAE3D_CODES {
            let px = dev.upload(&x, dt);
            unsafe {
                dk_nchw_to_nhwc_bf16(px as _, py as _, n as i32, c as i32, hw as i32, code, s)
            };
            let xr = round(&round(&x, dt), DT_BF16);
            let mut want = Vec::new();
            for b in 0..n {
                for sp in 0..hw {
                    for ch in 0..c {
                        want.push(xr[(b * c + ch) * hw + sp]);
                    }
                }
            }
            assert_eq!(
                dev.download(py, x.len(), DT_BF16),
                want,
                "nchw_to_nhwc code {code}"
            );

            let xb = round(&x, DT_BF16);
            let pnhwc = dev.upload(&xb, DT_BF16);
            unsafe {
                dk_nhwc_bf16_to_nchw(pnhwc as _, py as _, n as i32, c as i32, hw as i32, code, s)
            };
            let xo = round(&xb, dt);
            let mut want = Vec::new();
            for b in 0..n {
                for ch in 0..c {
                    for sp in 0..hw {
                        want.push(xo[(b * hw + sp) * c + ch]);
                    }
                }
            }
            assert_eq!(
                dev.download(py, x.len(), dt),
                want,
                "nhwc_to_nchw code {code}"
            );
        }

        let (bc, sc, cols) = (3, 4, 37);
        let (ss, sb, ds, db) = (40, 4 * 40 + 3, 42, 4 * 42 + 1);
        let src = round(&values(bc * sb, 62, 2.0), DT_BF16);
        let psrc = dev.upload(&src, DT_BF16);
        let mut want = vec![7.0f32; bc * db];
        let pdst = dev.upload(&want, DT_BF16);
        unsafe {
            dk_copy_2d_strided_bf16(
                psrc as _,
                sb as i64,
                ss as i64,
                pdst as _,
                db as i64,
                ds as i64,
                bc as i32,
                sc as i32,
                cols as i32,
                s,
            )
        };
        for b in 0..bc {
            for r in 0..sc {
                want[b * db + r * ds..b * db + r * ds + cols]
                    .copy_from_slice(&src[b * sb + r * ss..b * sb + r * ss + cols]);
            }
        }
        assert_eq!(dev.download(pdst, want.len(), DT_BF16), want);

        let (n, h, w, c) = (2, 3, 5, 7);
        let x = round(&values(n * h * w * c, 63, 2.0), DT_BF16);
        let px = dev.upload(&x, DT_BF16);
        let pup = dev.alloc(x.len() * 4 * 2);
        unsafe {
            dk_upsample2x_nearest_nhwc_bf16(
                px as _, pup as _, n as i32, h as i32, w as i32, c as i32, s,
            )
        };
        let mut want = Vec::new();
        for b in 0..n {
            for oh in 0..2 * h {
                for ow in 0..2 * w {
                    let at = ((b * h + oh / 2) * w + ow / 2) * c;
                    want.extend_from_slice(&x[at..at + c]);
                }
            }
        }
        assert_eq!(dev.download(pup, want.len(), DT_BF16), want);

        let (n, h, w, c) = (2, 7, 6, 5);
        let x = round(&values(n * h * w * c, 64, 2.0), DT_BF16);
        let px = dev.upload(&x, DT_BF16);
        let ppool = dev.alloc(x.len() * 2);
        unsafe {
            dk_avgpool2x_nhwc_bf16(
                px as _, ppool as _, n as i32, h as i32, w as i32, c as i32, s,
            )
        };
        let at = |b: usize, y: usize, xx: usize, ch: usize| x[((b * h + y) * w + xx) * c + ch];
        let mut want = Vec::new();
        for b in 0..n {
            for oh in 0..h / 2 {
                for ow in 0..w / 2 {
                    for ch in 0..c {
                        let (y, xx) = (2 * oh, 2 * ow);
                        let sum = at(b, y, xx, ch)
                            + at(b, y, xx + 1, ch)
                            + at(b, y + 1, xx, ch)
                            + at(b, y + 1, xx + 1, ch);
                        want.push(sum / 4.0);
                    }
                }
            }
        }
        assert_close(
            &dev.download(ppool, want.len(), DT_BF16),
            &want,
            DT_BF16,
            0.0,
        );

        let (rows_n, ca, cb) = (13, 3, 5);
        let a = round(&values(rows_n * ca, 65, 2.0), DT_BF16);
        let bb = round(&values(rows_n * cb, 66, 2.0), DT_BF16);
        let (pa, pb) = (dev.upload(&a, DT_BF16), dev.upload(&bb, DT_BF16));
        let pcat = dev.alloc(rows_n * (ca + cb) * 2);
        unsafe {
            dk_concat_last_dim_bf16(
                pa as _,
                ca as i32,
                pb as _,
                cb as i32,
                pcat as _,
                rows_n as i64,
                s,
            )
        };
        let want: Vec<f32> = (0..rows_n)
            .flat_map(|r| {
                a[r * ca..(r + 1) * ca]
                    .iter()
                    .chain(&bb[r * cb..(r + 1) * cb])
                    .copied()
            })
            .collect();
        assert_eq!(dev.download(pcat, want.len(), DT_BF16), want);

        let (n, hw, c) = (4, 9, 6);
        let hv = round(&values(n * hw * c, 67, 2.0), DT_BF16);
        for (n_emb, scale_shift) in [(1, 0), (4, 1), (2, 1), (2, 0)] {
            let width = if scale_shift != 0 { 2 * c } else { c };
            let emb = round(&values(n_emb * width, 68 + n_emb as u64, 1.0), DT_BF16);
            let pe = dev.upload(&emb, DT_BF16);
            let ph = dev.upload(&hv, DT_BF16);
            unsafe {
                dk_add_emb_nhwc_bf16(
                    ph as _,
                    pe as _,
                    n as i32,
                    n_emb as i32,
                    hw as i32,
                    c as i32,
                    scale_shift,
                    s,
                )
            };
            let want: Vec<f32> = hv
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let (b, ch) = (i / (hw * c), i % c);
                    // Each embedding row covers n / n_emb consecutive batch items.
                    let e = &emb[(b / (n / n_emb)) * width..];
                    if scale_shift != 0 {
                        silu(v * (1.0 + e[ch]) + e[c + ch])
                    } else {
                        v + e[ch]
                    }
                })
                .collect();
            assert_close(&dev.download(ph, want.len(), DT_BF16), &want, DT_BF16, 1e-6);
        }
    }

    /// Flux/Wan/NextDiT patchify (wrapping partial patches, both feature orders, every input
    /// dtype), the 2-D FP32 patchify, unpatchify with a padded batch stride, the Wan VAE
    /// (c r q) patchify pair, time interleave, AvgDown3D and DupUp3D (first chunk, residual add).
    #[test]
    fn patchify_and_wan_resampling_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let s = dev.stream();

        let (b, c, f, h, w, pt, ph, pw) = (2, 3, 3, 5, 6, 2, 2, 4);
        let (fp, hp, wp) = (2, 3, 2);
        let x = values(b * c * f * h * w, 71, 2.0);
        let feat = c * pt * ph * pw;
        let n_out = b * fp * hp * wp * feat;
        let pout = dev.alloc(n_out * 2);
        for (code, dt) in VAE3D_CODES {
            let xr = round(&x, dt);
            let px = dev.upload(&x, dt);
            for inner in [0, 1] {
                unsafe {
                    if inner == 0 && code != 2 {
                        dk_patchify_3d_to_bf16(
                            px as _, pout as _, b as i32, c as i32, f as i32, h as i32, w as i32,
                            pt as i32, ph as i32, pw as i32, code, s,
                        )
                    } else {
                        dk_patchify_3d_ex_to_bf16(
                            px as _, pout as _, b as i32, c as i32, f as i32, h as i32, w as i32,
                            pt as i32, ph as i32, pw as i32, inner, code, s,
                        )
                    }
                };
                let at = |bi: usize, ch: usize, ft: usize, hh: usize, ww: usize| {
                    xr[(((bi * c + ch) * f + ft % f) * h + hh % h) * w + ww % w]
                };
                let mut want = Vec::new();
                for bi in 0..b {
                    for (tf, th, tw) in (0..fp).flat_map(|a| {
                        (0..hp).flat_map(move |bb| (0..wp).map(move |cc| (a, bb, cc)))
                    }) {
                        let taps: Vec<(usize, usize, usize)> = (0..pt)
                            .flat_map(|a| {
                                (0..ph).flat_map(move |bb| (0..pw).map(move |cc| (a, bb, cc)))
                            })
                            .collect();
                        let mut push = |ch: usize, (a, r, q): (usize, usize, usize)| {
                            want.push(at(bi, ch, tf * pt + a, th * ph + r, tw * pw + q))
                        };
                        if inner == 0 {
                            for ch in 0..c {
                                taps.iter().for_each(|&t| push(ch, t));
                            }
                        } else {
                            for &t in &taps {
                                (0..c).for_each(|ch| push(ch, t));
                            }
                        }
                    }
                }
                let want = round(&want, DT_BF16);
                assert_eq!(
                    dev.download(pout, n_out, DT_BF16),
                    want,
                    "patchify code {code} inner {inner}"
                );
            }
        }

        let (b2, c2, h2, w2, p2) = (2, 3, 7, 9, 2);
        let x = values(b2 * c2 * h2 * w2, 72, 2.0);
        let px = dev.upload(&x, DT_F32);
        let n2 = b2 * 3 * 4 * c2 * p2 * p2;
        let p2out = dev.alloc(n2 * 4);
        unsafe {
            dk_patchify_2d_nchw_f32(
                px as _, p2out as _, b2 as i32, c2 as i32, h2 as i32, w2 as i32, p2 as i32, s,
            )
        };
        let mut want = Vec::new();
        for bi in 0..b2 {
            for th in 0..3 {
                for tw in 0..4 {
                    for ch in 0..c2 {
                        for r in 0..p2 {
                            for q in 0..p2 {
                                want.push(
                                    x[((bi * c2 + ch) * h2 + th * p2 + r) * w2 + tw * p2 + q],
                                );
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(dev.download(p2out, n2, DT_F32), want);

        // Unpatchify reads token (f/pt, h/ph, w/pw) of a batch row padded to `stride` elements.
        let stride = fp * hp * wp * feat + 10;
        let tokens = round(&values(b * stride, 73, 2.0), DT_BF16);
        let ptok = dev.upload(&tokens, DT_BF16);
        let n_vid = b * c * f * h * w;
        let pvid = dev.alloc(n_vid * 4);
        for (code, dt) in VAE3D_CODES {
            for inner in [0, 1] {
                unsafe {
                    dk_unpatchify_3d_from_bf16(
                        ptok as _,
                        stride as i64,
                        pvid as _,
                        b as i32,
                        c as i32,
                        f as i32,
                        h as i32,
                        w as i32,
                        pt as i32,
                        ph as i32,
                        pw as i32,
                        inner,
                        code,
                        s,
                    )
                };
                let mut want = Vec::new();
                for bi in 0..b {
                    for ch in 0..c {
                        for ft in 0..f {
                            for hh in 0..h {
                                for ww in 0..w {
                                    let tok = ((ft / pt) * hp + hh / ph) * wp + ww / pw;
                                    let tap = ((ft % pt) * ph + hh % ph) * pw + ww % pw;
                                    let fe = if inner != 0 {
                                        tap * c + ch
                                    } else {
                                        ch * pt * ph * pw + tap
                                    };
                                    want.push(tokens[bi * stride + tok * feat + fe]);
                                }
                            }
                        }
                    }
                }
                assert_eq!(
                    dev.download(pvid, n_vid, dt),
                    round(&want, dt),
                    "unpatchify code {code} inner {inner}"
                );
            }
        }

        // Wan VAE patchify: [B, C, T, H, W] -> [B, T, H/p, W/p, (c, r = w % p, q = h % p)].
        let (b, c, t, h, w, p) = (2, 3, 2, 6, 4, 2);
        let x = values(b * c * t * h * w, 74, 2.0);
        let n_w = x.len();
        let pwo = dev.alloc(n_w * 4);
        for (code, dt) in VAE3D_CODES {
            let px = dev.upload(&x, dt);
            unsafe {
                dk_wan_ncthw_to_nthwc_patchify_bf16(
                    px as _, pwo as _, b as i32, c as i32, t as i32, h as i32, w as i32, p as i32,
                    code, s,
                )
            };
            let xr = round(&x, dt);
            let mut want = Vec::new();
            for bi in 0..b {
                for ti in 0..t {
                    for th in 0..h / p {
                        for tw in 0..w / p {
                            for ch in 0..c {
                                for r in 0..p {
                                    for q in 0..p {
                                        want.push(
                                            xr[(((bi * c + ch) * t + ti) * h + th * p + q) * w
                                                + tw * p
                                                + r],
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(
                dev.download(pwo, n_w, DT_BF16),
                round(&want, DT_BF16),
                "wan patchify code {code}"
            );

            let lat = round(&values(n_w, 75, 2.0), DT_BF16);
            let plat = dev.upload(&lat, DT_BF16);
            unsafe {
                dk_wan_nthwc_unpatchify_to_ncthw(
                    plat as _,
                    pwo as _,
                    b as i32,
                    c as i32,
                    t as i32,
                    (h / p) as i32,
                    (w / p) as i32,
                    p as i32,
                    code,
                    s,
                )
            };
            let mut want = Vec::new();
            for bi in 0..b {
                for ch in 0..c {
                    for ti in 0..t {
                        for hh in 0..h {
                            for ww in 0..w {
                                let pix = ((bi * t + ti) * (h / p) + hh / p) * (w / p) + ww / p;
                                want.push(lat[pix * c * p * p + (ch * p + ww % p) * p + hh % p]);
                            }
                        }
                    }
                }
            }
            assert_eq!(
                dev.download(pwo, n_w, dt),
                round(&want, dt),
                "wan unpatchify code {code}"
            );
        }

        let (b, t_in, hw, c) = (2, 3, 5, 4);
        let x = round(&values(b * t_in * hw * 2 * c, 76, 2.0), DT_BF16);
        let px = dev.upload(&x, DT_BF16);
        let pt2 = dev.alloc(x.len() * 2);
        unsafe {
            dk_wan_time_upsample2x_interleave_bf16(
                px as _,
                pt2 as _,
                b as i32,
                t_in as i32,
                hw as i32,
                c as i32,
                s,
            )
        };
        let mut want = Vec::new();
        for bi in 0..b {
            for ti in 0..t_in {
                for half in 0..2 {
                    for sp in 0..hw {
                        let at = ((bi * t_in + ti) * hw + sp) * 2 * c + half * c;
                        want.extend_from_slice(&x[at..at + c]);
                    }
                }
            }
        }
        assert_eq!(dev.download(pt2, want.len(), DT_BF16), want);

        // AvgDown3D: front zero pad T to a multiple of ft, fold (ci, ft, fs, fs) into channels,
        // average consecutive groups of `group` folded channels.
        let (b, t_in, h, w, c_in, c_out, ft, fs) = (2, 3, 4, 6, 4, 8, 2, 2);
        let pad = 1;
        let (t_o, h_o, w_o) = ((t_in + pad) / ft, h / fs, w / fs);
        let group = c_in * ft * fs * fs / c_out;
        let x = round(&values(b * t_in * h * w * c_in, 77, 2.0), DT_BF16);
        let px = dev.upload(&x, DT_BF16);
        let n_o = b * t_o * h_o * w_o * c_out;
        let prev = round(&values(n_o, 78, 1.0), DT_BF16);
        for add in [0, 1] {
            let pd = dev.upload(&prev, DT_BF16);
            unsafe {
                dk_wan_avg_down_3d_bf16(
                    px as _,
                    pd as _,
                    b as i32,
                    t_in as i32,
                    h as i32,
                    w as i32,
                    c_in as i32,
                    c_out as i32,
                    ft as i32,
                    fs as i32,
                    add,
                    s,
                )
            };
            let mut acc = vec![0f32; n_o];
            for bi in 0..b {
                for ot in 0..t_o {
                    for oh in 0..h_o {
                        for ow in 0..w_o {
                            let o = ((bi * t_o + ot) * h_o + oh) * w_o + ow;
                            for ci in 0..c_in {
                                for a in 0..ft {
                                    for r in 0..fs {
                                        for q in 0..fs {
                                            let tp = ot * ft + a;
                                            if tp < pad {
                                                continue;
                                            }
                                            let v = x[(((bi * t_in + tp - pad) * h + oh * fs + r)
                                                * w
                                                + ow * fs
                                                + q)
                                                * c_in
                                                + ci];
                                            let flat = ((ci * ft + a) * fs + r) * fs + q;
                                            acc[o * c_out + flat / group] += v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let want: Vec<f32> = acc
                .iter()
                .zip(&prev)
                .map(|(&v, &d)| v / group as f32 + if add != 0 { d } else { 0.0 })
                .collect();
            assert_close(&dev.download(pd, n_o, DT_BF16), &want, DT_BF16, 1e-6);
        }

        // DupUp3D: repeat channels, unfold (co, ft, fs, fs) into T/H/W, drop ft - 1 leading
        // frames on the first chunk.
        let (b, t_in, h, w, c_in, c_out, ft, fs) = (2, 2, 3, 2, 8, 4, 2, 2);
        let rep = c_out * ft * fs * fs / c_in;
        let x = round(&values(b * t_in * h * w * c_in, 79, 2.0), DT_BF16);
        let px = dev.upload(&x, DT_BF16);
        for (first, add) in [(0, 0), (1, 1)] {
            let skip = if first != 0 { ft - 1 } else { 0 };
            let (t_o, h_o, w_o) = (t_in * ft - skip, h * fs, w * fs);
            let n_o = b * t_o * h_o * w_o * c_out;
            let prev = round(&values(n_o, 80, 1.0), DT_BF16);
            let pd = dev.upload(&prev, DT_BF16);
            unsafe {
                dk_wan_dup_up_3d_bf16(
                    px as _,
                    pd as _,
                    b as i32,
                    t_in as i32,
                    h as i32,
                    w as i32,
                    c_in as i32,
                    c_out as i32,
                    ft as i32,
                    fs as i32,
                    first,
                    add,
                    s,
                )
            };
            let mut want = vec![f32::NAN; n_o];
            for bi in 0..b {
                for it in 0..t_in {
                    for ih in 0..h {
                        for iw in 0..w {
                            for flat in 0..c_out * ft * fs * fs {
                                let (co, rem) = (flat / (ft * fs * fs), flat % (ft * fs * fs));
                                let (a, r, q) = (rem / (fs * fs), (rem / fs) % fs, rem % fs);
                                let Some(to) = (it * ft + a).checked_sub(skip) else {
                                    continue;
                                };
                                let o = (((bi * t_o + to) * h_o + ih * fs + r) * w_o + iw * fs + q)
                                    * c_out
                                    + co;
                                let v =
                                    x[(((bi * t_in + it) * h + ih) * w + iw) * c_in + flat / rep];
                                want[o] = v + if add != 0 { prev[o] } else { 0.0 };
                            }
                        }
                    }
                }
            }
            assert_close(&dev.download(pd, n_o, DT_BF16), &want, DT_BF16, 1e-6);
        }
    }

    /// LTX-2 audio patchify pair and the HunyuanVideo 1.5 video/audio packing pairs (with the
    /// zero fill past odd edges and the negated inverse) in every dtype code.
    #[test]
    fn ltx_and_hunyuan_packing_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let s = dev.stream();
        let aud_t = 7;
        let a = values(8 * aud_t * 16, 81, 2.0);
        let ab = round(&a, DT_BF16);
        let (vid_t, vh, vw) = (2, 5, 7);
        let (hp, wp) = (3, 4);
        let v = values(24 * vid_t * vh * vw, 82, 2.0);
        let packed = values(vid_t * hp * wp * 96, 83, 2.0);
        let at = 9;
        let ha = values(64 * at, 84, 2.0);
        let out = dev.alloc(8192 * 4);
        for (code, dt) in KERNEL_CODES {
            let pa = dev.upload(&a, dt);
            unsafe { dk_ltx_audio_patchify_to_bf16(pa as _, out as _, aud_t as i64, code, s) };
            let ar = round(&a, dt);
            let want: Vec<f32> = (0..aud_t)
                .flat_map(|t| (0..8).flat_map(move |c| (0..16).map(move |f| (c, t, f))))
                .map(|(c, t, f)| ar[(c * aud_t + t) * 16 + f])
                .collect();
            assert_eq!(
                dev.download(out, want.len(), DT_BF16),
                round(&want, DT_BF16),
                "ltx patchify {code}"
            );

            let pab = dev.upload(&ab, DT_BF16);
            unsafe { dk_ltx_audio_unpatchify_from_bf16(pab as _, out as _, aud_t as i64, code, s) };
            let want: Vec<f32> = (0..8)
                .flat_map(|c| (0..aud_t).flat_map(move |t| (0..16).map(move |f| (c, t, f))))
                .map(|(c, t, f)| ab[t * 128 + c * 16 + f])
                .collect();
            assert_eq!(
                dev.download(out, want.len(), dt),
                round(&want, dt),
                "ltx unpatchify {code}"
            );

            let pv = dev.upload(&v, dt);
            unsafe {
                dk_h3_patchify_video_to_f32(
                    pv as _,
                    out as _,
                    vid_t as i32,
                    vh as i32,
                    vw as i32,
                    code,
                    s,
                )
            };
            let vr = round(&v, dt);
            let mut want = Vec::new();
            for t in 0..vid_t {
                for y in 0..hp {
                    for x in 0..wp {
                        for c in 0..24 {
                            for p in 0..2 {
                                for q in 0..2 {
                                    let (yy, xx) = (2 * y + p, 2 * x + q);
                                    want.push(if yy < vh && xx < vw {
                                        vr[((c * vid_t + t) * vh + yy) * vw + xx]
                                    } else {
                                        0.0
                                    });
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(
                dev.download(out, want.len(), DT_F32),
                want,
                "h3 patchify {code}"
            );

            let pp = dev.upload(&packed, DT_F32);
            unsafe {
                dk_h3_unpatchify_neg_video_from_f32(
                    pp as _,
                    out as _,
                    vid_t as i32,
                    vh as i32,
                    vw as i32,
                    code,
                    s,
                )
            };
            let mut want = Vec::new();
            for c in 0..24 {
                for t in 0..vid_t {
                    for y in 0..vh {
                        for x in 0..vw {
                            let row = (t * hp + y / 2) * wp + x / 2;
                            want.push(-packed[row * 96 + (c * 2 + y % 2) * 2 + x % 2]);
                        }
                    }
                }
            }
            assert_eq!(
                dev.download(out, want.len(), dt),
                round(&want, dt),
                "h3 unpatchify {code}"
            );

            let pha = dev.upload(&ha, dt);
            unsafe { dk_h3_pack_audio_to_f32(pha as _, out as _, at as i32, code, s) };
            let hr = round(&ha, dt);
            let want: Vec<f32> = (0..2)
                .flat_map(|ch| (0..at).flat_map(move |t| (0..32).map(move |c| (ch, t, c))))
                .map(|(ch, t, c)| hr[(c * 2 + ch) * at + t])
                .collect();
            assert_eq!(
                dev.download(out, want.len(), DT_F32),
                want,
                "h3 pack audio {code}"
            );

            let phf = dev.upload(&ha, DT_F32);
            unsafe { dk_h3_unpack_neg_audio_from_f32(phf as _, out as _, at as i32, code, s) };
            let want: Vec<f32> = (0..32)
                .flat_map(|c| (0..2).flat_map(move |ch| (0..at).map(move |t| (c, ch, t))))
                .map(|(c, ch, t)| -ha[(ch * at + t) * 32 + c])
                .collect();
            assert_eq!(
                dev.download(out, want.len(), dt),
                round(&want, dt),
                "h3 unpack audio {code}"
            );
        }
    }
}
