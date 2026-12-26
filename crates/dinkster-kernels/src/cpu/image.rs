//! CPU entries for convolutional models and CLIP-style text encoders: layout changes between
//! NCHW and NHWC, GroupNorm, the column matrix of a convolution, LayerNorm, pointwise
//! activations and masked attention.
//!
//! Activations are BF16 in NHWC, `[n, h * w, c]`, as on CUDA.

use super::*;

#[inline(always)]
fn half_to_f32(x: u16) -> f32 {
    half::f16::from_bits(x).to_f32()
}

#[inline(always)]
fn f32_to_half(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

/// `erf(x)`, from the series `2 / sqrt(pi) * exp(-x^2) * sum(2^n x^(2n+1) / (2n+1)!!)`, whose
/// terms all have one sign. Past `|x| = 4` the result rounds to one in FP32.
fn erf(x: f32) -> f32 {
    let x = x as f64;
    if x.abs() >= 4.0 {
        return x.signum() as f32;
    }
    let x2 = 2.0 * x * x;
    let (mut term, mut sum, mut n) = (x, x, 0.0f64);
    while term.abs() > 1e-11 * sum.abs() {
        n += 1.0;
        term *= x2 / (2.0 * n + 1.0);
        sum += term;
    }
    (std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp() * sum) as f32
}

#[inline(always)]
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// `out[i] = f(x[i])` over `n` BF16 elements; `x` and `out` may be the same address.
unsafe fn map_bf16(x: *const c_void, out: *mut c_void, n: i64, f: impl Fn(f32) -> f32 + Sync + Send) {
    if n <= 0 {
        return;
    }
    let n = n as usize;
    let (x, out) = (SharedConst(x as *const u16), Shared(out as *mut u16));
    for_each_run(n, 4096, n * 8, move |first, count| {
        let (x, out) = (x, out);
        for i in first..first + count {
            *out.0.add(i) = to_bf(f(bf(*x.0.add(i))));
        }
    });
}

pub(crate) unsafe fn dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, _stream: *mut c_void) {
    map_bf16(x, y, n, silu);
}

pub(crate) unsafe fn dk_relu_bf16(x: *const c_void, y: *mut c_void, n: i64, _stream: *mut c_void) {
    map_bf16(x, y, n, |v| v.max(0.0));
}

pub(crate) unsafe fn dk_accum_modulated_control_bf16(
    src: *const c_void, src_stride: i64, dst: *mut c_void, dst_stride: i64, offset: i64,
    scales: *const f32, weights: *const f32, block: i32, scalar: f32, mask: *const f32,
    lanes: i32, src_b: i32, frames: i32, h: i32, w: i32, c: i32,
    mf: i32, mh: i32, mw: i32, accumulate: i32, _stream: *mut c_void,
) {
    if lanes <= 0 || frames <= 0 || h <= 0 || w <= 0 || c <= 0 {
        return;
    }
    let weight = if weights.is_null() { scalar } else { *weights.add(block as usize) };
    let (h, w, c, frames) = (h as usize, w as usize, c as usize, frames as usize);
    let tokens = frames * h * w;
    let (src, dst) = (SharedConst(src as *const u16), Shared(dst as *mut u16));
    let (scales, mask) = (SharedConst(scales), SharedConst(mask));
    let total = lanes as usize * tokens;
    for_each_run(total, 16, total * c, move |first, count| {
        let (src, dst, scales, mask) = (src, dst, scales, mask);
        for p in first..first + count {
            let (lane, tok) = (p / tokens, p % tokens);
            let frame = tok / (h * w);
            let mut scale = weight;
            if !scales.0.is_null() {
                scale *= *scales.0.add(lane * frames + frame);
            }
            if !mask.0.is_null() && mf > 0 && mh > 0 && mw > 0 {
                let (mh, mw) = (mh as usize, mw as usize);
                let plane = mask.0.add((frame % mf as usize) * mh * mw);
                // Sample at pixel centers, clamping the border as in CUDA.
                let axis = |i: usize, from: usize, to: usize| {
                    let v = ((i as f32 + 0.5) * (from as f32 / to as f32) - 0.5).max(0.0);
                    let lo = (v as usize).min(from - 1);
                    (lo, (lo + 1).min(from - 1), v - lo as f32)
                };
                let (x0, x1, dx) = axis(tok % w, mw, w);
                let (y0, y1, dy) = axis(tok / w % h, mh, h);
                let row = |y| {
                    let a = *plane.add(y * mw + x0);
                    a + dx * (*plane.add(y * mw + x1) - a)
                };
                let top = row(y0);
                scale *= top + dy * (row(y1) - top);
            }
            if accumulate != 0 && scale == 0.0 {
                continue;
            }
            let input = src.0.add((lane % src_b.max(1) as usize) * src_stride as usize + tok * c);
            let output = dst.0.add(lane * dst_stride as usize + (offset as usize + tok) * c);
            for k in 0..c {
                let value = scale * bf(*input.add(k));
                *output.add(k) = to_bf(if accumulate != 0 { value + bf(*output.add(k)) } else { value });
            }
        }
    });
}

pub(crate) unsafe fn dk_avgpool2x_nhwc_bf16(
    src: *const c_void, dst: *mut c_void, n: i32, h: i32, w: i32, c: i32, _stream: *mut c_void,
) {
    if n <= 0 || h < 2 || w < 2 || c <= 0 {
        return;
    }
    let (h, w, c) = (h as usize, w as usize, c as usize);
    let (src, dst) = (SharedConst(src as *const u16), Shared(dst as *mut u16));
    let pixels = n as usize * (h / 2) * (w / 2);
    for_each_run(pixels, 16, pixels * c * 4, move |first, count| {
        let (src, dst) = (src, dst);
        for p in first..first + count {
            let row = p / (w / 2);
            let y = row / (h / 2) * h + 2 * (row % (h / 2));
            let top = src.0.add((y * w + 2 * (p % (w / 2))) * c);
            let bottom = top.add(w * c);
            for k in 0..c {
                let a = bf(*top.add(k)) + bf(*top.add(c + k));
                let b = bf(*bottom.add(k)) + bf(*bottom.add(c + k));
                *dst.0.add(p * c + k) = to_bf((a + b) * 0.25);
            }
        }
    });
}

pub(crate) unsafe fn dk_quick_gelu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, _stream: *mut c_void) {
    map_bf16(x_bf16, out_bf16, n, |v| v / (1.0 + (-1.702 * v).exp()));
}

pub(crate) unsafe fn dk_gelu_exact_bf16(x: *const c_void, y: *mut c_void, n: i64, _stream: *mut c_void) {
    map_bf16(x, y, n, gelu_exact);
}

pub(crate) unsafe fn dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, _stream: *mut c_void) {
    map_bf16(x, y, n, gelu_tanh);
}

pub(crate) unsafe fn dk_flux_mlp_act_strided_bf16(
    src: *const c_void, src_stride: i64, dst: *mut c_void, dst_stride: i64,
    rows: i64, dim: i32, act_type: i32, _stream: *mut c_void,
) {
    if rows <= 0 || dim <= 0 {
        return;
    }
    let (rows, dim) = (rows as usize, dim as usize);
    let (src, dst) = (SharedConst(src as *const u16), Shared(dst as *mut u16));
    for_each_run(rows, 4, rows * dim * 8, move |first, count| {
        let (src, dst) = (src, dst);
        for r in first..first + count {
            let input = src.0.add(r * src_stride as usize);
            let output = dst.0.add(r * dst_stride as usize);
            for c in 0..dim {
                let x = bf(*input.add(c));
                *output.add(c) = to_bf(match act_type {
                    1 => silu(x) * bf(*input.add(dim + c)),
                    2 => silu(bf(*input.add(dim + c))) * x,
                    _ => gelu_tanh(x),
                });
            }
        }
    });
}

pub(crate) unsafe fn dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, _stream: *mut c_void) {
    if n <= 0 {
        return;
    }
    let n = n as usize;
    let (src, dst) = (SharedConst(src as *const u16), Shared(dst));
    for_each_run(n, 4096, n, move |first, count| {
        let (src, dst) = (src, dst);
        for i in first..first + count {
            *dst.0.add(i) = bf(*src.0.add(i));
        }
    });
}

/// `dst[c, r] = src[r, c]` as BF16. `dtype_code`: `0` FP32, `1` FP16, otherwise BF16.
pub(crate) unsafe fn dk_transpose_to_bf16(
    src: *const c_void,
    dst: *mut c_void,
    rows: i64,
    cols: i64,
    dtype_code: i32,
    _stream: *mut c_void,
) {
    if rows <= 0 || cols <= 0 {
        return;
    }
    let (rows, cols) = (rows as usize, cols as usize);
    let (src, dst) = (SharedConst(src as *const u8), Shared(dst as *mut u16));
    for_each_run(cols, 1, rows * cols, move |first, count| {
        let (src, dst) = (src, dst);
        for c in first..first + count {
            for r in 0..rows {
                let i = r * cols + c;
                let v = match dtype_code {
                    0 => to_bf(*(src.0 as *const f32).add(i)),
                    1 => to_bf(half_to_f32(*(src.0 as *const u16).add(i))),
                    _ => *(src.0 as *const u16).add(i),
                };
                *dst.0.add(c * rows + r) = v;
            }
        }
    });
}

/// `[n, c, hw]` to BF16 `[n, hw, c]`. `in_dtype_code`: `1` BF16, `2` FP16, otherwise FP32.
pub(crate) unsafe fn dk_nchw_to_nhwc_bf16(
    src: *const c_void,
    dst_bf16: *mut c_void,
    n: i32,
    c: i32,
    hw: i32,
    in_dtype_code: i32,
    _stream: *mut c_void,
) {
    if n <= 0 || c <= 0 || hw <= 0 {
        return;
    }
    let (n, c, hw) = (n as usize, c as usize, hw as usize);
    let (src, dst) = (SharedConst(src as *const u8), Shared(dst_bf16 as *mut u16));
    for_each_run(n * hw, 64, n * hw * c, move |first, count| {
        let (src, dst) = (src, dst);
        for row in first..first + count {
            let (b, sp) = (row / hw, row % hw);
            for ch in 0..c {
                let i = (b * c + ch) * hw + sp;
                *dst.0.add(row * c + ch) = match in_dtype_code {
                    1 => *(src.0 as *const u16).add(i),
                    2 => to_bf(half_to_f32(*(src.0 as *const u16).add(i))),
                    _ => to_bf(*(src.0 as *const f32).add(i)),
                };
            }
        }
    });
}

/// BF16 `[n, hw, c]` to `[n, c, hw]`. `out_dtype_code`: `1` BF16, `2` FP16, otherwise FP32.
pub(crate) unsafe fn dk_nhwc_bf16_to_nchw(
    src_bf16: *const c_void,
    dst: *mut c_void,
    n: i32,
    c: i32,
    hw: i32,
    out_dtype_code: i32,
    _stream: *mut c_void,
) {
    if n <= 0 || c <= 0 || hw <= 0 {
        return;
    }
    let (n, c, hw) = (n as usize, c as usize, hw as usize);
    let (src, dst) = (SharedConst(src_bf16 as *const u16), Shared(dst as *mut u8));
    for_each_run(n * c, 1, n * hw * c, move |first, count| {
        let (src, dst) = (src, dst);
        for plane in first..first + count {
            let (b, ch) = (plane / c, plane % c);
            for sp in 0..hw {
                let v = *src.0.add((b * hw + sp) * c + ch);
                let i = plane * hw + sp;
                match out_dtype_code {
                    1 => *(dst.0 as *mut u16).add(i) = v,
                    2 => *(dst.0 as *mut u16).add(i) = f32_to_half(bf(v)),
                    _ => *(dst.0 as *mut f32).add(i) = bf(v),
                }
            }
        }
    });
}

/// GroupNorm over `[n, hw, c]` with FP32 weight and bias, either of which may be null, then
/// SiLU when `apply_silu` is set. Mean and variance are summed in FP64.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_groupnorm_silu_nhwc_bf16(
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
    _stream: *mut c_void,
) {
    if n <= 0 || num_groups <= 0 || hw <= 0 || c <= 0 {
        return;
    }
    let (n, hw, c, groups) = (n as usize, hw as usize, c as usize, num_groups as usize);
    let per = c / groups;
    let (x, out) = (SharedConst(x_bf16 as *const u16), Shared(out_bf16 as *mut u16));
    let (w, b) = (SharedConst(w_f32), SharedConst(b_f32));
    for_each_run(n * groups, 1, n * hw * c * 4, move |first, count| {
        let (x, out, w, b) = (x, out, w, b);
        for ng in first..first + count {
            let (bi, g) = (ng / groups, ng % groups);
            let c0 = g * per;
            let base = bi * hw * c + c0;
            let (mut sum, mut sq) = (0.0f64, 0.0f64);
            for sp in 0..hw {
                let row = std::slice::from_raw_parts(x.0.add(base + sp * c), per);
                let (mut s, mut q) = (0.0f32, 0.0f32);
                for &v in row {
                    let v = bf(v);
                    s += v;
                    q += v * v;
                }
                sum += s as f64;
                sq += q as f64;
            }
            let elems = (hw * per) as f64;
            let mean_d = sum / elems;
            let mean = mean_d as f32;
            let var = (sq / elems - mean_d * mean_d).max(0.0) as f32;
            let inv_std = 1.0 / (var + eps).sqrt();
            for sp in 0..hw {
                let xr = x.0.add(base + sp * c);
                let or = out.0.add(base + sp * c);
                for k in 0..per {
                    let mut y = (bf(*xr.add(k)) - mean) * inv_std;
                    if !w.0.is_null() {
                        y *= *w.0.add(c0 + k);
                    }
                    if !b.0.is_null() {
                        y += *b.0.add(c0 + k);
                    }
                    if apply_silu != 0 {
                        y = silu(y);
                    }
                    *or.add(k) = to_bf(y);
                }
            }
        }
    });
}

/// Rows `row_offset..row_offset + row_count` of the column matrix of a convolution over
/// `[n, h_in, w_in, c_in]`: one row an output pixel, `kh * kw * c_in` wide, zero where the
/// kernel reaches outside the image.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_im2col_2d_slice_nhwc_bf16(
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
    _stream: *mut c_void,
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
        _stream,
    );
}

/// Gather temporal taps from the virtual sequence [zero padding, cached frames, input].
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_wan_causal_im2col_3d_slice_bf16(
    x_bf16: *const c_void,
    t_x: i32,
    cache_bf16: *const c_void,
    t_cache: i32,
    col_bf16: *mut c_void,
    row_offset: i64,
    row_count: i64,
    front: i32,
    h_in: i32,
    w_in: i32,
    c_in: i32,
    t_out: i32,
    h_out: i32,
    w_out: i32,
    kt: i32,
    kh: i32,
    kw: i32,
    stride_t: i32,
    stride_h: i32,
    stride_w: i32,
    pad_top: i32,
    pad_left: i32,
    _stream: *mut c_void,
) {
    if row_count <= 0 || t_out <= 0 || h_out <= 0 || w_out <= 0 || c_in <= 0 || kt <= 0 || kh <= 0 || kw <= 0 {
        return;
    }
    let (rows, c) = (row_count as usize, c_in as usize);
    let width = (kt * kh * kw) as usize * c;
    let cache = SharedConst(cache_bf16 as *const u16);
    let (x, col) = (SharedConst(x_bf16 as *const u16), Shared(col_bf16 as *mut u16));
    for_each_run(rows, 16, rows * width, move |first, count| {
        let (x, col, cache) = (x, col, cache);
        for row in first..first + count {
            let pix = row_offset + row as i64;
            let ow = (pix % w_out as i64) as i32;
            let rem = pix / w_out as i64;
            let oh = (rem % h_out as i64) as i32;
            let frame = rem / h_out as i64;
            let b = frame / t_out as i64;
            let t = (frame % t_out as i64) as i32 * stride_t - front;
            let mut dst = col.0.add(row * width);
            for tap in t..t + kt {
                let (base, index) = if tap >= 0 && tap < t_cache && !cache.0.is_null() {
                    (cache.0, b * t_cache as i64 + tap as i64)
                } else if tap >= t_cache && tap - t_cache < t_x {
                    (x.0, b * t_x as i64 + (tap - t_cache) as i64)
                } else {
                    let plane = (kh * kw) as usize * c;
                    std::ptr::write_bytes(dst, 0, plane);
                    dst = dst.add(plane);
                    continue;
                };
                for r in 0..kh {
                    let ih = oh * stride_h - pad_top + r;
                    for s in 0..kw {
                        let iw = ow * stride_w - pad_left + s;
                        if (ih as u32) < h_in as u32 && (iw as u32) < w_in as u32 {
                            let src = base.add(
                                ((index as usize * h_in as usize + ih as usize) * w_in as usize + iw as usize) * c,
                            );
                            std::ptr::copy_nonoverlapping(src, dst, c);
                        } else {
                            std::ptr::write_bytes(dst, 0, c);
                        }
                        dst = dst.add(c);
                    }
                }
            }
        }
    });
}

/// `y[r, c] = round(y[r, c] + bias[c] + resid_scale * resid[r, c])`; bias and residual may
/// be null.
pub(crate) unsafe fn dk_bias_add_residual_bf16(
    y_bf16: *mut c_void,
    bias_f32: *const f32,
    resid_bf16: *const c_void,
    rows: i64,
    cols: i32,
    resid_scale: f32,
    _stream: *mut c_void,
) {
    if rows <= 0 || cols <= 0 {
        return;
    }
    let (rows, cols) = (rows as usize, cols as usize);
    let (y, bias, resid) = (Shared(y_bf16 as *mut u16), SharedConst(bias_f32), SharedConst(resid_bf16 as *const u16));
    for_each_run(rows, 16, rows * cols, move |first, count| {
        let (y, bias, resid) = (y, bias, resid);
        for r in first..first + count {
            for c in 0..cols {
                let i = r * cols + c;
                let mut v = bf(*y.0.add(i));
                if !bias.0.is_null() {
                    v += *bias.0.add(c);
                }
                if !resid.0.is_null() {
                    v = resid_scale.mul_add(bf(*resid.0.add(i)), v);
                }
                *y.0.add(i) = to_bf(v);
            }
        }
    });
}

/// Adds an embedding `[n_emb, c]` to every pixel of `[n, hw, c]`, or with `is_scale_shift`
/// applies `silu(h * (1 + scale) + shift)` from an embedding `[n_emb, 2 * c]`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_add_emb_nhwc_bf16(
    h_bf16: *mut c_void,
    emb_bf16: *const c_void,
    n: i32,
    n_emb: i32,
    hw: i32,
    c: i32,
    is_scale_shift: i32,
    _stream: *mut c_void,
) {
    if n <= 0 || hw <= 0 || c <= 0 {
        return;
    }
    let (n, hw, c) = (n as usize, hw as usize, c as usize);
    let n_emb = n_emb.max(0) as usize;
    let (h, emb) = (Shared(h_bf16 as *mut u16), SharedConst(emb_bf16 as *const u16));
    for_each_run(n * hw, 64, n * hw * c, move |first, count| {
        let (h, emb) = (h, emb);
        for row in first..first + count {
            let b = row / hw;
            let eb = if n_emb <= 1 {
                0
            } else if n_emb == n {
                b
            } else {
                b * n_emb / n
            };
            let hr = h.0.add(row * c);
            if is_scale_shift != 0 {
                let e = emb.0.add(eb * 2 * c);
                for ch in 0..c {
                    let v = bf(*hr.add(ch)).mul_add(1.0 + bf(*e.add(ch)), bf(*e.add(c + ch)));
                    *hr.add(ch) = to_bf(silu(v));
                }
            } else {
                let e = emb.0.add(eb * c);
                for ch in 0..c {
                    *hr.add(ch) = to_bf(bf(*hr.add(ch)) + bf(*e.add(ch)));
                }
            }
        }
    });
}

/// `[n, h_in, w_in, c]` to `[n, 2 * h_in, 2 * w_in, c]`, each pixel repeated.
pub(crate) unsafe fn dk_upsample2x_nearest_nhwc_bf16(
    src_bf16: *const c_void,
    dst_bf16: *mut c_void,
    n: i32,
    h_in: i32,
    w_in: i32,
    c: i32,
    _stream: *mut c_void,
) {
    if n <= 0 || h_in <= 0 || w_in <= 0 || c <= 0 {
        return;
    }
    let (n, h_in, w_in, c) = (n as usize, h_in as usize, w_in as usize, c as usize);
    let (h_out, w_out) = (2 * h_in, 2 * w_in);
    let (src, dst) = (SharedConst(src_bf16 as *const u16), Shared(dst_bf16 as *mut u16));
    for_each_run(n * h_out, 1, n * h_out * w_out * c, move |first, count| {
        let (src, dst) = (src, dst);
        for line in first..first + count {
            let (b, oh) = (line / h_out, line % h_out);
            let from = src.0.add((b * h_in + oh / 2) * w_in * c);
            let to = dst.0.add(line * w_out * c);
            for ow in 0..w_out {
                std::ptr::copy_nonoverlapping(from.add(ow / 2 * c), to.add(ow * c), c);
            }
        }
    });
}

/// Rows of `a` (`c_a` wide) and `b` (`c_b` wide) side by side.
pub(crate) unsafe fn dk_concat_last_dim_bf16(
    a_bf16: *const c_void,
    c_a: i32,
    b_bf16: *const c_void,
    c_b: i32,
    out_bf16: *mut c_void,
    rows: i64,
    _stream: *mut c_void,
) {
    if rows <= 0 || c_a < 0 || c_b < 0 {
        return;
    }
    let (rows, c_a, c_b) = (rows as usize, c_a as usize, c_b as usize);
    let (a, b, out) = (SharedConst(a_bf16 as *const u16), SharedConst(b_bf16 as *const u16), Shared(out_bf16 as *mut u16));
    for_each_run(rows, 64, rows * (c_a + c_b), move |first, count| {
        let (a, b, out) = (a, b, out);
        for r in first..first + count {
            let o = out.0.add(r * (c_a + c_b));
            std::ptr::copy_nonoverlapping(a.0.add(r * c_a), o, c_a);
            std::ptr::copy_nonoverlapping(b.0.add(r * c_b), o.add(c_a), c_b);
        }
    });
}

/// GEGLU: `out[r, c] = proj[r, c] * gelu(proj[r, dim + c])`, with the exact GELU.
pub(crate) unsafe fn dk_geglu_bf16(proj_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, dim: i32, _stream: *mut c_void) {
    if rows <= 0 || dim <= 0 {
        return;
    }
    let (rows, dim) = (rows as usize, dim as usize);
    let (proj, out) = (SharedConst(proj_bf16 as *const u16), Shared(out_bf16 as *mut u16));
    for_each_run(rows, 4, rows * dim * 32, move |first, count| {
        let (proj, out) = (proj, out);
        for r in first..first + count {
            let p = proj.0.add(r * 2 * dim);
            let o = out.0.add(r * dim);
            for c in 0..dim {
                *o.add(c) = to_bf(bf(*p.add(c)) * gelu_exact(bf(*p.add(dim + c))));
            }
        }
    });
}

/// Softmax of each row in place.
pub(crate) unsafe fn dk_softmax_rows_bf16(x_bf16: *mut c_void, rows: i32, cols: i32, _stream: *mut c_void) {
    if rows <= 0 || cols <= 0 {
        return;
    }
    let (rows, cols) = (rows as usize, cols as usize);
    let x = Shared(x_bf16 as *mut u16);
    for_each_run(rows, 4, rows * cols * 16, move |first, count| {
        let x = x;
        let mut e = vec![0.0f32; cols];
        for r in first..first + count {
            let row = std::slice::from_raw_parts_mut(x.0.add(r * cols), cols);
            let max = row.iter().fold(-1e30f32, |m, &v| m.max(bf(v)));
            let mut sum = 0.0f32;
            for (e, &v) in e.iter_mut().zip(row.iter()) {
                *e = (bf(v) - max).exp();
                sum += *e;
            }
            let inv = 1.0 / sum.max(1e-20);
            for (o, &e) in row.iter_mut().zip(e.iter()) {
                *o = to_bf(e * inv);
            }
        }
    });
}

/// Rotate adjacent pairs in place or into a strided destination. RMS weights span
/// one head in mode 1 and the entire row in mode 2.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_rms_rope_2x2_strided_bf16(
    src: *const c_void, src_b: i64, src_s: i64, weight: *const c_void,
    freqs: *const f32, freqs_b: i32, rot_pairs: i32,
    dst: *mut c_void, dst_b: i64, dst_s: i64,
    batch: i32, seq: i32, heads: i32, head_dim: i32, mode: i32, eps: f32, _stream: *mut c_void,
) {
    if batch <= 0 || seq <= 0 || heads <= 0 || head_dim <= 0 {
        return;
    }
    let (seq, hd) = (seq as usize, head_dim as usize);
    let rows = batch as usize * seq;
    let dim = heads as usize * hd;
    let width = if mode == 1 { hd } else { dim };
    let (src, dst) = (SharedConst(src.cast::<u16>()), Shared(dst.cast::<u16>()));
    let (freqs, weight) = (SharedConst(freqs), SharedConst(weight.cast::<u16>()));
    for_each_run(rows, 4, rows * dim * 4, move |first, count| {
        let (src, dst, freqs, weight) = (src, dst, freqs, weight);
        for row in first..first + count {
            let (b, s) = ((row / seq) as i64, (row % seq) as i64);
            let x = src.0.offset((b * src_b + s * src_s) as isize);
            let out = dst.0.offset((b * dst_b + s * dst_s) as isize);
            let freq_row = (row / seq % freqs_b.max(1) as usize) * seq + row % seq;
            for start in (0..dim).step_by(width) {
                let inv = if mode == 1 || mode == 2 {
                    let sum = (0..width).map(|i| bf(*x.add(start + i)).powi(2)).sum::<f32>();
                    1.0 / (sum / width as f32 + eps).sqrt()
                } else {
                    1.0
                };
                let read = |i: usize| {
                    let v = bf(*x.add(start + i)) * inv;
                    if (mode == 1 || mode == 2) && !weight.0.is_null() {
                        v * bf(*weight.0.add(i))
                    } else {
                        v
                    }
                };
                for pair in 0..width / 2 {
                    let i = pair * 2;
                    let (a, b) = (read(i), read(i + 1));
                    let p = (i % hd) / 2;
                    let (u, v) = if !freqs.0.is_null() && (p as i32) < rot_pairs {
                        let f = freqs.0.add((freq_row * rot_pairs as usize + p) * 4);
                        (a.mul_add(*f, b * *f.add(1)), a.mul_add(*f.add(2), b * *f.add(3)))
                    } else {
                        (a, b)
                    };
                    *out.add(start + i) = to_bf(u);
                    *out.add(start + i + 1) = to_bf(v);
                }
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_gated_residual_adaln_bf16(
    x: *mut c_void,
    branch: *const c_void,
    branch_b_stride: i64,
    branch_s_stride: i64,
    gate: *const c_void,
    gate_b_stride: i64,
    gate_s_stride: i64,
    base_gate: *const c_void,
    mod_s: i32,
    b_count: i32,
    s_count: i32,
    dim: i32,
    _stream: *mut c_void,
) {
    if b_count <= 0 || s_count <= 0 || dim <= 0 {
        return;
    }
    let (s_count, dim) = (s_count as usize, dim as usize);
    let rows = b_count as usize * s_count;
    let (x, branch) = (Shared(x.cast::<u16>()), SharedConst(branch.cast::<u16>()));
    let (gate, base) = (SharedConst(gate.cast::<u16>()), SharedConst(base_gate.cast::<u16>()));
    for_each_run(rows, 4, rows * dim * 6, move |first, count| {
        let (x, branch, gate, base) = (x, branch, gate, base);
        for row in first..first + count {
            let (b, s) = ((row / s_count) as i64, (row % s_count) as i64);
            let ms = s % i64::from(mod_s.max(1));
            let src = branch.0.offset((b * branch_b_stride + s * branch_s_stride) as isize);
            let dst = x.0.add(row * dim);
            for c in 0..dim {
                let mut g = if gate.0.is_null() {
                    if base.0.is_null() { 1.0 } else { 0.0 }
                } else {
                    bf(*gate.0.offset((b * gate_b_stride + ms * gate_s_stride) as isize).add(c))
                };
                if !base.0.is_null() {
                    g += bf(*base.0.add(c));
                }
                *dst.add(c) = to_bf(bf(*src.add(c)).mul_add(g, bf(*dst.add(c))));
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_layer_norm_bf16(
    x: *const c_void,
    w: *const c_void,
    b: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    stream: *mut c_void,
) {
    use std::ptr::null;
    dk_layernorm_adaln_bf16(
        x, w, b, null(), 0, 0, null(), 0, 0, null(), null(), 1, out,
        1, rows, dim, eps, stream,
    );
}

/// LayerNorm of each of `b_count * s_count` rows with BF16 weight and bias, then
/// `y * (1 + scale) + shift` when any of the four modulation tensors is given. `shift` and
/// `scale` are read at `b * b_stride + (s % mod_s) * s_stride`; the base tensors are one row.
/// Any of the tensors but `x` may be null.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_layernorm_adaln_bf16(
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
    s_count: impl Into<i64>,
    dim: impl Into<i64>,
    eps: f32,
    _stream: *mut c_void,
) {
    let (s_count, dim) = (s_count.into(), dim.into());
    if b_count <= 0 || s_count <= 0 || dim <= 0 {
        return;
    }
    let (s_count, dim) = (s_count as usize, dim as usize);
    let rows = b_count as usize * s_count;
    let (x, out) = (SharedConst(x_bf16 as *const u16), Shared(out_bf16 as *mut u16));
    let (w, b) = (SharedConst(norm_w_bf16 as *const u16), SharedConst(norm_b_bf16 as *const u16));
    let (shift, scale) = (SharedConst(shift_bf16 as *const u16), SharedConst(scale_bf16 as *const u16));
    let (base_shift, base_scale) =
        (SharedConst(base_shift_bf16 as *const u16), SharedConst(base_scale_bf16 as *const u16));
    for_each_run(rows, 4, rows * dim * 4, move |first, count| {
        let (x, out, w, b, shift, scale, base_shift, base_scale) = (x, out, w, b, shift, scale, base_shift, base_scale);
        let at = |p: *const u16, k: usize| if p.is_null() { 0.0 } else { bf(*p.add(k)) };
        for row in first..first + count {
            let (bi, s) = (row / s_count, row % s_count);
            let ms = if mod_s <= 1 { 0 } else { s % mod_s as usize };
            let sh_row = if shift.0.is_null() {
                std::ptr::null()
            } else {
                shift.0.offset(bi as isize * shift_b_stride as isize + ms as isize * shift_s_stride as isize)
            };
            let sc_row = if scale.0.is_null() {
                std::ptr::null()
            } else {
                scale.0.offset(bi as isize * scale_b_stride as isize + ms as isize * scale_s_stride as isize)
            };
            let has_mod =
                !sh_row.is_null() || !sc_row.is_null() || !base_shift.0.is_null() || !base_scale.0.is_null();
            let xr = std::slice::from_raw_parts(x.0.add(row * dim), dim);
            let mean = xr.iter().map(|&v| bf(v)).sum::<f32>() / dim as f32;
            let var = xr.iter().map(|&v| (bf(v) - mean) * (bf(v) - mean)).sum::<f32>() / dim as f32;
            let inv_std = 1.0 / (var + eps).sqrt();
            let or = out.0.add(row * dim);
            for k in 0..dim {
                let mut y = (bf(xr[k]) - mean) * inv_std;
                if !w.0.is_null() {
                    y *= bf(*w.0.add(k));
                }
                if !b.0.is_null() {
                    y += bf(*b.0.add(k));
                }
                if has_mod {
                    let sc = at(sc_row, k) + at(base_scale.0, k);
                    let sh = at(sh_row, k) + at(base_shift.0, k);
                    y = y.mul_add(1.0 + sc, sh);
                }
                *or.add(k) = to_bf(y);
            }
        }
    });
}

/// Attention of `[b, s, heads * head_dim]` queries over keys and values of the same shape,
/// with FP32 sums. Row `(b, s)` of a tensor starts `(b * s_len + s) * stride` elements into
/// it. `bias_f32` (`[bias_heads, s, s]`, one head shared when `bias_heads` is one) is added
/// to the scores; keys at or past `valid_lens[b]` are left out, and with `is_causal` keys
/// after the query. Key `0` always takes part.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_masked_biased_sdpa_bf16(
    q_bf16: *const c_void,
    q_s_stride: i64,
    k_bf16: *const c_void,
    k_s_stride: i64,
    v_bf16: *const c_void,
    v_s_stride: i64,
    bias_f32: *const f32,
    bias_heads: i32,
    valid_lens_dev: *const i32,
    out_bf16: *mut c_void,
    b_count: i32,
    s_len: i32,
    heads: i32,
    head_dim: i32,
    sm_scale: f32,
    is_causal: i32,
    _stream: *mut c_void,
) {
    if b_count <= 0 || s_len <= 0 || heads <= 0 || head_dim <= 0 || head_dim > 128 {
        return;
    }
    let (s_len, heads, d) = (s_len as usize, heads as usize, head_dim as usize);
    let rows = b_count as usize * s_len;
    let (q, k, v) = (SharedConst(q_bf16 as *const u16), SharedConst(k_bf16 as *const u16), SharedConst(v_bf16 as *const u16));
    let (bias, valid, out) = (SharedConst(bias_f32), SharedConst(valid_lens_dev), Shared(out_bf16 as *mut u16));
    let (q_stride, k_stride, v_stride) = (q_s_stride as usize, k_s_stride as usize, v_s_stride as usize);
    let dot = simd::dot_bf16_f32();
    let axpy = simd::axpy_bf16();
    for_each_run(rows, 1, rows * heads * s_len * d * 2, move |first, count| {
        let (q, k, v, bias, valid, out) = (q, k, v, bias, valid, out);
        let mut qv = [0.0f32; 128];
        let mut acc = [0.0f32; 128];
        let mut scores = vec![0.0f32; s_len];
        for row in first..first + count {
            let (bi, qi) = (row / s_len, row % s_len);
            let mut k_limit = s_len;
            if !valid.0.is_null() {
                k_limit = k_limit.min((*valid.0.add(bi)).max(0) as usize);
            }
            if is_causal != 0 {
                k_limit = k_limit.min(qi + 1);
            }
            let k_limit = k_limit.max(1);
            for hi in 0..heads {
                let qp = q.0.add(row * q_stride + hi * d);
                for (j, qv) in qv[..d].iter_mut().enumerate() {
                    *qv = bf(*qp.add(j)) * sm_scale;
                }
                let bias_row = if !bias.0.is_null() && bias_heads > 0 {
                    let bh = if bias_heads == 1 { 0 } else { hi };
                    bias.0.add((bh * s_len + qi) * s_len)
                } else {
                    std::ptr::null()
                };
                let mut max = f32::MIN;
                for ki in 0..k_limit {
                    let kp = k.0.add((bi * s_len + ki) * k_stride + hi * d);
                    let mut s = dot(kp, qv.as_ptr(), d);
                    if !bias_row.is_null() {
                        s += *bias_row.add(ki);
                    }
                    scores[ki] = s;
                    max = max.max(s);
                }
                acc[..d].fill(0.0);
                let mut sum = 0.0f32;
                for (ki, s) in scores[..k_limit].iter().enumerate() {
                    let p = (s - max).exp();
                    sum += p;
                    axpy(p, v.0.add((bi * s_len + ki) * v_stride + hi * d), acc.as_mut_ptr(), d);
                }
                let inv = 1.0 / sum;
                let op = out.0.add(row * heads * d + hi * d);
                for (j, a) in acc[..d].iter().enumerate() {
                    *op.add(j) = to_bf(a * inv);
                }
            }
        }
    });
}
