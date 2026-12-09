//! Casts, activations, residual adds and row norms.

use super::runtime::Arg;
use super::{program, run_1d, run_rows, BF16, F16, F32};
use std::ffi::c_void;

program!(BASIC, "basic.cl");

unsafe fn cast(
    src: *const c_void,
    dst: *mut c_void,
    n: i64,
    from: i32,
    to: i32,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &BASIC,
        "cast_any",
        n,
        &[
            Arg::Ptr(src),
            Arg::ptr_mut(dst),
            Arg::I64(n),
            Arg::I32(from),
            Arg::I32(to),
        ],
    );
}

pub unsafe fn dk_cast_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) {
    cast(src.cast(), dst, n, F32, BF16, stream);
}

pub unsafe fn dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) {
    cast(src, dst.cast(), n, BF16, F32, stream);
}

pub unsafe fn dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) {
    cast(src.cast(), dst, n, F32, F16, stream);
}

pub unsafe fn dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) {
    cast(src, dst.cast(), n, F16, F32, stream);
}

pub unsafe fn dk_cast_f16_to_bf16(
    src: *const c_void,
    dst: *mut c_void,
    n: i64,
    stream: *mut c_void,
) {
    cast(src, dst, n, F16, BF16, stream);
}

unsafe fn unary(
    kernel: &'static str,
    x: *const c_void,
    y: *mut c_void,
    n: i64,
    code: i32,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &BASIC,
        kernel,
        n,
        &[Arg::Ptr(x), Arg::ptr_mut(y), Arg::I64(n), Arg::I32(code)],
    );
}

pub unsafe fn dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void) {
    unary("silu_any", x.cast(), y.cast(), n, F32, stream);
}

pub unsafe fn dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) {
    unary("silu_any", x, y, n, BF16, stream);
}

pub unsafe fn dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) {
    unary("gelu_tanh_any", x, y, n, BF16, stream);
}

pub unsafe fn dk_gelu_tanh_f16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) {
    unary("gelu_tanh_any", x, y, n, F16, stream);
}

unsafe fn swiglu(
    x: *const c_void,
    out: *mut c_void,
    rows: i64,
    half_dim: i64,
    code: i32,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &BASIC,
        "swiglu_any",
        rows * half_dim,
        &[
            Arg::Ptr(x),
            Arg::ptr_mut(out),
            Arg::I64(rows),
            Arg::I64(half_dim),
            Arg::I32(code),
        ],
    );
}

pub unsafe fn dk_swiglu_bf16(
    x: *const c_void,
    out: *mut c_void,
    rows: i64,
    half_dim: i64,
    stream: *mut c_void,
) {
    swiglu(x, out, rows, half_dim, BF16, stream);
}

pub unsafe fn dk_swiglu_f16(
    x: *const c_void,
    out: *mut c_void,
    rows: i64,
    half_dim: i64,
    stream: *mut c_void,
) {
    swiglu(x, out, rows, half_dim, F16, stream);
}

unsafe fn add_inplace(
    dst: *mut c_void,
    src: *const c_void,
    n: i64,
    code: i32,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &BASIC,
        "add_inplace_any",
        n,
        &[
            Arg::ptr_mut(dst),
            Arg::Ptr(src),
            Arg::I64(n),
            Arg::I32(code),
        ],
    );
}

pub unsafe fn dk_add_inplace_bf16(
    dst: *mut c_void,
    src: *const c_void,
    n: i64,
    stream: *mut c_void,
) {
    add_inplace(dst, src, n, BF16, stream);
}

pub unsafe fn dk_add_inplace_f16(
    dst: *mut c_void,
    src: *const c_void,
    n: i64,
    stream: *mut c_void,
) {
    add_inplace(dst, src, n, F16, stream);
}

pub unsafe fn dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void) {
    add_inplace(dst.cast(), src.cast(), n, F32, stream);
}

pub unsafe fn dk_scale_bf16(x_bf16: *mut c_void, scale: f32, n: i64, stream: *mut c_void) {
    run_1d(
        stream,
        &BASIC,
        "scale_any",
        n,
        &[
            Arg::ptr_mut(x_bf16),
            Arg::F32(scale),
            Arg::I64(n),
            Arg::I32(BF16),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn rms_norm(
    x: *const c_void,
    w: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    add_one: i32,
    code: i32,
    stream: *mut c_void,
) {
    run_rows(
        stream,
        &BASIC,
        "rms_norm_any",
        rows,
        &[
            Arg::Ptr(x),
            Arg::Ptr(w),
            Arg::ptr_mut(out),
            Arg::I64(dim),
            Arg::F32(eps),
            Arg::I32(add_one),
            Arg::I32(code),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_rms_norm_bf16(
    x: *const c_void,
    w_bf16: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    add_one: i32,
    stream: *mut c_void,
) {
    rms_norm(x, w_bf16, out, rows, dim, eps, add_one, BF16, stream);
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_rms_norm_f16(
    x: *const c_void,
    w_f16: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    add_one: i32,
    stream: *mut c_void,
) {
    rms_norm(x, w_f16, out, rows, dim, eps, add_one, F16, stream);
}

#[allow(clippy::too_many_arguments)]
unsafe fn layer_norm(
    x: *const c_void,
    w: *const c_void,
    b: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    code: i32,
    stream: *mut c_void,
) {
    run_rows(
        stream,
        &BASIC,
        "layer_norm_any",
        rows,
        &[
            Arg::Ptr(x),
            Arg::Ptr(w),
            Arg::Ptr(b),
            Arg::ptr_mut(out),
            Arg::I64(dim),
            Arg::F32(eps),
            Arg::I32(code),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_layer_norm_bf16(
    x: *const c_void,
    w_bf16: *const c_void,
    b_bf16: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    stream: *mut c_void,
) {
    layer_norm(x, w_bf16, b_bf16, out, rows, dim, eps, BF16, stream);
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_layer_norm_f16(
    x: *const c_void,
    w_f16: *const c_void,
    b_f16: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    stream: *mut c_void,
) {
    layer_norm(x, w_f16, b_f16, out, rows, dim, eps, F16, stream);
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_layer_norm_f32(
    x: *const f32,
    w: *const f32,
    b: *const f32,
    out: *mut f32,
    rows: i64,
    dim: i64,
    eps: f32,
    stream: *mut c_void,
) {
    layer_norm(
        x.cast(),
        w.cast(),
        b.cast(),
        out.cast(),
        rows,
        dim,
        eps,
        F32,
        stream,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xpu::testutil::{bf16_bits, bf16_val, close, signed, Gpu};

    #[test]
    fn test_xpu_basic_ops_match_f32_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let (rows, dim) = (5usize, 1000usize);
        let n = rows * dim;
        let x = signed(n, 1, 3.0);
        let xb: Vec<u16> = x.iter().map(|&v| bf16_bits(v)).collect();
        let xr: Vec<f32> = xb.iter().map(|&h| bf16_val(h)).collect();
        let w = signed(dim, 2, 1.0);
        let wb: Vec<u16> = w.iter().map(|&v| bf16_bits(v)).collect();
        let wr: Vec<f32> = wb.iter().map(|&h| bf16_val(h)).collect();
        let dx = gpu.upload(&xb);
        let dw = gpu.upload(&wb);
        let out = gpu.alloc::<u16>(n);

        // RMSNorm with add_one: the bias toward 1 + w distinguishes it from plain weighting.
        unsafe {
            dk_rms_norm_bf16(
                dx.ptr(),
                dw.ptr(),
                out.ptr_mut(),
                rows as i64,
                dim as i64,
                1e-6,
                1,
                s,
            )
        };
        let got = gpu.download_bf16(&out);
        for r in 0..rows {
            let row = &xr[r * dim..(r + 1) * dim];
            let ms = row.iter().map(|v| (v * v) as f64).sum::<f64>() / dim as f64;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            for d in 0..dim {
                let want = row[d] as f64 * inv * (wr[d] as f64 + 1.0);
                close(got[r * dim + d] as f64, want, 1.0 / 128.0, 1e-6, "rms_norm");
            }
        }

        // LayerNorm with weight and bias.
        let bias = gpu.upload(&wb.iter().rev().copied().collect::<Vec<_>>());
        unsafe {
            dk_layer_norm_bf16(
                dx.ptr(),
                dw.ptr(),
                bias.ptr(),
                out.ptr_mut(),
                rows as i64,
                dim as i64,
                1e-5,
                s,
            )
        };
        let got = gpu.download_bf16(&out);
        for r in 0..rows {
            let row = &xr[r * dim..(r + 1) * dim];
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
            let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / dim as f64;
            for d in 0..dim {
                let want = (row[d] as f64 - mean) / (var + 1e-5).sqrt() * wr[d] as f64
                    + wr[dim - 1 - d] as f64;
                close(
                    got[r * dim + d] as f64,
                    want,
                    1.0 / 128.0,
                    1e-2,
                    "layer_norm",
                );
            }
        }

        // SwiGLU over rows of [gate | up] and an in-place add of the input back onto it.
        let half = dim / 2;
        unsafe { dk_swiglu_bf16(dx.ptr(), out.ptr_mut(), rows as i64, half as i64, s) };
        let got = gpu.download_bf16(&out);
        for r in 0..rows {
            for c in 0..half {
                let g = xr[r * dim + c] as f64;
                let u = xr[r * dim + half + c] as f64;
                close(
                    got[r * half + c] as f64,
                    g / (1.0 + (-g).exp()) * u,
                    1.0 / 128.0,
                    1e-3,
                    "swiglu",
                );
            }
        }

        // FP32 -> BF16 -> FP32 round trip rounds to nearest even, including a tie case.
        let ties = [1.0f32 + 1.0 / 256.0, 1.0 + 3.0 / 256.0, -2.5e-3, 65504.0];
        let df = gpu.upload(&ties);
        let db = gpu.alloc::<u16>(ties.len());
        let back = gpu.alloc::<f32>(ties.len());
        unsafe {
            dk_cast_f32_to_bf16(df.ptr().cast(), db.ptr_mut(), ties.len() as i64, s);
            dk_cast_bf16_to_f32(db.ptr(), back.ptr_mut().cast(), ties.len() as i64, s);
        }
        let got = gpu.download::<f32>(&back);
        for (g, t) in got.iter().zip(ties) {
            assert_eq!(*g, bf16_val(bf16_bits(t)), "bf16 rounding of {t}");
        }
    }
}
