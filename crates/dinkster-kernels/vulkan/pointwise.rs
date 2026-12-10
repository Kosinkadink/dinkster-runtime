//! Casts, activations, scaling, in-place adds, gated linear units and transposes
//! (`kernels.cu` section 1 and the matching `vae3d_dit_te.cu` helpers).

use super::shaders::{PW_AXPY, PW_GLU, PW_TRANSPOSE, PW_UNARY};
use super::{addr, dt_kernels, dt_vae3d, elems, launch, stream, DT_BF16, DT_F16, DT_F32};
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Args {
    x: u64,
    y: u64,
    n: u64,
    n2: u64,
    dt_in: i32,
    dt_out: i32,
    op: i32,
    a: f32,
    b: f32,
    c: f32,
}

const COPY: i32 = 0;
const SILU: i32 = 1;
const GELU_TANH: i32 = 2;
const GELU_ERF: i32 = 3;
const QUICK_GELU: i32 = 4;
const RELU: i32 = 5;
const SCALE: i32 = 6;
const NEG: i32 = 7;
const CLAMP_SCALE: i32 = 8;
/// GLU ops at or above this apply the activation to the second half instead of the first.
const ACT_SECOND: i32 = 16;

#[allow(clippy::too_many_arguments)]
unsafe fn unary(
    x: u64,
    y: u64,
    n: i64,
    dt_in: i32,
    dt_out: i32,
    op: i32,
    a: f32,
    b: f32,
    c: f32,
    st: *mut c_void,
) {
    if n <= 0 {
        return;
    }
    let args = Args {
        x,
        y,
        n: n as u64,
        n2: 1,
        dt_in,
        dt_out,
        op,
        a,
        b,
        c,
    };
    launch(stream(st), &PW_UNARY, &args, elems(n as u64));
}

unsafe fn axpy(y: u64, x: u64, a: f32, n: i64, dt: i32, st: *mut c_void) {
    if n <= 0 {
        return;
    }
    let args = Args {
        x,
        y,
        n: n as u64,
        n2: 1,
        dt_in: dt,
        dt_out: dt,
        op: 0,
        a,
        b: 0.0,
        c: 0.0,
    };
    launch(stream(st), &PW_AXPY, &args, elems(n as u64));
}

unsafe fn glu(x: u64, y: u64, rows: i64, half: i64, dt: i32, op: i32, st: *mut c_void) {
    if rows <= 0 || half <= 0 {
        return;
    }
    let args = Args {
        x,
        y,
        n: rows as u64,
        n2: half as u64,
        dt_in: dt,
        dt_out: dt,
        op,
        a: 0.0,
        b: 0.0,
        c: 0.0,
    };
    launch(stream(st), &PW_GLU, &args, elems(rows as u64 * half as u64));
}

unsafe fn transpose(
    src: u64,
    dst: u64,
    rows: i64,
    cols: i64,
    dt_in: i32,
    dt_out: i32,
    st: *mut c_void,
) {
    if rows <= 0 || cols <= 0 {
        return;
    }
    let args = Args {
        x: src,
        y: dst,
        n: rows as u64,
        n2: cols as u64,
        dt_in,
        dt_out,
        op: 0,
        a: 0.0,
        b: 0.0,
        c: 0.0,
    };
    launch(
        stream(st),
        &PW_TRANSPOSE,
        &args,
        elems(rows as u64 * cols as u64),
    );
}

pub unsafe fn dk_cast_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) {
    unary(
        addr(src),
        addr(dst),
        n,
        DT_F32,
        DT_BF16,
        COPY,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) {
    unary(
        addr(src),
        addr(dst),
        n,
        DT_BF16,
        DT_F32,
        COPY,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void) {
    unary(
        addr(src),
        addr(dst),
        n,
        DT_F32,
        DT_F16,
        COPY,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void) {
    unary(
        addr(src),
        addr(dst),
        n,
        DT_F16,
        DT_F32,
        COPY,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_cast_f16_to_bf16(
    src: *const c_void,
    dst: *mut c_void,
    n: i64,
    stream: *mut c_void,
) {
    unary(
        addr(src),
        addr(dst),
        n,
        DT_F16,
        DT_BF16,
        COPY,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void) {
    unary(
        addr(x),
        addr(y),
        n,
        DT_F32,
        DT_F32,
        SILU,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) {
    unary(
        addr(x),
        addr(y),
        n,
        DT_BF16,
        DT_BF16,
        SILU,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) {
    unary(
        addr(x),
        addr(y),
        n,
        DT_BF16,
        DT_BF16,
        GELU_TANH,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_gelu_tanh_f16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void) {
    unary(
        addr(x),
        addr(y),
        n,
        DT_F16,
        DT_F16,
        GELU_TANH,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_gelu_exact_bf16(
    x_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i64,
    stream: *mut c_void,
) {
    unary(
        addr(x_bf16),
        addr(out_bf16),
        n,
        DT_BF16,
        DT_BF16,
        GELU_ERF,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_quick_gelu_bf16(
    x_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i64,
    stream: *mut c_void,
) {
    unary(
        addr(x_bf16),
        addr(out_bf16),
        n,
        DT_BF16,
        DT_BF16,
        QUICK_GELU,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_relu_bf16(
    x_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i64,
    stream: *mut c_void,
) {
    unary(
        addr(x_bf16),
        addr(out_bf16),
        n,
        DT_BF16,
        DT_BF16,
        RELU,
        0.0,
        0.0,
        0.0,
        stream,
    );
}

pub unsafe fn dk_scale_bf16(x_bf16: *mut c_void, scale: f32, n: i64, stream: *mut c_void) {
    unary(
        addr(x_bf16),
        addr(x_bf16),
        n,
        DT_BF16,
        DT_BF16,
        SCALE,
        scale,
        0.0,
        0.0,
        stream,
    );
}

/// `dtype_code` follows `vae3d_dit_te.cu`: 1 BF16, 2 FP16, otherwise FP32.
pub unsafe fn dk_negate_inplace_any(
    dst: *mut c_void,
    n: i64,
    dtype_code: i32,
    stream: *mut c_void,
) {
    let dt = dt_vae3d(dtype_code);
    unary(addr(dst), addr(dst), n, dt, dt, NEG, 0.0, 0.0, 0.0, stream);
}

pub unsafe fn dk_clamp_scale_f32(
    x: *mut f32,
    scale: f32,
    lo: f32,
    hi: f32,
    n: i64,
    stream: *mut c_void,
) {
    unary(
        addr(x),
        addr(x),
        n,
        DT_F32,
        DT_F32,
        CLAMP_SCALE,
        scale,
        lo,
        hi,
        stream,
    );
}

pub unsafe fn dk_add_inplace_bf16(
    dst: *mut c_void,
    src: *const c_void,
    n: i64,
    stream: *mut c_void,
) {
    axpy(addr(dst), addr(src), 1.0, n, DT_BF16, stream);
}

pub unsafe fn dk_add_inplace_f16(
    dst: *mut c_void,
    src: *const c_void,
    n: i64,
    stream: *mut c_void,
) {
    axpy(addr(dst), addr(src), 1.0, n, DT_F16, stream);
}

pub unsafe fn dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void) {
    axpy(addr(dst), addr(src), 1.0, n, DT_F32, stream);
}

pub unsafe fn dk_scaled_add_bf16(
    dst: *mut c_void,
    src: *const c_void,
    scale: f32,
    n: i64,
    stream: *mut c_void,
) {
    if scale != 0.0 {
        axpy(addr(dst), addr(src), scale, n, DT_BF16, stream);
    }
}

pub unsafe fn dk_swiglu_bf16(
    x: *const c_void,
    out: *mut c_void,
    rows: i64,
    half_dim: i64,
    stream: *mut c_void,
) {
    glu(addr(x), addr(out), rows, half_dim, DT_BF16, SILU, stream);
}

pub unsafe fn dk_swiglu_f16(
    x: *const c_void,
    out: *mut c_void,
    rows: i64,
    half_dim: i64,
    stream: *mut c_void,
) {
    glu(addr(x), addr(out), rows, half_dim, DT_F16, SILU, stream);
}

/// `out[r, c] = proj[r, c] * gelu_erf(proj[r, dim + c])`.
pub unsafe fn dk_geglu_bf16(
    proj_bf16: *const c_void,
    out_bf16: *mut c_void,
    rows: i64,
    dim: i32,
    stream: *mut c_void,
) {
    glu(
        addr(proj_bf16),
        addr(out_bf16),
        rows,
        dim as i64,
        DT_BF16,
        ACT_SECOND + GELU_ERF,
        stream,
    );
}

/// `out[r, c] = act(wi0[r, c]) * wi1[r, c]`, `act_mode` 0 gelu_tanh, 1 gelu_erf, otherwise relu.
pub unsafe fn dk_geglu_split_bf16(
    wi0_wi1_bf16: *const c_void,
    out_bf16: *mut c_void,
    rows: i64,
    ff_dim: i32,
    act_mode: i32,
    stream: *mut c_void,
) {
    let op = match act_mode {
        0 => GELU_TANH,
        1 => GELU_ERF,
        _ => RELU,
    };
    glu(
        addr(wi0_wi1_bf16),
        addr(out_bf16),
        rows,
        ff_dim as i64,
        DT_BF16,
        op,
        stream,
    );
}

pub unsafe fn dk_transpose_to_f32(
    src: *const c_void,
    dst: *mut f32,
    rows: i64,
    cols: i64,
    dtype_code: i32,
    stream: *mut c_void,
) {
    transpose(
        addr(src),
        addr(dst),
        rows,
        cols,
        dt_kernels(dtype_code),
        DT_F32,
        stream,
    );
}

pub unsafe fn dk_transpose_to_bf16(
    src: *const c_void,
    dst: *mut c_void,
    rows: i64,
    cols: i64,
    dtype_code: i32,
    stream: *mut c_void,
) {
    transpose(
        addr(src),
        addr(dst),
        rows,
        cols,
        dt_kernels(dtype_code),
        DT_BF16,
        stream,
    );
}

pub unsafe fn dk_transpose_from_bf16(
    src_bf16: *const c_void,
    dst: *mut c_void,
    rows: i64,
    cols: i64,
    out_dtype_code: i32,
    stream: *mut c_void,
) {
    transpose(
        addr(src_bf16),
        addr(dst),
        rows,
        cols,
        DT_BF16,
        dt_kernels(out_dtype_code),
        stream,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::testutil::*;

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn gelu_tanh(x: f32) -> f32 {
        0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
    }

    /// Activations, casts and in-place updates match an FP32 reference rounded to the output
    /// type, including the vae3d dtype convention of `dk_negate_inplace_any`.
    #[test]
    fn elementwise_ops_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let n = 70_001usize;
        let x = values(n, 1, 6.0);
        let px = dev.upload(&x, DT_BF16);
        let xb = round(&x, DT_BF16);
        let py = dev.alloc(n * 4);

        type Op = (
            unsafe fn(*const c_void, *mut c_void, i64, *mut c_void),
            fn(f32) -> f32,
        );
        let ops: [Op; 5] = [
            (dk_silu_bf16, silu),
            (dk_gelu_tanh_bf16, gelu_tanh),
            (dk_gelu_exact_bf16, |x| {
                0.5 * x * (1.0 + erf(x / 2f32.sqrt()))
            }),
            (dk_quick_gelu_bf16, |x| x / (1.0 + (-1.702 * x).exp())),
            (dk_relu_bf16, |x| x.max(0.0)),
        ];
        for (f, r) in ops {
            unsafe { f(px as _, py as _, n as i64, dev.stream()) };
            let want: Vec<f32> = xb.iter().map(|&v| r(v)).collect();
            assert_close(&dev.download(py, n, DT_BF16), &want, DT_BF16, 1e-5);
        }

        unsafe { dk_cast_bf16_to_f32(px as _, py as _, n as i64, dev.stream()) };
        assert_eq!(dev.download(py, n, DT_F32), xb);
        let pf = dev.upload(&x, DT_F32);
        unsafe { dk_cast_f32_to_f16(pf as _, py as _, n as i64, dev.stream()) };
        assert_eq!(dev.download(py, n, DT_F16), round(&x, DT_F16));

        let p2 = dev.upload(&x, DT_F16);
        unsafe { dk_negate_inplace_any(p2 as _, n as i64, 2, dev.stream()) };
        let want: Vec<f32> = round(&x, DT_F16).iter().map(|v| -v).collect();
        assert_eq!(dev.download(p2, n, DT_F16), want);

        let y = values(n, 2, 3.0);
        let py2 = dev.upload(&y, DT_BF16);
        unsafe { dk_scaled_add_bf16(py2 as _, px as _, -0.75, n as i64, dev.stream()) };
        let want: Vec<f32> = round(&y, DT_BF16)
            .iter()
            .zip(&xb)
            .map(|(a, b)| a - 0.75 * b)
            .collect();
        assert_close(&dev.download(py2, n, DT_BF16), &want, DT_BF16, 0.0);

        unsafe { dk_clamp_scale_f32(pf as _, 0.5, -1.0, 2.0, n as i64, dev.stream()) };
        let want: Vec<f32> = x.iter().map(|v| (v * 0.5).clamp(-1.0, 2.0)).collect();
        assert_eq!(dev.download(pf, n, DT_F32), want);
    }

    /// Gated linear units take the gate and value halves from the right sides of each row, and
    /// transposes move element (r, c) to (c, r) for non-square shapes.
    #[test]
    fn glu_and_transpose_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let (rows, half) = (37usize, 129usize);
        let x = round(&values(rows * 2 * half, 3, 4.0), DT_BF16);
        let px = dev.upload(&x, DT_BF16);
        let py = dev.alloc(rows * half * 4);
        let at = |r: usize, c: usize| x[r * 2 * half + c];

        unsafe { dk_swiglu_bf16(px as _, py as _, rows as i64, half as i64, dev.stream()) };
        let want: Vec<f32> = (0..rows * half)
            .map(|i| silu(at(i / half, i % half)) * at(i / half, half + i % half))
            .collect();
        assert_close(
            &dev.download(py, rows * half, DT_BF16),
            &want,
            DT_BF16,
            1e-5,
        );

        unsafe { dk_geglu_bf16(px as _, py as _, rows as i64, half as i32, dev.stream()) };
        let want: Vec<f32> = (0..rows * half)
            .map(|i| {
                let g = at(i / half, half + i % half);
                at(i / half, i % half) * 0.5 * g * (1.0 + erf(g / 2f32.sqrt()))
            })
            .collect();
        assert_close(
            &dev.download(py, rows * half, DT_BF16),
            &want,
            DT_BF16,
            1e-5,
        );

        let (r, c) = (19usize, 300usize);
        let t = values(r * c, 4, 2.0);
        let pt = dev.upload(&t, DT_F32);
        unsafe { dk_transpose_to_bf16(pt as _, py as _, r as i64, c as i64, 0, dev.stream()) };
        let got = dev.download(py, r * c, DT_BF16);
        let tb = round(&t, DT_BF16);
        for i in 0..r {
            for j in 0..c {
                assert_eq!(got[j * r + i], tb[i * c + j]);
            }
        }
    }
}
