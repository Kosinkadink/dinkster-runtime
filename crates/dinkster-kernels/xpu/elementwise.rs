//! Activations, gated and scaled residual updates, strided copies, concatenation and transposes.

use super::runtime::Arg;
use super::{groups_for, program, run, run_1d, BF16, F16, F32};
use std::ffi::c_void;

program!(ELEMENTWISE, "elementwise.cl");

/// `act_any` modes in `elementwise.cl`.
const ACT_GELU_ERF: i32 = 0;
const ACT_QUICK_GELU: i32 = 1;
const ACT_GELU_TANH: i32 = 2;
const ACT_RELU: i32 = 3;

unsafe fn act(x: *const c_void, y: *mut c_void, n: i64, mode: i32, code: i32, stream: *mut c_void) {
    run_1d(
        stream,
        &ELEMENTWISE,
        "act_any",
        n,
        &[
            Arg::Ptr(x),
            Arg::ptr_mut(y),
            Arg::I64(n),
            Arg::I32(mode),
            Arg::I32(code),
        ],
    );
}

pub unsafe fn dk_relu_bf16(
    x_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i64,
    stream: *mut c_void,
) {
    act(x_bf16, out_bf16, n, ACT_RELU, BF16, stream);
}

pub unsafe fn dk_gelu_exact_bf16(
    x_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i64,
    stream: *mut c_void,
) {
    act(x_bf16, out_bf16, n, ACT_GELU_ERF, BF16, stream);
}

pub unsafe fn dk_quick_gelu_bf16(
    x_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i64,
    stream: *mut c_void,
) {
    act(x_bf16, out_bf16, n, ACT_QUICK_GELU, BF16, stream);
}

/// `act_mode` 0 = GELU (erf), 1 = quick GELU, anything else = GELU (tanh).
pub unsafe fn dk_vision_act_f32(
    x: *const f32,
    out: *mut f32,
    n: i64,
    act_mode: i32,
    stream: *mut c_void,
) {
    let mode = match act_mode {
        0 => ACT_GELU_ERF,
        1 => ACT_QUICK_GELU,
        _ => ACT_GELU_TANH,
    };
    act(x.cast(), out.cast(), n, mode, F32, stream);
}

pub unsafe fn dk_clamp_scale_f32(
    x: *mut f32,
    scale: f32,
    lo: f32,
    hi: f32,
    n: i64,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &ELEMENTWISE,
        "clamp_scale_f32",
        n,
        &[
            Arg::ptr_mut(x),
            Arg::F32(scale),
            Arg::F32(lo),
            Arg::F32(hi),
            Arg::I64(n),
        ],
    );
}

/// Negates in place. This entry point's `dtype_code` is 1 = BF16, 2 = FP16, anything else = FP32
/// (the VAE / DiT convention, unlike the 1 = FP16, 2 = BF16 codes elsewhere).
pub unsafe fn dk_negate_inplace_any(
    dst: *mut c_void,
    n: i64,
    dtype_code: i32,
    stream: *mut c_void,
) {
    let code = match dtype_code {
        1 => BF16,
        2 => F16,
        _ => F32,
    };
    run_1d(
        stream,
        &ELEMENTWISE,
        "negate_any",
        n,
        &[Arg::ptr_mut(dst), Arg::I64(n), Arg::I32(code)],
    );
}

/// `dst += scale * src`; a zero scale leaves `dst` untouched.
pub unsafe fn dk_scaled_add_bf16(
    dst: *mut c_void,
    src: *const c_void,
    scale: f32,
    n: i64,
    stream: *mut c_void,
) {
    if scale == 0.0 {
        return;
    }
    run_1d(
        stream,
        &ELEMENTWISE,
        "scaled_add_bf16",
        n,
        &[
            Arg::ptr_mut(dst),
            Arg::Ptr(src),
            Arg::F32(scale),
            Arg::I64(n),
        ],
    );
}

/// `src [rows, cols] -> dst [cols, rows]` with a cast; codes are 0 = FP32, 1 = FP16, anything
/// else = BF16.
unsafe fn transpose(
    src: *const c_void,
    dst: *mut c_void,
    rows: i64,
    cols: i64,
    src_code: i32,
    dst_code: i32,
    stream: *mut c_void,
) {
    if rows <= 0 || cols <= 0 {
        return;
    }
    run(
        stream,
        &ELEMENTWISE,
        "transpose_any",
        [groups_for(cols, 16), groups_for(rows, 16), 1],
        [16, 16, 1],
        &[
            Arg::Ptr(src),
            Arg::ptr_mut(dst),
            Arg::I64(rows),
            Arg::I64(cols),
            Arg::I32(src_code),
            Arg::I32(dst_code),
        ],
    );
}

fn transpose_code(dtype_code: i32) -> i32 {
    match dtype_code {
        0 => F32,
        1 => F16,
        _ => BF16,
    }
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
        src,
        dst.cast(),
        rows,
        cols,
        transpose_code(dtype_code),
        F32,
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
        src,
        dst,
        rows,
        cols,
        transpose_code(dtype_code),
        BF16,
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
        src_bf16,
        dst,
        rows,
        cols,
        BF16,
        transpose_code(out_dtype_code),
        stream,
    );
}

pub unsafe fn dk_uniform_gated_residual_bf16(
    x: *mut c_void,
    branch: *const c_void,
    gate_bf16: *const c_void,
    rows: i64,
    dim: i64,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &ELEMENTWISE,
        "uniform_gated_residual_bf16",
        rows * dim,
        &[
            Arg::ptr_mut(x),
            Arg::Ptr(branch),
            Arg::Ptr(gate_bf16),
            Arg::I64(rows),
            Arg::I64(dim),
        ],
    );
}

pub unsafe fn dk_gated_residual_segmented_bf16(
    x: *mut c_void,
    branch: *const c_void,
    gate_table: *const f32,
    seg_ids: *const i32,
    rows: i64,
    dim: i64,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &ELEMENTWISE,
        "gated_residual_segmented_bf16",
        rows * dim,
        &[
            Arg::ptr_mut(x),
            Arg::Ptr(branch),
            Arg::ptr(gate_table),
            Arg::ptr(seg_ids),
            Arg::I64(rows),
            Arg::I64(dim),
        ],
    );
}

pub unsafe fn dk_scaled_residual_f16(
    x: *mut c_void,
    branch: *const c_void,
    scale: *const f32,
    rows: i64,
    dim: i64,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &ELEMENTWISE,
        "scaled_residual_f16",
        rows * dim,
        &[
            Arg::ptr_mut(x),
            Arg::Ptr(branch),
            Arg::ptr(scale),
            Arg::I64(rows),
            Arg::I64(dim),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_scale_shift_segmented_bf16(
    x: *const c_void,
    shift_table: *const f32,
    scale_table: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &ELEMENTWISE,
        "scale_shift_segmented_bf16",
        rows * dim,
        &[
            Arg::Ptr(x),
            Arg::ptr(shift_table),
            Arg::ptr(scale_table),
            Arg::ptr(seg_ids),
            Arg::ptr_mut(out),
            Arg::I64(rows),
            Arg::I64(dim),
        ],
    );
}

pub unsafe fn dk_bias_add_residual_bf16(
    y_bf16: *mut c_void,
    bias_f32: *const f32,
    resid_bf16: *const c_void,
    rows: i64,
    cols: i32,
    resid_scale: f32,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &ELEMENTWISE,
        "bias_add_residual_bf16",
        rows * cols as i64,
        &[
            Arg::ptr_mut(y_bf16),
            Arg::ptr(bias_f32),
            Arg::Ptr(resid_bf16),
            Arg::I64(rows),
            Arg::I64(cols as i64),
            Arg::F32(resid_scale),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_flux_mlp_act_strided_bf16(
    src_bf16: *const c_void,
    src_row_stride: i64,
    dst_bf16: *mut c_void,
    dst_row_stride: i64,
    rows: i64,
    mlp_hidden_dim: i32,
    act_type: i32,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &ELEMENTWISE,
        "flux_mlp_act_strided_bf16",
        rows * mlp_hidden_dim as i64,
        &[
            Arg::Ptr(src_bf16),
            Arg::I64(src_row_stride),
            Arg::ptr_mut(dst_bf16),
            Arg::I64(dst_row_stride),
            Arg::I64(rows),
            Arg::I64(mlp_hidden_dim as i64),
            Arg::I32(act_type),
        ],
    );
}

unsafe fn geglu(
    proj: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i32,
    act_mode: i32,
    gate_second: i32,
    stream: *mut c_void,
) {
    run_1d(
        stream,
        &ELEMENTWISE,
        "geglu_bf16",
        rows * dim as i64,
        &[
            Arg::Ptr(proj),
            Arg::ptr_mut(out),
            Arg::I64(rows),
            Arg::I64(dim as i64),
            Arg::I32(act_mode),
            Arg::I32(gate_second),
        ],
    );
}

/// `x, gate = proj.chunk(2, -1); x * gelu_erf(gate)`.
pub unsafe fn dk_geglu_bf16(
    proj_bf16: *const c_void,
    out_bf16: *mut c_void,
    rows: i64,
    dim: i32,
    stream: *mut c_void,
) {
    geglu(proj_bf16, out_bf16, rows, dim, 1, 1, stream);
}

/// `act(wi_0) * wi_1` with `act_mode` 0 = GELU (tanh), 1 = GELU (erf), anything else = ReLU.
pub unsafe fn dk_geglu_split_bf16(
    wi0_wi1_bf16: *const c_void,
    out_bf16: *mut c_void,
    rows: i64,
    ff_dim: i32,
    act_mode: i32,
    stream: *mut c_void,
) {
    geglu(wi0_wi1_bf16, out_bf16, rows, ff_dim, act_mode, 0, stream);
}

#[allow(clippy::too_many_arguments)]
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
    if b_count <= 0 || s_count <= 0 || cols <= 0 {
        return;
    }
    run_1d(
        stream,
        &ELEMENTWISE,
        "copy_2d_strided_bf16",
        total,
        &[
            Arg::Ptr(src_bf16),
            Arg::I64(src_b_stride),
            Arg::I64(src_s_stride),
            Arg::ptr_mut(dst_bf16),
            Arg::I64(dst_b_stride),
            Arg::I64(dst_s_stride),
            Arg::I64(s_count as i64),
            Arg::I64(cols as i64),
            Arg::I64(total),
        ],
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
    run_1d(
        stream,
        &ELEMENTWISE,
        "concat_last_dim_bf16",
        rows * (c_a as i64 + c_b as i64),
        &[
            Arg::Ptr(a_bf16),
            Arg::I64(c_a as i64),
            Arg::Ptr(b_bf16),
            Arg::I64(c_b as i64),
            Arg::ptr_mut(out_bf16),
            Arg::I64(rows),
        ],
    );
}

/// Zeroes rows `s >= valid_lens[b]` of `x [b_count, s_len, dim]`; a null `valid_lens_dev` is a
/// no-op.
pub unsafe fn dk_zero_masked_tail_bf16(
    x_bf16: *mut c_void,
    valid_lens_dev: *const i32,
    b_count: i32,
    s_len: i32,
    dim: i32,
    stream: *mut c_void,
) {
    if valid_lens_dev.is_null() || b_count <= 0 || s_len <= 0 || dim <= 0 {
        return;
    }
    let total = b_count as i64 * s_len as i64 * dim as i64;
    run_1d(
        stream,
        &ELEMENTWISE,
        "zero_masked_tail_bf16",
        total,
        &[
            Arg::ptr_mut(x_bf16),
            Arg::ptr(valid_lens_dev),
            Arg::I64(s_len as i64),
            Arg::I64(dim as i64),
            Arg::I64(total),
        ],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xpu::testutil::{bf16_bits, bf16_val, close, f16_bits, f16_val, signed, Gpu};

    const BF16_REL: f64 = 1.0 / 256.0;
    const F16_REL: f64 = 1.0 / 2048.0;

    /// BF16 bits of `v` and the values they hold.
    fn bf(v: &[f32]) -> (Vec<u16>, Vec<f32>) {
        let bits: Vec<u16> = v.iter().map(|&x| bf16_bits(x)).collect();
        let vals = bits.iter().map(|&h| bf16_val(h)).collect();
        (bits, vals)
    }

    fn bf16_round(v: f32) -> f32 {
        bf16_val(bf16_bits(v))
    }

    /// Maclaurin series of erf; accurate to ~1e-12 for |x| <= 4, which covers the test inputs.
    fn erf(x: f64) -> f64 {
        if x.abs() > 5.5 {
            return x.signum();
        }
        let (mut term, mut sum) = (x, x);
        for n in 1..400 {
            term *= -x * x / n as f64;
            let t = term / (2 * n + 1) as f64;
            sum += t;
            if t.abs() < 1e-18 {
                break;
            }
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    }

    fn gelu_erf(x: f64) -> f64 {
        0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
    }

    fn gelu_tanh(x: f64) -> f64 {
        let k = (2.0 / std::f64::consts::PI).sqrt();
        0.5 * x * (1.0 + (k * (x + 0.044715 * x * x * x)).tanh())
    }

    fn quick_gelu(x: f64) -> f64 {
        x / (1.0 + (-1.702 * x).exp())
    }

    fn silu(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    #[test]
    fn test_xpu_elementwise_activations_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let n = 1001usize;
        let (xb, xr) = bf(&signed(n, 11, 4.0));
        let dx = gpu.upload(&xb);
        let out = gpu.alloc::<u16>(n);

        unsafe { dk_relu_bf16(dx.ptr(), out.ptr_mut(), n as i64, s) };
        for (g, &x) in gpu.download_bf16(&out).iter().zip(&xr) {
            assert_eq!(*g, if x > 0.0 { x } else { 0.0 }, "relu of {x}");
        }

        type Ref = fn(f64) -> f64;
        let bf16_acts: [(
            &str,
            Ref,
            unsafe fn(*const c_void, *mut c_void, i64, *mut c_void),
        ); 2] = [
            ("gelu_exact", gelu_erf, dk_gelu_exact_bf16),
            ("quick_gelu", quick_gelu, dk_quick_gelu_bf16),
        ];
        for (what, reference, f) in bf16_acts {
            unsafe { f(dx.ptr(), out.ptr_mut(), n as i64, s) };
            for (g, &x) in gpu.download_bf16(&out).iter().zip(&xr) {
                close(*g as f64, reference(x as f64), BF16_REL, 1e-5, what);
            }
        }

        // FP32 vision activations; any mode above 1 selects the tanh GELU.
        let xf = signed(n, 12, 4.0);
        let dxf = gpu.upload(&xf);
        let outf = gpu.alloc::<f32>(n);
        let modes: [(i32, Ref); 4] = [
            (0, gelu_erf),
            (1, quick_gelu),
            (2, gelu_tanh),
            (7, gelu_tanh),
        ];
        for (mode, reference) in modes {
            unsafe {
                dk_vision_act_f32(dxf.ptr().cast(), outf.ptr_mut().cast(), n as i64, mode, s)
            };
            for (g, &x) in gpu.download::<f32>(&outf).iter().zip(&xf) {
                close(*g as f64, reference(x as f64), 1e-5, 2e-6, "vision_act");
            }
        }

        // Clamp after scaling, in place.
        unsafe { dk_clamp_scale_f32(dxf.ptr_mut().cast(), 1.75, -2.5, 3.0, n as i64, s) };
        for (g, &x) in gpu.download::<f32>(&dxf).iter().zip(&xf) {
            assert_eq!(*g, (x * 1.75).max(-2.5).min(3.0), "clamp_scale of {x}");
        }

        // Negation flips only the sign bit for FP32 (code 0), BF16 (code 1) and FP16 (code 2).
        let pattern: Vec<u16> = (0..n as u32)
            .map(|i| (i.wrapping_mul(7919).wrapping_add(12345) & 0xfbff) as u16)
            .collect();
        for code in [1, 2] {
            let d = gpu.upload(&pattern);
            unsafe { dk_negate_inplace_any(d.ptr_mut(), n as i64, code, s) };
            for (g, &p) in gpu.download::<u16>(&d).iter().zip(&pattern) {
                assert_eq!(*g, p ^ 0x8000, "negate code {code} of {p:#06x}");
            }
        }
        let d = gpu.upload(&xf);
        unsafe { dk_negate_inplace_any(d.ptr_mut(), n as i64, 0, s) };
        for (g, &x) in gpu.download::<f32>(&d).iter().zip(&xf) {
            assert_eq!(g.to_bits(), (-x).to_bits(), "negate f32 of {x}");
        }

        // dst += scale * src; a zero scale is skipped, so a NaN in src does not reach dst.
        let (mut sb, sr) = bf(&signed(n, 13, 2.0));
        let dst = gpu.upload(&xb);
        let src = gpu.upload(&sb);
        unsafe { dk_scaled_add_bf16(dst.ptr_mut(), src.ptr(), -0.37, n as i64, s) };
        let got = gpu.download_bf16(&dst);
        for i in 0..n {
            let want = xr[i] as f64 - 0.37f32 as f64 * sr[i] as f64;
            close(got[i] as f64, want, BF16_REL, 1e-6, "scaled_add");
        }
        sb[5] = 0x7fc0;
        gpu.write(&src, &sb);
        gpu.write(&dst, &xb);
        unsafe { dk_scaled_add_bf16(dst.ptr_mut(), src.ptr(), 0.0, n as i64, s) };
        assert_eq!(gpu.download::<u16>(&dst), xb, "scaled_add with zero scale");
    }

    #[test]
    fn test_xpu_residual_updates_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let (rows, dim) = (7usize, 203usize);
        let n = rows * dim;
        let (xb, xr) = bf(&signed(n, 21, 3.0));
        let (bb, br) = bf(&signed(n, 22, 2.0));
        let dx = gpu.upload(&xb);
        let db = gpu.upload(&bb);

        // x += gate[d] * branch with a BF16 gate row.
        let (gb, gr) = bf(&signed(dim, 23, 1.5));
        let dg = gpu.upload(&gb);
        unsafe {
            dk_uniform_gated_residual_bf16(
                dx.ptr_mut(),
                db.ptr(),
                dg.ptr(),
                rows as i64,
                dim as i64,
                s,
            )
        };
        let got = gpu.download_bf16(&dx);
        for i in 0..n {
            let want = xr[i] as f64 + gr[i % dim] as f64 * br[i] as f64;
            close(
                got[i] as f64,
                want,
                BF16_REL,
                1e-6,
                "uniform_gated_residual",
            );
        }

        // x += gate_table[seg_ids[m], d] * branch with an FP32 table.
        let segs = [2i32, 0, 1, 2, 1, 0, 2];
        let table = signed(3 * dim, 24, 1.5);
        let dseg = gpu.upload(&segs);
        let dtable = gpu.upload(&table);
        gpu.write(&dx, &xb);
        unsafe {
            dk_gated_residual_segmented_bf16(
                dx.ptr_mut(),
                db.ptr(),
                dtable.ptr().cast(),
                dseg.ptr().cast(),
                rows as i64,
                dim as i64,
                s,
            )
        };
        let got = gpu.download_bf16(&dx);
        for i in 0..n {
            let g = table[segs[i / dim] as usize * dim + i % dim] as f64;
            let want = xr[i] as f64 + g * br[i] as f64;
            close(
                got[i] as f64,
                want,
                BF16_REL,
                1e-6,
                "gated_residual_segmented",
            );
        }

        // out = bf16(x * (1 + bf16(scale))) + bf16(shift), per segment and with null seg_ids.
        let shift = signed(3 * dim, 25, 1.0);
        let scale = signed(3 * dim, 26, 0.8);
        let dshift = gpu.upload(&shift);
        let dscale = gpu.upload(&scale);
        let out = gpu.alloc::<u16>(n);
        for with_segs in [true, false] {
            let seg_ptr = if with_segs {
                dseg.ptr().cast()
            } else {
                std::ptr::null()
            };
            unsafe {
                dk_scale_shift_segmented_bf16(
                    dx.ptr(),
                    dshift.ptr().cast(),
                    dscale.ptr().cast(),
                    seg_ptr,
                    out.ptr_mut(),
                    rows as i64,
                    dim as i64,
                    s,
                )
            };
            let xs = gpu.download_bf16(&dx);
            let got = gpu.download_bf16(&out);
            for i in 0..n {
                let seg = if with_segs { segs[i / dim] as usize } else { 0 };
                let t = seg * dim + i % dim;
                let m1 = bf16_round(xs[i] * (1.0 + bf16_round(scale[t])));
                let want = m1 as f64 + bf16_round(shift[t]) as f64;
                close(got[i] as f64, want, BF16_REL, 1e-6, "scale_shift_segmented");
            }
        }

        // y += bias[c] (FP32, optional) then y += resid_scale * resid (optional).
        let bias = signed(dim, 27, 0.5);
        let dbias = gpu.upload(&bias);
        for (use_bias, use_resid) in [(true, true), (true, false), (false, true), (false, false)] {
            gpu.write(&dx, &xb);
            let bias_ptr = if use_bias {
                dbias.ptr().cast()
            } else {
                std::ptr::null()
            };
            let resid_ptr = if use_resid {
                db.ptr()
            } else {
                std::ptr::null()
            };
            unsafe {
                dk_bias_add_residual_bf16(
                    dx.ptr_mut(),
                    bias_ptr,
                    resid_ptr,
                    rows as i64,
                    dim as i32,
                    0.625,
                    s,
                )
            };
            let got = gpu.download_bf16(&dx);
            for i in 0..n {
                let mut want = xr[i] as f64;
                if use_bias {
                    want += bias[i % dim] as f64;
                }
                if use_resid {
                    want += 0.625 * br[i] as f64;
                }
                close(got[i] as f64, want, BF16_REL, 1e-6, "bias_add_residual");
            }
        }

        // FP16 x += scale[d] * branch.
        let (rows, dim) = (3usize, 37usize);
        let n = rows * dim;
        let xh: Vec<u16> = signed(n, 28, 3.0).iter().map(|&v| f16_bits(v)).collect();
        let bh: Vec<u16> = signed(n, 29, 2.0).iter().map(|&v| f16_bits(v)).collect();
        let sc = signed(dim, 30, 1.5);
        let dxh = gpu.upload(&xh);
        let dbh = gpu.upload(&bh);
        let dsc = gpu.upload(&sc);
        unsafe {
            dk_scaled_residual_f16(
                dxh.ptr_mut(),
                dbh.ptr(),
                dsc.ptr().cast(),
                rows as i64,
                dim as i64,
                s,
            )
        };
        let got = gpu.download_f16(&dxh);
        for i in 0..n {
            let want = f16_val(xh[i]) as f64 + sc[i % dim] as f64 * f16_val(bh[i]) as f64;
            close(got[i] as f64, want, F16_REL, 1e-6, "scaled_residual_f16");
        }
    }

    #[test]
    fn test_xpu_gated_activations_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let (rows, hidden) = (5usize, 133usize);

        // Flux MLP activation between strided rows; destination padding must stay untouched.
        let (src_stride, dst_stride) = (2 * hidden + 9, hidden + 11);
        let (sb, sr) = bf(&signed(rows * src_stride, 31, 4.0));
        let dsrc = gpu.upload(&sb);
        let sentinel = vec![0x7e7eu16; rows * dst_stride];
        let ddst = gpu.upload(&sentinel);
        type Ref = fn(f64, f64) -> f64;
        let flux: [(i32, Ref); 4] = [
            (0, |a, _| gelu_tanh(a)),
            (1, |a, b| silu(a) * b),
            (2, |a, b| silu(b) * a),
            (5, |a, _| gelu_tanh(a)),
        ];
        for (act_type, reference) in flux {
            unsafe {
                dk_flux_mlp_act_strided_bf16(
                    dsrc.ptr(),
                    src_stride as i64,
                    ddst.ptr_mut(),
                    dst_stride as i64,
                    rows as i64,
                    hidden as i32,
                    act_type,
                    s,
                )
            };
            let bits = gpu.download::<u16>(&ddst);
            for r in 0..rows {
                for c in 0..dst_stride {
                    let got = bits[r * dst_stride + c];
                    if c >= hidden {
                        assert_eq!(got, 0x7e7e, "flux_mlp_act wrote padding");
                        continue;
                    }
                    let a = sr[r * src_stride + c] as f64;
                    let b = sr[r * src_stride + hidden + c] as f64;
                    close(
                        bf16_val(got) as f64,
                        reference(a, b),
                        BF16_REL,
                        1e-5,
                        "flux_mlp_act",
                    );
                }
            }
        }

        // GEGLU over [x | gate]: x * gelu_erf(gate).
        let (pb, pr) = bf(&signed(rows * 2 * hidden, 32, 4.0));
        let dp = gpu.upload(&pb);
        let out = gpu.alloc::<u16>(rows * hidden);
        unsafe { dk_geglu_bf16(dp.ptr(), out.ptr_mut(), rows as i64, hidden as i32, s) };
        let got = gpu.download_bf16(&out);
        for r in 0..rows {
            for c in 0..hidden {
                let x = pr[r * 2 * hidden + c] as f64;
                let g = pr[r * 2 * hidden + hidden + c] as f64;
                close(
                    got[r * hidden + c] as f64,
                    x * gelu_erf(g),
                    BF16_REL,
                    1e-5,
                    "geglu",
                );
            }
        }

        // T5 gated activations over [wi_0 | wi_1]: act(wi_0) * wi_1.
        let split: [(i32, fn(f64) -> f64); 4] = [
            (0, gelu_tanh),
            (1, gelu_erf),
            (2, |a| a.max(0.0)),
            (9, |a| a.max(0.0)),
        ];
        for (mode, act) in split {
            unsafe {
                dk_geglu_split_bf16(dp.ptr(), out.ptr_mut(), rows as i64, hidden as i32, mode, s)
            };
            let got = gpu.download_bf16(&out);
            for r in 0..rows {
                for c in 0..hidden {
                    let a = pr[r * 2 * hidden + c] as f64;
                    let b = pr[r * 2 * hidden + hidden + c] as f64;
                    close(
                        got[r * hidden + c] as f64,
                        act(a) * b,
                        BF16_REL,
                        1e-5,
                        "geglu_split",
                    );
                }
            }
        }
    }

    #[test]
    fn test_xpu_layout_kernels_match_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let (rows, cols) = (19usize, 37usize);
        let n = rows * cols;
        let xf = signed(n, 41, 3.0);
        let (xb, xr) = bf(&xf);
        let xh: Vec<u16> = xf.iter().map(|&v| f16_bits(v)).collect();
        let df = gpu.upload(&xf);
        let db = gpu.upload(&xb);
        let dh = gpu.upload(&xh);
        let t = |r: usize, c: usize| c * rows + r;

        // To FP32 from FP32 (0), FP16 (1) and BF16 (2).
        let out32 = gpu.alloc::<f32>(n);
        for (code, src, vals) in [
            (0, df.ptr(), xf.clone()),
            (
                1,
                dh.ptr(),
                xh.iter().map(|&h| f16_val(h)).collect::<Vec<_>>(),
            ),
            (2, db.ptr(), xr.clone()),
        ] {
            unsafe {
                dk_transpose_to_f32(
                    src,
                    out32.ptr_mut().cast(),
                    rows as i64,
                    cols as i64,
                    code,
                    s,
                )
            };
            let got = gpu.download::<f32>(&out32);
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(
                        got[t(r, c)],
                        vals[r * cols + c],
                        "transpose_to_f32 code {code}"
                    );
                }
            }
        }

        // To BF16 from FP32 rounds to nearest even.
        let out16 = gpu.alloc::<u16>(n);
        unsafe { dk_transpose_to_bf16(df.ptr(), out16.ptr_mut(), rows as i64, cols as i64, 0, s) };
        let got = gpu.download::<u16>(&out16);
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(
                    got[t(r, c)],
                    bf16_bits(xf[r * cols + c]),
                    "transpose_to_bf16"
                );
            }
        }

        // From BF16 to FP32, FP16 and BF16.
        unsafe {
            dk_transpose_from_bf16(db.ptr(), out32.ptr_mut(), rows as i64, cols as i64, 0, s)
        };
        let got32 = gpu.download::<f32>(&out32);
        unsafe {
            dk_transpose_from_bf16(db.ptr(), out16.ptr_mut(), rows as i64, cols as i64, 1, s)
        };
        let got_h = gpu.download::<u16>(&out16);
        unsafe {
            dk_transpose_from_bf16(db.ptr(), out16.ptr_mut(), rows as i64, cols as i64, 2, s)
        };
        let got_b = gpu.download::<u16>(&out16);
        for r in 0..rows {
            for c in 0..cols {
                let i = r * cols + c;
                assert_eq!(got32[t(r, c)], xr[i], "transpose_from_bf16 to f32");
                assert_eq!(
                    got_h[t(r, c)],
                    f16_bits(xr[i]),
                    "transpose_from_bf16 to f16"
                );
                assert_eq!(got_b[t(r, c)], xb[i], "transpose_from_bf16 to bf16");
            }
        }

        // Strided [b, s, cols] copy; bytes outside the destination rows stay untouched.
        let (bc, sc, cc) = (3usize, 5usize, 37usize);
        let (ss_s, ss_b) = (50usize, 5 * 50 + 3);
        let (ds_s, ds_b) = (41usize, 5 * 41 + 7);
        let src: Vec<u16> = (0..bc * ss_b).map(|i| (i * 13 + 1) as u16).collect();
        let dsrc = gpu.upload(&src);
        let ddst = gpu.upload(&vec![0xffffu16; bc * ds_b]);
        unsafe {
            dk_copy_2d_strided_bf16(
                dsrc.ptr(),
                ss_b as i64,
                ss_s as i64,
                ddst.ptr_mut(),
                ds_b as i64,
                ds_s as i64,
                bc as i32,
                sc as i32,
                cc as i32,
                s,
            )
        };
        let mut want = vec![0xffffu16; bc * ds_b];
        for b in 0..bc {
            for q in 0..sc {
                for c in 0..cc {
                    want[b * ds_b + q * ds_s + c] = src[b * ss_b + q * ss_s + c];
                }
            }
        }
        assert_eq!(gpu.download::<u16>(&ddst), want, "copy_2d_strided");

        // [rows, 13] ++ [rows, 22] along the last dimension.
        let (cr, ca, cb) = (9usize, 13usize, 22usize);
        let a: Vec<u16> = (0..cr * ca).map(|i| i as u16).collect();
        let b: Vec<u16> = (0..cr * cb).map(|i| 0x4000 + i as u16).collect();
        let (da, dbb) = (gpu.upload(&a), gpu.upload(&b));
        let dout = gpu.alloc::<u16>(cr * (ca + cb));
        unsafe {
            dk_concat_last_dim_bf16(
                da.ptr(),
                ca as i32,
                dbb.ptr(),
                cb as i32,
                dout.ptr_mut(),
                cr as i64,
                s,
            )
        };
        let got = gpu.download::<u16>(&dout);
        for r in 0..cr {
            for c in 0..ca + cb {
                let w = if c < ca {
                    a[r * ca + c]
                } else {
                    b[r * cb + c - ca]
                };
                assert_eq!(got[r * (ca + cb) + c], w, "concat_last_dim");
            }
        }

        // Rows at or past valid_lens[b] become zero; a null valid_lens leaves x unchanged.
        let (zb, zs, zd) = (3usize, 6usize, 29usize);
        let x: Vec<u16> = (0..zb * zs * zd)
            .map(|i| 0x3f80 + (i % 50) as u16)
            .collect();
        let dx = gpu.upload(&x);
        let lens = gpu.upload(&[6i32, 2, 0]);
        unsafe {
            dk_zero_masked_tail_bf16(
                dx.ptr_mut(),
                std::ptr::null(),
                zb as i32,
                zs as i32,
                zd as i32,
                s,
            )
        };
        assert_eq!(
            gpu.download::<u16>(&dx),
            x,
            "zero_masked_tail without lengths"
        );
        unsafe {
            dk_zero_masked_tail_bf16(
                dx.ptr_mut(),
                lens.ptr().cast(),
                zb as i32,
                zs as i32,
                zd as i32,
                s,
            )
        };
        let got = gpu.download::<u16>(&dx);
        for (i, (&g, &v)) in got.iter().zip(&x).enumerate() {
            let (bi, si) = (i / (zs * zd), (i / zd) % zs);
            let want = if si >= [6, 2, 0][bi] { 0 } else { v };
            assert_eq!(g, want, "zero_masked_tail at {i}");
        }
    }
}
