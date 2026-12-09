//! M = 1 fused GEMV and strided copy parity against host references.

use dinkster_metal_parity::*;
use std::ptr::null;

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

/// The BF16-rounded activated input the GEMV multiplies by (modes 0 none, 1 SwiGLU, 2 RMSNorm,
/// 3 GELU-tanh).
fn activate(x: &[f32], rms_w: &[f32], k: usize, mode: i32, eps: f32) -> Vec<f32> {
    match mode {
        1 => (0..k).map(|c| rb(rb(silu(x[c])) * x[k + c])).collect(),
        2 => {
            let ms = x[..k].iter().map(|v| v * v).sum::<f32>() / k as f32;
            let rstd = 1.0 / (ms + eps).sqrt();
            (0..k).map(|c| rb(rb(x[c] * rstd) * rms_w[c])).collect()
        }
        3 => (0..k).map(|c| rb(gelu_tanh(x[c]))).collect(),
        _ => x[..k].to_vec(),
    }
}

#[test]
fn bf16_gemv_all_activation_modes_with_bias_and_residual() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(7);
    // K above 16384 takes the unstaged path that recomputes the activation per row.
    for &(n, k) in &[(37usize, 200usize), (9, 16400)] {
        for mode in 0..4 {
            let xk = if mode == 1 { 2 * k } else { k };
            let x = rng.vec_bf16(xk, 2.0);
            let rms_w = rng.vec_bf16(k, 1.5);
            let w = rng.vec_bf16(n * k, 0.5);
            let bias = rng.vec_bf16(n, 1.0);
            let resid = rng.vec_bf16(n, 4.0);
            let (dx, dr, dw, db, dres) = (
                gpu.u16s(&bf16s(&x)),
                gpu.u16s(&bf16s(&rms_w)),
                gpu.u16s(&bf16s(&w)),
                gpu.u16s(&bf16s(&bias)),
                gpu.u16s(&bf16s(&resid)),
            );
            let out = gpu.zeros(n * 2);
            unsafe {
                dinkster_kernels::dk_bf16_gemv_fused(
                    dx.ptr(),
                    dr.ptr(),
                    1e-5,
                    dw.ptr(),
                    db.ptr(),
                    dres.ptr(),
                    out.ptr(),
                    n as i32,
                    k as i32,
                    mode,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let a = activate(&x, &rms_w, k, mode, 1e-5);
            let want: Vec<f32> = (0..n)
                .map(|r| {
                    let dot: f32 = (0..k).map(|c| w[r * k + c] * a[c]).sum();
                    rb(resid[r] + rb(dot + bias[r]))
                })
                .collect();
            let got = out.read_bf16(n);
            assert_close(
                &format!("bf16 gemv n={n} k={k} mode={mode}"),
                &got,
                &want,
                0.05,
                0.02,
            );
        }
    }
}

#[test]
fn fp8_and_mxfp8_gemv_match_dequantized_reference() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(11);
    let (n, k) = (19usize, 96usize);
    // Codes avoid NaN (0x7f / 0xff); the host decoder mirrors OCP E4M3FN.
    let codes: Vec<u8> = (0..n * k)
        .map(|_| (rng.next_u32() % 0x7f) as u8 | ((rng.next_u32() & 1) << 7) as u8)
        .collect();
    let dec = |b: u8| -> f32 {
        let e = ((b >> 3) & 15) as i32;
        let m = (b & 7) as f32;
        let v = if e == 0 {
            m / 512.0
        } else {
            (1.0 + m / 8.0) * 2f32.powi(e - 7)
        };
        if b & 0x80 != 0 {
            -v
        } else {
            v
        }
    };
    let x = rng.vec_bf16(k, 1.0);
    let dx = gpu.u16s(&bf16s(&x));
    let dw = gpu.bytes(&codes);

    // FP8 with per-row scales; output rounds before the residual add.
    let scales: Vec<f32> = (0..n).map(|r| 0.01 * (r as f32 + 1.0)).collect();
    let ds = gpu.f32s(&scales);
    let resid = rng.vec_bf16(n, 2.0);
    let dres = gpu.u16s(&bf16s(&resid));
    let out = gpu.zeros(n * 2);
    unsafe {
        dinkster_kernels::dk_fp8_gemv_fused_bf16(
            dx.ptr(),
            null(),
            0.0,
            dw.ptr() as *const u8,
            ds.ptr() as *const f32,
            0,
            null(),
            dres.ptr(),
            out.ptr(),
            n as i32,
            k as i32,
            0,
            gpu.stream(),
        );
    }
    gpu.sync();
    let want: Vec<f32> =
        (0..n)
            .map(|r| {
                rb(resid[r]
                    + rb(scales[r] * (0..k).map(|c| dec(codes[r * k + c]) * x[c]).sum::<f32>()))
            })
            .collect();
    assert_close("fp8 gemv", &out.read_bf16(n), &want, 0.02, 0.01);

    // MXFP8 with E8M0 block scales (0xff decodes to 0) and an FP32 residual add.
    let e8: Vec<u8> = (0..n * k / 32)
        .map(|i| if i == 3 { 255 } else { 120 + (i % 9) as u8 })
        .collect();
    let de8 = gpu.bytes(&e8);
    let out = gpu.zeros(n * 2);
    unsafe {
        dinkster_kernels::dk_mxfp8_gemv_fused_bf16(
            dx.ptr(),
            null(),
            0.0,
            dw.ptr() as *const u8,
            de8.ptr() as *const u8,
            null(),
            dres.ptr(),
            out.ptr(),
            n as i32,
            k as i32,
            0,
            gpu.stream(),
        );
    }
    gpu.sync();
    let e8f = |e: u8| {
        if e == 255 {
            0.0
        } else {
            2f32.powi(e as i32 - 127)
        }
    };
    let want: Vec<f32> = (0..n)
        .map(|r| {
            rb(resid[r]
                + (0..k)
                    .map(|c| dec(codes[r * k + c]) * e8f(e8[r * (k / 32) + c / 32]) * x[c])
                    .sum::<f32>())
        })
        .collect();
    assert_close("mxfp8 gemv", &out.read_bf16(n), &want, 0.02, 0.01);
}

#[test]
fn copy_2d_strided_moves_only_the_addressed_rows() {
    let Some(gpu) = Gpu::open() else { return };
    let (b, s, cols) = (3usize, 5usize, 7usize);
    let (sb, ss, db, ds) = (50usize, 9usize, 60usize, 11usize);
    let src: Vec<u16> = (0..b * sb).map(|i| i as u16 + 1).collect();
    let dsrc = gpu.u16s(&src);
    let dst = gpu.zeros(b * db * 2);
    unsafe {
        dinkster_kernels::dk_copy_2d_strided_bf16(
            dsrc.ptr(),
            sb as i64,
            ss as i64,
            dst.ptr(),
            db as i64,
            ds as i64,
            b as i32,
            s as i32,
            cols as i32,
            gpu.stream(),
        );
    }
    gpu.sync();
    let mut want = vec![0u16; b * db];
    for bi in 0..b {
        for si in 0..s {
            for c in 0..cols {
                want[bi * db + si * ds + c] = src[bi * sb + si * ss + c];
            }
        }
    }
    assert_eq!(dst.read_u16(b * db), want);
}
