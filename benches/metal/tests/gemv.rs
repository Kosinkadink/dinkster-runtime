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
    // K = 200 takes the 8-wide vector path, K = 203 the scalar one, and K above 16384 the
    // unstaged path that recomputes the activation per row.
    for &(n, k) in &[(37usize, 200usize), (5, 203), (9, 16400)] {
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
    // K = 96 takes the 16-wide vector path; K = 104 and a misaligned weight take the scalar one.
    for &(n, k, off) in &[(19usize, 96usize, 0usize), (7, 104, 0), (19, 96, 1)] {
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
        // A leading pad byte misaligns the weight, which takes the scalar path like a ragged K.
        let padded: Vec<u8> = std::iter::repeat(0u8)
            .take(off)
            .chain(codes.iter().copied())
            .collect();
        let dw = gpu.bytes(&padded);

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
                dw.at(off) as *const u8,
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
        let want: Vec<f32> = (0..n)
            .map(|r| {
                rb(resid[r]
                    + rb(scales[r] * (0..k).map(|c| dec(codes[r * k + c]) * x[c]).sum::<f32>()))
            })
            .collect();
        assert_close(
            &format!("fp8 gemv k={k} off={off}"),
            &out.read_bf16(n),
            &want,
            0.02,
            0.01,
        );

        // FP8 dequant tile from row 1, row scales applied: K = 96 takes the 32-element chunk
        // kernel, K = 104 the per-element one; the misaligned case writes FP16.
        let (dt, rows) = (if off == 0 { 2 } else { 1 }, n - 1);
        let tile = gpu.zeros(rows * k * 2);
        unsafe {
            dinkster_kernels::dk_fp8_dequant_tile(
                dw.at(off) as *const u8,
                ds.ptr() as *const f32,
                0,
                tile.ptr(),
                dt,
                1,
                rows as i64,
                k as i64,
                gpu.stream(),
            );
        }
        gpu.sync();
        let round = |v: f32| if dt == 2 { rb(v) } else { rh(v) };
        let want: Vec<f32> = (0..rows * k)
            .map(|i| round(dec(codes[k + i]) * scales[1 + i / k]))
            .collect();
        let got = if dt == 2 {
            tile.read_bf16(rows * k)
        } else {
            tile.read_f16(rows * k)
        };
        assert_close(
            &format!("fp8 tile k={k} off={off}"),
            &got,
            &want,
            1e-6,
            4e-3,
        );

        if k % 32 != 0 {
            continue;
        }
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
                dw.at(off) as *const u8,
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
        assert_close(
            &format!("mxfp8 gemv k={k} off={off}"),
            &out.read_bf16(n),
            &want,
            0.02,
            0.01,
        );

        // MXFP8 dequant tile from row 2 (its block scales include the 0xff -> 0 code).
        let rows = n - 2;
        let tile = gpu.zeros(rows * k * 2);
        unsafe {
            dinkster_kernels::dk_mxfp8_dequant_tile(
                dw.at(off) as *const u8,
                de8.ptr() as *const u8,
                tile.ptr(),
                2,
                2,
                rows as i64,
                k as i64,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = (0..rows * k)
            .map(|i| {
                let (r, c) = (2 + i / k, i % k);
                rb(dec(codes[r * k + c]) * e8f(e8[r * (k / 32) + c / 32]))
            })
            .collect();
        assert_close(
            &format!("mxfp8 tile k={k} off={off}"),
            &tile.read_bf16(rows * k),
            &want,
            1e-6,
            4e-3,
        );
    }
}

#[test]
fn copy_2d_strided_moves_only_the_addressed_rows() {
    let Some(gpu) = Gpu::open() else { return };
    // The second shape has cols and strides in multiples of 8, which takes the vector kernel.
    for &(b, s, cols, sb, ss, db, ds) in &[
        (3usize, 5usize, 7usize, 50usize, 9usize, 60usize, 11usize),
        (3, 5, 24, 136, 24, 200, 40),
    ] {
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
        assert_eq!(dst.read_u16(b * db), want, "cols={cols}");
    }
}

const IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn h(b: &[u8], o: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[o], b[o + 1]]))
}

fn k4_scale_min(j: usize, q: &[u8]) -> (f32, f32) {
    if j < 4 {
        ((q[j] & 63) as f32, (q[j + 4] & 63) as f32)
    } else {
        (
            ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4)) as f32,
            ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f32,
        )
    }
}

/// One GGUF block decoded as ggml's `dequantize_row_*` reference does.
fn gguf_decode(ty: u32, b: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    match ty {
        8 => y.extend((0..32).map(|j| b[2 + j] as i8 as f32 * h(b, 0))),
        2 | 3 | 20 => {
            let off = if ty == 3 { 4 } else { 2 };
            let v = |q: u8| match ty {
                2 => (q as f32 - 8.0) * h(b, 0),
                3 => q as f32 * h(b, 0) + h(b, 2),
                _ => IQ4NL[q as usize] as f32 * h(b, 0),
            };
            y.extend((0..16).map(|j| v(b[off + j] & 0xf)));
            y.extend((0..16).map(|j| v(b[off + j] >> 4)));
        }
        6 | 7 => {
            let o = if ty == 7 { 2 } else { 0 };
            let qh = u32::from_le_bytes([b[2 + o], b[3 + o], b[4 + o], b[5 + o]]);
            let qs = &b[6 + o..];
            let v = |q: u32| {
                if ty == 6 {
                    (q as f32 - 16.0) * h(b, 0)
                } else {
                    q as f32 * h(b, 0) + h(b, 2)
                }
            };
            y.extend((0..16).map(|j| v((qs[j] & 0xf) as u32 | (((qh >> j) << 4) & 0x10))));
            y.extend((0..16).map(|j| v((qs[j] >> 4) as u32 | ((qh >> (j + 12)) & 0x10))));
        }
        12 | 13 => {
            let (d, dmin) = (h(b, 0), h(b, 2));
            let sc = &b[4..16];
            let (qh, qs) = if ty == 13 {
                (&b[16..48], &b[48..])
            } else {
                (&b[0..0], &b[16..])
            };
            for j in 0..4 {
                let (s1, m1) = k4_scale_min(2 * j, sc);
                let (s2, m2) = k4_scale_min(2 * j + 1, sc);
                let hb = |l: usize, bit: usize| {
                    if ty == 13 && qh[l] & (1 << bit) != 0 {
                        16.0
                    } else {
                        0.0
                    }
                };
                let ql = &qs[32 * j..];
                y.extend(
                    (0..32).map(|l| d * s1 * ((ql[l] & 0xf) as f32 + hb(l, 2 * j)) - dmin * m1),
                );
                y.extend(
                    (0..32).map(|l| d * s2 * ((ql[l] >> 4) as f32 + hb(l, 2 * j + 1)) - dmin * m2),
                );
            }
        }
        14 => {
            let d = h(b, 208);
            for n in 0..2 {
                let (ql, qh, sc) = (&b[64 * n..], &b[128 + 32 * n..], &b[192 + 8 * n..]);
                let mut t = [0f32; 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    t[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                    t[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                    t[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                    t[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                }
                y.extend(t);
            }
        }
        10 => {
            let (d, dmin) = (h(b, 80), h(b, 82));
            let mut is = 0;
            for n in 0..2 {
                let q = &b[16 + 32 * n..];
                for j in 0..4 {
                    for half in 0..2 {
                        let sc = b[is];
                        is += 1;
                        let (dl, ml) = (d * (sc & 0xf) as f32, dmin * (sc >> 4) as f32);
                        y.extend(
                            (0..16).map(|l| dl * ((q[l + 16 * half] >> (2 * j)) & 3) as f32 - ml),
                        );
                    }
                }
            }
        }
        11 => {
            let d = h(b, 108);
            let a = |i: usize| {
                u32::from_le_bytes([b[96 + 4 * i], b[97 + 4 * i], b[98 + 4 * i], b[99 + 4 * i]])
            };
            let (a0, a1, tmp) = (a(0), a(1), a(2));
            let (k1, k2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
            let aux = [
                (a0 & k2) | ((tmp & k1) << 4),
                (a1 & k2) | (((tmp >> 2) & k1) << 4),
                ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
                ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
            ];
            let scales: Vec<i32> = aux
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .map(|v| v as i8 as i32)
                .collect();
            let hm = &b[0..32];
            let (mut is, mut m) = (0, 1u8);
            for n in 0..2 {
                let q = &b[32 + 32 * n..];
                for j in 0..4 {
                    for half in 0..2 {
                        let dl = d * (scales[is] - 32) as f32;
                        is += 1;
                        y.extend((0..16).map(|l| {
                            let i = l + 16 * half;
                            let lo = ((q[i] >> (2 * j)) & 3) as i32;
                            dl * (lo - if hm[i] & m != 0 { 0 } else { 4 }) as f32
                        }));
                    }
                    m <<= 1;
                }
            }
        }
        23 => {
            let d = h(b, 0);
            let sh = u16::from_le_bytes([b[2], b[3]]) as u32;
            for ib in 0..8 {
                let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) as u32
                    | (((sh >> (2 * ib)) & 3) << 4);
                let dl = d * (ls as f32 - 32.0);
                let qs = &b[8 + 16 * ib..];
                y.extend((0..16).map(|j| dl * IQ4NL[(qs[j] & 0xf) as usize] as f32));
                y.extend((0..16).map(|j| dl * IQ4NL[(qs[j] >> 4) as usize] as f32));
            }
        }
        _ => unreachable!(),
    }
    y
}

#[test]
fn gguf_gemv_matches_reference_decoder_for_every_block_type() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(23);
    // (type, elements, bytes, offsets of the FP16 scale fields)
    let types: [(u32, usize, usize, &[usize]); 12] = [
        (8, 32, 34, &[0]),
        (2, 32, 18, &[0]),
        (3, 32, 20, &[0, 2]),
        (6, 32, 22, &[0]),
        (7, 32, 24, &[0, 2]),
        (12, 256, 144, &[0, 2]),
        (13, 256, 176, &[0, 2]),
        (14, 256, 210, &[208]),
        (10, 256, 84, &[80, 82]),
        (11, 256, 110, &[108]),
        (20, 32, 18, &[0]),
        (23, 256, 136, &[0]),
    ];
    for &(ty, eb, bb, halves) in &types {
        // K above 16384 takes the unstaged path; the second shape adds RMSNorm, bias and residual.
        for &(n, k, mode) in &[(13usize, 768usize, 0i32), (3, 16640, 2)] {
            let k = k / eb * eb;
            let nb = n * k / eb;
            let mut raw: Vec<u8> = (0..nb * bb).map(|_| rng.next_u32() as u8).collect();
            for blk in raw.chunks_mut(bb) {
                for &o in halves {
                    let v = f32_to_f16(0.002 + rng.f32(0.03).abs()).to_le_bytes();
                    blk[o..o + 2].copy_from_slice(&v);
                }
            }
            let w: Vec<f32> = raw
                .chunks(bb)
                .flat_map(|blk| gguf_decode(ty, blk))
                .collect();
            let x = rng.vec_bf16(k, 2.0);
            let rms_w = rng.vec_bf16(k, 1.5);
            let bias = rng.vec_bf16(n, 1.0);
            let resid = rng.vec_bf16(n, 4.0);
            let (dx, dr, dw, db, dres) = (
                gpu.u16s(&bf16s(&x)),
                gpu.u16s(&bf16s(&rms_w)),
                gpu.bytes(&raw),
                gpu.u16s(&bf16s(&bias)),
                gpu.u16s(&bf16s(&resid)),
            );
            let fused = mode != 0;
            let out = gpu.zeros(n * 2);
            let ok = unsafe {
                dinkster_kernels::dk_gguf_gemv_fused_bf16(
                    dx.ptr(),
                    dr.ptr(),
                    1e-5,
                    dw.ptr() as *const u8,
                    ty,
                    if fused { db.ptr() } else { null() },
                    if fused { dres.ptr() } else { null() },
                    out.ptr(),
                    n as i32,
                    k as i32,
                    mode,
                    gpu.stream(),
                )
            };
            assert!(ok, "type {ty} rejected");
            gpu.sync();
            let a = activate(&x, &rms_w, k, mode, 1e-5);
            let want: Vec<f32> = (0..n)
                .map(|r| {
                    let dot: f32 = (0..k).map(|c| w[r * k + c] * a[c]).sum();
                    if fused {
                        rb(resid[r] + (dot + bias[r]))
                    } else {
                        rb(dot)
                    }
                })
                .collect();
            let got = out.read_bf16(n);
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert_close(
                &format!("gguf type {ty} gemv n={n} k={k}"),
                &got,
                &want,
                0.01 * scale,
                0.01,
            );

            // Dequant tile from row 1, BF16 for the first shape and FP16 for the second.
            let (dt, rows) = (if mode == 0 { 2 } else { 1 }, n - 1);
            let tile = gpu.zeros(rows * k * 2);
            let ok = unsafe {
                dinkster_kernels::dk_gguf_dequant_tile(
                    dw.ptr() as *const u8,
                    ty,
                    tile.ptr(),
                    dt,
                    1,
                    rows as i64,
                    k as i64,
                    gpu.stream(),
                )
            };
            assert!(ok, "type {ty} tile rejected");
            gpu.sync();
            let (got, want): (Vec<f32>, Vec<f32>) = if dt == 2 {
                (
                    tile.read_bf16(rows * k),
                    w[k..].iter().map(|&v| rb(v)).collect(),
                )
            } else {
                (
                    tile.read_f16(rows * k),
                    w[k..].iter().map(|&v| rh(v)).collect(),
                )
            };
            let wmax = w.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert_close(
                &format!("gguf type {ty} tile k={k}"),
                &got,
                &want,
                1e-4 * wmax,
                4e-3,
            );
        }
    }
}
