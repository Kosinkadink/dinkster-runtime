//! FP8 E4M3FN linear layers, as in Flux.1-dev FP8: weight dequantization followed by the BF16
//! GEMM, dynamic per-tensor activation quantization, and the native FP8 GEMM when the backend
//! offers it.

use dinkster_hal::DType;
use dinkster_rocm_parity::*;
use std::ptr::null;

/// OCP E4M3FN bits -> value.
fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    if e == 15 && b & 7 == 7 {
        return f32::NAN;
    }
    let mag = if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    sign * mag
}

/// Value in [-448, 448] -> nearest OCP E4M3FN bits, ties to even; -0 keeps its sign.
fn f32_to_e4m3(v: f32) -> u8 {
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for b in 0..0x7fu8 {
        let err = (e4m3_to_f32(b) - v.abs()).abs();
        if err < best_err || (err == best_err && b & 1 == 0) {
            best = b;
            best_err = err;
        }
    }
    if v.is_sign_negative() {
        best | 0x80
    } else {
        best
    }
}

/// FP64 dot products of BF16 rows on a sample of output positions, plus bias.
fn sampled_reference(
    a: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<(usize, f32)> {
    let stride = ((m * n) / 4093).max(1);
    (0..m * n)
        .step_by(stride)
        .map(|idx| {
            let (r, c) = (idx / n, idx % n);
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += a[r * k + i] as f64 * w[c * k + i] as f64;
            }
            (idx, (acc + bias.map_or(0.0, |b| b[c] as f64)) as f32)
        })
        .collect()
}

fn check_sampled(what: &str, got: &[f32], want: &[(usize, f32)]) {
    let g: Vec<f32> = want.iter().map(|&(i, _)| got[i]).collect();
    let w: Vec<f32> = want.iter().map(|&(_, v)| v).collect();
    let peak = w.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
    let cos = cosine(&g, &w);
    assert!(cos > 0.9999, "{what}: cosine {cos}");
    assert_close(what, &g, &w, 2e-3 * peak, 1e-2);
}

#[test]
fn fp8_weight_dequant_then_bf16_gemm_matches_host() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(11);
    // M = 4352, K = N = 3072 is a Flux.1-dev double-block projection at 512 x 512 (4096 image and
    // 256 text tokens); the per-row cases dequantize a tile that starts past row 0, the last with
    // K not a multiple of 8 so rows start unaligned.
    for &(m, k, n, per_row, row_offset) in &[
        (4352usize, 3072usize, 3072usize, false, 0usize),
        (77, 520, 96, true, 40),
        (9, 36, 20, true, 3),
    ] {
        let rows = n + row_offset;
        let w_q: Vec<u8> = rng
            .vec(rows * k, 448.0)
            .iter()
            .map(|&v| f32_to_e4m3(v))
            .collect();
        let scales: Vec<f32> = if per_row {
            rng.vec(rows, 0.01).iter().map(|v| v.abs() + 1e-3).collect()
        } else {
            vec![0.0037]
        };
        let x = rng.vec_bf16(m * k, 3.0);
        let bias = rng.vec_bf16(n, 1.0);
        let (dw, ds, dx, db) = (
            gpu.bytes(&w_q),
            gpu.f32s(&scales),
            gpu.u16s(&bf16s(&x)),
            gpu.u16s(&bf16s(&bias)),
        );
        let tile = gpu.zeros(n * k * 2);
        let out = gpu.zeros(m * n * 2);
        unsafe {
            kernels::dk_fp8_dequant_tile(
                dw.ptr() as *const u8,
                ds.ptr() as *const f32,
                i32::from(!per_row),
                tile.ptr(),
                2,
                row_offset as i64,
                n as i64,
                k as i64,
                gpu.stream(),
            );
            gpu.be
                .gemm_float_raw(
                    dx.ptr(),
                    tile.ptr(),
                    db.ptr(),
                    out.ptr(),
                    m,
                    n,
                    k,
                    DType::BF16,
                    1.0,
                    0.0,
                )
                .expect("BF16 GEMM");
        }
        gpu.sync();

        let want_w: Vec<f32> = (0..n * k)
            .map(|i| {
                let r = row_offset + i / k;
                rb(e4m3_to_f32(w_q[r * k + i % k]) * if per_row { scales[r] } else { scales[0] })
            })
            .collect();
        let got_w = tile.read_bf16(n * k);
        let bad = got_w
            .iter()
            .zip(&want_w)
            .filter(|(g, w)| g.to_bits() != w.to_bits())
            .count();
        assert_eq!(
            bad, 0,
            "n={n} k={k} per_row={per_row}: dequantized weights differ in {bad} places"
        );

        let want = sampled_reference(&x, &want_w, Some(&bias), m, n, k);
        check_sampled(
            &format!("m={m} k={k} n={n} dequant GEMM"),
            &out.read_bf16(m * n),
            &want,
        );
    }
}

#[test]
fn dynamic_fp8_activation_quant_matches_host_and_native_gemm_is_exact_or_absent() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(12);
    for &(m, k, n, mode) in &[(1usize, 64usize, 32usize, 0i32), (300, 3072, 256, 3)] {
        let x = rng.vec_bf16(m * k, 3.0);
        let rms_w = rng.vec_bf16(k, 1.5);
        let w_q: Vec<u8> = rng
            .vec(n * k, 400.0)
            .iter()
            .map(|&v| f32_to_e4m3(v))
            .collect();
        let w_scale = 0.000_37f32;
        let (dx, drms, dw, dws) = (
            gpu.u16s(&bf16s(&x)),
            gpu.u16s(&bf16s(&rms_w)),
            gpu.bytes(&w_q),
            gpu.f32s(&[w_scale]),
        );
        let act = gpu.zeros(m * k * 2);
        let q = gpu.zeros(m * k);
        let sc = gpu.zeros(16);
        let out = gpu.zeros(m * n * 2);
        let native = unsafe {
            kernels::dk_fp8_quant_act(
                dx.ptr(),
                2,
                mode,
                if mode == 3 { drms.ptr() } else { null() },
                1e-6,
                null(),
                act.ptr(),
                q.ptr() as *mut u8,
                sc.ptr() as *mut f32,
                m as i64,
                k as i64,
                gpu.stream(),
            );
            gpu.be.gemm_fp8_bf16_raw(
                q.ptr(),
                dw.ptr(),
                sc.ptr() as *const f32,
                dws.ptr() as *const f32,
                null(),
                out.ptr(),
                m,
                n,
                k,
                1.0,
                0.0,
            )
        };
        gpu.sync();

        // Mode 3 is RMSNorm: x * rsqrt(mean(x^2) + eps), rounded to BF16, times the weight.
        let mut a = x.clone();
        if mode == 3 {
            for r in 0..m {
                let row = &x[r * k..(r + 1) * k];
                let rstd = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / k as f32 + 1e-6).sqrt();
                for c in 0..k {
                    a[r * k + c] = rb(rb(row[c] * rstd) * rms_w[c]);
                }
            }
        }
        // The kernel keeps the activated rows in `act`; the device's reduction order and rsqrt can
        // move an RMSNorm value by a BF16 step in each of its two roundings, so scale and bytes are
        // checked against `act`.
        let got_act = act.read_bf16(m * k);
        assert_close(
            &format!("m={m} k={k} mode={mode} activation"),
            &got_act,
            &a,
            1e-6,
            1.0 / 64.0,
        );
        let scale = got_act.iter().fold(0.0f32, |acc, v| acc.max(v.abs())) * (1.0 / 448.0);
        assert_eq!(sc.read_f32(1)[0], scale, "m={m} k={k}: activation scale");
        let got_q = q.read_u8(m * k);
        let bad = got_act
            .iter()
            .zip(&got_q)
            .filter(|(&v, &g)| f32_to_e4m3((v * (1.0 / scale)).clamp(-448.0, 448.0)) != g)
            .count();
        assert_eq!(
            bad, 0,
            "m={m} k={k} mode={mode}: quantized activation bytes differ"
        );

        // A backend may decline the native FP8 GEMM (callers then dequantize); one that runs it
        // must apply both scales as single per-tensor values.
        if native.is_ok() {
            let a_deq: Vec<f32> = got_q.iter().map(|&b| e4m3_to_f32(b) * scale).collect();
            let w_deq: Vec<f32> = w_q.iter().map(|&b| e4m3_to_f32(b) * w_scale).collect();
            let want = sampled_reference(&a_deq, &w_deq, None, m, n, k);
            check_sampled(
                &format!("m={m} k={k} n={n} native FP8 GEMM"),
                &out.read_bf16(m * n),
                &want,
            );
        }
    }
}
