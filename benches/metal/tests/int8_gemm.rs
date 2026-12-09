//! Fused INT8 dequant GEMM (`launch_cutlass_int8_dequant` and its residual form) against exact
//! integer dot products on the host.

use dinkster_metal_parity::*;
use std::ptr::null;

const F32: i32 = 0;
const F16: i32 = 1;
const BF16: i32 = 2;

fn rnd(v: f32, dt: i32) -> f32 {
    match dt {
        F16 => f16_to_f32(f32_to_f16(v)),
        BF16 => bf16_to_f32(f32_to_bf16(v)),
        _ => v,
    }
}

fn upload(gpu: &Gpu, v: &[f32], dt: i32) -> Buf {
    match dt {
        F16 => gpu.u16s(&f16s(v)),
        BF16 => gpu.u16s(&bf16s(v)),
        _ => gpu.f32s(v),
    }
}

fn read(b: &Buf, n: usize, dt: i32) -> Vec<f32> {
    match dt {
        F16 => b.read_u16(n).into_iter().map(f16_to_f32).collect(),
        BF16 => b.read_bf16(n),
        _ => b.read_f32(n),
    }
}

fn i8buf(gpu: &Gpu, v: &[i8]) -> Buf {
    gpu.bytes(&v.iter().map(|&x| x as u8).collect::<Vec<u8>>())
}

fn dots(a: &[i8], b: &[i8], m: usize, n: usize, k: usize) -> Vec<i32> {
    let mut c = vec![0i32; m * n];
    for r in 0..m {
        for col in 0..n {
            let mut s = 0i64;
            for e in 0..k {
                s += a[r * k + e] as i64 * b[col * k + e] as i64;
            }
            c[r * n + col] = s as i32;
        }
    }
    c
}

#[allow(clippy::too_many_arguments)]
unsafe fn run(
    gpu: &Gpu,
    a: &Buf,
    b: &Buf,
    xs: &Buf,
    ws: &Buf,
    bias: Option<&Buf>,
    resid: Option<(&Buf, &Buf)>,
    d: &Buf,
    m: usize,
    n: usize,
    k: usize,
    dt: i32,
) -> bool {
    let bias = bias.map_or(null(), |b| b.ptr() as *const _);
    let ok = match resid {
        Some((rs, res)) => kernels::launch_cutlass_int8_dequant_residual(
            a.ptr(),
            b.ptr(),
            xs.ptr(),
            ws.ptr(),
            bias,
            rs.ptr(),
            res.ptr(),
            d.ptr(),
            m as i64,
            n as i64,
            k as i64,
            dt,
            gpu.stream(),
        ),
        None => kernels::launch_cutlass_int8_dequant(
            a.ptr(),
            b.ptr(),
            xs.ptr(),
            ws.ptr(),
            bias,
            d.ptr(),
            m as i64,
            n as i64,
            k as i64,
            dt,
            gpu.stream(),
        ),
    };
    gpu.sync();
    ok
}

#[test]
fn int8_dequant_gemm_matches_exact_dots_epilogues_and_status() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(77);
    // (m, n, k): M = 1, tile tails in M and N, K below one tile, K with a 16-byte tail (scalar
    // loads), K past the 1024-wide exact FP32 window with a partial last tile.
    let shapes = [
        (1usize, 37usize, 48usize),
        (70, 130, 2080),
        (5, 64, 3000),
        (129, 65, 1056),
    ];
    for &(m, n, k) in &shapes {
        let a: Vec<i8> = (0..m * k)
            .map(|_| (rng.next_u32() % 256) as u8 as i8)
            .collect();
        let b: Vec<i8> = (0..n * k)
            .map(|_| (rng.next_u32() % 256) as u8 as i8)
            .collect();
        let xs: Vec<f32> = (0..m).map(|_| 1e-3 * (1.0 + rng.f32(0.9))).collect();
        let ws: Vec<f32> = (0..n).map(|_| 2e-3 * (1.0 + rng.f32(0.9))).collect();
        let c = dots(&a, &b, m, n, k);
        let (da, db, dxs, dws) = (
            i8buf(&gpu, &a),
            i8buf(&gpu, &b),
            gpu.f32s(&xs),
            gpu.f32s(&ws),
        );
        for dt in [F32, F16, BF16] {
            let bias: Vec<f32> = (0..n).map(|_| rnd(rng.f32(2.0), dt)).collect();
            let rscale: Vec<f32> = (0..n).map(|_| rnd(rng.f32(1.5), dt)).collect();
            let res: Vec<f32> = (0..m * n).map(|_| rnd(rng.f32(8.0), dt)).collect();
            let (dbias, drs) = (upload(&gpu, &bias, dt), upload(&gpu, &rscale, dt));
            let (rtol, atol) = match dt {
                F32 => (1e-6, 1e-6),
                F16 => (2e-3, 1e-3),
                _ => (8e-3, 4e-3),
            };
            for with_bias in [false, true] {
                let lin = |i: usize| {
                    let (r, col) = (i / n, i % n);
                    let mut v = c[i] as f32 * xs[r] * ws[col];
                    if with_bias {
                        v += bias[col];
                    }
                    v
                };
                let what = format!("int8 gemm m={m} n={n} k={k} dt={dt} bias={with_bias}");
                let d = gpu.zeros(m * n * 4);
                let ok = unsafe {
                    run(
                        &gpu,
                        &da,
                        &db,
                        &dxs,
                        &dws,
                        with_bias.then_some(&dbias),
                        None,
                        &d,
                        m,
                        n,
                        k,
                        dt,
                    )
                };
                assert!(ok, "{what}");
                let want: Vec<f32> = (0..m * n).map(|i| rnd(lin(i), dt)).collect();
                assert_close(&what, &read(&d, m * n, dt), &want, atol, rtol);

                // Residual form, written in place over the residual as the pre-norm blocks do.
                let dres = upload(&gpu, &res, dt);
                let ok = unsafe {
                    run(
                        &gpu,
                        &da,
                        &db,
                        &dxs,
                        &dws,
                        with_bias.then_some(&dbias),
                        Some((&drs, &dres)),
                        &dres,
                        m,
                        n,
                        k,
                        dt,
                    )
                };
                assert!(ok, "{what} residual");
                let want: Vec<f32> = (0..m * n)
                    .map(|i| rnd(res[i] + rscale[i % n] * rnd(lin(i), dt), dt))
                    .collect();
                assert_close(
                    &format!("{what} residual"),
                    &read(&dres, m * n, dt),
                    &want,
                    atol,
                    rtol,
                );
            }
        }
    }

    // Every product 127 * 127: the dot passes 2^24 after 1041 terms, where a plain FP32
    // accumulator starts rounding, so only an exact INT32 sum gives float(127^2 * K).
    for k in [4095usize, 4096] {
        let (m, n) = (3usize, 70usize);
        let (da, db) = (
            i8buf(&gpu, &vec![127; m * k]),
            i8buf(&gpu, &vec![127; n * k]),
        );
        let (dxs, dws, d) = (
            gpu.f32s(&vec![1.0; m]),
            gpu.f32s(&vec![1.0; n]),
            gpu.zeros(m * n * 4),
        );
        assert!(unsafe { run(&gpu, &da, &db, &dxs, &dws, None, None, &d, m, n, k, F32) });
        let want = (16_129i64 * k as i64) as i32 as f32;
        let got = d.read_f32(m * n);
        assert!(
            got.iter().all(|&v| v == want),
            "k={k}: got {} want {want}",
            got[0]
        );
    }

    // Status: empty problems succeed without writing; the residual form declines K = 0 and a
    // missing rscale or residual; unknown output dtypes are declined.
    let (da, dxs, d) = (gpu.zeros(4096), gpu.f32s(&[1.0; 64]), gpu.f32s(&[7.0; 64]));
    unsafe {
        assert!(run(
            &gpu, &da, &da, &dxs, &dxs, None, None, &d, 4, 4, 0, F32
        ));
        assert!(run(
            &gpu, &da, &da, &dxs, &dxs, None, None, &d, 0, 4, 16, F32
        ));
        assert_eq!(d.read_f32(16), vec![7.0; 16], "K = 0 must not write");
        assert!(!run(
            &gpu,
            &da,
            &da,
            &dxs,
            &dxs,
            None,
            Some((&dxs, &d)),
            &d,
            4,
            4,
            0,
            F32
        ));
        assert!(!run(
            &gpu, &da, &da, &dxs, &dxs, None, None, &d, 4, 4, 16, 3
        ));
        let missing = kernels::launch_cutlass_int8_dequant_residual(
            da.ptr(),
            da.ptr(),
            dxs.ptr(),
            dxs.ptr(),
            null(),
            null(),
            d.ptr(),
            d.ptr(),
            4,
            4,
            16,
            F32,
            gpu.stream(),
        );
        assert!(!missing, "missing rscale");
    }
}

#[test]
#[ignore]
fn int8_dequant_gemm_throughput() {
    let Some(gpu) = Gpu::open() else { return };
    for &(m, n, k) in &[
        (4096usize, 4096usize, 4096usize),
        (4680, 1536, 1536),
        (4680, 8960, 1536),
        (256, 3072, 3072),
    ] {
        let (a, b) = (gpu.zeros(m * k), gpu.zeros(n * k));
        let (xs, ws, d) = (
            gpu.f32s(&vec![1.0; m]),
            gpu.f32s(&vec![1.0; n]),
            gpu.zeros(m * n * 2),
        );
        let call = || unsafe { run(&gpu, &a, &b, &xs, &ws, None, None, &d, m, n, k, BF16) };
        call();
        let iters = 5;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            call();
        }
        let s = t.elapsed().as_secs_f64() / iters as f64;
        eprintln!(
            "int8 {m}x{n}x{k}: {:.2} ms, {:.2} TOPS",
            s * 1e3,
            2.0 * (m * n * k) as f64 / s / 1e12
        );
    }
}
