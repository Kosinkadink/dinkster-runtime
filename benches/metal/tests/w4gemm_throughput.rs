//! 4-bit weight GEMM throughput on the Metal device next to the dense BF16 GEMM of the same
//! shape (run explicitly; it measures, it does not assert):
//!   cargo test --release --manifest-path benches/metal/Cargo.toml --test w4gemm_throughput -- --ignored --nocapture

use dinkster_hal::DType;
use dinkster_metal_parity::*;
use std::ptr::null;
use std::time::Instant;

/// Mean seconds per call over a few calls after one warm-up call.
fn time(gpu: &Gpu, run: &dyn Fn()) -> f64 {
    run();
    gpu.sync();
    let iters = 20;
    let t = Instant::now();
    for _ in 0..iters {
        run();
    }
    gpu.sync();
    t.elapsed().as_secs_f64() / iters as f64
}

fn random_bytes(gpu: &Gpu, rng: &mut Rng, len: usize) -> Buf {
    gpu.bytes(&(0..len).map(|_| rng.next_u32() as u8).collect::<Vec<u8>>())
}

#[test]
#[ignore]
fn w4gemm_throughput() {
    let Some(gpu) = Gpu::open() else { return };
    let (n, k) = (3072usize, 3072usize);
    let mut rng = Rng::new(1);
    // Random inputs everywhere (all-zero operands run faster on Apple GPUs), with E4M3 scales of
    // 1 so values stay finite.
    let wq = random_bytes(&gpu, &mut rng, n * k / 2);
    let sf = gpu.bytes(&vec![0x38u8; n * k / 16]);
    let ones = gpu.f32s(&vec![1.0f32; 4096.max(n)]);
    let lut = gpu.f32s(&[0.1f32; 16]);
    let wb = gpu.u16s(&bf16s(&rng.vec(n * k, 1.0)));
    // Lift the GPU off its idle clocks before the first (smallest, most clock-sensitive) shape.
    let warm = gpu.zeros(4096 * n * 2);
    for _ in 0..20 {
        unsafe {
            gpu.be
                .gemm_float_raw(
                    warm.ptr(),
                    wb.ptr(),
                    null(),
                    warm.ptr(),
                    4096,
                    n,
                    k,
                    DType::BF16,
                    1.0,
                    0.0,
                )
                .expect("gemm");
        }
    }
    gpu.sync();
    for m in [1usize, 16, 256, 4096] {
        let a8 = random_bytes(&gpu, &mut rng, m * k);
        // BF16 values in [-1, 1]; read as FP16 the same bits are finite values in [-2, 2].
        let a16 = gpu.u16s(&bf16s(&rng.vec(m * k, 1.0)));
        let afp4 = random_bytes(&gpu, &mut rng, m * k / 2);
        let sfa = gpu.bytes(&vec![0x38u8; m * k / 16]);
        let out = gpu.zeros(m * n * 4);
        let flops = 2.0 * (m * n * k) as f64;
        let report = |name: &str, s: f64| {
            eprintln!(
                "{name:<14} m={m:<4} n={n} k={k}: {:8.3} ms, {:6.2} TFLOP/s",
                s * 1e3,
                flops / s / 1e12
            );
        };
        let dense = time(&gpu, &|| unsafe {
            gpu.be
                .gemm_float_raw(
                    a16.ptr(),
                    wb.ptr(),
                    null(),
                    out.ptr(),
                    m,
                    n,
                    k,
                    DType::BF16,
                    1.0,
                    0.0,
                )
                .expect("gemm");
        });
        report("dense bf16", dense);
        let w4a8 = time(&gpu, &|| unsafe {
            assert!(kernels::dk_w4a8_mma_gemm(
                a8.ptr() as *const i8,
                ones.ptr() as *const f32,
                wq.ptr() as *const u8,
                sf.ptr() as *const u8,
                ones.ptr() as *const f32,
                lut.ptr() as *const f32,
                null(),
                null(),
                null(),
                null(),
                out.ptr(),
                2,
                m as i64,
                n as i64,
                k as i64,
                16,
                0,
                gpu.stream(),
            ));
        });
        report("w4a8", w4a8);
        let fp4 = time(&gpu, &|| unsafe {
            assert!(kernels::dk_nvfp4_gemm(
                afp4.ptr() as *const u8,
                wq.ptr() as *const u8,
                sfa.ptr() as *const u8,
                sf.ptr() as *const u8,
                ones.ptr() as *const f32,
                ones.ptr() as *const f32,
                null(),
                null(),
                null(),
                null(),
                out.ptr(),
                2,
                m as i64,
                m as i64,
                n as i64,
                k as i64,
                0,
                gpu.stream(),
            ));
        });
        report("nvfp4 x nvfp4", fp4);
        for (dt, name) in [(2, "w4a16 bf16"), (1, "w4a16 f16")] {
            let s = time(&gpu, &|| unsafe {
                assert!(kernels::dk_nvfp4_w4a16_mma_gemm(
                    a16.ptr(),
                    wq.ptr() as *const u8,
                    sf.ptr() as *const u8,
                    ones.ptr() as *const f32,
                    null(),
                    out.ptr(),
                    dt,
                    m as i64,
                    n as i64,
                    k as i64,
                    gpu.stream(),
                ));
            });
            report(name, s);
        }
    }
}
