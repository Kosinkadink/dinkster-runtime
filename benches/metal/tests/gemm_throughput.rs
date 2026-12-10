//! Dense GEMM throughput on the Metal device (run explicitly; it measures, it does not assert):
//!   cargo test --release --manifest-path benches/metal/Cargo.toml --test gemm_throughput -- --ignored --nocapture

use dinkster_hal::DType;
use dinkster_metal_parity::*;
use std::time::Instant;

#[test]
#[ignore]
fn gemm_throughput() {
    let Some(gpu) = Gpu::open() else { return };
    // Square, Flux.1 512x512 (1536 tokens) and long-sequence shapes. Random inputs: all-zero
    // operands draw less power and run at higher clocks than real activations.
    let shapes = [
        (4096usize, 4096usize, 4096usize),
        (1536, 3072, 3072),
        (1536, 12288, 3072),
        (1536, 3072, 12288),
        (1536, 21504, 3072),
        (256, 3072, 3072),
        (16384, 3072, 3072),
    ];
    let only_bf16 = std::env::var("DK_GEMM_BF16_ONLY").is_ok();
    let mut rng = Rng::new(7);
    for &(m, n, k) in &shapes {
        let a = gpu.f32s(&rng.vec(m * k, 1.0));
        let b = gpu.f32s(&rng.vec(n * k, 1.0));
        let c = gpu.zeros(m * n * 4);
        for (dt, name) in [
            (DType::BF16, "bf16"),
            (DType::F16, "f16"),
            (DType::F32, "f32"),
        ] {
            if only_bf16 && dt != DType::BF16 {
                continue;
            }
            let run = || unsafe {
                gpu.be
                    .gemm_float_raw(
                        a.ptr(),
                        b.ptr(),
                        std::ptr::null(),
                        c.ptr(),
                        m,
                        n,
                        k,
                        dt,
                        1.0,
                        0.0,
                    )
                    .expect("gemm")
            };
            run();
            gpu.sync();
            let iters = 5;
            let t = Instant::now();
            for _ in 0..iters {
                run();
            }
            gpu.sync();
            let s = t.elapsed().as_secs_f64() / iters as f64;
            let tflops = 2.0 * (m * n * k) as f64 / s / 1e12;
            eprintln!("{name} {m}x{n}x{k}: {:.2} ms, {tflops:.2} TFLOP/s", s * 1e3);
        }
    }
}
