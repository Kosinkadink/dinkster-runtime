//! GroupNorm + SiLU throughput on the Metal device (run explicitly; it measures, it does not assert):
//!   cargo test --release --manifest-path benches/metal/Cargo.toml --test norm_throughput -- --ignored --nocapture

use dinkster_metal_parity::*;
use std::time::Instant;

#[test]
#[ignore]
fn groupnorm_silu_throughput() {
    let Some(gpu) = Gpu::open() else { return };
    // (n, hw, c) with 32 groups: SDXL UNet blocks at batch 2, then the SDXL VAE decoder at 1024x1024.
    let shapes = [
        (2usize, 16384usize, 320usize),
        (2, 4096, 640),
        (2, 1024, 1280),
        (1, 1048576, 128),
        (1, 262144, 256),
        (1, 65536, 512),
    ];
    for &(n, hw, c) in &shapes {
        let elems = n * hw * c;
        let host: Vec<u16> = (0..elems)
            .map(|i| f32_to_bf16(((i * 7919 % 1013) as f32 / 1013.0 - 0.5) * 2.0))
            .collect();
        let x = gpu.u16s(&host);
        let w = gpu.f32s(&vec![1.0f32; c]);
        let b = gpu.f32s(&vec![0.0f32; c]);
        let out = gpu.zeros(elems * 2);
        let run = || unsafe {
            kernels::dk_groupnorm_silu_nhwc_bf16(
                x.ptr(),
                w.ptr() as *const f32,
                b.ptr() as *const f32,
                out.ptr(),
                n as i32,
                hw as i32,
                c as i32,
                32,
                1e-5,
                1,
                gpu.stream(),
            );
        };
        // Warm runs first so the GPU clock has ramped before timing.
        for _ in 0..5 {
            run();
        }
        gpu.sync();
        let iters = 10;
        let t = Instant::now();
        for _ in 0..iters {
            run();
        }
        gpu.sync();
        let sec = t.elapsed().as_secs_f64() / iters as f64;
        // One read for the statistics, one read and one write for the output.
        let gbs = 3.0 * (elems * 2) as f64 / sec / 1e9;
        eprintln!("n={n} hw={hw} c={c}: {:.3} ms, {gbs:.0} GB/s", sec * 1e3);
    }
}
