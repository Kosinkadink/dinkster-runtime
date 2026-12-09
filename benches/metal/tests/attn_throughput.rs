//! Flash attention throughput on the Metal device (run explicitly; it measures, it does not assert):
//!   cargo test --release --manifest-path benches/metal/Cargo.toml --test attn_throughput -- --ignored --nocapture

use dinkster_metal_parity::*;
use std::time::Instant;

#[test]
#[ignore]
fn flash_attn_throughput() {
    let Some(gpu) = Gpu::open() else { return };
    // (seq, heads, head_dim): Wan 1.3B and Flux self-attention, SDXL and SD1.5 spatial attention.
    let shapes = [
        (4680usize, 12usize, 128usize),
        (4608, 24, 128),
        (4096, 10, 64),
        (4096, 8, 40),
    ];
    for &(s, h, d) in &shapes {
        let n = s * h * d;
        let host: Vec<f32> = (0..n)
            .map(|i| ((i * 7919 % 1013) as f32 / 1013.0 - 0.5) * 2.0)
            .collect();
        for bf16 in [true, false] {
            let bits: Vec<u16> = if bf16 {
                host.iter().map(|&x| f32_to_bf16(x)).collect()
            } else {
                host.iter().map(|&x| f32_to_f16(x)).collect()
            };
            let q = gpu.u16s(&bits);
            let out = gpu.zeros(n * 2);
            let f = if bf16 {
                kernels::dk_flash_attn_bf16
            } else {
                kernels::dk_flash_attn_f16
            };
            let row = (h * d) as i64;
            let run = || unsafe {
                let rc = f(
                    q.ptr(),
                    s as i64 * row,
                    row,
                    q.ptr(),
                    s as i64 * row,
                    row,
                    q.ptr(),
                    s as i64 * row,
                    row,
                    out.ptr(),
                    1,
                    s as i32,
                    s as i32,
                    h as i32,
                    h as i32,
                    d as i32,
                    0,
                    gpu.stream(),
                );
                assert_eq!(rc, 0);
            };
            run();
            gpu.sync();
            let iters = 5;
            let t = Instant::now();
            for _ in 0..iters {
                run();
            }
            gpu.sync();
            let sec = t.elapsed().as_secs_f64() / iters as f64;
            let tflops = 4.0 * (s * s * h * d) as f64 / sec / 1e12;
            let name = if bf16 { "bf16" } else { "f16" };
            eprintln!(
                "{name} s={s} h={h} d={d}: {:.2} ms, {tflops:.2} TFLOP/s",
                sec * 1e3
            );
        }
    }
}
