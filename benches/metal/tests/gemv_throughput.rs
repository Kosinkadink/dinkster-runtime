//! M = 1 GEMV bandwidth on the Metal device (run explicitly; it measures, it does not assert):
//!   cargo test --release --manifest-path benches/metal/Cargo.toml --test gemv_throughput -- --ignored --nocapture

use dinkster_metal_parity::*;
use std::ptr::null;
use std::time::Instant;

fn time<F: Fn()>(gpu: &Gpu, f: F) -> f64 {
    // Warm up long enough for the GPU to leave its low clock state.
    for _ in 0..200 {
        f();
    }
    gpu.sync();
    let iters = 200;
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    gpu.sync();
    t.elapsed().as_secs_f64() / iters as f64
}

#[test]
#[ignore]
fn gemv_throughput() {
    let Some(gpu) = Gpu::open() else { return };
    let (n, k) = (4096usize, 4096usize);
    let x = gpu.zeros(k * 2);
    let out = gpu.zeros(n * 2);
    let wb = gpu.zeros(n * k * 2);
    let s = time(&gpu, || unsafe {
        kernels::dk_bf16_gemv_fused(
            x.ptr(),
            null(),
            0.0,
            wb.ptr(),
            null(),
            null(),
            out.ptr(),
            n as i32,
            k as i32,
            0,
            gpu.stream(),
        )
    });
    eprintln!(
        "bf16 gemv {n}x{k}: {:.1} us, {:.0} GB/s",
        s * 1e6,
        (n * k * 2) as f64 / s / 1e9
    );
    let w8 = gpu.zeros(n * k);
    let sc = gpu.f32s(&vec![1.0; n]);
    let s = time(&gpu, || unsafe {
        kernels::dk_fp8_gemv_fused_bf16(
            x.ptr(),
            null(),
            0.0,
            w8.ptr() as *const u8,
            sc.ptr() as *const f32,
            0,
            null(),
            null(),
            out.ptr(),
            n as i32,
            k as i32,
            0,
            gpu.stream(),
        )
    });
    eprintln!(
        "fp8 gemv {n}x{k}: {:.1} us, {:.0} GB/s",
        s * 1e6,
        (n * k) as f64 / s / 1e9
    );
    // Q4_K: 144 bytes per 256 elements; Q6_K: 210 per 256; Q8_0: 34 per 32.
    for (ty, name, eb, bb) in [
        (12u32, "q4_k", 256usize, 144usize),
        (14, "q6_k", 256, 210),
        (8, "q8_0", 32, 34),
        (23, "iq4_xs", 256, 136),
    ] {
        let wq = gpu.zeros(n * k / eb * bb);
        let s = time(&gpu, || unsafe {
            assert!(kernels::dk_gguf_gemv_fused_bf16(
                x.ptr(),
                null(),
                0.0,
                wq.ptr() as *const u8,
                ty,
                null(),
                null(),
                out.ptr(),
                n as i32,
                k as i32,
                0,
                gpu.stream()
            ));
        });
        eprintln!(
            "{name} gemv {n}x{k}: {:.1} us, {:.0} GB/s",
            s * 1e6,
            (n * k / eb * bb) as f64 / s / 1e9
        );
    }
}
