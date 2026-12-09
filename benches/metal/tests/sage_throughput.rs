//! INT8 SageAttention and FP8 PV-skip attention throughput at Wan 1.3B's self-attention shape,
//! next to BF16 flash attention (run explicitly; it measures, it does not assert):
//!   cargo test --release --manifest-path benches/metal/Cargo.toml --test sage_throughput -- --ignored --nocapture

use dinkster_metal_parity::*;
use std::ptr::{null, null_mut};
use std::time::Instant;

fn time_ms(gpu: &Gpu, iters: usize, mut f: impl FnMut()) -> f64 {
    f();
    gpu.sync();
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    gpu.sync();
    t.elapsed().as_secs_f64() * 1e3 / iters as f64
}

#[test]
#[ignore]
fn sage_and_fp8_attn_throughput() {
    let Some(gpu) = Gpu::open() else { return };
    let (s, h, d) = (4680usize, 12usize, 128usize);
    let n = s * h * d;
    let host: Vec<f32> = (0..n)
        .map(|i| ((i * 7919 % 1013) as f32 / 1013.0 - 0.5) * 2.0)
        .collect();
    let x = gpu.u16s(&bf16s(&host));
    let out = gpu.zeros(n * 2);
    let row = (h * d) as i64;
    let flops = 4.0 * (s * s * h * d) as f64;
    let report = |name: &str, ms: f64| {
        eprintln!(
            "{name} s={s} h={h} d={d}: {ms:.2} ms, {:.2} TFLOP/s",
            flops / ms / 1e9
        )
    };

    let flash = time_ms(&gpu, 5, || unsafe {
        let rc = kernels::dk_flash_attn_bf16(
            x.ptr(),
            s as i64 * row,
            row,
            x.ptr(),
            s as i64 * row,
            row,
            x.ptr(),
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
    });
    report("bf16 flash", flash);

    // The CkInt8 workspace contract: 128-key tiles past 1024 keys at head_dim >= 128.
    let ck = 128usize;
    let padded = s.div_ceil(ck) * ck;
    let qi = gpu.zeros(n);
    let ki = gpu.zeros(n);
    let vi = gpu.zeros(h * d * padded);
    let qs = gpu.zeros(h * s.div_ceil(128) * 32 * 4);
    let ks = gpu.zeros(h * s.div_ceil(ck) * 16);
    let vs = gpu.zeros(h * d * 4);
    let anchors = gpu.zeros(h * 4);
    let quant = || unsafe {
        kernels::launch_quant_qk_per_thread_int8(
            x.ptr(),
            qi.ptr(),
            qs.ptr(),
            x.ptr(),
            ki.ptr(),
            ks.ptr(),
            1,
            h as i32,
            s as i32,
            h as i32,
            s as i32,
            d as i32,
            128,
            32,
            ck as i32,
            ck as i32,
            s as i64 * row,
            d as i64,
            row,
            s as i64 * row,
            d as i64,
            row,
            2,
            anchors.ptr(),
            gpu.stream(),
        );
        kernels::launch_quant_v_int8_kernel(
            x.ptr(),
            vi.ptr(),
            vs.ptr(),
            1,
            h as i32,
            s as i32,
            d as i32,
            padded as i32,
            s as i64 * row,
            d as i64,
            row,
            2,
            gpu.stream(),
        );
    };
    let attn = || unsafe {
        kernels::launch_sage_attn_kernel(
            qi.ptr(),
            ki.ptr(),
            vi.ptr(),
            out.ptr(),
            qs.ptr(),
            ks.ptr(),
            vs.ptr(),
            null(),
            0,
            0,
            0,
            0,
            0,
            ck as i32,
            1,
            s as i32,
            s as i32,
            h as i32,
            h as i32,
            d as i32,
            (h * s * d) as i64,
            d as i32,
            (s * d) as i64,
            (h * s * d) as i64,
            d as i32,
            (s * d) as i64,
            (h * d * padded) as i64,
            (d * padded) as i64,
            padded as i32,
            s as i64 * row,
            row as i32,
            d as i64,
            1.0 / (d as f32).sqrt(),
            2,
            gpu.stream(),
            null(),
        );
    };
    let quant_ms = time_ms(&gpu, 5, quant);
    let attn_ms = time_ms(&gpu, 5, attn);
    let full_ms = time_ms(&gpu, 5, || {
        quant();
        attn();
    });
    eprintln!("int8 sage quantize Q/K/V s={s} h={h} d={d}: {quant_ms:.2} ms");
    report("int8 sage attention kernel", attn_ms);
    report("int8 sage quantize + attention", full_ms);

    let scratch_bytes = 2 * n + 4 * s * h + h * d * s.div_ceil(64) * 64 + (1 << 20);
    let scratch = gpu.zeros(scratch_bytes);
    for eps in [0.0f32, 1e-3] {
        let ms = time_ms(&gpu, 5, || unsafe {
            let ok = kernels::dk_fp8_pvskip_attn_bf16(
                x.ptr(),
                s as i64 * row,
                row,
                d as i64,
                x.ptr(),
                s as i64 * row,
                row,
                d as i64,
                x.ptr(),
                s as i64 * row,
                row,
                d as i64,
                out.ptr(),
                s as i64 * row,
                row,
                d as i64,
                scratch.ptr(),
                scratch_bytes,
                1,
                s as i32,
                s as i32,
                h as i32,
                h as i32,
                d as i32,
                0,
                eps,
                null_mut(),
                null_mut(),
                gpu.stream(),
            );
            assert!(ok);
        });
        report(&format!("fp8 pv-skip eps={eps}"), ms);
    }
}
