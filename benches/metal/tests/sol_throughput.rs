//! Sol / Spark sparse attention throughput next to BF16 flash attention at Wan 1.3B's
//! self-attention shape (run explicitly; it measures, it does not assert):
//!   cargo test --release --manifest-path benches/metal/Cargo.toml --test sol_throughput -- --ignored --nocapture

use dinkster_metal_parity::*;
use std::ptr::null;
use std::time::Instant;

fn time_ms(gpu: &Gpu, iters: usize, mut run: impl FnMut()) -> f64 {
    run();
    gpu.sync();
    let t = Instant::now();
    for _ in 0..iters {
        run();
    }
    gpu.sync();
    t.elapsed().as_secs_f64() * 1e3 / iters as f64
}

#[test]
#[ignore]
fn sol_spark_throughput() {
    let Some(gpu) = Gpu::open() else { return };
    let (s, h, d) = (4680usize, 12usize, 128usize);
    let n = s * h * d;
    let mut rng = Rng::new(5);
    let (q, k, v) = (
        rng.vec_bf16(n, 2.0),
        rng.vec_bf16(n, 2.0),
        rng.vec_bf16(n, 1.0),
    );
    let (qb, kb, vb) = (
        gpu.u16s(&bf16s(&q)),
        gpu.u16s(&bf16s(&k)),
        gpu.u16s(&bf16s(&v)),
    );
    let out = gpu.zeros(n * 2);
    let ws_bytes = unsafe { kernels::spark_attn_workspace_bytes(1, s as i32, h as i32) };
    let ws = gpu.zeros(ws_bytes);
    let row = (h * d) as i64;
    let sb = s as i64 * row;
    let ntb = s.div_ceil(64);
    let scale = 1.0 / (d as f32).sqrt();
    let iters = 5;

    let flash = time_ms(&gpu, iters, || unsafe {
        let rc = kernels::dk_flash_attn_bf16(
            qb.ptr(),
            sb,
            row,
            kb.ptr(),
            sb,
            row,
            vb.ptr(),
            sb,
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
    eprintln!("flash bf16 s={s} h={h} d={d}: {flash:.2} ms");
    eprintln!("workspace {:.1} MiB", ws_bytes as f64 / (1 << 20) as f64);

    for permille in [250u32, 500] {
        let topk = ((ntb as f32 * permille as f32 * 0.001).round() as i32).max(1);
        let sol = time_ms(&gpu, iters, || unsafe {
            kernels::launch_sol_attn_strided(
                qb.ptr(),
                kb.ptr(),
                vb.ptr(),
                out.ptr(),
                ws.ptr(),
                1,
                s as i32,
                s as i32,
                h as i32,
                d as i32,
                2,
                1.0,
                scale,
                null(),
                null(),
                1,
                0,
                0,
                0,
                0,
                0,
                sb,
                row,
                d as i64,
                sb,
                row,
                d as i64,
                sb,
                row,
                d as i64,
                sb,
                row,
                d as i64,
                0,
                gpu.stream(),
                null(),
                topk,
            );
        });
        let spark = time_ms(&gpu, iters, || unsafe {
            kernels::launch_spark_attn_strided(
                qb.ptr(),
                kb.ptr(),
                vb.ptr(),
                out.ptr(),
                ws.ptr(),
                1,
                s as i32,
                h as i32,
                d as i32,
                2,
                1.0,
                scale,
                0,
                topk,
                1,
                1,
                sb,
                row,
                d as i64,
                sb,
                row,
                d as i64,
                sb,
                row,
                d as i64,
                sb,
                row,
                d as i64,
                gpu.stream(),
            );
        });
        eprintln!(
            "top-{:.1}% ({topk} of {ntb} key blocks): sol_sparse {sol:.2} ms, spark_sparse {spark:.2} ms",
            permille as f64 / 10.0
        );
    }
}
