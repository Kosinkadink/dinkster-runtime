//! Device tests. They run on any Vulkan 1.2+ driver, including Mesa lavapipe
//! (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`), and return early when no device
//! is visible.

use super::context::code;
use super::*;
use crate::BackendRegistry;

fn open(budget: usize) -> Option<Arc<DeviceContext>> {
    if device_count() == 0 {
        return None;
    }
    Some(DeviceContext::open(0, budget).expect("open Vulkan device 0"))
}

fn pattern(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 24) as u8
        })
        .collect()
}

/// Exercises stream ordering across the compute and DMA streams (joined by an event), staged
/// copies larger than one staging chunk, fills with unaligned edges, pitched copies, and
/// readback into both pinned and pageable memory.
#[test]
fn copies_fills_and_cross_stream_events_match_host_model() {
    let Some(ctx) = open(1 << 30) else { return };
    let n = stream::STAGING_CHUNK + (8 << 20) + 7;
    let data = pattern(n, 1);
    let (a, am) = ctx.alloc(n).unwrap();
    let (b, bm) = ctx.alloc(n).unwrap();
    let (c, d) = (&ctx.compute, &ctx.dma);

    unsafe { c.memcpy_h2d(a, data.as_ptr(), n) }.unwrap();
    c.memcpy_d2d(b, a, n).unwrap();
    c.memset(b + 3, 0xAB, 10).unwrap();
    c.memset(b + 4096, 0x5C, 8194).unwrap();
    c.memset(b + 70_001, 0x11, 2).unwrap();
    c.memcpy_2d(b + 1_000_000, 300, a + 50, 200, 100, 7)
        .unwrap();
    let ev = Event::new();
    ev.record(c).unwrap();
    ev.wait_on(d).unwrap();

    let pinned = PinnedHost::alloc(n).unwrap();
    let mut pageable = vec![0u8; n];
    unsafe {
        d.memcpy_d2h(pinned.as_ptr(), b, n).unwrap();
        d.memcpy_d2h(pageable.as_mut_ptr(), b, n).unwrap();
    }
    d.synchronize().unwrap();

    let mut want = data.clone();
    want[3..13].fill(0xAB);
    want[4096..4096 + 8194].fill(0x5C);
    want[70_001..70_003].fill(0x11);
    for r in 0..7 {
        let (dst, src) = (1_000_000 + r * 300, 50 + r * 200);
        want[dst..dst + 100].copy_from_slice(&data[src..src + 100]);
    }
    assert!(
        pageable == want,
        "pageable readback differs from the host model"
    );
    assert!(
        pinned.as_slice()[..n] == want[..],
        "pinned readback differs from the host model"
    );

    ctx.free(a, am);
    ctx.free(b, bm);
}

/// A pageable readback is visible to the host as soon as an event recorded after it reports
/// completion, and as soon as a stream that waited on that event is synchronized, and it
/// lands before any readback the event orders after it.
#[test]
fn pageable_readback_is_visible_once_a_later_event_completes() {
    let Some(ctx) = open(1 << 30) else { return };
    let n = 1 << 20;
    let (p, pm) = ctx.alloc(n).unwrap();
    let (c, d) = (&ctx.compute, &ctx.dma);
    c.memset(p, 0x37, n).unwrap();

    let mut polled = vec![0u8; n];
    unsafe { c.memcpy_d2h(polled.as_mut_ptr(), p, n) }.unwrap();
    let ev = Event::new();
    ev.record(c).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !ev.is_complete() {
        assert!(
            std::time::Instant::now() < deadline,
            "event never completed"
        );
        std::thread::yield_now();
    }
    assert!(
        polled.iter().all(|&x| x == 0x37),
        "readback stale after the event reported completion"
    );

    // `earlier` is written only by the compute stream; `later` is written by both, and the
    // event orders the DMA stream's readback last.
    let mut earlier = vec![0u8; n];
    let mut later = vec![0u8; n];
    unsafe {
        c.memcpy_d2h(earlier.as_mut_ptr(), p, n).unwrap();
        c.memcpy_d2h(later.as_mut_ptr(), p, n).unwrap();
    }
    let ev = Event::new();
    ev.record(c).unwrap();
    ev.wait_on(d).unwrap();
    d.memset(p, 0x59, n).unwrap();
    unsafe { d.memcpy_d2h(later.as_mut_ptr(), p, n) }.unwrap();
    d.synchronize().unwrap();
    assert!(
        earlier.iter().all(|&x| x == 0x37),
        "readback stale after synchronizing a stream that waited on it"
    );
    assert!(
        later.iter().all(|&x| x == 0x59),
        "an earlier event-ordered readback overwrote a later one"
    );

    ctx.free(p, pm);
}

/// A graph longer than one submission replays its command buffers in order: a chain of 100
/// dependent copies, spread over several command buffers, carries each launch's input to the
/// last slot.
#[test]
fn long_captured_graph_replays_in_order() {
    let Some(ctx) = open(1 << 30) else { return };
    let slots = 101usize;
    let (p, pm) = ctx.alloc(slots * 4).unwrap();
    let c = &ctx.compute;
    c.memset(p, 0, slots * 4).unwrap();
    c.begin_capture().unwrap();
    for i in 0..slots as u64 - 1 {
        c.memcpy_d2d(p + (i + 1) * 4, p + i * 4, 4).unwrap();
    }
    let graph = c.end_capture().unwrap();
    for round in 1..=3u32 {
        let v = 0x1000_0000 + round;
        unsafe { c.memcpy_h2d(p, v.to_ne_bytes().as_ptr(), 4) }.unwrap();
        c.launch(&graph).unwrap();
        let got = download(&ctx, p, slots * 4);
        let want: Vec<u8> = (0..slots).flat_map(|_| v.to_ne_bytes()).collect();
        assert!(got == want, "replay {round} lost the order of its command buffers");
    }
    drop(graph);
    ctx.free(p, pm);
}

/// A captured graph re-reads pinned host memory at every launch, like a CUDA graph, and a
/// pageable copy inside a capture invalidates it instead of baking in stale data.
#[test]
fn captured_graph_replays_against_current_pinned_contents() {
    let Some(ctx) = open(1 << 30) else { return };
    if !ctx.shared.info.has_external_memory_host {
        return;
    }
    let len = 1 << 20;
    let mut src = PinnedHost::alloc(len).unwrap();
    let out = PinnedHost::alloc(len).unwrap();
    let (a, am) = ctx.alloc(len).unwrap();
    let (b, bm) = ctx.alloc(len).unwrap();
    let c = &ctx.compute;

    c.begin_capture().unwrap();
    unsafe { c.memcpy_h2d(a, src.as_ptr(), len) }.unwrap();
    c.memcpy_d2d(b, a, len).unwrap();
    c.memset(b + 7, 0, 5).unwrap();
    unsafe { c.memcpy_d2h(out.as_ptr(), b, len) }.unwrap();
    let graph = c.end_capture().unwrap();

    for round in 0..3u64 {
        let input = pattern(len, 100 + round);
        src.as_mut_slice()[..len].copy_from_slice(&input);
        c.launch(&graph).unwrap();
        c.synchronize().unwrap();
        let mut want = input;
        want[7..12].fill(0);
        assert!(
            out.as_slice()[..len] == want[..],
            "replay {round} did not use the current input"
        );
    }
    drop(graph);

    c.begin_capture().unwrap();
    let pageable = [1u8; 16];
    assert!(unsafe { c.memcpy_h2d(a, pageable.as_ptr(), 16) }.is_err());
    assert!(c.end_capture().is_err());
    unsafe { c.memcpy_h2d(a, pageable.as_ptr(), 16) }.unwrap();
    c.synchronize().unwrap();

    ctx.free(a, am);
    ctx.free(b, bm);
}

/// Budget admission and the demote / re-promote cycle a block streamer runs when the device
/// budget shrinks under it (for example a WDDM Local budget drop): the deficit equals the
/// exact overshoot, demoting the tail blocks clears it, and re-promoted blocks come back
/// bit-identical.
#[test]
fn budget_pressure_demotes_and_repromotes_blocks_bit_exactly() {
    let Some(ctx) = open(1 << 30) else { return };
    let block = 8 << 20;
    let base_used = ctx.allocated_bytes();
    let budget = base_used + 6 * block;
    ctx.set_budget(budget);

    let originals: Vec<Vec<u8>> = (0..6).map(|i| pattern(block, 10 + i)).collect();
    let mut blocks: Vec<Option<(u64, usize)>> = Vec::new();
    for host in &originals {
        let (p, m) = ctx.alloc(block).unwrap();
        assert_eq!(m, block);
        unsafe { ctx.dma.memcpy_h2d(p, host.as_ptr(), block) }.unwrap();
        blocks.push(Some((p, m)));
    }
    ctx.dma.synchronize().unwrap();
    assert_eq!(ctx.allocated_bytes(), budget);
    assert_eq!(ctx.alloc(1), Err(code::OVER_BUDGET));
    assert_eq!(ctx.allocated_bytes(), budget);
    assert_eq!(ctx.pressure_deficit(0), 0);

    ctx.set_budget(budget - 2 * block - block / 2);
    assert_eq!(ctx.pressure_deficit(0), 2 * block + block / 2);

    let mut parked: Vec<(usize, Vec<u8>)> = Vec::new();
    for i in (0..6).rev() {
        if ctx.pressure_deficit(0) == 0 {
            break;
        }
        let (p, m) = blocks[i].take().unwrap();
        let mut host = vec![0u8; block];
        unsafe { ctx.dma.memcpy_d2h(host.as_mut_ptr(), p, block) }.unwrap();
        ctx.dma.synchronize().unwrap();
        ctx.free(p, m);
        parked.push((i, host));
    }
    assert_eq!(
        parked.len(),
        3,
        "exactly three tail blocks cover a 2.5-block deficit"
    );
    assert_eq!(ctx.pressure_deficit(0), 0);

    ctx.set_budget(budget);
    for (i, host) in parked {
        let (p, m) = ctx.alloc(block).unwrap();
        unsafe { ctx.dma.memcpy_h2d(p, host.as_ptr(), block) }.unwrap();
        blocks[i] = Some((p, m));
    }
    ctx.dma.synchronize().unwrap();
    for (i, slot) in blocks.iter().enumerate() {
        let (p, _) = slot.unwrap();
        let mut back = vec![0u8; block];
        unsafe { ctx.compute.memcpy_d2h(back.as_mut_ptr(), p, block) }.unwrap();
        ctx.compute.synchronize().unwrap();
        assert!(
            back == originals[i],
            "block {i} changed across demotion and re-promotion"
        );
    }
    for (p, m) in blocks.into_iter().flatten() {
        ctx.free(p, m);
    }
    assert_eq!(ctx.allocated_bytes(), base_used);

    // A request above everything the device can back is refused outright, whatever the budget.
    let limit = ctx.max_alloc_bytes();
    assert!(limit > 0 && limit % context::GRANULARITY == 0);
    assert!(limit as u64 <= ctx.shared.info.max_buffer_size);
    let max = ctx.shared.max_device_alloc();
    assert!(max >= limit as u64);
    ctx.set_budget(usize::MAX);
    if let Some(too_big) = usize::try_from(max).ok().and_then(|n| n.checked_add(1)) {
        assert_eq!(ctx.alloc(too_big), Err(code::TOO_LARGE));
    }
    assert_eq!(ctx.alloc(usize::MAX), Err(code::TOO_LARGE));
    assert_eq!(ctx.allocated_bytes(), base_used);
}

/// The registry discovers and opens Vulkan devices behind `DeviceBackend`, and the trait's
/// synchronous copies reach device memory.
#[test]
fn registry_opens_vulkan_backend() {
    if device_count() == 0 {
        return;
    }
    assert!(BackendRegistry::compiled_backends().contains(&BackendKind::Vulkan));
    assert_eq!(
        BackendRegistry::device_count(BackendKind::Vulkan),
        device_count()
    );
    let be = BackendRegistry::open_device(BackendKind::Vulkan, 0, 1 << 30).unwrap();
    assert_eq!(be.kind(), BackendKind::Vulkan);
    assert_eq!(be.capabilities().kind, BackendKind::Vulkan);
    let (ws, cap) = be.workspace_ptr_and_cap();
    assert!(!ws.is_null() && cap >= 32 << 20);
    let data = pattern(cap, 7);
    let mut back = vec![0u8; cap];
    unsafe {
        be.copy_h2d_sync(ws, &data).unwrap();
        be.copy_d2h_sync(&mut back, ws).unwrap();
    }
    assert!(back == data);
}

fn upload(ctx: &DeviceContext, bytes: &[u8]) -> (u64, usize) {
    let (p, m) = ctx.alloc(bytes.len().max(4)).unwrap();
    unsafe { ctx.compute.memcpy_h2d(p, bytes.as_ptr(), bytes.len()) }.unwrap();
    (p, m)
}

fn download(ctx: &DeviceContext, p: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    unsafe { ctx.compute.memcpy_d2h(out.as_mut_ptr(), p, len) }.unwrap();
    ctx.compute.synchronize().unwrap();
    out
}

/// Values in [-1, 1) on a 1/256 grid, exactly representable in BF16, FP16 and FP32.
fn grid_values(n: usize, seed: u64) -> Vec<f32> {
    pattern(n, seed)
        .into_iter()
        .map(|b| (b as f32 - 128.0) / 128.0)
        .collect()
}

fn encode(vals: &[f32], dtype: i32) -> Vec<u8> {
    match dtype {
        0 => bytemuck::cast_slice(vals).to_vec(),
        1 => vals
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect(),
        _ => vals
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
            .collect(),
    }
}

fn decode(bytes: &[u8], dtype: i32) -> Vec<f32> {
    match dtype {
        0 => bytemuck::cast_slice::<u8, f32>(bytes).to_vec(),
        1 => bytes
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        _ => bytes
            .chunks_exact(2)
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
    }
}

/// The GEMM kernels a device runs for `dtype`: the portable one, plus the cooperative-matrix
/// one when the device enabled it.
fn gemm_kernels(ctx: &DeviceContext, dtype: i32) -> Vec<&'static Kernel> {
    let portable = gemm::kernel_for(dtype, ShaderCaps::default()).unwrap();
    let chosen = gemm::kernel_for(dtype, ctx.compute.shader_caps()).unwrap();
    if std::ptr::eq(portable, chosen) {
        vec![portable]
    } else {
        vec![portable, chosen]
    }
}

/// GEMM matches an FP64 reference of `alpha * A @ B^T + beta * C + bias` for every element
/// type and kernel variant, with shapes that leave partial tiles on all three dimensions.
#[test]
fn gemm_matches_reference_for_every_dtype() {
    let Some(ctx) = open(1 << 30) else { return };
    for (dtype, m, n, k, with_bias, alpha, beta) in [
        (2, 67, 130, 45, true, 0.75f32, 0.5f32),
        (1, 64, 64, 64, false, 1.0, 0.0),
        (1, 129, 70, 261, true, 0.5, 0.25),
        (0, 5, 3, 300, true, 1.0, 0.0),
        (5, 130, 17, 70, true, -1.0, 1.0),
    ] {
        let (in_dt, out_dt) = if dtype == 5 { (2, 0) } else { (dtype, dtype) };
        let a = grid_values(m * k, 11);
        let b = grid_values(n * k, 12);
        let bias = grid_values(n, 13);
        let c0 = grid_values(m * n, 14);
        let (pa, ma) = upload(&ctx, &encode(&a, in_dt));
        let (pb, mb) = upload(&ctx, &encode(&b, in_dt));
        let (pbias, mbias) = upload(&ctx, &encode(&bias, out_dt));
        for kernel in gemm_kernels(&ctx, dtype) {
            let (pc, mc) = upload(&ctx, &encode(&c0, out_dt));
            gemm::launch(
                &ctx.compute,
                kernel,
                pa,
                pb,
                if with_bias { pbias } else { 0 },
                pc,
                (0, 0),
                m as i64,
                n as i64,
                k as i64,
                alpha,
                beta,
            )
            .unwrap();
            let out_bytes = if out_dt == 0 { 4 } else { 2 };
            let got = decode(&download(&ctx, pc, m * n * out_bytes), out_dt);
            let tol = match out_dt {
                0 => 1e-4,
                1 => 2e-3,
                _ => 1.6e-2,
            };
            let mut worst = 0.0f64;
            for i in 0..m {
                for j in 0..n {
                    let dot: f64 = (0..k)
                        .map(|t| a[i * k + t] as f64 * b[j * k + t] as f64)
                        .sum();
                    let mut want = alpha as f64 * dot + beta as f64 * c0[i * n + j] as f64;
                    if with_bias {
                        want += bias[j] as f64;
                    }
                    let err = (got[i * n + j] as f64 - want).abs() / want.abs().max(1.0);
                    worst = worst.max(err);
                }
            }
            assert!(
                worst <= tol,
                "{} {m}x{n}x{k}: relative error {worst} > {tol}",
                kernel.name
            );
            ctx.free(pc, mc);
        }
        for (p, mm) in [(pa, ma), (pb, mb), (pbias, mbias)] {
            ctx.free(p, mm);
        }
    }
}

fn e4m3(b: u8) -> f32 {
    let (s, e, m) = (b >> 7, (b >> 3) & 15, b & 7);
    let v = if e == 0 {
        m as f32 / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7)
    };
    if s == 1 {
        -v
    } else {
        v
    }
}

/// The cooperative-matrix GEMM sums a long K at least about as accurately as the portable
/// kernel, which adds in FP32 one product at a time. Inputs carry full BF16 mantissas over nine
/// binades, so every product is exact in FP32 and only the summation rounds; the cooperative
/// kernel may not drift from the FP64 reference by more than twice the portable one (feeding
/// the running sum back through AMD WMMA drifts about six times as far). Runs where the device
/// has the cooperative variant.
#[test]
fn long_k_gemm_variants_round_alike() {
    let Some(ctx) = open(1 << 30) else { return };
    let kernels = gemm_kernels(&ctx, 5);
    if kernels.len() < 2 {
        return;
    }
    let (m, n, k) = (64usize, 64usize, 10240usize);
    let vals = |count: usize, seed: u64| -> Vec<f32> {
        pattern(count * 2, seed)
            .chunks_exact(2)
            .map(|c| {
                let mant = 1.0 + (c[0] & 0x7f) as f32 / 128.0;
                let sign = if c[0] & 0x80 != 0 { -1.0 } else { 1.0 };
                sign * mant * 2f32.powi((c[1] % 9) as i32 - 4)
            })
            .collect()
    };
    let (a, b) = (vals(m * k, 51), vals(n * k, 52));
    let want: Vec<f64> = (0..m * n)
        .map(|o| {
            let (i, j) = (o / n, o % n);
            (0..k)
                .map(|t| a[i * k + t] as f64 * b[j * k + t] as f64)
                .sum()
        })
        .collect();
    let scale = (want.iter().map(|w| w * w).sum::<f64>() / want.len() as f64).sqrt();
    let (pa, ma) = upload(&ctx, &encode(&a, 2));
    let (pb, mb) = upload(&ctx, &encode(&b, 2));
    let (pc, mc) = ctx.alloc(m * n * 4).unwrap();
    let errs: Vec<f64> = kernels
        .iter()
        .map(|kernel| {
            gemm::launch(
                &ctx.compute,
                kernel,
                pa,
                pb,
                0,
                pc,
                (0, 0),
                m as i64,
                n as i64,
                k as i64,
                1.0,
                0.0,
            )
            .unwrap();
            let got = decode(&download(&ctx, pc, m * n * 4), 0);
            let sq: f64 = got.iter().zip(&want).map(|(&g, w)| (g as f64 - w).powi(2)).sum();
            (sq / want.len() as f64).sqrt() / scale
        })
        .collect();
    eprintln!(
        "long-K GEMM relative RMS error: {} {:.3e}, {} {:.3e}",
        kernels[0].name, errs[0], kernels[1].name, errs[1]
    );
    assert!(errs[1] <= 2.0 * errs[0] + 1e-7, "{errs:?}");
    for (p, mm) in [(pa, ma), (pb, mb), (pc, mc)] {
        ctx.free(p, mm);
    }
}

/// INT8 GEMM is exact; FP8 GEMM applies its device-side scalar scales, and treats absent
/// scales as 1.
#[test]
fn int8_and_fp8_gemms_match_reference() {
    let Some(ctx) = open(1 << 30) else { return };
    let (m, n, k) = (70usize, 33usize, 1100usize);
    let a: Vec<u8> = pattern(m * k, 21);
    let b: Vec<u8> = pattern(n * k, 22);
    let (pa, ma) = upload(&ctx, &a);
    let (pb, mb) = upload(&ctx, &b);
    let (pc, mc) = ctx.alloc(m * n * 4).unwrap();

    gemm::gemm_s8_s32(&ctx.compute, pa, pb, pc, m as i64, n as i64, k as i64).unwrap();
    let got: Vec<i32> = bytemuck::cast_slice(&download(&ctx, pc, m * n * 4)).to_vec();
    for i in 0..m {
        for j in 0..n {
            let want: i32 = (0..k)
                .map(|t| a[i * k + t] as i8 as i32 * b[j * k + t] as i8 as i32)
                .sum();
            assert_eq!(got[i * n + j], want, "int8 element ({i}, {j})");
        }
    }

    // E4M3 bytes without the two NaN encodings, small enough that the sums stay finite.
    let fp8 = |v: Vec<u8>| -> Vec<u8> { v.into_iter().map(|x| x & 0xb7).collect() };
    let (a8, b8) = (fp8(a), fp8(b));
    unsafe {
        ctx.compute.memcpy_h2d(pa, a8.as_ptr(), a8.len()).unwrap();
        ctx.compute.memcpy_h2d(pb, b8.as_ptr(), b8.len()).unwrap();
    }
    let (ps, ms) = upload(&ctx, bytemuck::cast_slice(&[0.5f32, 3.0f32]));
    let mut fp8_kernels = vec![&shaders::GEMM_FP8_BF16];
    if ctx.compute.shader_caps().coop_f16 {
        fp8_kernels.push(&shaders::GEMM_COOP_FP8_BF16);
    }
    for kernel in fp8_kernels {
        for (sa, sb, scale) in [(ps, ps + 4, 1.5f64), (ps, 0, 0.5), (0, 0, 1.0)] {
            gemm::launch(
                &ctx.compute,
                kernel,
                pa,
                pb,
                0,
                pc,
                (sa, sb),
                m as i64,
                n as i64,
                k as i64,
                1.0,
                0.0,
            )
            .unwrap();
            let got = decode(&download(&ctx, pc, m * n * 2), 2);
            for i in 0..m {
                for j in 0..n {
                    let dot: f64 = (0..k)
                        .map(|t| e4m3(a8[i * k + t]) as f64 * e4m3(b8[j * k + t]) as f64)
                        .sum();
                    let want = dot * scale;
                    let err = (got[i * n + j] as f64 - want).abs() / want.abs().max(1.0);
                    assert!(
                        err < 1.6e-2,
                        "{} element ({i}, {j}): {} vs {want}",
                        kernel.name,
                        got[i * n + j]
                    );
                }
            }
        }
    }
    for (p, mm) in [(pa, ma), (pb, mb), (pc, mc), (ps, ms)] {
        ctx.free(p, mm);
    }
}

/// An allocation above the buffer size limit spans several buffers at consecutive device
/// addresses: copies, fills and a kernel reading across the first boundary all see one range.
/// Checked with a lowered buffer limit on every driver, and with the device's own limits where
/// the device can back an allocation above them.
#[test]
fn allocation_above_buffer_limit_spans_buffers() {
    let Some(ctx) = open(1 << 30) else { return };
    let real = ctx.shared.buffer_limit.load(Ordering::Relaxed);
    ctx.shared.buffer_limit.store(32 << 20, Ordering::Relaxed);
    assert!(check_spanned_allocation(&ctx));
    ctx.shared.buffer_limit.store(real, Ordering::Relaxed);
    check_spanned_allocation(&ctx);
}

/// Allocates 6 MiB more than one buffer holds and checks the whole range. Returns false when
/// the device cannot back it.
fn check_spanned_allocation(ctx: &DeviceContext) -> bool {
    let span = ctx.max_alloc_bytes();
    let size = span + (6 << 20);
    if (size as u64) > ctx.shared.max_device_alloc() {
        return false;
    }
    let base_used = ctx.allocated_bytes();
    ctx.set_budget(base_used + size + (256 << 20));
    let (p, mapped) = match ctx.alloc(size) {
        Ok(a) => a,
        // The driver declined to place blocks at consecutive addresses.
        Err(code::TOO_LARGE) => return false,
        Err(c) => panic!("allocating {size} bytes failed ({c})"),
    };
    let boundary = p + span as u64;
    assert!(ctx.shared.segment(boundary - 4, 8).is_some_and(|(_, n)| n == 4));
    assert!(ctx.shared.segment(p + (size - 4) as u64, 8).is_none());

    // Copies and fills across the boundary, in both directions and device to device.
    let data = pattern(3 << 20, 41);
    let at = boundary - (1 << 20) - 3;
    unsafe { ctx.compute.memcpy_h2d(at, data.as_ptr(), data.len()) }.unwrap();
    assert!(download(ctx, at, data.len()) == data);
    ctx.compute.memset(boundary - 5, 0xA5, 10).unwrap();
    let mut want = data.clone();
    let rel = (boundary - 5 - at) as usize;
    want[rel..rel + 10].fill(0xA5);
    let (q, mq) = ctx.alloc(data.len()).unwrap();
    ctx.compute.memcpy_d2d(q, at, data.len()).unwrap();
    ctx.compute.memcpy_d2d(at + 1, q, data.len()).unwrap();
    assert!(download(ctx, at + 1, data.len()) == want);
    ctx.free(q, mq);

    // A GEMM whose A operand starts below the boundary and ends above it.
    let (m, n, k) = (64usize, 32usize, 96usize);
    let a = grid_values(m * k, 42);
    let b = grid_values(n * k, 43);
    let pa = (boundary - (m * k * 2) as u64) & !255;
    unsafe { ctx.compute.memcpy_h2d(pa, encode(&a, 0).as_ptr(), m * k * 4) }.unwrap();
    let (pb, mb) = upload(ctx, &encode(&b, 0));
    let (pc, mc) = upload(ctx, &vec![0u8; m * n * 4]);
    gemm::launch(
        &ctx.compute,
        gemm::kernel_for(0, ShaderCaps::default()).unwrap(),
        pa,
        pb,
        0,
        pc,
        (0, 0),
        m as i64,
        n as i64,
        k as i64,
        1.0,
        0.0,
    )
    .unwrap();
    let got = decode(&download(ctx, pc, m * n * 4), 0);
    for i in 0..m {
        for j in 0..n {
            let dot: f64 = (0..k)
                .map(|t| a[i * k + t] as f64 * b[j * k + t] as f64)
                .sum();
            assert!((got[i * n + j] as f64 - dot).abs() <= 1e-4 * dot.abs().max(1.0));
        }
    }
    for (q, mq) in [(pb, mb), (pc, mc), (p, mapped)] {
        ctx.free(q, mq);
    }
    ctx.synchronize_all().unwrap();
    assert_eq!(ctx.allocated_bytes(), base_used);
    true
}
