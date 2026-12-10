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

    let max_hw = ctx
        .shared
        .info
        .max_memory_allocation_size
        .min(ctx.shared.info.max_buffer_size);
    ctx.set_budget(usize::MAX);
    if let Some(too_big) = usize::try_from(max_hw).ok().and_then(|n| n.checked_add(1)) {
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
