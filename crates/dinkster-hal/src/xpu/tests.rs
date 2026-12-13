use super::device;
use super::ze::{DeviceMemAllocDesc, ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
use super::XpuBackend;
use crate::{
    BackendKind, BackendRegistry, ComputeBackend, CudaBackend, CudaIpcExportAllocation,
    DeviceBackend, GpuEvent, MappedPortableBuffer, PinnedHostBuffer, VmmAllocation,
};
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::{RwLock, RwLockReadGuard};

const MIB: usize = 1 << 20;

static VRAM: RwLock<()> = RwLock::new(());

/// Held by tests that allocate device memory, so the external-pressure test, which leaves
/// only 64 MiB of VRAM free for a moment, never runs alongside them.
pub(crate) fn shared_vram() -> RwLockReadGuard<'static, ()> {
    VRAM.read().unwrap_or_else(|e| e.into_inner())
}

/// Deterministic, position-dependent bytes so swapped or shifted ranges never compare equal.
fn pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(0x9e37_79b9);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 24) as u8
        })
        .collect()
}

#[test]
fn test_xpu_registry_matches_device_count() {
    let _vram = shared_vram();
    let n = XpuBackend::device_count();
    assert_eq!(BackendRegistry::device_count(BackendKind::Xpu), n);
    if n == 0 {
        assert!(CudaBackend::open_kind(BackendKind::Xpu, 0, 1 << 30).is_err());
        assert!(BackendRegistry::open_device(BackendKind::Xpu, 0, 1 << 30).is_err());
        return;
    }
    if BackendRegistry::device_count(BackendKind::Cuda) == 0
        && BackendRegistry::device_count(BackendKind::Rocm) == 0
    {
        assert_eq!(
            BackendRegistry::resolve_default_kind().unwrap(),
            BackendKind::Xpu
        );
    }
    let be = BackendRegistry::open_device(BackendKind::Xpu, 0, 1 << 30).unwrap();
    let caps = be.capabilities();
    assert_eq!(caps.kind, BackendKind::Xpu);
    assert!(be.workspace_ptr_and_cap().1 >= 32 * MIB);
    assert!(!be.compute_queue_raw().is_null() && be.compute_queue_raw() != be.dma_queue_raw());
}

#[test]
fn test_xpu_vmm_budget_copies_events_and_graph_replay() {
    let _vram = shared_vram();
    if XpuBackend::device_count() == 0 {
        return;
    }
    let budget = 1usize << 30;
    let xpu = XpuBackend::open(0, budget).unwrap();
    let be = Arc::clone(xpu.compute_handle());
    let gran = be.vmm_granularity();
    assert!(gran.is_power_of_two() && gran >= 64 << 10);

    // Budget accounting: a 3 MiB request maps whole pages and returns them exactly on drop.
    let base = be.allocated_vram_bytes();
    let a = VmmAllocation::alloc(&be, 3 * MIB).unwrap();
    assert_eq!(a.len_bytes(), 3 * MIB);
    assert_eq!(a.mapped_bytes(), (3 * MIB).div_ceil(gran) * gran);
    assert_eq!(be.allocated_vram_bytes(), base + a.mapped_bytes());
    assert!(be.peak_vram_bytes() >= base + a.mapped_bytes());
    let over = budget - be.allocated_vram_bytes() + gran;
    assert!(VmmAllocation::alloc(&be, over).is_err());
    assert_eq!(be.allocated_vram_bytes(), base + a.mapped_bytes());

    let n = 3 * MIB;
    let src = pattern(n, 1);
    let compute = be.compute_stream();
    let dma = be.dma_stream();

    // Pageable host -> device on the copy engine, then device -> device on compute after an
    // event, so the read-back only matches if the cross-queue wait is honored.
    let b = VmmAllocation::alloc(&be, n).unwrap();
    a.copy_from_host_async(0, &src, dma).unwrap();
    let ev = GpuEvent::new_on(&be).unwrap();
    ev.record(dma).unwrap();
    ev.wait_on(compute).unwrap();
    unsafe { crate::d2d_copy_async(b.as_mut_ptr(), a.as_ptr(), n, compute).unwrap() };
    assert_eq!(b.download_vec::<u8>(0, n).unwrap(), src);

    // A re-recorded event completes only with the new work: after a host wait on it, the tail
    // of a large fill must already be visible to the copy engine, which does not wait on the
    // compute queue. The event is complete from its first record when the fill is queued.
    let big_len = 256 * MIB;
    let big = VmmAllocation::alloc(&be, big_len).unwrap();
    ev.record(compute).unwrap();
    ev.synchronize().unwrap();
    unsafe { crate::memset_async(big.as_mut_ptr(), 0x5a, big_len, compute).unwrap() };
    ev.record(compute).unwrap();
    ev.synchronize().unwrap();
    let mut tail = PinnedHostBuffer::alloc(4096).unwrap();
    tail.copy_from_vmm(0, 4096, &big, big_len - 4096, dma)
        .unwrap();
    be.sync_dma().unwrap();
    assert!(
        tail.as_slice().iter().all(|&x| x == 0x5a),
        "event wait returned before the fill"
    );
    drop(big);

    // Pinned host buffers: direct USM DMA and the staging ring for unregistered huge pages.
    let mut pinned = PinnedHostBuffer::alloc(n).unwrap();
    pinned.copy_from_vmm(0, n, &b, 0, dma).unwrap();
    be.sync_dma().unwrap();
    assert_eq!(pinned.as_slice(), &src[..]);
    let mut huge = PinnedHostBuffer::alloc_huge_unpinned(n).unwrap();
    let src2 = pattern(n, 2);
    huge.as_mut_slice().copy_from_slice(&src2);
    huge.copy_to_vmm(0, n, &a, 0, dma).unwrap();
    be.sync_dma().unwrap();
    assert_eq!(a.download_vec::<u8>(0, n).unwrap(), src2);
    let registered = huge.try_register_cuda();
    huge.as_mut_slice().fill(0);
    huge.copy_from_vmm(0, n, &a, 0, dma).unwrap();
    be.sync_dma().unwrap();
    assert_eq!(huge.as_slice(), &src2[..], "registered={registered}");

    // 2D copy with different pitches and a byte memset.
    let (rows, width, spitch, dpitch) = (7usize, 1000usize, 1536usize, 1024usize);
    b.zero_async(compute).unwrap();
    unsafe {
        crate::d2d_copy_2d_async(
            b.as_mut_ptr(),
            dpitch,
            a.as_ptr(),
            spitch,
            width,
            rows,
            compute,
        )
        .unwrap()
    };
    let got = b.download_vec::<u8>(0, rows * dpitch).unwrap();
    for r in 0..rows {
        assert_eq!(
            &got[r * dpitch..r * dpitch + width],
            &src2[r * spitch..r * spitch + width]
        );
        assert!(got[r * dpitch + width..(r + 1) * dpitch]
            .iter()
            .all(|&v| v == 0));
    }
    unsafe { crate::memset_async(b.as_mut_ptr(), 0x5a, 4096, compute).unwrap() };
    assert!(b
        .download_vec::<u8>(0, 4096)
        .unwrap()
        .iter()
        .all(|&v| v == 0x5a));

    // Captured work replays from the recorded list: each launch copies the then-current
    // contents of `a`, and nothing runs at capture time.
    b.zero_async(compute).unwrap();
    be.sync_compute().unwrap();
    be.begin_graph_capture().unwrap();
    unsafe {
        crate::memset_async(b.ptr_offset(4096), 0x11, 4096, compute).unwrap();
        crate::d2d_copy_async(b.as_mut_ptr(), a.as_ptr(), 4096, compute).unwrap();
    }
    let graph = be.end_graph_capture().unwrap();
    assert!(b
        .download_vec::<u8>(0, 8192)
        .unwrap()
        .iter()
        .all(|&v| v == 0));
    for seed in 3..6u32 {
        let fresh = pattern(4096, seed);
        a.copy_from_host_async(0, &fresh, compute).unwrap();
        be.launch_graph(&graph).unwrap();
        let got = b.download_vec::<u8>(0, 8192).unwrap();
        assert_eq!(&got[..4096], &fresh[..]);
        assert!(got[4096..].iter().all(|&v| v == 0x11));
    }
    drop(graph);

    // Back-to-back replays run in order: the graph moves `b` into `c` and then `a` into `b`,
    // so `c` holds `a` only if the second replay starts after the first one finished.
    let c = VmmAllocation::alloc(&be, 4096).unwrap();
    let fresh = pattern(4096, 9);
    a.copy_from_host_async(0, &fresh, compute).unwrap();
    b.zero_async(compute).unwrap();
    be.begin_graph_capture().unwrap();
    unsafe {
        crate::d2d_copy_async(c.as_mut_ptr(), b.as_ptr(), 4096, compute).unwrap();
        crate::d2d_copy_async(b.as_mut_ptr(), a.as_ptr(), 4096, compute).unwrap();
    }
    let graph = be.end_graph_capture().unwrap();
    be.launch_graph(&graph).unwrap();
    be.launch_graph(&graph).unwrap();
    assert_eq!(c.download_vec::<u8>(0, 4096).unwrap(), fresh);
    drop(graph);
    drop(c);
    drop(b);
    drop(a);
    assert_eq!(be.allocated_vram_bytes(), base);
}

/// Pinned host buffers allocated and freed on another thread must never read as WDDM spill.
/// Their pages appear in this process's NonLocal usage before the allocation returns, and the
/// driver keeps them there after the free, so an exact live count would misread both.
#[test]
fn test_xpu_concurrent_pinned_buffers_are_not_spill() {
    let _vram = shared_vram();
    if XpuBackend::device_count() == 0 {
        return;
    }
    let xpu = XpuBackend::open(0, 1 << 30).unwrap();
    let be = Arc::clone(xpu.compute_handle());
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for _ in 0..4 {
                let first = PinnedHostBuffer::alloc(32 * MIB).unwrap();
                let second = PinnedHostBuffer::alloc(32 * MIB).unwrap();
                drop((first, second));
            }
            done.store(true, std::sync::atomic::Ordering::Release);
        });
        let mut allocs = 0;
        while !done.load(std::sync::atomic::Ordering::Acquire) || allocs < 16 {
            drop(VmmAllocation::alloc(&be, 2 * MIB).unwrap());
            allocs += 1;
        }
    });
    assert_eq!(be.memory_telemetry().nonlocal_spill_bytes, 0);
    drop(VmmAllocation::alloc(&be, 2 * MIB).unwrap());
}

/// Mapped host buffers are pinned host memory: they count while alive, and their unsized free
/// returns exactly what they counted.
#[test]
fn test_xpu_mapped_host_buffers_count_as_pinned() {
    // Exclusive, so no other test changes the process-wide pinned count meanwhile.
    let _vram = VRAM.write().unwrap_or_else(|e| e.into_inner());
    if XpuBackend::device_count() == 0 {
        return;
    }
    let xpu = XpuBackend::open(0, 1 << 30).unwrap();
    let be = Arc::clone(xpu.compute_handle());
    let before = be.memory_telemetry().pinned_host_bytes;
    let mapped = MappedPortableBuffer::alloc(16 * MIB + 1).unwrap();
    let pinned = PinnedHostBuffer::alloc(3 * MIB).unwrap();
    let counted = be.memory_telemetry().pinned_host_bytes - before;
    assert_eq!(counted, mapped.len_bytes() + 3 * MIB);
    drop(mapped);
    assert_eq!(be.memory_telemetry().pinned_host_bytes - before, 3 * MIB);
    drop(pinned);
    assert_eq!(be.memory_telemetry().pinned_host_bytes, before);
}

/// Simulates another process taking VRAM: the deficit must turn positive, new allocations
/// must be refused instead of oversubscribing VRAM, freeing blocks must clear the deficit,
/// and after the pressure ends the blocks re-promote with bit-identical contents.
#[test]
fn test_xpu_external_pressure_demotes_and_repromotes() {
    let _vram = VRAM.write().unwrap_or_else(|e| e.into_inner());
    if XpuBackend::device_count() == 0 {
        return;
    }
    let xpu = XpuBackend::open(0, 64usize << 30).unwrap();
    let tel = xpu.unified_memory_telemetry();
    if tel.is_unified_memory || tel.is_wddm {
        return;
    }
    let be = Arc::clone(xpu.compute_handle());
    let headroom = 256 * MIB;
    let block = 256 * MIB;
    let blocks: Vec<Vec<u8>> = (0..4).map(|i| pattern(block, 100 + i)).collect();
    let mut resident: Vec<Option<VmmAllocation>> = blocks
        .iter()
        .map(|data| {
            let v = VmmAllocation::alloc(&be, block).unwrap();
            v.copy_from_host_async(0, data, be.dma_stream()).unwrap();
            Some(v)
        })
        .collect();
    be.sync_dma().unwrap();
    assert_eq!(be.vram_pressure_deficit(headroom), 0);

    // Raw Level Zero allocations stand in for another process: they bypass this HAL's
    // admission and leave only 64 MiB physically free, below the 128 MiB safety floor.
    let c = unsafe { device::ctx_ref(be.raw.as_ptr()) }.unwrap();
    let g = device::global().unwrap();
    let mut external: Vec<*mut c_void> = Vec::new();
    loop {
        let (free, _) = c.sysman_state().unwrap();
        if free <= 80 * MIB {
            break;
        }
        let take = (free - 64 * MIB).min(1 << 30);
        let desc = DeviceMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            ordinal: 0,
        };
        let mut p = std::ptr::null_mut();
        let rc = unsafe { (g.api.zeMemAllocDevice)(c.context, &desc, take, 0, c.device, &mut p) };
        assert_eq!(rc, 0, "external allocation of {take} bytes failed");
        unsafe { crate::memset_async(p, 0x77, take, be.dma_stream()).unwrap() };
        be.sync_dma().unwrap();
        external.push(p);
    }
    let deficit = be.vram_pressure_deficit(headroom);
    assert!(
        deficit > 0,
        "free_hw={} budget={} used={}",
        be.free_hardware_vram_bytes(),
        be.vram_budget_bytes(),
        be.allocated_vram_bytes()
    );
    for bytes in [8 * MIB, block] {
        assert!(
            VmmAllocation::alloc(&be, bytes).is_err(),
            "{bytes}-byte allocation admitted under external pressure"
        );
        assert!(
            CudaIpcExportAllocation::alloc(&be, bytes).is_err(),
            "{bytes}-byte IPC export admitted under external pressure"
        );
    }

    // Demote tail blocks until the deficit clears, as BlockStreamer does.
    let mut demoted = 0;
    for slot in resident.iter_mut().rev() {
        if be.vram_pressure_deficit(headroom) == 0 {
            break;
        }
        *slot = None;
        demoted += 1;
    }
    assert!(demoted >= 1);
    assert_eq!(be.vram_pressure_deficit(headroom), 0);

    // Pressure clears: every demoted block fits again and comes back unchanged.
    for p in external {
        unsafe { (g.api.zeMemFree)(c.context, p) };
    }
    assert!(be.free_hardware_vram_bytes() >= demoted * block + headroom);
    for (i, slot) in resident.iter_mut().enumerate() {
        if slot.is_none() {
            let v = VmmAllocation::alloc(&be, block).unwrap();
            v.copy_from_host_async(0, &blocks[i], be.dma_stream())
                .unwrap();
            *slot = Some(v);
        }
    }
    be.sync_dma().unwrap();
    assert_eq!(be.vram_pressure_deficit(headroom), 0);
    for (i, slot) in resident.iter().enumerate() {
        let got = slot.as_ref().unwrap().download_vec::<u8>(0, block).unwrap();
        assert!(got == blocks[i], "block {i} differs after re-promotion");
    }
}

/// Values in [-1, 1) from `pattern`, so every product and sum is exercised with both signs.
fn signed_values(len: usize, seed: u32) -> Vec<f32> {
    pattern(len, seed)
        .into_iter()
        .map(|b| (b as f32 - 128.0) / 128.0)
        .collect()
}

/// Row-major `alpha * A[M, K] * B[N, K]^T + beta * C + bias[N]` in f64.
#[allow(clippy::too_many_arguments)]
fn gemm_ref(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    bias: Option<&[f64]>,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    beta: f64,
) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let dot: f64 = (0..k).map(|p| a[i * k + p] * b[j * k + p]).sum();
            out[i * n + j] = alpha * dot + beta * c[i * n + j] + bias.map_or(0.0, |v| v[j]);
        }
    }
    out
}

fn assert_close(got: &[f64], want: &[f64], rel: f64, abs: f64, what: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= abs + rel * w.abs(),
            "{what}: element {i} got {g} want {w}"
        );
    }
}

/// Decodes OCP FP8 E4M3FN (bias 7, no infinities) independently of the kernel's decoder.
fn e4m3(x: u8) -> f64 {
    let sign = if x & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((x >> 3) & 0xf) as i32;
    let m = (x & 7) as f64;
    sign * if e == 0 {
        m / 8.0 * 2f64.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f64.powi(e - 7)
    }
}

#[test]
fn test_xpu_gemm_matches_f64_reference() {
    let _vram = shared_vram();
    if XpuBackend::device_count() == 0 {
        return;
    }
    use half::{bf16, f16};
    let xpu = XpuBackend::open(0, 1 << 30).unwrap();
    let be = Arc::clone(xpu.compute_handle());
    let s = be.compute_stream();
    // Sizes that are not multiples of the 64 x 64 x 16 tile, so every edge path runs.
    let (m, n, k) = (67usize, 130usize, 45usize);
    let a = signed_values(m * k, 11);
    let b = signed_values(n * k, 12);
    let c0 = signed_values(m * n, 13);
    let bias = signed_values(n, 14);
    let up = |bytes: &[u8]| {
        let v = VmmAllocation::alloc(&be, bytes.len().max(1)).unwrap();
        v.copy_from_host_async(0, bytes, s).unwrap();
        v
    };
    let f64s = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<_>>();

    // FP32: exact inputs, beta = 0 ignores whatever C held.
    let (da, db) = (up(bytemuck::cast_slice(&a)), up(bytemuck::cast_slice(&b)));
    let dc = up(bytemuck::cast_slice(&vec![f32::NAN; m * n]));
    unsafe {
        be.gemm_float_raw(
            da.as_ptr(),
            db.as_ptr(),
            std::ptr::null(),
            dc.as_mut_ptr(),
            m,
            n,
            k,
            crate::DType::F32,
            0.5,
            0.0,
        )
        .unwrap()
    };
    let want = gemm_ref(
        &f64s(&a),
        &f64s(&b),
        &vec![0.0; m * n],
        None,
        m,
        n,
        k,
        0.5,
        0.0,
    );
    let got = f64s(&dc.download_vec::<f32>(0, m * n).unwrap());
    assert_close(&got, &want, 1e-6, 1e-6, "f32");

    // BF16 and FP16 with bias and beta = 1: the reference uses the rounded inputs, so only
    // the final output rounding (8 or 11 mantissa bits) separates the two.
    // K = 45 takes the portable kernel; K = 64 takes the XMX kernel on devices that have it.
    for (dt, tol, k) in [
        (crate::DType::BF16, 1.0 / 128.0, k),
        (crate::DType::F16, 1.0 / 1024.0, k),
        (crate::DType::BF16, 1.0 / 128.0, 64),
        (crate::DType::F16, 1.0 / 1024.0, 64),
    ] {
        let a = signed_values(m * k, 15 + k as u32);
        let b = signed_values(n * k, 16 + k as u32);
        let enc = |v: &[f32]| -> (Vec<u8>, Vec<f64>) {
            if dt == crate::DType::BF16 {
                let h: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
                (
                    bytemuck::cast_slice(&h).to_vec(),
                    h.iter().map(|x| x.to_f64()).collect(),
                )
            } else {
                let h: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
                (
                    bytemuck::cast_slice(&h).to_vec(),
                    h.iter().map(|x| x.to_f64()).collect(),
                )
            }
        };
        let ((ab, ar), (bb, br), (cb, cr), (biasb, biasr)) =
            (enc(&a), enc(&b), enc(&c0), enc(&bias));
        let (da, db, dc, dbias) = (up(&ab), up(&bb), up(&cb), up(&biasb));
        unsafe {
            be.gemm_float_raw(
                da.as_ptr(),
                db.as_ptr(),
                dbias.as_ptr(),
                dc.as_mut_ptr(),
                m,
                n,
                k,
                dt,
                1.0,
                1.0,
            )
            .unwrap()
        };
        let want = gemm_ref(&ar, &br, &cr, Some(&biasr), m, n, k, 1.0, 1.0);
        let raw = dc.download_vec::<u16>(0, m * n).unwrap();
        let got: Vec<f64> = raw
            .iter()
            .map(|&h| {
                if dt == crate::DType::BF16 {
                    bf16::from_bits(h).to_f64()
                } else {
                    f16::from_bits(h).to_f64()
                }
            })
            .collect();
        assert_close(&got, &want, tol, tol, &format!("{dt:?} k={k}"));

        // BF16 inputs accumulated into FP32 output.
        if dt == crate::DType::BF16 {
            let dc32 = up(bytemuck::cast_slice(&vec![0f32; m * n]));
            unsafe {
                be.gemm_bf16_f32_raw(
                    da.as_ptr(),
                    db.as_ptr(),
                    std::ptr::null(),
                    dc32.as_mut_ptr().cast(),
                    m,
                    n,
                    k,
                    2.0,
                    0.0,
                )
                .unwrap()
            };
            let want = gemm_ref(&ar, &br, &cr, None, m, n, k, 2.0, 0.0);
            let got = f64s(&dc32.download_vec::<f32>(0, m * n).unwrap());
            assert_close(&got, &want, 1e-6, 1e-5, &format!("bf16->f32 k={k}"));
        }
    }

    // INT8 -> INT32 must be exact; both K overflow the 24-bit mantissa an f32 sum would have.
    // K = 4099 runs the SIMT kernel, K = 4128 (a multiple of 32) the XMX one with plain loads and
    // K = 4160 (a multiple of 64) the XMX one with 2D block reads.
    for k8 in [4099usize, 4128, 4160] {
        let a8: Vec<i8> = pattern(m * k8, 21).into_iter().map(|x| x as i8).collect();
        let b8: Vec<i8> = pattern(n * k8, 22).into_iter().map(|x| x as i8).collect();
        let (da, db) = (up(bytemuck::cast_slice(&a8)), up(bytemuck::cast_slice(&b8)));
        let dc = up(bytemuck::cast_slice(&vec![0i32; m * n]));
        unsafe {
            be.gemm_s8_s32_raw(
                da.as_ptr().cast(),
                db.as_ptr().cast(),
                dc.as_mut_ptr().cast(),
                m,
                n,
                k8,
            )
            .unwrap()
        };
        let got = dc.download_vec::<i32>(0, m * n).unwrap();
        for i in 0..m {
            for j in 0..n {
                let want: i64 = (0..k8)
                    .map(|p| a8[i * k8 + p] as i64 * b8[j * k8 + p] as i64)
                    .sum();
                assert_eq!(got[i * n + j] as i64, want, "s8 element ({i}, {j})");
            }
        }
    }

    // FP8 E4M3 with device-resident per-tensor scales and a BF16 bias.
    let fp8 = |seed| -> Vec<u8> {
        pattern(m.max(n) * k, seed)
            .into_iter()
            .map(|x| if x & 0x7f == 0x7f { x ^ 1 } else { x })
            .collect()
    };
    let (a8, b8) = (fp8(31)[..m * k].to_vec(), fp8(32)[..n * k].to_vec());
    let bias_h: Vec<bf16> = bias.iter().map(|&x| bf16::from_f32(x)).collect();
    let (sa, sb) = (0.25f32, 3.0f32);
    let (da, db, dbias) = (up(&a8), up(&b8), up(bytemuck::cast_slice(&bias_h)));
    let (dsa, dsb) = (up(bytemuck::bytes_of(&sa)), up(bytemuck::bytes_of(&sb)));
    let dc = up(bytemuck::cast_slice(&vec![0u16; m * n]));
    unsafe {
        be.gemm_fp8_bf16_raw(
            da.as_ptr(),
            db.as_ptr(),
            dsa.as_ptr().cast(),
            dsb.as_ptr().cast(),
            dbias.as_ptr(),
            dc.as_mut_ptr(),
            m,
            n,
            k,
            1.0,
            0.0,
        )
        .unwrap()
    };
    let ar: Vec<f64> = a8.iter().map(|&x| e4m3(x) * sa as f64).collect();
    let br: Vec<f64> = b8.iter().map(|&x| e4m3(x) * sb as f64).collect();
    let biasr: Vec<f64> = bias_h.iter().map(|x| x.to_f64()).collect();
    let want = gemm_ref(&ar, &br, &vec![0.0; m * n], Some(&biasr), m, n, k, 1.0, 0.0);
    let got: Vec<f64> = dc
        .download_vec::<u16>(0, m * n)
        .unwrap()
        .iter()
        .map(|&h| bf16::from_bits(h).to_f64())
        .collect();
    assert_close(&got, &want, 1.0 / 128.0, 1e-2, "fp8");
}

/// The large-tile XMX kernels: M, N and K tails (K a multiple of 8 but not of 32), several
/// work-group bands, alpha / beta / bias epilogues through block writes (row pitch a multiple
/// of 16 bytes) and per-element stores (other pitches), BF16 and FP16 inputs with 16-bit or FP32
/// output, and a misaligned A that must take the fallback kernels and still be right. Bytes
/// after C must stay untouched, so tails are never written past the matrix.
#[test]
fn test_xpu_gemm_large_tiles_match_f64_reference() {
    let _vram = shared_vram();
    if CudaBackend::device_count() == 0 {
        return;
    }
    use half::{bf16, f16};
    let xpu = XpuBackend::open(0, 1 << 30).unwrap();
    let be = Arc::clone(xpu.compute_handle());
    let s = be.compute_stream();
    // Byte offset 0 is 64-byte aligned (VMM pages); 32 is not. Each upload is followed by 1 KiB
    // of guard bytes.
    const GUARD: usize = 1024;
    static GUARD_BYTES: [u8; GUARD] = [0xa5; GUARD];
    let up = |bytes: &[u8], offset: usize| {
        let v = VmmAllocation::alloc(&be, offset + bytes.len() + GUARD).unwrap();
        v.copy_from_host_async(offset, bytes, s).unwrap();
        v.copy_from_host_async(offset + bytes.len(), &GUARD_BYTES, s)
            .unwrap();
        v
    };
    let guard_intact = |v: &VmmAllocation, len: usize| {
        let tail = v.download_vec::<u8>(len, GUARD).unwrap();
        tail.iter().all(|&b| b == 0xa5)
    };
    for (m, n, k, a_off) in [
        (300usize, 296usize, 200usize, 0usize),
        (1100, 530, 1032, 0),
        (600, 520, 136, 0),
        (33, 712, 96, 0),
        (130, 70, 96, 32),
    ] {
        let a = signed_values(m * k, 41 + k as u32);
        let b = signed_values(n * k, 42 + k as u32);
        let c0 = signed_values(m * n, 43);
        let bias = signed_values(n, 44);
        for dt in [crate::DType::BF16, crate::DType::F16] {
            let enc = |v: &[f32]| -> (Vec<u8>, Vec<f64>) {
                if dt == crate::DType::BF16 {
                    let h: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
                    (
                        bytemuck::cast_slice(&h).to_vec(),
                        h.iter().map(|x| x.to_f64()).collect(),
                    )
                } else {
                    let h: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
                    (
                        bytemuck::cast_slice(&h).to_vec(),
                        h.iter().map(|x| x.to_f64()).collect(),
                    )
                }
            };
            let ((ab, ar), (bb, br), (cb, cr), (biasb, biasr)) =
                (enc(&a), enc(&b), enc(&c0), enc(&bias));
            let (da, db, dc, dbias) = (up(&ab, a_off), up(&bb, 0), up(&cb, 0), up(&biasb, 0));
            let (alpha, beta) = (0.75f32, -0.5f32);
            unsafe {
                be.gemm_float_raw(
                    da.as_ptr().byte_add(a_off),
                    db.as_ptr(),
                    dbias.as_ptr(),
                    dc.as_mut_ptr(),
                    m,
                    n,
                    k,
                    dt,
                    alpha,
                    beta,
                )
                .unwrap()
            };
            let want = gemm_ref(
                &ar,
                &br,
                &cr,
                Some(&biasr),
                m,
                n,
                k,
                alpha as f64,
                beta as f64,
            );
            let got: Vec<f64> = dc
                .download_vec::<u16>(0, m * n)
                .unwrap()
                .iter()
                .map(|&h| {
                    if dt == crate::DType::BF16 {
                        bf16::from_bits(h).to_f64()
                    } else {
                        f16::from_bits(h).to_f64()
                    }
                })
                .collect();
            let tol = if dt == crate::DType::BF16 {
                1.0 / 128.0
            } else {
                1.0 / 1024.0
            };
            let what = format!("{dt:?} {m}x{n}x{k} a+{a_off}");
            assert_close(&got, &want, tol, tol, &what);
            assert!(guard_intact(&dc, m * n * 2), "{what}: wrote past C");

            if dt == crate::DType::BF16 {
                let c32: Vec<f32> = cr.iter().map(|&x| x as f32).collect();
                let dc32 = up(bytemuck::cast_slice(&c32), 0);
                unsafe {
                    be.gemm_bf16_f32_raw(
                        da.as_ptr().byte_add(a_off),
                        db.as_ptr(),
                        std::ptr::null(),
                        dc32.as_mut_ptr().cast(),
                        m,
                        n,
                        k,
                        2.0,
                        0.25,
                    )
                    .unwrap()
                };
                let want = gemm_ref(&ar, &br, &cr, None, m, n, k, 2.0, 0.25);
                let got: Vec<f64> = dc32
                    .download_vec::<f32>(0, m * n)
                    .unwrap()
                    .iter()
                    .map(|&x| x as f64)
                    .collect();
                assert_close(&got, &want, 1e-5, 1e-4, &format!("{what} -> f32"));
                assert!(
                    guard_intact(&dc32, m * n * 4),
                    "{what} -> f32: wrote past C"
                );
            }
        }
    }
}

/// Every replay of a graph runs, including many back-to-back replays whose work depends on the
/// previous replay: the graph accumulates `C += A * B`, so a dropped or overlapping replay leaves
/// `C` short of `replays * k`.
#[test]
fn test_xpu_back_to_back_graph_replays_all_run() {
    let _vram = shared_vram();
    if XpuBackend::device_count() == 0 {
        return;
    }
    let xpu = XpuBackend::open(0, 1 << 30).unwrap();
    let be = Arc::clone(xpu.compute_handle());
    let s = be.compute_stream();
    let (m, n, k) = (64usize, 64usize, 64usize);
    let up = |v: &[f32]| {
        let d = VmmAllocation::alloc(&be, v.len() * 4).unwrap();
        d.copy_from_host_async(0, bytemuck::cast_slice(v), s)
            .unwrap();
        d
    };
    let (da, db) = (up(&vec![1.0; m * k]), up(&vec![1.0; n * k]));
    for replays in [1usize, 2, 5, 31] {
        let dc = up(&vec![0.0; m * n]);
        be.sync_compute().unwrap();
        be.begin_graph_capture().unwrap();
        unsafe {
            be.gemm_float_raw(
                da.as_ptr(),
                db.as_ptr(),
                std::ptr::null(),
                dc.as_mut_ptr(),
                m,
                n,
                k,
                crate::DType::F32,
                1.0,
                1.0,
            )
            .unwrap()
        };
        let graph = be.end_graph_capture().unwrap();
        for _ in 0..replays {
            be.launch_graph(&graph).unwrap();
        }
        let want = (replays * k) as f32;
        let got = dc.download_vec::<f32>(0, m * n).unwrap();
        assert!(
            got.iter().all(|&x| x == want),
            "{replays} replays: C[0] = {}, want {want}",
            got[0]
        );
    }
}
