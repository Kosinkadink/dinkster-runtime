use super::*;
use crate::{CudaIpcExportAllocation, GpuEvent, PinnedHostBuffer, VmmAllocation};

#[test]
fn test_missing_hip_runtime_is_a_clean_error() {
    let err = hip::HipApi::load_from(&["/nonexistent/libamdhip64.so.7".to_string()])
        .err()
        .expect("a missing library must not load");
    assert!(err.contains("HIP runtime not found"), "{err}");
    assert!(err.contains("/nonexistent/libamdhip64.so.7"), "{err}");
}

#[test]
fn test_arch_matrix_support_separates_fnuz_and_ocp_fp8() {
    assert_eq!(arch_matrix_support("gfx942:sramecc+:xnack-").2, Fp8Format::FnuzE4M3);
    assert_eq!(arch_matrix_support("gfx950").2, Fp8Format::OcpE4M3Fn);
    assert_eq!(arch_matrix_support("gfx1201").2, Fp8Format::OcpE4M3Fn);
    assert_eq!(arch_matrix_support("gfx1200").2, Fp8Format::OcpE4M3Fn);
    assert_eq!(arch_matrix_support("gfx1100").2, Fp8Format::None);
    assert_eq!(arch_matrix_support("gfx1151").2, Fp8Format::None);
    assert_eq!(arch_matrix_support("gfx90a:xnack-").2, Fp8Format::None);
    assert!(arch_matrix_support("gfx1151").1, "RDNA 3.5 has WMMA iu8");
    assert!(!arch_matrix_support("gfx1030").0, "RDNA 2 has no matrix cores");
    assert!(arch_matrix_support("gfx950").3 && !arch_matrix_support("gfx942").3);
}

fn open_or_skip(budget: usize) -> Option<Arc<RocmBackend>> {
    if RocmBackend::device_count() == 0 {
        eprintln!(
            "skipping: no HIP device ({})",
            RocmBackend::runtime_unavailable_reason().unwrap_or("0 devices")
        );
        return None;
    }
    Some(RocmBackend::open(0, budget).expect("open HIP device 0"))
}

fn pattern(block: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i as u32).wrapping_mul(2_654_435_761) ^ (block as u32).wrapping_mul(0x9e37_79b9)) as u8)
        .collect()
}

/// External VRAM pressure must surface as a deficit before the kernel evicts anything, the
/// demoted tail must round-trip through pinned host memory bit-exactly, and residency must be
/// re-admitted once the pressure is released.
#[test]
fn test_vram_governance_demotes_under_external_pressure_and_repromotes() {
    let Some(rb) = open_or_skip(4 << 30) else { return };
    let be = rb.cuda_compat().clone();
    let a = hip::api().unwrap();
    let caps = rb.capabilities();
    assert_eq!(caps.kind, BackendKind::Rocm);
    assert_eq!(
        rb.device_info().wave_size,
        if rb.device_info().base_arch().starts_with("gfx9") {
            64
        } else {
            32
        }
    );
    if caps.is_wddm || caps.is_unified_memory {
        eprintln!("skipping: external-pressure scenario targets Linux discrete GPUs");
        return;
    }

    let baseline_alloc = be.allocated_vram_bytes();
    const BLOCK: usize = 64 << 20;
    const N: usize = 8;
    let mut blocks: Vec<Option<VmmAllocation>> = Vec::new();
    for i in 0..N {
        let blk = VmmAllocation::alloc(&be, BLOCK).unwrap();
        blk.copy_from_host_async(0, &pattern(i, BLOCK), be.compute_stream())
            .unwrap();
        blocks.push(Some(blk));
    }
    be.sync_compute().unwrap();
    assert!(be.allocated_vram_bytes() >= baseline_alloc + N * BLOCK);
    assert_eq!(be.vram_pressure_deficit(0), 0, "no deficit without pressure");

    // Another tenant takes all but 64 MiB of the free VRAM (well below the 256 MiB headroom).
    let mut free_raw = 0usize;
    let mut total_raw = 0usize;
    unsafe { (a.mem_get_info)(&mut free_raw, &mut total_raw) };
    let sysfs_free = host::AmdgpuSysfs::for_pci_bus_id(&rb.device_info().pci_bus_id)
        .and_then(|s| s.vram())
        .map_or(free_raw, |(t, u)| t.saturating_sub(u));
    let squeeze = free_raw.min(sysfs_free).saturating_sub(64 << 20);
    let mut filler = std::ptr::null_mut();
    assert_eq!(unsafe { (a.malloc)(&mut filler, squeeze) }, hip::HIP_SUCCESS);
    unsafe { (a.memset_async)(filler, 0x5a, squeeze, std::ptr::null_mut()) };
    unsafe { (a.stream_synchronize)(std::ptr::null_mut()) };

    let deficit = be.vram_pressure_deficit(0);
    assert!(deficit > 0, "external pressure must raise a deficit");
    assert!(
        VmmAllocation::alloc(&be, BLOCK).is_err(),
        "admission must refuse new blocks while free VRAM is below the headroom"
    );
    assert!(
        CudaIpcExportAllocation::alloc(&be, BLOCK).is_err(),
        "exportable allocations pass the same physical admission"
    );

    // Demote tail blocks to pinned host memory until the deficit clears.
    let mut parked: Vec<(usize, PinnedHostBuffer)> = Vec::new();
    for i in (0..N).rev() {
        if be.vram_pressure_deficit(0) == 0 {
            break;
        }
        let blk = blocks[i].take().unwrap();
        let mut host_copy = PinnedHostBuffer::alloc(BLOCK).unwrap();
        host_copy.copy_from_vmm(0, BLOCK, &blk, 0, be.dma_stream()).unwrap();
        be.sync_dma().unwrap();
        drop(blk);
        parked.push((i, host_copy));
    }
    assert_eq!(be.vram_pressure_deficit(0), 0, "demotion must clear the deficit");
    assert!(
        !parked.is_empty() && parked.len() < N,
        "only the tail is demoted ({} blocks)",
        parked.len()
    );

    unsafe { (a.free)(filler) };
    // amdgpu releases freed VRAM asynchronously (about 200 ms measured on gfx1201), so wait for
    // the physical free signal that re-promotion is gated on.
    let need = parked.len() * BLOCK;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while be.free_hardware_vram_bytes() < need {
        assert!(std::time::Instant::now() < deadline, "freed VRAM never became visible");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    // Re-promote from the parked host copies once the pressure is gone.
    for (i, host_copy) in parked.drain(..) {
        let blk = VmmAllocation::alloc(&be, BLOCK).expect("re-promotion after pressure clears");
        host_copy.copy_to_vmm(0, BLOCK, &blk, 0, be.dma_stream()).unwrap();
        blocks[i] = Some(blk);
    }
    be.sync_dma().unwrap();
    for (i, blk) in blocks.iter().enumerate() {
        let got = blk.as_ref().unwrap().download_vec::<u8>(0, BLOCK).unwrap();
        assert!(got == pattern(i, BLOCK), "block {i} must survive demotion bit-exactly");
    }
    assert_eq!(be.vram_pressure_deficit(0), 0);
    drop(blocks);
    assert_eq!(
        be.allocated_vram_bytes(),
        baseline_alloc,
        "every byte returns to the budget"
    );
}

/// Device writes reach a buffer mapped at an address that an earlier buffer just gave back
/// (ROCm/TheRock#8744). The memset runs as a kernel, so a stale GPU translation sends it to the
/// old pages, while the download goes through the copy engine and reads the new ones.
#[test]
fn test_reused_vmm_addresses_reach_their_new_pages() {
    let Some(rb) = open_or_skip(1 << 30) else { return };
    let be = rb.cuda_compat().clone();
    let bytes = 8 << 20;
    for round in 1..=16u8 {
        let buf = VmmAllocation::alloc(&be, bytes).unwrap();
        unsafe {
            crate::memset_async(buf.as_ptr() as *mut std::ffi::c_void, round as i32, bytes, be.compute_stream()).unwrap()
        };
        be.sync_compute().unwrap();
        let got = buf.download_vec::<u8>(0, bytes).unwrap();
        let wrong = got.iter().filter(|&&b| b != round).count();
        assert_eq!(wrong, 0, "round {round}: {wrong} of {bytes} bytes missed the memset");
    }
}

/// A compute-stream copy that waits on a DMA-stream event sees the DMA upload, and a captured
/// graph re-reads its source on every replay.
#[test]
fn test_dual_queue_event_ordering_and_graph_replay() {
    let Some(rb) = open_or_skip(2 << 30) else { return };
    let be = rb.cuda_compat().clone();
    const LEN: usize = 192 << 20;
    let staging = {
        let mut p = PinnedHostBuffer::alloc(LEN).unwrap();
        p.as_mut_slice().copy_from_slice(&pattern(7, LEN));
        p
    };
    let src = VmmAllocation::alloc(&be, LEN).unwrap();
    let dst = VmmAllocation::alloc(&be, LEN).unwrap();
    dst.zero_async(be.compute_stream()).unwrap();
    be.sync_compute().unwrap();

    let uploaded = GpuEvent::new_on(&be).unwrap();
    staging.copy_to_vmm(0, LEN, &src, 0, be.dma_stream()).unwrap();
    uploaded.record(be.dma_stream()).unwrap();
    uploaded.wait_on(be.compute_stream()).unwrap();
    let rc = unsafe { crate::dk_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), LEN, be.compute_stream()) };
    assert_eq!(rc, 0);
    be.sync_compute().unwrap();
    assert!(
        dst.download_vec::<u8>(0, LEN).unwrap() == staging.as_slice(),
        "event wait must order the queues"
    );

    const SMALL: usize = 1 << 20;
    be.begin_graph_capture().unwrap();
    let rc = unsafe { crate::dk_memcpy_d2d_async(dst.as_mut_ptr(), src.as_ptr(), SMALL, be.compute_stream()) };
    assert_eq!(rc, 0);
    let graph = be.end_graph_capture().unwrap();
    for round in 0..2u8 {
        let fresh = vec![round.wrapping_add(0x31); SMALL];
        src.copy_from_host_async(0, &fresh, be.compute_stream()).unwrap();
        be.launch_graph(&graph).unwrap();
        be.sync_compute().unwrap();
        assert_eq!(
            dst.download_vec::<u8>(0, SMALL).unwrap(),
            fresh,
            "replay {round} must copy current contents"
        );
    }
}

/// Row-major `C = A @ B^T + bias` and `C += A @ B^T` through hipBLASLt match an FP64 host product
/// for every float dtype, including single-row (decode) shapes and odd sizes.
#[test]
fn test_gemm_float_matches_host_reference() {
    use crate::DType;
    use half::{bf16, f16};
    let Some(rb) = open_or_skip(1 << 30) else { return };
    let be = rb.cuda_compat().clone();
    let (n, k) = (96usize, 136usize);
    let val = |i: usize, s: u32| (((i as u32).wrapping_mul(2_654_435_761) ^ s) % 1000) as f32 / 500.0 - 1.0;
    for &m in &[1usize, 7, 77] {
        let a: Vec<f32> = (0..m * k).map(|i| val(i, 11)).collect();
        let b: Vec<f32> = (0..n * k).map(|i| val(i, 29)).collect();
        let bias: Vec<f32> = (0..n).map(|i| val(i, 5)).collect();
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let q = |x: &[f32]| -> (Vec<u8>, Vec<f32>) {
                match dtype {
                    DType::F32 => (bytemuck::cast_slice(x).to_vec(), x.to_vec()),
                    DType::F16 => {
                        let v: Vec<f16> = x.iter().map(|&f| f16::from_f32(f)).collect();
                        (bytemuck::cast_slice(&v).to_vec(), v.iter().map(|h| h.to_f32()).collect())
                    }
                    _ => {
                        let v: Vec<bf16> = x.iter().map(|&f| bf16::from_f32(f)).collect();
                        (bytemuck::cast_slice(&v).to_vec(), v.iter().map(|h| h.to_f32()).collect())
                    }
                }
            };
            let (ab, aq) = q(&a);
            let (bb, bq) = q(&b);
            let (biasb, biasq) = q(&bias);
            let es = dtype.byte_size();
            let buf = VmmAllocation::alloc(&be, (m * k + n * k + n + m * n) * es + 4096).unwrap();
            let base = buf.as_ptr() as *mut u8;
            let (oa, ob, obias) = (0, m * k * es, (m * k + n * k) * es);
            let oc = obias + n * es;
            buf.copy_from_host_async(oa, &ab, be.compute_stream()).unwrap();
            buf.copy_from_host_async(ob, &bb, be.compute_stream()).unwrap();
            buf.copy_from_host_async(obias, &biasb, be.compute_stream()).unwrap();
            // C = A @ B^T + bias, then C += A @ B^T without bias: C ends as 2 A @ B^T + bias.
            unsafe {
                for (bias_ptr, beta) in [(base.add(obias) as *const c_void, 0.0), (std::ptr::null(), 1.0)] {
                    be.gemm_float_raw(
                        base.add(oa) as *const c_void,
                        base.add(ob) as *const c_void,
                        bias_ptr,
                        base.add(oc) as *mut c_void,
                        m,
                        n,
                        k,
                        dtype,
                        1.0,
                        beta,
                    )
                    .unwrap();
                }
            }
            be.sync_compute().unwrap();
            let got: Vec<f32> = match dtype {
                DType::F32 => buf.download_vec::<f32>(oc, m * n).unwrap(),
                DType::F16 => buf.download_vec::<f16>(oc, m * n).unwrap().iter().map(|h| h.to_f32()).collect(),
                _ => buf.download_vec::<bf16>(oc, m * n).unwrap().iter().map(|h| h.to_f32()).collect(),
            };
            let tol = match dtype {
                DType::F32 => 1e-4,
                DType::F16 => 2e-2,
                _ => 1e-1,
            };
            for mi in 0..m {
                for ni in 0..n {
                    let want = biasq[ni] as f64
                        + 2.0 * (0..k).map(|ki| aq[mi * k + ki] as f64 * bq[ni * k + ki] as f64).sum::<f64>();
                    let g = got[mi * n + ni] as f64;
                    assert!((g - want).abs() <= tol * (1.0 + want.abs()), "{dtype:?} m={m} [{mi},{ni}] got {g} want {want}");
                }
            }
        }
    }
}
