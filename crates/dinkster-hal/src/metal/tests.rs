use super::*;
use crate::{memset_async, BackendRegistry, DType, GpuEvent, VmmAllocation};
use half::{bf16, f16};

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn upload<T: bytemuck::Pod>(be: &Arc<CudaBackend>, data: &[T]) -> VmmAllocation {
    let v = VmmAllocation::alloc(be, std::mem::size_of_val(data).max(1)).unwrap();
    v.copy_from_host_async(0, bytemuck::cast_slice(data), be.compute_stream())
        .unwrap();
    v
}

/// `C[m, n] = sum_k A[m, k] * B[n, k]` in f64.
fn ref_gemm(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = (0..k).map(|t| a[i * k + t] * b[j * k + t]).sum();
        }
    }
    c
}

fn assert_close(name: &str, got: &[f64], want: &[f64], rel: f64, abs: f64) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= rel * w.abs() + abs,
            "{name}: element {i} got {g} want {w}"
        );
    }
}

#[test]
fn test_metal_registry_opens_device_with_unified_memory_roundtrip() {
    assert!(BackendRegistry::compiled_backends().contains(&BackendKind::Metal));
    let count = BackendRegistry::device_count(BackendKind::Metal);
    assert_eq!(count, MetalBackend::device_count());
    if count == 0 {
        assert!(BackendRegistry::open_device(BackendKind::Metal, 0, 1 << 30).is_err());
        return;
    }
    let dev = BackendRegistry::open_device(BackendKind::Metal, 0, 1 << 30).unwrap();
    assert_eq!(dev.kind(), BackendKind::Metal);
    let tel = dev.unified_memory_telemetry();
    assert!(!tel.is_wddm);
    assert_eq!(tel.nonlocal_spill_bytes, 0);
    assert!(tel.free_hardware_vram_bytes > 0);
    if cfg!(target_arch = "aarch64") {
        assert!(
            tel.is_unified_memory,
            "Apple Silicon GPUs share system memory"
        );
        assert!(dev.capabilities().is_unified_memory);
    }

    // The registry-opened backend's allocations are reachable through the generic seam.
    let mb = MetalBackend::open(0, 1 << 30).unwrap();
    let pattern: Vec<u8> = (0..(3 << 20) + 5).map(|i| (i * 7 + 3) as u8).collect();
    let buf = VmmAllocation::alloc(mb.backend(), pattern.len()).unwrap();
    unsafe { mb.copy_h2d_sync(buf.as_mut_ptr(), &pattern).unwrap() };
    let mut back = vec![0u8; pattern.len()];
    unsafe { mb.copy_d2h_sync(&mut back, buf.as_ptr()).unwrap() };
    assert_eq!(back, pattern);
    assert!(mb.allocated_vram_bytes() >= pattern.len());

    // The block streamer splits its arena at this size, so it must be the device's real
    // `maxBufferLength` (between 1 GiB and 1 TiB on every Apple GPU), not the unbounded default.
    let max = mb.max_single_alloc_bytes();
    assert_eq!(max, mb.backend().max_single_alloc_bytes());
    assert!(
        (1usize << 30..1usize << 40).contains(&max),
        "max_single_alloc_bytes = {max}"
    );
}

/// BF16 rows mixing magnitudes far outside the FP16 range (about 1e6 and 1e-6) must multiply
/// exactly as in FP64: M1/M2 stage BF16 through `half`, so this catches an unscaled conversion
/// (overflow to Inf) or a scale applied to the wrong row.
#[test]
fn test_metal_bf16_gemm_beyond_half_range() {
    if MetalBackend::device_count() == 0 {
        return;
    }
    let be = CudaBackend::open_kind(BackendKind::Metal, 0, 1 << 30).unwrap();
    let (m, n, k) = (70usize, 66usize, 40usize);
    let mut seed = 0xb16_u64;
    // Row magnitude varies by row so per-row scales differ; one element per row is tiny.
    let mag = |r: usize| [1.0e6f32, 3.0e-3, 7.5e4, 1.0][r % 4];
    let gen = |rows: usize, seed: &mut u64| -> Vec<bf16> {
        (0..rows * k)
            .map(|i| {
                let v = if i % k == 5 {
                    1.0e-6
                } else {
                    lcg(seed) * mag(i / k)
                };
                bf16::from_f32(v)
            })
            .collect()
    };
    let ab = gen(m, &mut seed);
    let bb = gen(n, &mut seed);
    let (a, b) = (upload(&be, &ab), upload(&be, &bb));
    let c = VmmAllocation::alloc(&be, m * n * 4).unwrap();
    unsafe {
        be.gemm_bf16_f32_raw(
            a.as_ptr(),
            b.as_ptr(),
            c.as_mut_ptr() as *mut f32,
            m,
            n,
            k,
            1.0,
            0.0,
        )
        .unwrap();
    }
    be.sync_compute().unwrap();
    let got: Vec<f64> = c
        .download_vec::<f32>(0, m * n)
        .unwrap()
        .iter()
        .map(|&v| v as f64)
        .collect();
    let a64: Vec<f64> = ab.iter().map(|v| v.to_f64()).collect();
    let b64: Vec<f64> = bb.iter().map(|v| v.to_f64()).collect();
    let want = ref_gemm(&a64, &b64, m, n, k);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(g.is_finite(), "element {i} is {g}");
        let row_scale = mag(i / n) as f64 * mag(i % n) as f64 * k as f64;
        assert!(
            (g - w).abs() <= 1e-5 * row_scale,
            "element {i} got {g} want {w}"
        );
    }
}

#[test]
fn test_metal_gemm_matches_fp64_reference() {
    if MetalBackend::device_count() == 0 {
        return;
    }
    let be = CudaBackend::open_kind(BackendKind::Metal, 0, 1 << 30).unwrap();
    // Shapes that are not multiples of the 64 x 64 x 32 tile, with N != K so a missing
    // transpose of B cannot pass.
    let (m, n, k) = (67usize, 130usize, 75usize);
    let mut seed = 0x5eed_u64;
    let af: Vec<f32> = (0..m * k).map(|_| lcg(&mut seed)).collect();
    let bf: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed)).collect();
    let biasf: Vec<f32> = (0..n).map(|j| j as f32 * 0.01 - 0.5).collect();
    let c0f: Vec<f32> = (0..m * n).map(|i| ((i % 13) as f32) * 0.25 - 1.0).collect();

    // FP32, alpha = 1.5, no bias.
    {
        let a = upload(&be, &af);
        let b = upload(&be, &bf);
        let c = VmmAllocation::alloc(&be, m * n * 4).unwrap();
        unsafe {
            be.gemm_float_raw(
                a.as_ptr(),
                b.as_ptr(),
                std::ptr::null(),
                c.as_mut_ptr(),
                m,
                n,
                k,
                DType::F32,
                1.5,
                0.0,
            )
            .unwrap();
        }
        be.sync_compute().unwrap();
        let got: Vec<f64> = c
            .download_vec::<f32>(0, m * n)
            .unwrap()
            .iter()
            .map(|&v| v as f64)
            .collect();
        let a64: Vec<f64> = af.iter().map(|&v| v as f64).collect();
        let b64: Vec<f64> = bf.iter().map(|&v| v as f64).collect();
        let want: Vec<f64> = ref_gemm(&a64, &b64, m, n, k)
            .iter()
            .map(|v| v * 1.5)
            .collect();
        assert_close("f32", &got, &want, 1e-5, 1e-5);
    }

    // BF16 with bias and beta = 0.5 accumulating into an existing C.
    {
        let ab: Vec<bf16> = af.iter().map(|&v| bf16::from_f32(v)).collect();
        let bb: Vec<bf16> = bf.iter().map(|&v| bf16::from_f32(v)).collect();
        let biasb: Vec<bf16> = biasf.iter().map(|&v| bf16::from_f32(v)).collect();
        let c0b: Vec<bf16> = c0f.iter().map(|&v| bf16::from_f32(v)).collect();
        let (a, b, bias, c) = (
            upload(&be, &ab),
            upload(&be, &bb),
            upload(&be, &biasb),
            upload(&be, &c0b),
        );
        unsafe {
            be.gemm_float_raw(
                a.as_ptr(),
                b.as_ptr(),
                bias.as_ptr(),
                c.as_mut_ptr(),
                m,
                n,
                k,
                DType::BF16,
                1.0,
                0.5,
            )
            .unwrap();
        }
        be.sync_compute().unwrap();
        let got: Vec<f64> = c
            .download_vec::<bf16>(0, m * n)
            .unwrap()
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let a64: Vec<f64> = ab.iter().map(|v| v.to_f64()).collect();
        let b64: Vec<f64> = bb.iter().map(|v| v.to_f64()).collect();
        let prod = ref_gemm(&a64, &b64, m, n, k);
        let want: Vec<f64> = (0..m * n)
            .map(|i| prod[i] + 0.5 * c0b[i].to_f64() + biasb[i % n].to_f64())
            .collect();
        assert_close("bf16+bias+beta", &got, &want, 8e-3, 8e-3);

        // BF16 inputs with FP32 output (dtype code 5).
        let cf = VmmAllocation::alloc(&be, m * n * 4).unwrap();
        unsafe {
            be.gemm_bf16_f32_raw(
                a.as_ptr(),
                b.as_ptr(),
                cf.as_mut_ptr() as *mut f32,
                m,
                n,
                k,
                1.0,
                0.0,
            )
            .unwrap()
        };
        be.sync_compute().unwrap();
        let got: Vec<f64> = cf
            .download_vec::<f32>(0, m * n)
            .unwrap()
            .iter()
            .map(|&v| v as f64)
            .collect();
        assert_close("bf16->f32", &got, &prod, 1e-5, 1e-5);
    }

    // FP16 and BF16 with bias, alpha = 1.5 and no accumulation, the shape linear layers use.
    for dtype in [DType::F16, DType::BF16] {
        let round = |v: &f32| match dtype {
            DType::F16 => f16::from_f32(*v).to_f64(),
            _ => bf16::from_f32(*v).to_f64(),
        };
        let upload_as = |v: &[f32]| match dtype {
            DType::F16 => upload(&be, &v.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>()),
            _ => upload(&be, &v.iter().map(|&x| bf16::from_f32(x)).collect::<Vec<_>>()),
        };
        let (a, b, bias) = (upload_as(&af), upload_as(&bf), upload_as(&biasf));
        let c = VmmAllocation::alloc(&be, m * n * 2).unwrap();
        unsafe {
            be.gemm_float_raw(
                a.as_ptr(),
                b.as_ptr(),
                bias.as_ptr(),
                c.as_mut_ptr(),
                m,
                n,
                k,
                dtype,
                1.5,
                0.0,
            )
            .unwrap();
        }
        be.sync_compute().unwrap();
        let got: Vec<f64> = match dtype {
            DType::F16 => c
                .download_vec::<f16>(0, m * n)
                .unwrap()
                .iter()
                .map(|v| v.to_f64())
                .collect(),
            _ => c
                .download_vec::<bf16>(0, m * n)
                .unwrap()
                .iter()
                .map(|v| v.to_f64())
                .collect(),
        };
        let a64: Vec<f64> = af.iter().map(round).collect();
        let b64: Vec<f64> = bf.iter().map(round).collect();
        let bias64: Vec<f64> = biasf.iter().map(round).collect();
        let want: Vec<f64> = ref_gemm(&a64, &b64, m, n, k)
            .iter()
            .enumerate()
            .map(|(i, v)| 1.5 * v + bias64[i % n])
            .collect();
        let tol = if dtype == DType::F16 { 2e-3 } else { 8e-3 };
        assert_close(&format!("{dtype:?}+bias"), &got, &want, tol, tol);

        // Accumulate into the same C with beta = 0.5 and no bias, as residual adds do.
        unsafe {
            be.gemm_float_raw(
                a.as_ptr(),
                b.as_ptr(),
                std::ptr::null(),
                c.as_mut_ptr(),
                m,
                n,
                k,
                dtype,
                1.0,
                0.5,
            )
            .unwrap();
        }
        be.sync_compute().unwrap();
        let acc: Vec<f64> = match dtype {
            DType::F16 => c
                .download_vec::<f16>(0, m * n)
                .unwrap()
                .iter()
                .map(|v| v.to_f64())
                .collect(),
            _ => c
                .download_vec::<bf16>(0, m * n)
                .unwrap()
                .iter()
                .map(|v| v.to_f64())
                .collect(),
        };
        let prod = ref_gemm(&a64, &b64, m, n, k);
        let want: Vec<f64> = (0..m * n).map(|i| prod[i] + 0.5 * got[i]).collect();
        assert_close(&format!("{dtype:?}+beta"), &acc, &want, tol, tol);
    }

    // INT8 -> INT32 must be exact, including K large enough to overflow FP32 mantissas.
    {
        let (m8, n8, k8) = (33usize, 70usize, 1100usize);
        let a8: Vec<i8> = (0..m8 * k8)
            .map(|i| if i % 3 == 0 { 127 } else { -((i % 128) as i8) })
            .collect();
        let b8: Vec<i8> = (0..n8 * k8)
            .map(|i| if i % 5 == 0 { -127 } else { (i % 127) as i8 })
            .collect();
        let (a, b) = (upload(&be, &a8), upload(&be, &b8));
        let c = VmmAllocation::alloc(&be, m8 * n8 * 4).unwrap();
        unsafe {
            be.gemm_s8_s32_raw(
                a.as_ptr() as *const i8,
                b.as_ptr() as *const i8,
                c.as_mut_ptr() as *mut i32,
                m8,
                n8,
                k8,
            )
            .unwrap()
        };
        be.sync_compute().unwrap();
        let got = c.download_vec::<i32>(0, m8 * n8).unwrap();
        for i in 0..m8 {
            for j in 0..n8 {
                let want: i64 = (0..k8)
                    .map(|t| a8[i * k8 + t] as i64 * b8[j * k8 + t] as i64)
                    .sum();
                assert_eq!(got[i * n8 + j] as i64, want, "int8 ({i}, {j})");
            }
        }
    }

    // FP8 E4M3 with per-tensor scales and MXFP8 with E8M0 block scales spanning two 128-row tiles.
    {
        // Known E4M3FN encodings: min subnormal, min normal, 0.5, 1, -1, 2, 448 (max).
        let lut: [(u8, f64); 7] = [
            (0x01, 1.0 / 512.0),
            (0x08, 1.0 / 64.0),
            (0x30, 0.5),
            (0x38, 1.0),
            (0xB8, -1.0),
            (0x40, 2.0),
            (0x7E, 448.0),
        ];
        let (mq, nq, kq) = (70usize, 160usize, 96usize);
        let pick = |i: usize, salt: usize| lut[(i * 7 + salt) % lut.len()];
        let a8: Vec<u8> = (0..mq * kq).map(|i| pick(i, 1).0).collect();
        let b8: Vec<u8> = (0..nq * kq).map(|i| pick(i, 4).0).collect();
        let a64: Vec<f64> = (0..mq * kq).map(|i| pick(i, 1).1).collect();
        let b64: Vec<f64> = (0..nq * kq).map(|i| pick(i, 4).1).collect();
        let (a, b) = (upload(&be, &a8), upload(&be, &b8));
        let prod = ref_gemm(&a64, &b64, mq, nq, kq);

        let (sa, sb) = (upload(&be, &[0.25f32]), upload(&be, &[0.125f32]));
        let c = VmmAllocation::alloc(&be, mq * nq * 2).unwrap();
        unsafe {
            be.gemm_fp8_bf16_raw(
                a.as_ptr(),
                b.as_ptr(),
                sa.as_ptr() as *const f32,
                sb.as_ptr() as *const f32,
                std::ptr::null(),
                c.as_mut_ptr(),
                mq,
                nq,
                kq,
                1.0,
                0.0,
            )
            .unwrap();
        }
        be.sync_compute().unwrap();
        let got: Vec<f64> = c
            .download_vec::<bf16>(0, mq * nq)
            .unwrap()
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let want: Vec<f64> = prod.iter().map(|v| v * 0.25 * 0.125).collect();
        assert_close("fp8", &got, &want, 8e-3, 1e-4);

        // Dense E8M0 exponents per (row, 32-wide K block), swizzled into the cuBLASLt layout.
        let kb = kq / 32;
        let exp_a = |r: usize, c: usize| 125 + ((r + 2 * c) % 5) as u8;
        let exp_b = |r: usize, c: usize| 124 + ((3 * r + c) % 6) as u8;
        let swizzle = |rows: usize, e: &dyn Fn(usize, usize) -> u8| {
            let col_tiles = kb.div_ceil(4);
            let mut out = vec![127u8; rows.div_ceil(128) * 128 * col_tiles * 4];
            for r in 0..rows {
                for c in 0..kb {
                    let off = (((r / 128) * col_tiles + c / 4) * 32 + r % 32) * 16
                        + (r % 128) / 32 * 4
                        + c % 4;
                    out[off] = e(r, c);
                }
            }
            out
        };
        let (sa_mx, sb_mx) = (
            upload(&be, &swizzle(mq, &exp_a)),
            upload(&be, &swizzle(nq, &exp_b)),
        );
        let bias: Vec<bf16> = (0..nq).map(|j| bf16::from_f32(j as f32 * 0.5)).collect();
        let biasv = upload(&be, &bias);
        let c = VmmAllocation::alloc(&be, mq * nq * 2).unwrap();
        unsafe {
            be.gemm_mxfp8_bf16_raw(
                a.as_ptr(),
                b.as_ptr(),
                sa_mx.as_ptr(),
                sb_mx.as_ptr(),
                biasv.as_ptr(),
                c.as_mut_ptr(),
                mq,
                nq,
                kq,
                1.0,
                0.0,
            )
            .unwrap();
        }
        be.sync_compute().unwrap();
        let got: Vec<f64> = c
            .download_vec::<bf16>(0, mq * nq)
            .unwrap()
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let scale = |e: u8| 2f64.powi(e as i32 - 127);
        let mut want = vec![0.0f64; mq * nq];
        for i in 0..mq {
            for j in 0..nq {
                let mut s = bias[j].to_f64();
                for t in 0..kq {
                    s += a64[i * kq + t]
                        * scale(exp_a(i, t / 32))
                        * b64[j * kq + t]
                        * scale(exp_b(j, t / 32));
                }
                want[i * nq + j] = s;
            }
        }
        assert_close("mxfp8", &got, &want, 8e-3, 1e-4);
    }
}

#[test]
fn test_metal_stream_ordering_events_and_graph_replay() {
    if MetalBackend::device_count() == 0 {
        return;
    }
    let be = CudaBackend::open_kind(BackendKind::Metal, 0, 2 << 30).unwrap();
    let cs = be.compute_stream();

    // Odd sizes and offsets exercise the byte-wide copy paths; the host model mirrors each op.
    let len = (1 << 20) + 3;
    let src_host: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
    let src = upload(&be, &src_host);
    let dst = VmmAllocation::alloc(&be, len).unwrap();
    let mut model = vec![0u8; len];
    unsafe {
        memset_async(dst.as_mut_ptr(), 0, len, cs).unwrap();
        crate::d2d_copy_async(dst.ptr_offset(1), src.ptr_offset(3), len - 7, cs).unwrap();
        memset_async(dst.ptr_offset(100), 0xC3, 33, cs).unwrap();
        // 9 rows of 50 bytes from source pitch 101 into destination pitch 77 at offset 5000.
        crate::d2d_copy_2d_async(dst.ptr_offset(5000), 77, src.ptr_offset(11), 101, 50, 9, cs)
            .unwrap();
    }
    model[1..1 + len - 7].copy_from_slice(&src_host[3..len - 4]);
    model[100..133].fill(0xC3);
    for r in 0..9 {
        model[5000 + r * 77..5000 + r * 77 + 50]
            .copy_from_slice(&src_host[11 + r * 101..11 + r * 101 + 50]);
    }
    assert_eq!(dst.download_vec::<u8>(0, len).unwrap(), model);

    // Cross-stream ordering: the DMA stream copies a buffer only after the compute stream's fill.
    let big = 256 << 20;
    let x = VmmAllocation::alloc(&be, big).unwrap();
    let y = VmmAllocation::alloc(&be, big).unwrap();
    let ev = GpuEvent::new_on(&be).unwrap();
    unsafe { memset_async(x.as_mut_ptr(), 0x5A, big, cs).unwrap() };
    ev.record(cs).unwrap();
    ev.wait_on(be.dma_stream()).unwrap();
    unsafe { crate::d2d_copy_async(y.as_mut_ptr(), x.as_ptr(), big, be.dma_stream()).unwrap() };
    be.sync_dma().unwrap();
    ev.synchronize().unwrap();
    let ys = y.download_vec::<u8>(0, big).unwrap();
    assert!(ys.iter().all(|&b| b == 0x5A));

    // Graph capture records without executing; each replay reads the inputs' current contents.
    let a = VmmAllocation::alloc(&be, 4096).unwrap();
    let b = VmmAllocation::alloc(&be, 4096).unwrap();
    unsafe { memset_async(b.as_mut_ptr(), 0, 4096, cs).unwrap() };
    be.sync_compute().unwrap();
    be.begin_graph_capture().unwrap();
    unsafe {
        crate::d2d_copy_async(b.as_mut_ptr(), a.as_ptr(), 4096, cs).unwrap();
        memset_async(b.ptr_offset(4000), 0xEE, 96, cs).unwrap();
    }
    let graph = be.end_graph_capture().unwrap();
    be.sync_compute().unwrap();
    assert!(b
        .download_vec::<u8>(0, 4096)
        .unwrap()
        .iter()
        .all(|&v| v == 0));
    for round in 1u8..=2 {
        a.copy_from_host_async(0, &vec![round; 4096], cs).unwrap();
        be.launch_graph(&graph).unwrap();
        be.sync_compute().unwrap();
        let out = b.download_vec::<u8>(0, 4096).unwrap();
        assert!(
            out[..4000].iter().all(|&v| v == round),
            "replay {round} copied stale input"
        );
        assert!(out[4000..].iter().all(|&v| v == 0xEE));
    }
}

#[repr(C)]
struct RusageInfoV0 {
    uuid: [u8; 16],
    user_time: u64,
    system_time: u64,
    pkg_idle_wkups: u64,
    interrupt_wkups: u64,
    pageins: u64,
    wired_size: u64,
    resident_size: u64,
    phys_footprint: u64,
    proc_start_abstime: u64,
    proc_exit_abstime: u64,
}

extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfoV0) -> i32;
}

fn phys_footprint() -> u64 {
    let mut ri = std::mem::MaybeUninit::<RusageInfoV0>::zeroed();
    let rc = unsafe { proc_pid_rusage(std::process::id() as i32, 0, ri.as_mut_ptr()) };
    assert_eq!(rc, 0);
    unsafe { ri.assume_init() }.phys_footprint
}

/// Runs in a child process with `DK_INTEGRATED_RAM_CAP_MIB=2048`: a 2 GiB unified pool keeps a
/// 512 MiB OS headroom, so about 1.5 GiB is allocatable and our own allocations consume it.
#[test]
fn test_metal_unified_memory_pressure_refuses_then_repromotes() {
    const MIB: usize = 1 << 20;
    if std::env::var("DK_TEST_METAL_PRESSURE_CHILD").is_err() {
        if MetalBackend::device_count() == 0 {
            return;
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "metal::tests::test_metal_unified_memory_pressure_refuses_then_repromotes",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("DK_TEST_METAL_PRESSURE_CHILD", "1")
            .env("DK_INTEGRATED_RAM_CAP_MIB", "2048")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    let be = CudaBackend::open_kind(BackendKind::Metal, 0, 8 << 30).unwrap();
    assert!(be.memory_telemetry().is_integrated);
    // The budget follows the pool; lift it so only pressure admission can refuse below.
    assert!(be.vram_budget_bytes() <= 1536 * MIB);
    be.set_budget_bytes(8 << 30);

    let free0 = be.free_hardware_vram_bytes();
    assert!(free0 > 1024 * MIB && free0 <= 1536 * MIB, "free0 = {free0}");
    let headroom = 1024 * MIB;
    assert_eq!(be.vram_pressure_deficit(headroom), 0);

    // One 768 MiB block consumes the pool one to one: no second copy anywhere. A small fill
    // first keeps one-time pipeline and command-queue setup out of the measured window.
    let warm = VmmAllocation::alloc(&be, MIB).unwrap();
    unsafe { memset_async(warm.as_mut_ptr(), 0xA5, MIB, be.compute_stream()).unwrap() };
    be.sync_compute().unwrap();
    drop(warm);
    let foot0 = phys_footprint();
    let block = VmmAllocation::alloc(&be, 768 * MIB).unwrap();
    unsafe { memset_async(block.as_mut_ptr(), 0xA5, 768 * MIB, be.compute_stream()).unwrap() };
    be.sync_compute().unwrap();
    let grew = phys_footprint().saturating_sub(foot0) as f64;
    assert!(
        grew >= 0.9 * (768 * MIB) as f64 && grew <= 1.08 * (768 * MIB) as f64,
        "process footprint grew {grew} bytes for a 768 MiB allocation"
    );
    let free1 = be.free_hardware_vram_bytes();
    assert!(free0 - free1 >= 768 * MIB, "free {free0} -> {free1}");

    // Pressure: the deficit asks the streamer to demote, and admission refuses a second block.
    let deficit = be.vram_pressure_deficit(headroom);
    assert_eq!(deficit, headroom - free1);
    let used = be.allocated_vram_bytes();
    let refused = VmmAllocation::alloc(&be, 768 * MIB)
        .err()
        .expect("allocation past the headroom must be refused");
    assert!(format!("{refused}").contains("rc=-105"), "{refused}");
    assert_eq!(be.allocated_vram_bytes(), used);

    // Demotion releases the pool and the same allocation is admitted again.
    drop(block);
    assert_eq!(be.vram_pressure_deficit(headroom), 0);
    let again = VmmAllocation::alloc(&be, 768 * MIB).unwrap();
    assert_eq!(again.mapped_bytes(), 768 * MIB);
}
