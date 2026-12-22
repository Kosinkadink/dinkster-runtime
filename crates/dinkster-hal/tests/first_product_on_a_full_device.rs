//! The first matrix product of a type on a device with no memory left.
//!
//! This file holds one test, so the test runs in a process that has planned no product: a
//! process pays for a type's kernels once, at its first plan of that type.

use dinkster_hal::{BackendKind, ComputeBackend, CudaBackend, DType, VmmAllocation, BF16, FP16};

const M: usize = 10;
const N: usize = 10752;
const K: usize = 2688;

/// Row `i` of `A` is one at column `7 * i + 3` and zero elsewhere, so every sum has one term
/// and every value below is exact in each type.
fn a_value(i: usize, k: usize) -> f32 {
    if k == 7 * i + 3 { 1.0 } else { 0.0 }
}

fn b_value(n: usize, k: usize) -> f32 {
    ((n + 3 * k) % 5) as f32 - 2.0
}

fn bias_value(n: usize) -> f32 {
    (n % 3) as f32
}

fn expected(i: usize, n: usize) -> f32 {
    b_value(n, 7 * i + 3) + bias_value(n)
}

/// `A`, `B` and the bias on the device as 16-bit values made by `bits`.
fn upload_16(be: &std::sync::Arc<CudaBackend>, bits: fn(f32) -> u16) -> [VmmAllocation; 3] {
    let a: Vec<u16> = (0..M * K).map(|x| bits(a_value(x / K, x % K))).collect();
    let b: Vec<u16> = (0..N * K).map(|x| bits(b_value(x / K, x % K))).collect();
    let bias: Vec<u16> = (0..N).map(|n| bits(bias_value(n))).collect();
    let on_device = |data: &[u16]| {
        let v = VmmAllocation::alloc(be, data.len() * 2).unwrap();
        v.upload_slice(0, data, be.compute_stream()).unwrap();
        v
    };
    [on_device(&a), on_device(&b), on_device(&bias)]
}

#[test]
fn the_first_product_of_each_float_type_runs_with_no_device_memory_left() {
    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count() == 0 {
        return;
    }
    let be = CudaBackend::new(usize::MAX).unwrap();
    if be.kind() != BackendKind::Cuda {
        return;
    }
    let bf16 = upload_16(&be, |v| BF16::from_f32(v).to_bits());
    let f16 = upload_16(&be, |v| FP16::from_f32(v).to_bits());
    let bias_f32: Vec<f32> = (0..N).map(bias_value).collect();
    let bias_wide = VmmAllocation::alloc(&be, N * 4).unwrap();
    bias_wide.upload_slice(0, &bias_f32, be.compute_stream()).unwrap();
    let out = VmmAllocation::alloc(&be, M * N * 4).unwrap();
    be.sync_compute().unwrap();

    // Take what the device has left, in pieces that halve down to one page.
    let mut rest = Vec::new();
    let mut piece = 1usize << 30;
    while piece >= be.vmm_granularity() {
        match VmmAllocation::alloc(&be, piece) {
            Ok(v) => rest.push(v),
            Err(_) => piece /= 2,
        }
    }

    let want: Vec<f32> = (0..M * N).map(|x| expected(x / N, x % N)).collect();
    for (name, dtype, [a, b, bias], decode) in [
        ("BF16", DType::BF16, &bf16, (|v| BF16::from_bits(v).to_f32()) as fn(u16) -> f32),
        ("F16", DType::F16, &f16, |v| FP16::from_bits(v).to_f32()),
    ] {
        unsafe {
            be.gemm_float_raw(a.as_ptr(), b.as_ptr(), bias.as_ptr(), out.as_mut_ptr(), M, N, K, dtype, 1.0, 0.0)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        be.sync_compute().unwrap();
        let got: Vec<f32> = out.download_vec::<u16>(0, M * N).unwrap().into_iter().map(decode).collect();
        assert!(got == want, "{name} values differ");
    }
    unsafe {
        be.gemm_bf16_f32_raw(
            bf16[0].as_ptr(),
            bf16[1].as_ptr(),
            bias_wide.as_ptr() as *const f32,
            out.as_mut_ptr() as *mut f32,
            M,
            N,
            K,
            1.0,
            0.0,
        )
        .unwrap();
    }
    be.sync_compute().unwrap();
    assert!(out.download_vec::<f32>(0, M * N).unwrap() == want, "BF16 into F32 values differ");
}
