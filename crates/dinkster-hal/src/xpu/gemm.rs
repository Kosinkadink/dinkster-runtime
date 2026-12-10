//! Dense GEMM entry points (`dk_gemm_*`) on the context's compute stream.
//!
//! Same contract as the cuBLASLt plans in `cuda/hal.cu`: row-major
//! `C[M, N] = alpha * A[M, K] * B[N, K]^T + beta * C + bias[N]`, with the bias in the output
//! type (FP32 for the BF16 -> FP32 variant) and FP32 (or exact INT32) accumulation.

use super::device::{ctx_ref, dk_cuda_compute_stream, ip_has_xmx16};
use super::runtime::{launch, prepare, Arg, Program};
use crate::RawCudaCtx;
use std::ffi::c_void;

static GEMM: Program = Program {
    name: "gemm.cl",
    source: include_str!("gemm.cl"),
    options: "-cl-std=CL3.0",
};

const TILE: i64 = 64;

fn groups(m: i64, n: i64) -> Option<[u32; 3]> {
    let gx = (n + TILE - 1) / TILE;
    let gy = (m + TILE - 1) / TILE;
    (m > 0 && n > 0 && gx <= u32::MAX as i64 && gy <= u32::MAX as i64)
        .then_some([gx as u32, gy as u32, 1])
}

/// Maps a `DType::gemm_code` (plus 5 = BF16 inputs with FP32 output) to (input, output) codes.
fn codes(dtype_code: i32) -> Option<(i32, i32)> {
    match dtype_code {
        0 => Some((0, 0)),
        1 => Some((1, 1)),
        2 => Some((2, 2)),
        5 => Some((2, 0)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_nt(
    ctx: *mut RawCudaCtx,
    a: *const c_void,
    b: *const c_void,
    bias: *const c_void,
    c: *mut c_void,
    m: i64,
    n: i64,
    k: i64,
    in_code: i32,
    out_code: i32,
    alpha: f32,
    beta: f32,
    scale_a: *const f32,
    scale_b: *const f32,
) -> i32 {
    let Some(g) = groups(m, n) else {
        return if m == 0 || n == 0 { 0 } else { -1 };
    };
    // BF16 / FP16 inputs run on the 16-wide XMX matrix engines when K fills whole 16-deep steps;
    // each work-group of four sub-groups covers 128 x 32 outputs.
    let xmx = ctx_ref(ctx).is_some_and(|c| ip_has_xmx16(c.ip_version, c.props.physical_eu_simd_width));
    if xmx
        && (in_code == 1 || in_code == 2)
        && k % 16 == 0
        && scale_a.is_null()
        && scale_b.is_null()
    {
        let gx = (n + 31) / 32;
        let gy = (m + 127) / 128;
        // 2D block reads need 64-byte aligned bases and row pitches and 32-bit surface sizes.
        let block_io = (a as usize | b as usize) % 64 == 0
            && (k * 2) % 64 == 0
            && m < 1 << 24
            && n < 1 << 24
            && k * 2 < 1 << 24;
        return launch(
            dk_cuda_compute_stream(ctx),
            &GEMM,
            if block_io {
                "gemm_nt_xmx_2d"
            } else {
                "gemm_nt_xmx"
            },
            [gx as u32, gy as u32, 1],
            [16, 4, 1],
            &[
                Arg::Ptr(a),
                Arg::Ptr(b),
                Arg::Ptr(bias),
                Arg::ptr_mut(c),
                Arg::I64(m),
                Arg::I64(n),
                Arg::I64(k),
                Arg::I32(i32::from(in_code == 1)),
                Arg::I32(out_code),
                Arg::I32(out_code),
                Arg::F32(alpha),
                Arg::F32(beta),
            ],
        );
    }
    launch(
        dk_cuda_compute_stream(ctx),
        &GEMM,
        "gemm_nt",
        g,
        [16, 16, 1],
        &[
            Arg::Ptr(a),
            Arg::Ptr(b),
            Arg::Ptr(bias),
            Arg::ptr_mut(c),
            Arg::I64(m),
            Arg::I64(n),
            Arg::I64(k),
            Arg::I32(in_code),
            Arg::I32(out_code),
            Arg::I32(out_code),
            Arg::F32(alpha),
            Arg::F32(beta),
            Arg::ptr(scale_a),
            Arg::ptr(scale_b),
        ],
    )
}

/// Compiles the GEMM program for the context's device so the first call does not pay for it.
pub unsafe fn dk_gemm_prewarm(
    ctx: *mut RawCudaCtx,
    _m: i64,
    _n: i64,
    _k: i64,
    dtype_code: i32,
    _has_bias: i32,
) -> i32 {
    if dtype_code != 3 && codes(dtype_code).is_none() {
        return -1;
    }
    prepare(dk_cuda_compute_stream(ctx), &GEMM)
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_gemm_float(
    ctx: *mut RawCudaCtx,
    a: *const c_void,
    b: *const c_void,
    bias: *const c_void,
    c: *mut c_void,
    m: i64,
    n: i64,
    k: i64,
    dtype_code: i32,
    alpha: f32,
    beta: f32,
) -> i32 {
    let Some((in_code, out_code)) = codes(dtype_code) else {
        return -1;
    };
    gemm_nt(
        ctx,
        a,
        b,
        bias,
        c,
        m,
        n,
        k,
        in_code,
        out_code,
        alpha,
        beta,
        std::ptr::null(),
        std::ptr::null(),
    )
}

pub unsafe fn dk_gemm_s8_s32(
    ctx: *mut RawCudaCtx,
    a: *const i8,
    b: *const i8,
    c: *mut i32,
    m: i64,
    n: i64,
    k: i64,
) -> i32 {
    let Some(g) = groups(m, n) else {
        return if m == 0 || n == 0 { 0 } else { -1 };
    };
    launch(
        dk_cuda_compute_stream(ctx),
        &GEMM,
        "gemm_nt_s8_s32",
        g,
        [16, 16, 1],
        &[
            Arg::ptr(a),
            Arg::ptr(b),
            Arg::ptr_mut(c),
            Arg::I64(m),
            Arg::I64(n),
            Arg::I64(k),
        ],
    )
}

/// `C_bf16[M, N] = alpha * (A_fp8 * scale_a) * (B_fp8 * scale_b)^T + beta * C + bias_bf16`, with
/// the per-tensor scales read from device memory as cuBLASLt does.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_gemm_fp8_bf16(
    ctx: *mut RawCudaCtx,
    a: *const c_void,
    b: *const c_void,
    d_scale_a: *const f32,
    d_scale_b: *const f32,
    bias: *const c_void,
    c: *mut c_void,
    m: i64,
    n: i64,
    k: i64,
    alpha: f32,
    beta: f32,
) -> i32 {
    gemm_nt(
        ctx, a, b, bias, c, m, n, k, 4, 2, alpha, beta, d_scale_a, d_scale_b,
    )
}
