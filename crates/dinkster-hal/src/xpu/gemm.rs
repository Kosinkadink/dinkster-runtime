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

/// The same source with the 256-register mode, which only the large-tile kernels need.
static GEMM_LARGE: Program = Program {
    name: "gemm.cl (large tiles)",
    source: include_str!("gemm.cl"),
    options: "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -DDK_GEMM_LARGE",
};

const TILE: i64 = 64;

/// Launches a large-tile XMX kernel when the shape and alignment allow its 2D block reads;
/// returns `None` to leave the call to the other kernels.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_large(
    ctx: *mut RawCudaCtx,
    a: *const c_void,
    b: *const c_void,
    bias: *const c_void,
    c: *mut c_void,
    m: i64,
    n: i64,
    k: i64,
    is_f16: bool,
    out_code: i32,
    alpha: f32,
    beta: f32,
) -> Option<i32> {
    // 2D block reads need 64-byte aligned bases, a row pitch (2 * K bytes) that is a multiple
    // of 16 and at least 64 bytes, and 32-bit surface sizes.
    if (a as usize | b as usize) % 64 != 0
        || k % 8 != 0
        || k < 32
        || m >= 1 << 24
        || n >= 1 << 24
        || k * 2 >= 1 << 24
    {
        return None;
    }
    // 256 x 256 tiles (32 sub-groups, one work-group per Xe-core) keep the most data in
    // registers; 128 x 128 tiles (8 sub-groups) spread skinny or small products over more
    // Xe-cores.
    let big_tiles = ((m + 255) / 256) * ((n + 255) / 256);
    let (wg_m, wg_n) = if m <= 128 || big_tiles < 8 {
        (2i64, 4i64)
    } else {
        (4, 8)
    };
    let name = match (wg_m, is_f16) {
        (4, false) => "gemm_nt_xmx_l256x256_bf16",
        (4, true) => "gemm_nt_xmx_l256x256_f16",
        (_, false) => "gemm_nt_xmx_l128x128_bf16",
        (_, true) => "gemm_nt_xmx_l128x128_f16",
    };
    let (tm, tn) = (64 * wg_m, 32 * wg_n);
    let tiles = u32::try_from(((m + tm - 1) / tm) * ((n + tn - 1) / tn)).ok()?;
    // The epilogue writes whole 8 x 16 blocks with 2D block writes when C allows them.
    let out_bytes = if out_code == 0 { 4 } else { 2 };
    let block_store = c as usize % 64 == 0
        && (n * out_bytes) % 16 == 0
        && n * out_bytes >= 64
        && n * out_bytes < 1 << 24;
    Some(launch(
        dk_cuda_compute_stream(ctx),
        &GEMM_LARGE,
        name,
        [tiles, 1, 1],
        [(16 * wg_m * wg_n) as u32, 1, 1],
        &[
            Arg::Ptr(a),
            Arg::Ptr(b),
            Arg::Ptr(bias),
            Arg::ptr_mut(c),
            Arg::I32(m as i32),
            Arg::I32(n as i32),
            Arg::I32(k as i32),
            Arg::I32(out_code),
            Arg::I32(out_code),
            Arg::F32(alpha),
            Arg::F32(beta),
            Arg::I32(i32::from(block_store)),
        ],
    ))
}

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
    let xmx =
        ctx_ref(ctx).is_some_and(|c| ip_has_xmx16(c.ip_version, c.props.physical_eu_simd_width));
    if xmx
        && (in_code == 1 || in_code == 2)
        && k % 16 == 0
        && scale_a.is_null()
        && scale_b.is_null()
    {
        if let Some(rc) = gemm_large(
            ctx,
            a,
            b,
            bias,
            c,
            m,
            n,
            k,
            in_code == 1,
            out_code,
            alpha,
            beta,
        ) {
            return rc;
        }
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
    let rc = prepare(dk_cuda_compute_stream(ctx), &GEMM);
    // BF16 / FP16 inputs on devices with matrix engines also use the large-tile program.
    let xmx =
        ctx_ref(ctx).is_some_and(|c| ip_has_xmx16(c.ip_version, c.props.physical_eu_simd_width));
    if rc != 0 || !xmx || !matches!(dtype_code, 1 | 2 | 5) {
        return rc;
    }
    prepare(dk_cuda_compute_stream(ctx), &GEMM_LARGE)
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
    // INT8 DPAS when K fills whole 32-deep steps; B rows are read as dwords and A pairs as shorts.
    let xmx = ctx_ref(ctx)
        .is_some_and(|c| ip_has_xmx16(c.ip_version, c.props.physical_eu_simd_width))
        && k % 32 == 0
        && a as usize % 2 == 0
        && b as usize % 4 == 0;
    let (kernel, g, local) = if xmx {
        let gx = (n + 31) / 32;
        let gy = (m + 127) / 128;
        // 2D block reads need 64-byte aligned bases and row pitches and 32-bit surface sizes.
        let block_io = (a as usize | b as usize) % 64 == 0
            && k % 64 == 0
            && m < 1 << 24
            && n < 1 << 24
            && k < 1 << 24;
        let name = if block_io {
            "gemm_nt_s8_s32_xmx_2d"
        } else {
            "gemm_nt_s8_s32_xmx"
        };
        (name, [gx as u32, gy as u32, 1], [16, 4, 1])
    } else {
        ("gemm_nt_s8_s32", g, [16, 16, 1])
    };
    launch(
        dk_cuda_compute_stream(ctx),
        &GEMM,
        kernel,
        g,
        local,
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
