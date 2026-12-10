//! Dense GEMM with the `dk_gemm_float` contract:
//! `C[M, N] = alpha * (A[M, K] @ B[N, K]^T) + beta * C[M, N] (+ bias[N])`, row-major.

use super::kernel::{Kernel, ShaderCaps, MAX_GROUPS};
use super::shaders;
use super::stream::Stream;
use anyhow::{bail, Result};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemmArgs {
    a: u64,
    b: u64,
    bias: u64,
    c: u64,
    sa: u64,
    sb: u64,
    m: i32,
    n: i32,
    k: i32,
    /// Bit 0: `sa` present, bit 1: `sb` present.
    flags: i32,
    alpha: f32,
    beta: f32,
}

/// Element type codes of `dk_gemm_float`: 0 FP32, 1 FP16, 2 BF16, 5 BF16 inputs with an FP32
/// output (bias in the output type). FP16 and BF16 use cooperative matrices where the device
/// enabled them; FP32 always uses the portable kernel, which keeps full FP32 products.
pub(crate) fn kernel_for(dtype_code: i32, caps: ShaderCaps) -> Option<&'static Kernel> {
    Some(match dtype_code {
        0 => &shaders::GEMM_F32,
        1 if caps.coop_f16 => &shaders::GEMM_COOP_F16,
        1 => &shaders::GEMM_F16,
        2 if caps.coop_bf16 => &shaders::GEMM_COOP_BF16,
        2 => &shaders::GEMM_BF16,
        5 if caps.coop_bf16 => &shaders::GEMM_COOP_BF16_F32,
        5 => &shaders::GEMM_BF16_F32,
        _ => return None,
    })
}

pub fn supports_dtype(dtype_code: i32) -> bool {
    kernel_for(dtype_code, ShaderCaps::default()).is_some()
}

#[allow(clippy::too_many_arguments)]
pub fn gemm(
    stream: &Stream,
    a: u64,
    b: u64,
    bias: u64,
    c: u64,
    m: i64,
    n: i64,
    k: i64,
    dtype_code: i32,
    alpha: f32,
    beta: f32,
) -> Result<()> {
    let Some(kernel) = kernel_for(dtype_code, stream.shader_caps()) else {
        bail!("Vulkan GEMM does not support dtype code {dtype_code}");
    };
    launch(stream, kernel, a, b, bias, c, (0, 0), m, n, k, alpha, beta)
}

/// `C_bf16[M, N] = alpha * (A_fp8[M, K] * sa) @ (B_fp8[N, K] * sb)^T + beta * C (+ bias[N])`
/// with E4M3 inputs and scalar FP32 scales in device memory.
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp8_bf16(
    stream: &Stream,
    a: u64,
    b: u64,
    sa: u64,
    sb: u64,
    bias: u64,
    c: u64,
    m: i64,
    n: i64,
    k: i64,
    alpha: f32,
    beta: f32,
) -> Result<()> {
    let kernel = if stream.shader_caps().coop_f16 {
        &shaders::GEMM_COOP_FP8_BF16
    } else {
        &shaders::GEMM_FP8_BF16
    };
    launch(
        stream,
        kernel,
        a,
        b,
        bias,
        c,
        (sa, sb),
        m,
        n,
        k,
        alpha,
        beta,
    )
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemmI8Args {
    a: u64,
    b: u64,
    c: u64,
    m: i32,
    n: i32,
    k: i32,
    pad: i32,
}

/// `C_i32[M, N] = A_i8[M, K] @ B_i8[N, K]^T`, exact.
pub fn gemm_s8_s32(stream: &Stream, a: u64, b: u64, c: u64, m: i64, n: i64, k: i64) -> Result<()> {
    let Some(groups) = tile_groups(m, n, k)? else {
        return Ok(());
    };
    let args = GemmI8Args {
        a,
        b,
        c,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        pad: 0,
    };
    stream.run(&shaders::GEMM_I8, &args, groups)
}

/// Workgroup grid of 64x64 output tiles: x walks N tiles, y walks M tiles (the shaders loop
/// over M tiles beyond the y limit). `None` when the output is empty.
fn tile_groups(m: i64, n: i64, k: i64) -> Result<Option<[u32; 3]>> {
    if m <= 0 || n <= 0 {
        return Ok(None);
    }
    if m > i32::MAX as i64 || n > i32::MAX as i64 || k > i32::MAX as i64 || k < 0 {
        bail!("Vulkan GEMM dimensions out of range: {m}x{n}x{k}");
    }
    let n_tiles = (n as u64).div_ceil(64);
    let m_tiles = (m as u64).div_ceil(64);
    if n_tiles > MAX_GROUPS as u64 {
        bail!("Vulkan GEMM N too large: {n}");
    }
    Ok(Some([
        n_tiles as u32,
        m_tiles.min(MAX_GROUPS as u64) as u32,
        1,
    ]))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch(
    stream: &Stream,
    kernel: &'static Kernel,
    a: u64,
    b: u64,
    bias: u64,
    c: u64,
    (sa, sb): (u64, u64),
    m: i64,
    n: i64,
    k: i64,
    alpha: f32,
    beta: f32,
) -> Result<()> {
    let Some(groups) = tile_groups(m, n, k)? else {
        return Ok(());
    };
    let args = GemmArgs {
        a,
        b,
        bias,
        c,
        sa: stream.or_null_page(sa),
        sb: stream.or_null_page(sb),
        m: m as i32,
        n: n as i32,
        k: k as i32,
        flags: (sa != 0) as i32 | ((sb != 0) as i32) << 1,
        alpha,
        beta,
    };
    stream.run(kernel, &args, groups)
}
