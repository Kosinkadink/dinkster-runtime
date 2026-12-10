//! Streaming tile dequantizers (FP8, MXFP8, NVFP4, W4A8, GGUF), the fused M = 1 GGUF GEMV,
//! embedding gathers, the INT8 ConvRot dequantizer and the activation-side quantization helpers
//! (`quant4.cu` and the matching `kernels.cu` sections).

use super::shaders::{
    QUANTA_CONVROT_I8, QUANTA_FP8_TILE, QUANTA_GATHER_BF16, QUANTA_GATHER_FP8, QUANTA_GATHER_I8,
    QUANTA_GATHER_I8_I64, QUANTA_GGUF_GEMV, QUANTA_GGUF_TILE, QUANTA_MXFP8_QUANT,
    QUANTA_MXFP8_TILE, QUANTA_NVFP4_TILE, QUANTA_PREQUANT, QUANTA_SVD_DOWN, QUANTA_SVD_UP,
    QUANTA_W4A8_TILE,
};
use super::{addr, elems, launch, rows, stream, DT_BF16, DT_F16, DT_F32};
use dinkster_hal::vulkan::Kernel;
use std::ffi::c_void;

/// Push constants of `quanta_tile.comp`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TileArgs {
    w: u64,
    s: u64,
    s2: u64,
    out: u64,
    row_offset: u64,
    row_count: u64,
    k: u64,
    dt: i32,
    scalar: i32,
    sel: i32,
    pad: i32,
}

/// Push constants of the `QUANTA_GGUF_GEMV` variant of `quanta_tile.comp`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvArgs {
    x: u64,
    rms: u64,
    w: u64,
    bias: u64,
    res: u64,
    out: u64,
    n: i32,
    k: i32,
    ggml_type: i32,
    act: i32,
    eps: f32,
    has_rms: i32,
    has_bias: i32,
    has_res: i32,
}

/// Push constants of `quanta_rows.comp`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RowArgs {
    w: u64,
    scales: u64,
    ids: u64,
    out: u64,
    rows: u64,
    dim: u64,
    vocab: i32,
    scalar: i32,
    group: i32,
    pairwise: i32,
}

/// Push constants of `quanta_act.comp`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ActArgs {
    x: u64,
    a: u64,
    b: u64,
    c: u64,
    y: u64,
    n0: u64,
    n1: u64,
    dt: i32,
    f0: i32,
    f1: i32,
    pad: i32,
}

/// The `dtype_code` convention of the `quant4.cu` tile kernels: 2 BF16, 1 FP16, anything else
/// launches nothing.
fn dt_quant4(code: i32) -> Option<i32> {
    match code {
        2 => Some(DT_BF16),
        1 => Some(DT_F16),
        _ => None,
    }
}

/// Elements per block of the ggml types the tile dequantizer decodes: Q4_0, Q4_1, Q5_0, Q5_1,
/// Q8_0 and IQ4_NL (32) and Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and IQ4_XS (256).
fn gguf_block_elems(ggml_type: u32) -> Option<i64> {
    match ggml_type {
        2 | 3 | 6 | 7 | 8 | 20 => Some(32),
        10..=14 | 23 => Some(256),
        _ => None,
    }
}

/// Launches `k` over `total` output elements of a row tile.
#[allow(clippy::too_many_arguments)]
unsafe fn tile(
    k: &'static Kernel,
    st: *mut c_void,
    w: u64,
    s: u64,
    s2: u64,
    out: u64,
    row_offset: i64,
    row_count: i64,
    cols: i64,
    total: i64,
    dt: i32,
    scalar: i32,
    sel: i32,
) {
    let s_ = stream(st);
    let args = TileArgs {
        w,
        s: s_.or_null_page(s),
        s2: s_.or_null_page(s2),
        out,
        row_offset: row_offset as u64,
        row_count: row_count as u64,
        k: cols as u64,
        dt,
        scalar,
        sel,
        pad: 0,
    };
    launch(s_, k, &args, elems(total as u64));
}

pub unsafe fn dk_fp8_dequant_tile(
    w_fp8: *const u8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
) {
    let total = row_count * k;
    let Some(dt) = dt_quant4(dtype_code) else {
        return;
    };
    if total <= 0 {
        return;
    }
    tile(
        &QUANTA_FP8_TILE,
        stream,
        addr(w_fp8),
        addr(w_scales),
        0,
        addr(out_tile),
        row_offset,
        row_count,
        k,
        total,
        dt,
        w_scale_is_scalar,
        0,
    );
}

pub unsafe fn dk_mxfp8_dequant_tile(
    w_e4m3: *const u8,
    scale_e8m0: *const u8,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
) {
    let total = row_count * k;
    let Some(dt) = dt_quant4(dtype_code) else {
        return;
    };
    if total <= 0 {
        return;
    }
    tile(
        &QUANTA_MXFP8_TILE,
        stream,
        addr(w_e4m3),
        addr(scale_e8m0),
        0,
        addr(out_tile),
        row_offset,
        row_count,
        k,
        total,
        dt,
        0,
        0,
    );
}

pub unsafe fn dk_nvfp4_dequant_tile(
    w_fp4: *const u8,
    sfb_ue4m3: *const u8,
    w_scale2: *const f32,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
) {
    let total_blocks = row_count * (k >> 4);
    let Some(dt) = dt_quant4(dtype_code) else {
        return;
    };
    if total_blocks <= 0 {
        return;
    }
    tile(
        &QUANTA_NVFP4_TILE,
        stream,
        addr(w_fp4),
        addr(sfb_ue4m3),
        addr(w_scale2),
        addr(out_tile),
        row_offset,
        row_count,
        k,
        total_blocks * 16,
        dt,
        0,
        0,
    );
}

pub unsafe fn dk_gguf_dequant_tile(
    raw_blocks: *const u8,
    ggml_type: u32,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
) -> bool {
    let Some(blk_elems) = gguf_block_elems(ggml_type) else {
        return false;
    };
    if k % blk_elems != 0 {
        return false;
    }
    if row_count <= 0 || k <= 0 {
        return true;
    }
    let Some(dt) = dt_quant4(dtype_code) else {
        return false;
    };
    tile(
        &QUANTA_GGUF_TILE,
        stream,
        addr(raw_blocks),
        0,
        0,
        addr(out_tile),
        row_offset,
        row_count,
        k,
        row_count * k,
        dt,
        0,
        ggml_type as i32,
    );
    true
}

/// `out[n] = W[n, :] . act(x) + bias[n] + residual[n]` for one BF16 activation row and GGUF
/// weights `[n, k]`. `act_mode`: 1 SwiGLU (x holds gate and up halves, `[2k]`), 2 RMSNorm (with
/// optional weight `rms_w_bf16`), 3 GELU (tanh), anything else none. Returns false, without
/// launching, for a type the GGUF decoder does not handle, `k` that is not a whole number of
/// blocks, or `k` whose BF16 row exceeds the 96 KiB the CUDA kernel stages in shared memory.
pub unsafe fn dk_gguf_gemv_fused_bf16(
    x_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    rms_eps: f32,
    raw_blocks: *const u8,
    ggml_type: u32,
    bias_bf16: *const c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i32,
    k: i32,
    act_mode: i32,
    stream: *mut c_void,
) -> bool {
    let Some(blk_elems) = gguf_block_elems(ggml_type) else {
        return false;
    };
    if k as i64 % blk_elems != 0 {
        return false;
    }
    if n <= 0 || k <= 0 {
        return true;
    }
    if (k as usize * 2).next_multiple_of(16) > 96 * 1024 {
        return false;
    }
    let s = self::stream(stream);
    let args = GemvArgs {
        x: addr(x_bf16),
        rms: s.or_null_page(addr(rms_w_bf16)),
        w: addr(raw_blocks),
        bias: s.or_null_page(addr(bias_bf16)),
        res: s.or_null_page(addr(residual_bf16)),
        out: addr(out_bf16),
        n,
        k,
        ggml_type: ggml_type as i32,
        act: act_mode,
        eps: rms_eps,
        has_rms: !rms_w_bf16.is_null() as i32,
        has_bias: !bias_bf16.is_null() as i32,
        has_res: !residual_bf16.is_null() as i32,
    };
    launch(s, &QUANTA_GGUF_GEMV, &args, rows(n as u64));
    true
}

/// `group_size <= 0` launches nothing (the CUDA kernel divides by it).
pub unsafe fn dk_w4a8_unpack_i8_tile(
    w_q4: *const u8,
    s_rel_e4m3: *const u8,
    codebook16: *const f32,
    out_i8_tile: *mut i8,
    row_offset: i64,
    row_count: i64,
    k: i64,
    group_size: i32,
    stream: *mut c_void,
) {
    let total = row_count * (k >> 4);
    if total <= 0 || group_size <= 0 {
        return;
    }
    tile(
        &QUANTA_W4A8_TILE,
        stream,
        addr(w_q4),
        addr(s_rel_e4m3),
        addr(codebook16),
        addr(out_i8_tile),
        row_offset,
        row_count,
        k,
        total * 16,
        DT_F32,
        0,
        group_size,
    );
}

/// Launches `k` with one workgroup per (row, 256-column chunk).
#[allow(clippy::too_many_arguments)]
unsafe fn gather(
    k: &'static Kernel,
    st: *mut c_void,
    w: u64,
    scales: u64,
    ids: u64,
    out: u64,
    n_rows: i64,
    dim: i64,
    vocab: i32,
    scalar: i32,
    group: i32,
    pairwise: bool,
) {
    let s_ = stream(st);
    let args = RowArgs {
        w,
        scales: s_.or_null_page(scales),
        ids: s_.or_null_page(ids),
        out,
        rows: n_rows as u64,
        dim: dim as u64,
        vocab,
        scalar,
        group,
        pairwise: pairwise as i32,
    };
    launch(
        s_,
        k,
        &args,
        rows(n_rows as u64 * (dim as u64).div_ceil(256)),
    );
}

pub unsafe fn dk_llm_embed_gather_bf16(
    weight: *const c_void,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    is_int8: i32,
    convrot_group_size: i32,
    token_ids_dev: *const i32,
    out_bf16: *mut c_void,
    num_tokens: i32,
    vocab_size: i32,
    dim: i32,
    stream: *mut c_void,
) {
    if num_tokens <= 0 || dim <= 0 {
        return;
    }
    let (kernel, group) = if is_int8 == 0 {
        (&QUANTA_GATHER_BF16, 0)
    } else if convrot_group_size == 256 {
        (&QUANTA_GATHER_I8, 256)
    } else {
        (&QUANTA_GATHER_I8, 0)
    };
    gather(
        kernel,
        stream,
        addr(weight),
        addr(w_scales),
        addr(token_ids_dev),
        addr(out_bf16),
        num_tokens as i64,
        dim as i64,
        vocab_size,
        w_scale_is_scalar,
        group,
        false,
    );
}

pub unsafe fn dk_llm_embed_gather_fp8_bf16(
    w_fp8: *const u8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    token_ids_dev: *const i32,
    out_bf16: *mut c_void,
    num_tokens: i32,
    vocab_size: i32,
    dim: i32,
    stream: *mut c_void,
) {
    if num_tokens <= 0 || dim <= 0 {
        return;
    }
    gather(
        &QUANTA_GATHER_FP8,
        stream,
        addr(w_fp8),
        addr(w_scales),
        addr(token_ids_dev),
        addr(out_bf16),
        num_tokens as i64,
        dim as i64,
        vocab_size,
        w_scale_is_scalar,
        0,
        false,
    );
}

pub unsafe fn dk_int8_embedding_gather_bf16(
    weight: *const i8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    token_ids: *const i64,
    out_bf16: *mut c_void,
    num_tokens: i64,
    dim: i64,
    stream: *mut c_void,
) {
    if num_tokens <= 0 || dim <= 0 {
        return;
    }
    gather(
        &QUANTA_GATHER_I8_I64,
        stream,
        addr(weight),
        addr(w_scales),
        addr(token_ids),
        addr(out_bf16),
        num_tokens,
        dim,
        0,
        w_scale_is_scalar,
        0,
        false,
    );
}

/// Group size 256 rotates 256-column groups, 64 rotates 64-column groups, any other size only
/// dequantizes. With group size 256 and `k % 256 == 0` the result is rounded through FP16, as
/// the CUDA warp kernel for that case does.
pub unsafe fn dk_dequant_convrot_i8_to_f32(
    q_weight: *const i8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    out_f32: *mut f32,
    n: i64,
    k: i64,
    group_size: i32,
    stream: *mut c_void,
) {
    if n <= 0 || k <= 0 {
        return;
    }
    let group = if group_size == 256 || group_size == 64 {
        group_size
    } else {
        0
    };
    gather(
        &QUANTA_CONVROT_I8,
        stream,
        addr(q_weight),
        addr(w_scales),
        0,
        addr(out_f32),
        n,
        k,
        0,
        w_scale_is_scalar,
        group,
        group_size == 256 && k % 256 == 0,
    );
}

unsafe fn act(k: &'static Kernel, st: *mut c_void, args: ActArgs, groups: [u32; 3]) {
    launch(stream(st), k, &args, groups);
}

/// Adds the rank-`r` residual `up @ (down @ x)` to `y` for one activation row. `r` may exceed
/// 128 (the CUDA kernel stages at most 128 mid values in shared memory).
pub unsafe fn dk_svd_residual_m1_bf16(
    x_act_bf16: *const c_void,
    down_bf16: *const c_void,
    up_bf16: *const c_void,
    mid_f32_scratch: *mut f32,
    y_inout_bf16: *mut c_void,
    n: i32,
    k: i32,
    r: i32,
    stream: *mut c_void,
) {
    if n <= 0 || k <= 0 || r <= 0 {
        return;
    }
    let base = ActArgs {
        x: addr(x_act_bf16),
        a: addr(down_bf16),
        b: addr(up_bf16),
        c: addr(mid_f32_scratch),
        y: addr(y_inout_bf16),
        n0: r as u64,
        n1: k as u64,
        dt: DT_BF16,
        f0: 0,
        f1: 0,
        pad: 0,
    };
    act(&QUANTA_SVD_DOWN, stream, base, rows(r as u64));
    let up = ActArgs {
        n0: n as u64,
        n1: r as u64,
        ..base
    };
    act(&QUANTA_SVD_UP, stream, up, elems(n as u64));
}

/// `dtype_code`: 2 BF16, 1 FP16, otherwise FP32; `act_mode` 1 applies GELU (tanh) first.
pub unsafe fn dk_mxfp8_quantize_act_swizzled(
    x_in: *const c_void,
    dtype_code: i32,
    act_mode: i32,
    q_fp8_out: *mut u8,
    scale_swiz_out: *mut u8,
    m_rows: i64,
    k_cols: i64,
    stream: *mut c_void,
) {
    if m_rows <= 0 || k_cols <= 0 || (k_cols & 31) != 0 {
        return;
    }
    let dt = match dtype_code {
        2 => DT_BF16,
        1 => DT_F16,
        _ => DT_F32,
    };
    let blocks = m_rows as u64 * (k_cols as u64 >> 5).div_ceil(4) * 4;
    let args = ActArgs {
        x: addr(x_in),
        a: addr(scale_swiz_out),
        b: 0,
        c: 0,
        y: addr(q_fp8_out),
        n0: m_rows as u64,
        n1: k_cols as u64,
        dt,
        f0: act_mode,
        f1: 0,
        pad: 0,
    };
    act(&QUANTA_MXFP8_QUANT, stream, args, elems(blocks));
}

pub unsafe fn dk_apply_prequant_or_smooth(
    x_in: *const c_void,
    pre_quant_scale: *const c_void,
    smooth_scale: *const c_void,
    x_out: *mut c_void,
    dtype_code: i32,
    rows: i64,
    k: i64,
    stream: *mut c_void,
) {
    let total = rows * k;
    let Some(dt) = dt_quant4(dtype_code) else {
        return;
    };
    if total <= 0 {
        return;
    }
    let s = self::stream(stream);
    let args = ActArgs {
        x: addr(x_in),
        a: s.or_null_page(addr(pre_quant_scale)),
        b: s.or_null_page(addr(smooth_scale)),
        c: 0,
        y: addr(x_out),
        n0: rows as u64,
        n1: k as u64,
        dt,
        f0: !pre_quant_scale.is_null() as i32,
        f1: !smooth_scale.is_null() as i32,
        pad: 0,
    };
    launch(s, &QUANTA_PREQUANT, &args, elems(total as u64));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::testutil::*;

    /// Deterministic bytes from a xorshift generator.
    fn bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 32) as u8
            })
            .collect()
    }

    /// OCP FP8 E4M3FN: bias 7, subnormal step 2^-9, 0x7f / 0xff are NaN.
    fn e4m3(b: u8) -> f32 {
        let (e, m) = ((b >> 3) & 15, b & 7);
        let mag = if e == 15 && m == 7 {
            f32::NAN
        } else if e == 0 {
            m as f32 / 512.0
        } else {
            (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7)
        };
        if b & 0x80 != 0 {
            -mag
        } else {
            mag
        }
    }

    /// E4M3 bytes without the NaN codes.
    fn finite_e4m3(n: usize, seed: u64) -> Vec<u8> {
        bytes(n, seed)
            .into_iter()
            .map(|b| if b & 0x7f == 0x7f { b ^ 1 } else { b })
            .collect()
    }

    /// FP4 E2M1: sign bit 3, two exponent bits (bias 1), one mantissa bit.
    fn e2m1(nib: u8) -> f32 {
        let (e, m) = ((nib >> 1) & 3, nib & 1);
        let mag = if e == 0 {
            m as f32 * 0.5
        } else {
            (1.0 + m as f32 * 0.5) * 2f32.powi(e as i32 - 1)
        };
        if nib & 8 != 0 {
            -mag
        } else {
            mag
        }
    }

    fn f16_at(b: &[u8], off: usize) -> f32 {
        half::f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
    }

    const SENTINEL: u8 = 0xA5;

    /// Downloads a tile of `n` elements of `dt` and checks the `pad` bytes behind it kept the
    /// sentinel.
    fn tile_out(dev: &Dev, p: u64, n: usize, dt: i32, pad: usize) -> Vec<f32> {
        let raw = dev.download_bytes(p, n * size(dt) + pad);
        assert!(
            raw[n * size(dt)..].iter().all(|&b| b == SENTINEL),
            "wrote past the tile"
        );
        decode(&raw[..n * size(dt)], dt)
    }

    fn sentinel(dev: &Dev, n: usize) -> u64 {
        dev.upload_bytes(&vec![SENTINEL; n])
    }

    /// FP8, MXFP8, NVFP4 and W4A8 row tiles match a decoder written from the format
    /// definitions, for partial tiles at a row offset, K tails and both output types.
    #[test]
    fn fp8_mxfp8_nvfp4_w4a8_tiles_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (n, r0, rc) = (7usize, 2usize, 4usize);
        let scales: Vec<f32> = values(n, 3, 1.0).iter().map(|v| 1.25 + v).collect();
        let p_scales = dev.upload(&scales, DT_F32);
        let pad = 64;

        // FP8 E4M3 with per-row and scalar scales; dtype 0 launches nothing.
        let k = 75usize;
        let w = finite_e4m3(n * k, 5);
        let pw = dev.upload_bytes(&w);
        for dt in [DT_BF16, DT_F16] {
            for scalar in [0, 1] {
                let out = sentinel(&dev, rc * k * 2 + pad);
                unsafe {
                    dk_fp8_dequant_tile(
                        pw as *const u8,
                        p_scales as *const f32,
                        scalar,
                        out as *mut c_void,
                        if dt == DT_BF16 { 2 } else { 1 },
                        r0 as i64,
                        rc as i64,
                        k as i64,
                        st,
                    )
                };
                let want: Vec<f32> = (0..rc * k)
                    .map(|i| {
                        let r = r0 + i / k;
                        e4m3(w[r * k + i % k]) * scales[if scalar != 0 { 0 } else { r }]
                    })
                    .collect();
                assert_close(&tile_out(&dev, out, rc * k, dt, pad), &want, dt, 0.0);
            }
        }
        let out = sentinel(&dev, 64);
        unsafe {
            dk_fp8_dequant_tile(
                pw as *const u8,
                p_scales as *const f32,
                0,
                out as *mut c_void,
                0,
                0,
                1,
                k as i64,
                st,
            )
        };
        assert!(dev.download_bytes(out, 64).iter().all(|&b| b == SENTINEL));

        // MXFP8: E8M0 byte e scales by 2^(e - 127); the CUDA decoder maps 255 and 0 to zero.
        // A K tail reads the scale after the row's last whole block, as the CUDA kernel does.
        for k in [96usize, 80] {
            let w = finite_e4m3(n * k, 7);
            let mut sc: Vec<u8> = bytes(n * (k >> 5) + 1, 9)
                .iter()
                .map(|b| 115 + b % 20)
                .collect();
            sc[1] = 255;
            sc[2] = 0;
            let (pw, ps) = (dev.upload_bytes(&w), dev.upload_bytes(&sc));
            for dt in [DT_BF16, DT_F16] {
                let out = sentinel(&dev, rc * k * 2 + pad);
                unsafe {
                    dk_mxfp8_dequant_tile(
                        pw as *const u8,
                        ps as *const u8,
                        out as *mut c_void,
                        if dt == DT_BF16 { 2 } else { 1 },
                        0,
                        rc as i64,
                        k as i64,
                        st,
                    )
                };
                let want: Vec<f32> = (0..rc * k)
                    .map(|i| {
                        let (r, c) = (i / k, i % k);
                        let e = sc[r * (k / 32) + c / 32];
                        let s = if e == 255 || e == 0 {
                            0.0
                        } else {
                            2f32.powi(e as i32 - 127)
                        };
                        e4m3(w[r * k + c]) * s
                    })
                    .collect();
                assert_close(&tile_out(&dev, out, rc * k, dt, pad), &want, dt, 0.0);
            }
        }

        // NVFP4: 16-element blocks scaled by a UE4M3 byte times the row's FP32 scale; a K
        // tail shorter than a block is left untouched.
        for k in [48usize, 40] {
            let w = bytes(n * k / 2, 11);
            let sfb: Vec<u8> = bytes(n * (k >> 4), 13)
                .iter()
                .map(|b| 0x20 + b % 0x30)
                .collect();
            let s2: Vec<f32> = values(n, 15, 0.5).iter().map(|v| 1.0 + v).collect();
            let (pw, ps, ps2) = (
                dev.upload_bytes(&w),
                dev.upload_bytes(&sfb),
                dev.upload(&s2, DT_F32),
            );
            for dt in [DT_BF16, DT_F16] {
                let out = dev.upload(&vec![-7.0; rc * k], dt);
                unsafe {
                    dk_nvfp4_dequant_tile(
                        pw as *const u8,
                        ps as *const u8,
                        ps2 as *const f32,
                        out as *mut c_void,
                        if dt == DT_BF16 { 2 } else { 1 },
                        r0 as i64,
                        rc as i64,
                        k as i64,
                        st,
                    )
                };
                let want: Vec<f32> = (0..rc * k)
                    .map(|i| {
                        let (r, c) = (r0 + i / k, i % k);
                        if c >= k / 16 * 16 {
                            return -7.0;
                        }
                        let b = w[r * k / 2 + c / 2];
                        let nib = if c % 2 == 0 { b & 15 } else { b >> 4 };
                        e2m1(nib) * (e4m3(sfb[r * (k / 16) + c / 16]) * s2[r])
                    })
                    .collect();
                assert_close(&dev.download(out, rc * k, dt), &want, dt, 0.0);
            }
        }

        // W4A8: codebook value times the group's UE4M3 scale, rounded to nearest even and
        // saturated to INT8, for group sizes equal to, larger than and not dividing 16.
        let codebook: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 1.7).collect();
        let pcb = dev.upload(&codebook, DT_F32);
        let mut saturated = 0;
        for (k, gs) in [(64usize, 16usize), (64, 32), (48, 24), (40, 8)] {
            let w = bytes(n * k / 2, 17);
            let groups = k / gs;
            let mut sr: Vec<u8> = bytes(n * groups, 19)
                .iter()
                .map(|b| 0x18 + b % 0x48)
                .collect();
            sr[r0 * groups] = 0x5f;
            let (pw, ps) = (dev.upload_bytes(&w), dev.upload_bytes(&sr));
            let out = sentinel(&dev, rc * k + pad);
            unsafe {
                dk_w4a8_unpack_i8_tile(
                    pw as *const u8,
                    ps as *const u8,
                    pcb as *const f32,
                    out as *mut i8,
                    r0 as i64,
                    rc as i64,
                    k as i64,
                    gs as i32,
                    st,
                )
            };
            let got = dev.download_bytes(out, rc * k + pad);
            for i in 0..rc * k + pad {
                let (r, c) = (r0 + i / k, i % k);
                let want = if i >= rc * k || c >= k / 16 * 16 {
                    SENTINEL
                } else {
                    let b = w[r * k / 2 + c / 2];
                    let nib = if c % 2 == 0 { b & 15 } else { b >> 4 };
                    let v = codebook[nib as usize] * e4m3(sr[r * groups + c / gs]);
                    if v.abs() > 127.5 {
                        saturated += 1;
                    }
                    let rounded = v.round_ties_even().clamp(-128.0, 127.0);
                    rounded as i8 as u8
                };
                assert_eq!(got[i], want, "k {k} group {gs} byte {i}");
            }
        }
        assert!(
            saturated > 0,
            "the scales should drive some values to saturation"
        );
    }

    const IQ4NL: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];

    /// 6-bit scale and min `j` of the 12 packed bytes of a Q4_K / Q5_K block (ggml).
    fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
        if j < 4 {
            ((q[j] & 63) as f32, (q[j + 4] & 63) as f32)
        } else {
            (
                ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as f32,
                ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f32,
            )
        }
    }

    /// Decodes one ggml block the way ggml's `dequantize_row_*` functions do.
    fn gguf_ref(t: u32, x: &[u8]) -> Vec<f32> {
        let mut y = Vec::new();
        match t {
            8 => y.extend((0..32).map(|j| x[2 + j] as i8 as f32 * f16_at(x, 0))),
            2 | 3 | 20 => {
                let off = if t == 3 { 4 } else { 2 };
                let q = |j: usize, hi: bool| {
                    let b = x[off + j];
                    if hi {
                        b >> 4
                    } else {
                        b & 15
                    }
                };
                for hi in [false, true] {
                    for j in 0..16 {
                        let n = q(j, hi);
                        y.push(match t {
                            2 => (n as i32 - 8) as f32 * f16_at(x, 0),
                            3 => n as f32 * f16_at(x, 0) + f16_at(x, 2),
                            _ => f16_at(x, 0) * IQ4NL[n as usize] as f32,
                        });
                    }
                }
            }
            6 | 7 => {
                let (qh_off, qs_off) = if t == 6 { (2, 6) } else { (4, 8) };
                let qh = u32::from_le_bytes(x[qh_off..qh_off + 4].try_into().unwrap());
                let mut v = [0f32; 32];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let x0 = (x[qs_off + j] & 15) as u32 | xh0;
                    let x1 = (x[qs_off + j] >> 4) as u32 | xh1;
                    if t == 6 {
                        v[j] = (x0 as i32 - 16) as f32 * f16_at(x, 0);
                        v[j + 16] = (x1 as i32 - 16) as f32 * f16_at(x, 0);
                    } else {
                        v[j] = x0 as f32 * f16_at(x, 0) + f16_at(x, 2);
                        v[j + 16] = x1 as f32 * f16_at(x, 0) + f16_at(x, 2);
                    }
                }
                y.extend(v);
            }
            10 => {
                let (d, dmin) = (f16_at(x, 80), f16_at(x, 82));
                let mut is = 0;
                for n in 0..2 {
                    let q = &x[16 + n * 32..];
                    for shift in [0, 2, 4, 6] {
                        for half in 0..2 {
                            let sc = x[is];
                            is += 1;
                            let (dl, ml) = (d * (sc & 0xF) as f32, dmin * (sc >> 4) as f32);
                            for l in 0..16 {
                                y.push(dl * ((q[l + 16 * half] >> shift) & 3) as f32 - ml);
                            }
                        }
                    }
                }
            }
            11 => {
                let d = f16_at(x, 108);
                let mut aux = [0u32; 4];
                for (i, a) in aux.iter_mut().take(3).enumerate() {
                    *a = u32::from_le_bytes(x[96 + 4 * i..100 + 4 * i].try_into().unwrap());
                }
                let (k1, k2, tmp) = (0x0303_0303u32, 0x0f0f_0f0fu32, aux[2]);
                aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
                aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
                aux[0] = (aux[0] & k2) | ((tmp & k1) << 4);
                aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
                let scales: Vec<i8> = aux
                    .iter()
                    .flat_map(|a| a.to_le_bytes())
                    .map(|b| b as i8)
                    .collect();
                let (hm, mut m, mut is) = (&x[0..32], 1u8, 0);
                for n in 0..2 {
                    let q = &x[32 + n * 32..];
                    for shift in [0, 2, 4, 6] {
                        for half in 0..2 {
                            let dl = d * (scales[is] as i32 - 32) as f32;
                            is += 1;
                            for l in 16 * half..16 * half + 16 {
                                let lo = ((q[l] >> shift) & 3) as i32;
                                let sub = if hm[l] & m != 0 { 0 } else { 4 };
                                y.push(dl * (lo - sub) as f32);
                            }
                        }
                        m <<= 1;
                    }
                }
            }
            12 | 13 => {
                let (d, dmin) = (f16_at(x, 0), f16_at(x, 2));
                let sc = &x[4..16];
                let qh = &x[16..48];
                let ql = &x[if t == 12 { 16 } else { 48 }..];
                let (mut u1, mut u2) = (1u8, 2u8);
                for j in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * j, sc);
                    let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                    let q = &ql[32 * j..];
                    let h = |l: usize, u: u8| if t == 13 && qh[l] & u != 0 { 16.0 } else { 0.0 };
                    for l in 0..32 {
                        y.push(d * s1 * ((q[l] & 15) as f32 + h(l, u1)) - dmin * m1);
                    }
                    for l in 0..32 {
                        y.push(d * s2 * ((q[l] >> 4) as f32 + h(l, u2)) - dmin * m2);
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            14 => {
                let d = f16_at(x, 208);
                for n in 0..2 {
                    let (ql, qh) = (&x[64 * n..], &x[128 + 32 * n..]);
                    let sc = |i: usize| x[192 + 8 * n + i] as i8 as f32;
                    let mut v = [0f32; 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 15) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        v[l] = d * sc(is) * q1 as f32;
                        v[l + 32] = d * sc(is + 2) * q2 as f32;
                        v[l + 64] = d * sc(is + 4) * q3 as f32;
                        v[l + 96] = d * sc(is + 6) * q4 as f32;
                    }
                    y.extend(v);
                }
            }
            23 => {
                let d = f16_at(x, 0);
                let sh = u16::from_le_bytes([x[2], x[3]]);
                for ib in 0..8 {
                    let ls = ((x[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                        | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let qs = &x[8 + 16 * ib..];
                    y.extend((0..16).map(|j| dl * IQ4NL[(qs[j] & 15) as usize] as f32));
                    y.extend((0..16).map(|j| dl * IQ4NL[(qs[j] >> 4) as usize] as f32));
                }
            }
            _ => unreachable!(),
        }
        y
    }

    /// The ggml types the CUDA GGUF kernels decode: (type, elements, bytes, offsets of the FP16
    /// scale fields).
    const GGUF_TYPES: [(u32, usize, usize, &[usize]); 12] = [
        (2, 32, 18, &[0]),
        (3, 32, 20, &[0, 2]),
        (6, 32, 22, &[0]),
        (7, 32, 24, &[0, 2]),
        (8, 32, 34, &[0]),
        (10, 256, 84, &[80, 82]),
        (11, 256, 110, &[108]),
        (12, 256, 144, &[0, 2]),
        (13, 256, 176, &[0, 2]),
        (14, 256, 210, &[208]),
        (20, 32, 18, &[0]),
        (23, 256, 136, &[0]),
    ];

    /// `blocks` random blocks of ggml type `t` with finite FP16 scales in [-0.5, 0.5).
    fn gguf_blocks(t: u32, blocks: usize, seed: u64) -> Vec<u8> {
        let &(_, _, bb, f16s) = GGUF_TYPES.iter().find(|g| g.0 == t).unwrap();
        let mut raw = bytes(blocks * bb, 100 + seed);
        let scales = values(blocks * f16s.len(), 200 + seed, 0.5);
        for b in 0..blocks {
            for (j, &off) in f16s.iter().enumerate() {
                let h = half::f16::from_f32(scales[b * f16s.len() + j]).to_bits();
                raw[b * bb + off..b * bb + off + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        raw
    }

    /// Every ggml type the CUDA tile dequantizer decodes matches ggml's reference decoder on
    /// random blocks (byte-packed, not 4-byte aligned), for a row tile at an offset and both
    /// output types; unsupported types, K that is not a whole number of blocks and an
    /// unsupported output type return false exactly where CUDA does.
    #[test]
    fn gguf_tiles_match_ggml_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (n, r0, rc, pad) = (5usize, 1usize, 3usize, 32usize);
        for (seed, &(t, be, bb, _)) in GGUF_TYPES.iter().enumerate() {
            let k = if be == 32 { 3 * be } else { 2 * be };
            let raw = gguf_blocks(t, n * k / be, seed as u64);
            let want: Vec<f32> = raw
                .chunks_exact(bb)
                .flat_map(|blk| gguf_ref(t, blk))
                .skip(r0 * k)
                .take(rc * k)
                .collect();
            let p = dev.upload_bytes(&raw);
            for dt in [DT_BF16, DT_F16] {
                let out = sentinel(&dev, rc * k * 2 + pad);
                let ok = unsafe {
                    dk_gguf_dequant_tile(
                        p as *const u8,
                        t,
                        out as *mut c_void,
                        if dt == DT_BF16 { 2 } else { 1 },
                        r0 as i64,
                        rc as i64,
                        k as i64,
                        st,
                    )
                };
                assert!(ok, "type {t}");
                let got = tile_out(&dev, out, rc * k, dt, pad);
                let tol = want.iter().fold(0f32, |m, v| m.max(v.abs())) * 1e-6;
                for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    let lim = w.abs() * ulp(dt) + tol + 1e-6;
                    assert!(
                        (g - w).abs() <= lim,
                        "type {t} element {i}: got {g}, want {w}"
                    );
                }
            }
        }
        let out = sentinel(&dev, 64);
        let call = |t: u32, dtype: i32, rows: i64, k: i64| unsafe {
            dk_gguf_dequant_tile(
                out as *const u8,
                t,
                out as *mut c_void,
                dtype,
                0,
                rows,
                k,
                st,
            )
        };
        for t in [0, 1, 9, 15, 16, 21, 22, 30] {
            assert!(!call(t, 2, 1, 256), "type {t} is not decoded");
        }
        assert!(!call(2, 2, 1, 48), "K must be whole blocks");
        assert!(!call(12, 1, 1, 32), "K must be whole blocks");
        assert!(!call(2, 0, 1, 32), "FP32 output is not supported");
        assert!(
            call(2, 0, 0, 32),
            "an empty tile succeeds before the type check"
        );
        assert!(call(12, 2, 1, 0), "an empty tile succeeds");
        assert!(dev.download_bytes(out, 64).iter().all(|&b| b == SENTINEL));
    }

    /// `x` times the 4^n-point ConvRot matrix (the Kronecker power of H4, where
    /// H4[q][j] = -1 if q + j == 3 and 1 otherwise), normalized by sqrt(group), in FP64.
    fn rotate(x: &[f64]) -> Vec<f64> {
        let g = x.len();
        let digits = g.trailing_zeros() / 2;
        (0..g)
            .map(|i| {
                let sum: f64 = (0..g)
                    .map(|j| {
                        let neg = (0..digits)
                            .filter(|d| ((i >> (2 * d)) & 3) + ((j >> (2 * d)) & 3) == 3)
                            .count();
                        if neg % 2 == 1 {
                            -x[j]
                        } else {
                            x[j]
                        }
                    })
                    .sum();
                sum / (g as f64).sqrt()
            })
            .collect()
    }

    /// Dequantizes rows of `q` with per-row or scalar scales and rotates each `group` columns
    /// (padding a partial group with zeros); `group == 0` only dequantizes.
    fn convrot_ref(
        q: &[i8],
        s: &[f32],
        scalar: bool,
        rows: &[usize],
        k: usize,
        group: usize,
    ) -> Vec<f64> {
        let mut out = Vec::new();
        for &r in rows {
            let ws = s[if scalar { 0 } else { r }];
            let v: Vec<f64> = (0..k).map(|c| (q[r * k + c] as f32 * ws) as f64).collect();
            if group == 0 {
                out.extend(v);
                continue;
            }
            for g in (0..k).step_by(group) {
                let mut blk = vec![0.0; group];
                for (j, b) in blk.iter_mut().enumerate() {
                    *b = v.get(g + j).copied().unwrap_or(0.0);
                }
                out.extend(rotate(&blk).into_iter().take(k - g));
            }
        }
        out
    }

    fn close(got: &[f32], want: &[f64], rel: f64, what: &str) {
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g as f64 - w).abs() <= w.abs() * rel + 1e-5,
                "{what} element {i}: got {g}, want {w}"
            );
        }
    }

    /// Embedding gathers from BF16, INT8 (with and without the ConvRot un-rotation) and FP8
    /// tables with clamped INT32 or unclamped INT64 token ids, and the INT8 ConvRot
    /// dequantizer for 256- and 64-column groups, partial groups and unrotated sizes.
    #[test]
    fn gathers_and_convrot_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (vocab, dim) = (9usize, 300usize);
        let q: Vec<i8> = bytes(vocab * 512, 31).iter().map(|&b| b as i8).collect();
        let pq = dev.upload_bytes(bytemuck::cast_slice(&q));
        let scales: Vec<f32> = values(vocab, 33, 0.01).iter().map(|v| 0.02 + v).collect();
        let ps = dev.upload(&scales, DT_F32);
        let ids: Vec<i32> = vec![3, -4, 8, 40, 0];
        let clamped: Vec<usize> = vec![3, 0, 8, 8, 0];
        let pids = dev.upload_i32(&ids);
        let nt = ids.len();
        let bf = |v: f64| half::bf16::from_f32(v as f32).to_f32() as f64;

        // BF16 table: an exact copy of the selected rows.
        let table = bytes(vocab * dim * 2, 35);
        let pt = dev.upload_bytes(&table);
        let out = dev.alloc(nt * dim * 2);
        unsafe {
            dk_llm_embed_gather_bf16(
                pt as *const c_void,
                std::ptr::null(),
                0,
                0,
                256,
                pids as *const i32,
                out as *mut c_void,
                nt as i32,
                vocab as i32,
                dim as i32,
                st,
            )
        };
        let want: Vec<u8> = clamped
            .iter()
            .flat_map(|&t| table[t * dim * 2..(t + 1) * dim * 2].to_vec())
            .collect();
        assert_eq!(dev.download_bytes(out, nt * dim * 2), want);

        // INT8 table, plain and with ConvRot256 over 256-column chunks (the tail chunk is
        // zero padded before rotation).
        for (scalar, group) in [(0, 256), (1, 256), (0, 64)] {
            unsafe {
                dk_llm_embed_gather_bf16(
                    pq as *const c_void,
                    ps as *const f32,
                    scalar,
                    1,
                    group,
                    pids as *const i32,
                    out as *mut c_void,
                    nt as i32,
                    vocab as i32,
                    dim as i32,
                    st,
                )
            };
            let rot = if group == 256 { 256 } else { 0 };
            let want: Vec<f64> = convrot_ref(&q, &scales, scalar != 0, &clamped, dim, rot)
                .into_iter()
                .map(bf)
                .collect();
            close(
                &dev.download(out, nt * dim, DT_BF16),
                &want,
                1.0 / 128.0,
                "int8 gather",
            );
        }

        // FP8 table.
        let w8 = finite_e4m3(vocab * dim, 37);
        let pw8 = dev.upload_bytes(&w8);
        for scalar in [0, 1] {
            unsafe {
                dk_llm_embed_gather_fp8_bf16(
                    pw8 as *const u8,
                    ps as *const f32,
                    scalar,
                    pids as *const i32,
                    out as *mut c_void,
                    nt as i32,
                    vocab as i32,
                    dim as i32,
                    st,
                )
            };
            let want: Vec<f32> = clamped
                .iter()
                .flat_map(|&t| {
                    let ws = scales[if scalar != 0 { 0 } else { t }];
                    w8[t * dim..(t + 1) * dim]
                        .iter()
                        .map(move |&b| e4m3(b) * ws)
                })
                .collect();
            assert_close(&dev.download(out, nt * dim, DT_BF16), &want, DT_BF16, 0.0);
        }

        // INT8 gather with INT64 ids (not clamped).
        let ids64: Vec<i64> = vec![7, 0, 2, 7];
        let p64 = dev.upload_bytes(bytemuck::cast_slice(&ids64));
        let rows64: Vec<usize> = ids64.iter().map(|&t| t as usize).collect();
        for scalar in [0, 1] {
            unsafe {
                dk_int8_embedding_gather_bf16(
                    pq as *const i8,
                    ps as *const f32,
                    scalar,
                    p64 as *const i64,
                    out as *mut c_void,
                    ids64.len() as i64,
                    dim as i64,
                    st,
                )
            };
            let want: Vec<f64> = convrot_ref(&q, &scales, scalar != 0, &rows64, dim, 0)
                .into_iter()
                .map(bf)
                .collect();
            close(
                &dev.download(out, ids64.len() * dim, DT_BF16),
                &want,
                1.0 / 128.0,
                "int64 gather",
            );
        }

        // ConvRot dequantizer. Group 256 with K % 256 == 0 rounds through FP16.
        let n = 6usize;
        let all: Vec<usize> = (0..n).collect();
        for (k, group, scalar) in [
            (512usize, 256usize, 0),
            (300, 256, 1),
            (200, 64, 0),
            (200, 32, 0),
        ] {
            let pout = dev.alloc(n * k * 4);
            unsafe {
                dk_dequant_convrot_i8_to_f32(
                    pq as *const i8,
                    ps as *const f32,
                    scalar,
                    pout as *mut f32,
                    n as i64,
                    k as i64,
                    group as i32,
                    st,
                )
            };
            let got = dev.download(pout, n * k, DT_F32);
            let rot = if group == 256 || group == 64 {
                group
            } else {
                0
            };
            let want = convrot_ref(&q, &scales, scalar != 0, &all, k, rot);
            let half_path = group == 256 && k % 256 == 0;
            let what = format!("convrot k {k} group {group}");
            close(
                &got,
                &want,
                if half_path { 1.0 / 1024.0 } else { 1e-5 },
                &what,
            );
            let in_f16 = got
                .iter()
                .filter(|&&g| half::f16::from_f32(g).to_f32() == g)
                .count();
            if half_path {
                assert_eq!(
                    in_f16,
                    got.len(),
                    "{what}: results are rounded through FP16"
                );
            } else {
                assert!(in_f16 < got.len() / 2, "{what}: results stay in FP32");
            }
        }
    }

    /// Pre-quant and smooth scaling in both element types with either, both or neither scale,
    /// and the M = 1 SVD residual for a rank above the CUDA shared-memory stage.
    #[test]
    fn prequant_smooth_and_svd_residual_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (rows, k) = (5usize, 77usize);
        let x = values(rows * k, 41, 3.0);
        let pre = values(k, 43, 2.0);
        let mut smooth: Vec<f32> = values(k, 45, 1.0).iter().map(|v| v + 1.5).collect();
        smooth[3] = 0.0;
        smooth[40] = -1e-13;
        smooth[50] = -0.75;
        for (dt, code) in [(DT_BF16, 2), (DT_F16, 1)] {
            let (xr, pr, sr) = (round(&x, dt), round(&pre, dt), round(&smooth, dt));
            let (px, pp, psm) = (
                dev.upload(&x, dt),
                dev.upload(&pre, dt),
                dev.upload(&smooth, dt),
            );
            for (use_pre, use_smooth) in
                [(true, true), (true, false), (false, true), (false, false)]
            {
                let out = dev.alloc(rows * k * 2);
                unsafe {
                    dk_apply_prequant_or_smooth(
                        px as *const c_void,
                        if use_pre {
                            pp as *const c_void
                        } else {
                            std::ptr::null()
                        },
                        if use_smooth {
                            psm as *const c_void
                        } else {
                            std::ptr::null()
                        },
                        out as *mut c_void,
                        code,
                        rows as i64,
                        k as i64,
                        st,
                    )
                };
                let want: Vec<f32> = (0..rows * k)
                    .map(|i| {
                        let c = i % k;
                        let mut v = xr[i];
                        if use_pre {
                            v *= pr[c];
                        }
                        if use_smooth {
                            v = if sr[c].abs() > 1e-12 { v / sr[c] } else { 0.0 };
                        }
                        v
                    })
                    .collect();
                assert_close(&dev.download(out, rows * k, dt), &want, dt, 0.0);
            }
        }

        for (n, k, r) in [(300usize, 517usize, 37usize), (40, 64, 150)] {
            let xa = round(&values(k, 51, 1.0), DT_BF16);
            let down = round(&values(r * k, 53, 0.2), DT_BF16);
            let up = round(&values(n * r, 55, 0.2), DT_BF16);
            let y = round(&values(n, 57, 2.0), DT_BF16);
            let (px, pd, pu, py) = (
                dev.upload(&xa, DT_BF16),
                dev.upload(&down, DT_BF16),
                dev.upload(&up, DT_BF16),
                dev.upload(&y, DT_BF16),
            );
            let mid = dev.alloc(r * 4);
            unsafe {
                dk_svd_residual_m1_bf16(
                    px as *const c_void,
                    pd as *const c_void,
                    pu as *const c_void,
                    mid as *mut f32,
                    py as *mut c_void,
                    n as i32,
                    k as i32,
                    r as i32,
                    st,
                )
            };
            let mid_ref: Vec<f64> = (0..r)
                .map(|ri| (0..k).map(|c| xa[c] as f64 * down[ri * k + c] as f64).sum())
                .collect();
            let want: Vec<f32> = (0..n)
                .map(|ni| {
                    let acc: f64 = (0..r).map(|ri| mid_ref[ri] * up[ni * r + ri] as f64).sum();
                    (y[ni] as f64 + acc) as f32
                })
                .collect();
            let got_mid = dev.download(mid, r, DT_F32);
            let mid_f32: Vec<f32> = mid_ref.iter().map(|&v| v as f32).collect();
            assert_close(&got_mid, &mid_f32, DT_F32, 1e-5);
            assert_close(&dev.download(py, n, DT_BF16), &want, DT_BF16, 1e-4);
        }
    }

    /// Nearest E4M3 code to `v` (|v| <= 448), ties to the even code.
    fn e4m3_encode(v: f32) -> u8 {
        let mut best = 0u8;
        for c in 1..=0x7eu8 {
            let (d, db) = ((e4m3(c) - v.abs()).abs(), (e4m3(best) - v.abs()).abs());
            if d < db || (d == db && c % 2 == 0) {
                best = c;
            }
        }
        if v.is_sign_negative() {
            best | 0x80
        } else {
            best
        }
    }

    /// MXFP8 activation quantization: per 32-column block an E8M0 scale 2^e with e the
    /// smallest exponent making amax / 2^(e - 127) <= 448, E4M3 values rounded to nearest
    /// even, scales stored in 128-row x 4-block tiles (byte (rt * tiles + ct) * 512 +
    /// (row % 32) * 16 + (row % 128 / 32) * 4 + block % 4) with zero padding blocks, for all
    /// three input types, the GELU (tanh) input mode, a partial row tile and a partial block
    /// tile.
    #[test]
    fn mxfp8_quantize_act_swizzled_matches_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (m, k) = (130usize, 160usize);
        let (kb, tiles) = (k / 32, (k / 32).div_ceil(4));
        let mut x = values(m * k, 61, 4.0);
        for (i, v) in x.iter_mut().enumerate() {
            // Spread magnitudes so blocks span many scales and reach E4M3 subnormals.
            *v *= 2f32.powi((i / 32 % 13) as i32 - 6);
        }
        x[5 * k + 64..5 * k + 96].fill(0.0);
        // A large value pushes its neighbours into the E4M3 subnormal range and below.
        x[7 * k + 3] = 900.0;
        x[7 * k + 4] = 0.01;
        x[7 * k + 5] = 0.0021;
        x[7 * k + 6] = -0.03;
        let scale_bytes = m.div_ceil(128) * tiles * 512;
        for (dt, code) in [(DT_F32, 0), (DT_F16, 1), (DT_BF16, 2)] {
            for act_mode in [0, 1] {
                let xr = round(&x, dt);
                let px = dev.upload(&x, dt);
                let pq = sentinel(&dev, m * k);
                let ps = sentinel(&dev, scale_bytes);
                unsafe {
                    dk_mxfp8_quantize_act_swizzled(
                        px as *const c_void,
                        code,
                        act_mode,
                        pq as *mut u8,
                        ps as *mut u8,
                        m as i64,
                        k as i64,
                        st,
                    )
                };
                let gq = dev.download_bytes(pq, m * k);
                let gs = dev.download_bytes(ps, scale_bytes);
                let mut want_s = vec![SENTINEL; scale_bytes];
                for row in 0..m {
                    for b in 0..tiles * 4 {
                        let at = ((row / 128) * tiles + b / 4) * 512
                            + (row % 32) * 16
                            + (row % 128 / 32) * 4
                            + b % 4;
                        if b >= kb {
                            want_s[at] = 0;
                            continue;
                        }
                        let vals: Vec<f32> = (0..32)
                            .map(|j| {
                                let v = xr[row * k + b * 32 + j];
                                if act_mode == 1 {
                                    let v = v as f64;
                                    let u = (2.0 / std::f64::consts::PI).sqrt()
                                        * (v + 0.044715 * v * v * v);
                                    (0.5 * v * (1.0 + u.tanh())) as f32
                                } else {
                                    v
                                }
                            })
                            .collect();
                        let amax = vals.iter().fold(0f32, |a, v| a.max(v.abs()));
                        let e = if amax > 0.0 {
                            let need = amax * (1.0 / 448.0);
                            (1..=254)
                                .find(|&e| 2f32.powi(e - 127) >= need)
                                .unwrap_or(254)
                        } else {
                            0
                        };
                        want_s[at] = e as u8;
                        for (j, &v) in vals.iter().enumerate() {
                            let g = gq[row * k + b * 32 + j];
                            let want = if amax > 0.0 {
                                let q = (v * 2f32.powi(127 - e)).clamp(-448.0, 448.0);
                                e4m3_encode(q)
                            } else {
                                0
                            };
                            if act_mode == 0 {
                                assert_eq!(g, want, "dtype {code} row {row} column {}", b * 32 + j);
                            } else {
                                // GELU in FP32 may land on the other side of a rounding tie.
                                let (gv, wv) = (e4m3(g), e4m3(want));
                                assert!(
                                    (gv - wv).abs() <= wv.abs() / 8.0 + 1.0 / 512.0,
                                    "dtype {code} gelu row {row} column {}: {gv} vs {wv}",
                                    b * 32 + j
                                );
                            }
                        }
                    }
                }
                assert_eq!(gs, want_s, "dtype {code} act {act_mode} scales");
            }
        }
    }

    /// Activated GEMV input with the BF16 rounding points of the CUDA kernel: 1 SwiGLU over
    /// `x = [gate, up]`, 2 RMSNorm with optional weight, 3 GELU (tanh), otherwise `x` itself.
    fn gemv_act_ref(x: &[f32], rms_w: Option<&[f32]>, k: usize, act: i32, eps: f32) -> Vec<f32> {
        let bf = |v: f64| half::bf16::from_f32(v as f32).to_f32() as f64;
        let ms = x[..k].iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / k as f64;
        let rstd = 1.0 / (ms + eps as f64).sqrt();
        (0..k)
            .map(|c| {
                let v = x[c] as f64;
                (match act {
                    1 => bf(bf(v / (1.0 + (-v).exp())) * x[k + c] as f64),
                    2 => bf(bf(v * rstd) * rms_w.map_or(1.0, |w| w[c] as f64)),
                    3 => {
                        let u = (2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v);
                        bf(0.5 * v * (1.0 + u.tanh()))
                    }
                    _ => v,
                }) as f32
            })
            .collect()
    }

    /// The fused M = 1 GGUF GEMV matches ggml's block decoder and an FP64 dot product of the
    /// activated input for 32- and 256-element types, every activation mode (and an unknown
    /// mode, which means none), with and without RMS weight, bias and residual, K that leaves
    /// invocations with unequal or no work, and K at the 96 KiB limit; it returns false without
    /// writing where CUDA does.
    #[test]
    fn gguf_gemv_matches_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let eps = 1e-5f32;
        let run = |t: u32, n: usize, k: usize, seed: u64, acts: &[i32]| {
            let &(_, be, bb, _) = GGUF_TYPES.iter().find(|g| g.0 == t).unwrap();
            let raw = gguf_blocks(t, n * k / be, seed);
            let w: Vec<f32> = raw.chunks_exact(bb).flat_map(|b| gguf_ref(t, b)).collect();
            let x = round(&values(2 * k, seed + 1, 1.0), DT_BF16);
            let rms_w: Vec<f32> = values(k, seed + 2, 0.5).iter().map(|v| v + 1.0).collect();
            let rms_w = round(&rms_w, DT_BF16);
            let bias = round(&values(n, seed + 3, 64.0), DT_BF16);
            let res = round(&values(n, seed + 4, 64.0), DT_BF16);
            let pw = dev.upload_bytes(&raw);
            let (px, prms) = (dev.upload(&x, DT_BF16), dev.upload(&rms_w, DT_BF16));
            let (pb, pr) = (dev.upload(&bias, DT_BF16), dev.upload(&res, DT_BF16));
            for &act in acts {
                for (use_rms, use_bias, use_res) in [
                    (true, false, false),
                    (false, true, true),
                    (true, true, false),
                    (false, false, true),
                ] {
                    let out = sentinel(&dev, n * 2 + 16);
                    let opt = |on: bool, p: u64| {
                        if on {
                            p as *const c_void
                        } else {
                            std::ptr::null()
                        }
                    };
                    let ok = unsafe {
                        dk_gguf_gemv_fused_bf16(
                            px as *const c_void,
                            opt(use_rms, prms),
                            eps,
                            pw as *const u8,
                            t,
                            opt(use_bias, pb),
                            opt(use_res, pr),
                            out as *mut c_void,
                            n as i32,
                            k as i32,
                            act,
                            st,
                        )
                    };
                    assert!(ok, "type {t} k {k}");
                    let xa = gemv_act_ref(&x, use_rms.then_some(&rms_w[..]), k, act, eps);
                    let got = tile_out(&dev, out, n, DT_BF16, 16);
                    for row in 0..n {
                        let terms = (0..k).map(|c| w[row * k + c] as f64 * xa[c] as f64);
                        let (dot, mag) = terms.fold((0.0, 0.0), |(d, m), v| (d + v, m + v.abs()));
                        let mut want = dot;
                        if use_bias {
                            want += bias[row] as f64;
                        }
                        if use_res {
                            want += res[row] as f64;
                        }
                        let tol = want.abs() / 128.0 + mag / 65536.0 + 1e-5;
                        assert!(
                            (got[row] as f64 - want).abs() <= tol,
                            "type {t} k {k} act {act} rms {use_rms} bias {use_bias} res {use_res} \
                             row {row}: got {}, want {want}",
                            got[row]
                        );
                    }
                }
            }
        };
        for (seed, &(t, k)) in [
            (2u32, 96usize),
            (8, 800),
            (7, 288),
            (20, 800),
            (12, 768),
            (11, 256),
            (14, 512),
            (23, 768),
        ]
        .iter()
        .enumerate()
        {
            run(t, 37, k, 300 + 10 * seed as u64, &[0, 1, 2, 3, 9]);
        }
        // K = 49152: the BF16 row is exactly 96 KiB, the largest K the CUDA kernel accepts.
        run(2, 3, 49152, 400, &[0, 2]);

        let out = sentinel(&dev, 64);
        let call = |t: u32, n: i32, k: i32| unsafe {
            let p = out as *const u8;
            dk_gguf_gemv_fused_bf16(
                p as _,
                std::ptr::null(),
                eps,
                p,
                t,
                std::ptr::null(),
                std::ptr::null(),
                out as *mut c_void,
                n,
                k,
                0,
                st,
            )
        };
        for t in [0, 1, 9, 15, 16, 21, 30, 99] {
            assert!(!call(t, 4, 256), "type {t} is not decoded");
        }
        assert!(!call(2, 4, 48), "K must be whole blocks");
        assert!(!call(12, 4, 32), "K must be whole blocks");
        assert!(!call(2, 4, 49184), "a BF16 row above 96 KiB is not staged");
        assert!(
            !call(2, 0, 48),
            "the block check comes before the empty check"
        );
        assert!(call(2, 0, 32), "no rows");
        assert!(call(12, 4, 0), "no columns");
        assert!(
            call(2, 4, -32),
            "negative K that is a whole number of blocks"
        );
        assert!(dev.download_bytes(out, 64).iter().all(|&b| b == SENTINEL));
    }
}
