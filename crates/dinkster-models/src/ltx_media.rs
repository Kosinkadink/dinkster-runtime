//! Complete Native Rust Media Pipeline for `LTX-2 / 2.3 / 2.4 / 2.5`:
//! 1. `LtxVideoVaeEngine`:
//!    - `LTX-2.4 / 2.5` **`NADiffusionDecoder`** (`ltx-2.5-video-vae-bf16.safetensors`: 3D Neighborhood Attention
//!      `NA3D` with exact NATTEN boundary-shifted `(3,7,7)` / `(3,5,5)` / `(11,11,11)` windows, `(16,24,24)` axial
//!      interleaved 3D RoPE, `LinearPixelShuffleUpsample` with `p1==2` frame-0 trim, trailing `pad_lat=2 -> crop=16`,
//!      and Stage 4 single-step `t=1000.0` `x0` `DiffusionNABlock` seeded via `TorchCpuGenerator::manual_seed(0)`).
//!    - `LTX-2.3` **`CausalVideoAutoencoder`** Conv3d Decoder (`LTX23_video_vae_bf16.safetensors`: non-causal
//!      `front=1, back=1` symmetric frame repeat + `PixelNorm` + `DepthToSpaceUpsample`).
//!    - Shared 3D Causal Video Encoder (`encoder.down_blocks.0..8`, `SpaceToDepthDownsample`, `r`-before-`q`
//!      `patchify(4, 1)`, and `per_channel_statistics.{mean-of-means, std-of-means}`) + 3D `tiled_nd` tiling.
//! 2. `LtxAudioVaeEngine`:
//!    - Bundled `audio_vae.*` (2D Causal Mel Autoencoder + `AudioPatchifier` `[B, 8, T_lat, 16] <-> [B, T_lat, 128]`)
//!      + `vocoder.*` (`VocoderWithBWE`: 16 kHz BigVGAN-v2 + causal DFT-basis `mel_stft` + `16 -> 48 kHz` BWE
//!      generator + `ratio=3` `43`-tap FIR resampler -> `48 kHz` stereo waveform, plus `16 kHz` Mel encoder).
//! 3. `LtxLatentUpscalerEngine`:
//!    - Spatial `2x` (`H*2, W*2`, including `rational_resampler`) and Temporal `2x` (`2*F - 1`) 3D ResNet latent
//!      super-resolution (`ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`, `ltx-2.3-temporal-upscaler-x2`).

use crate::autoencoder_kl::{
    exec_conv2d_nhwc_bf16, pack_conv2d_nhwc_bf16, pack_groupnorm_f32, Conv2dNhwcSpec,
    GroupNormSpec, IM2COL_TILE_CAP_BYTES,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_f32, dk_bias_add_residual_bf16, dk_clamp_scale_f32, dk_conv1d_f32,
    dk_conv_transpose1d_f32, dk_groupnorm_silu_nhwc_bf16, dk_nchw_to_nhwc_bf16,
    dk_nhwc_bf16_to_nchw, dk_rms_norm_bf16, dk_snake_f32, dk_swiglu_bf16,
    dk_upsample2x_nearest_nhwc_bf16,
};
use dinkster_nn::orchestrator::{
    park_vmm_with_mirror, resume_vmm_from_mirror, ExactFootprint, ParkableStage,
};
use dinkster_nn::{BlobBuilder, BlobSink};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::TorchCpuGenerator;
use half::bf16;
use rayon::prelude::*;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

// ============================================================================
// Shared LTX Helpers (`LinearBf16`, `Conv3dBf16`, `PixelNorm`, `Patchify(4,1)`)
// ============================================================================

fn upload_blob_vmm(
    backend: &Arc<CudaBackend>,
    st: &SafetensorsFile,
    builder: BlobBuilder,
) -> Result<VmmAllocation> {
    let blob_vec = builder.finish_vec();
    let weights_vmm = VmmAllocation::alloc(backend, blob_vec.len().max(256))?;
    if !blob_vec.is_empty() {
        let chunk_cap = blob_vec.len().min(32 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = backend.compute_stream();
        let _ = stream;
        let mut off = 0usize;
        while off < blob_vec.len() {
            let take = (blob_vec.len() - off).min(chunk_cap);
            dinkster_nn::par_copy_bytes(
                &mut pinned.as_mut_slice()[..take],
                &blob_vec[off..off + take],
            );
            weights_vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            backend.sync_compute()?;
            off += take;
        }
    }
    if backend.memory_telemetry().is_integrated {
        let _ = st.evict_os_page_cache();
    }
    Ok(weights_vmm)
}

#[derive(Debug, Clone)]
struct LinearBf16Spec {
    in_dim: usize,
    out_dim: usize,
    w_bf16_off: usize, // [out_dim, in_dim] row-major
    b_f32_off: Option<usize>,
}

fn pack_linear_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<LinearBf16Spec> {
    let w_key = format!("{prefix}.weight");
    let meta = st.meta(&w_key)?;
    let (out_dim, in_dim) = match meta.shape.as_slice() {
        &[o, i] => (o, i),
        &[o, i, 1, 1] | &[o, i, 1, 1, 1] => (o, i),
        other => bail!("Unexpected Linear weight shape at {w_key}: {:?}", other),
    };
    let len = st.bf16_byte_len(&w_key)?;
    let (w_bf16_off, dst) = builder.alloc_aligned_slice(len);
    st.write_bf16_into(&w_key, dst)?;

    let b_key = format!("{prefix}.bias");
    let b_f32_off = if st.contains(&b_key) {
        Some(builder.push_pod(&st.read_f32_vec(&b_key)?))
    } else {
        None
    };
    Ok(LinearBf16Spec {
        in_dim,
        out_dim,
        w_bf16_off,
        b_f32_off,
    })
}

fn pack_swiglu_cat_bf16(
    st: &SafetensorsFile,
    gate_pfx: &str,
    up_pfx: &str,
    builder: &mut impl BlobSink,
) -> Result<(LinearBf16Spec, usize)> {
    let g_key = format!("{gate_pfx}.weight");
    let u_key = format!("{up_pfx}.weight");
    let gm = st.meta(&g_key)?;
    let um = st.meta(&u_key)?;
    if gm.shape.len() != 2 || gm.shape != um.shape {
        bail!(
            "SwiGLU gate/up shape mismatch at {g_key} ({:?}) vs {u_key} ({:?})",
            gm.shape,
            um.shape
        );
    }
    let mlp_dim = gm.shape[0];
    let in_dim = gm.shape[1];
    let g_bytes = st.read_bf16_bytes(&g_key)?;
    let u_bytes = st.read_bf16_bytes(&u_key)?;
    // `dk_swiglu_bf16` expects `[rows, 2 * mlp_dim]` where first `mlp_dim` is `gate` (`silu(gate) * up`)!
    // Interleave rows? Wait: `dk_swiglu_bf16(x, out, rows, half_dim)` reads `gate = row[0..half_dim]`,
    // `up = row[half_dim..2*half_dim]`, which equals stacking `[W_gate; W_up]` (`[2 * mlp_dim, in_dim]`)!
    let (w_bf16_off, dst) = builder.alloc_aligned_slice(g_bytes.len() + u_bytes.len());
    dst[..g_bytes.len()].copy_from_slice(&g_bytes);
    dst[g_bytes.len()..].copy_from_slice(&u_bytes);
    Ok((
        LinearBf16Spec {
            in_dim,
            out_dim: 2 * mlp_dim,
            w_bf16_off,
            b_f32_off: None,
        },
        mlp_dim,
    ))
}

unsafe fn exec_linear_bf16(
    backend: &CudaBackend,
    spec: &LinearBf16Spec,
    w_base: *const u8,
    x_bf16: *const c_void,
    out_bf16: *mut c_void,
    resid_bf16: *const c_void,
    resid_scale: f32,
    rows: usize,
) -> Result<()> {
    let inplace = !resid_bf16.is_null() && resid_bf16 == (out_bf16 as *const c_void);
    let beta = if inplace { resid_scale } else { 0.0 };
    backend.gemm_float_raw(
        x_bf16,
        w_base.add(spec.w_bf16_off) as *const c_void,
        std::ptr::null(),
        out_bf16,
        rows,
        spec.out_dim,
        spec.in_dim,
        DType::BF16,
        1.0,
        beta,
    )?;
    let post_resid = if inplace {
        std::ptr::null()
    } else {
        resid_bf16
    };
    if spec.b_f32_off.is_some() || !post_resid.is_null() {
        let b_ptr = spec
            .b_f32_off
            .map(|o| w_base.add(o) as *const f32)
            .unwrap_or(std::ptr::null());
        dk_bias_add_residual_bf16(
            out_bf16,
            b_ptr,
            post_resid,
            rows as i64,
            spec.out_dim as i32,
            resid_scale,
            backend.compute_stream(),
        );
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct Conv3dNdhwcSpec {
    c_in: usize,
    c_out: usize,
    kt: usize,
    kh: usize,
    kw: usize,
    w_bf16_off: usize, // [c_out, kt * kh * kw * c_in]
    b_f32_off: Option<usize>,
}

fn has_conv_pfx(st: &SafetensorsFile, prefix: &str) -> bool {
    st.contains(&format!("{prefix}.weight")) || st.contains(&format!("{prefix}.conv.weight"))
}

fn resolve_conv_pfx(st: &SafetensorsFile, prefix: &str) -> String {
    if st.contains(&format!("{prefix}.weight")) {
        prefix.to_string()
    } else if st.contains(&format!("{prefix}.conv.weight")) {
        format!("{prefix}.conv")
    } else {
        prefix.to_string()
    }
}

fn pack_conv2d_audio_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<Conv2dNhwcSpec> {
    let eff = resolve_conv_pfx(st, prefix);
    pack_conv2d_nhwc_bf16(st, &eff, builder)
}

fn pack_conv3d_ndhwc_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<Conv3dNdhwcSpec> {
    let eff = resolve_conv_pfx(st, prefix);
    let w_key = format!("{eff}.weight");
    let meta = st.meta(&w_key)?;
    if meta.shape.len() != 5 {
        bail!("Expected 5D Conv3d weight at {w_key}, got {:?}", meta.shape);
    }
    let (c_out, c_in, kt, kh, kw) = (
        meta.shape[0],
        meta.shape[1],
        meta.shape[2],
        meta.shape[3],
        meta.shape[4],
    );
    let k_vol = kt * kh * kw;
    let k_col = k_vol * c_in;
    let raw = st.read_bf16_bytes(&w_key)?;
    let (w_bf16_off, dst_bytes) = builder.alloc_aligned_slice(c_out * k_col * 2);
    let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst_bytes);
    dst_u16
        .par_chunks_mut(k_col)
        .enumerate()
        .for_each(|(co, row)| {
            let src_co = &raw[co * k_col * 2..(co + 1) * k_col * 2];
            for ci in 0..c_in {
                let src_ci = &src_co[ci * k_vol * 2..(ci + 1) * k_vol * 2];
                for kv in 0..k_vol {
                    row[kv * c_in + ci] = u16::from_le_bytes([src_ci[kv * 2], src_ci[kv * 2 + 1]]);
                }
            }
        });
    let b_key = format!("{eff}.bias");
    let b_f32_off = if st.contains(&b_key) {
        Some(builder.push_pod(&st.read_f32_vec(&b_key)?))
    } else {
        None
    };
    Ok(Conv3dNdhwcSpec {
        c_in,
        c_out,
        kt,
        kh,
        kw,
        w_bf16_off,
        b_f32_off,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TemporalPad3d {
    /// Standard zero padding (`padding = (kt/2, kh/2, kw/2)`).
    ZeroSymmetric,
    /// LTX causal 3D: repeat first frame `kt - 1` times on front, zero spatial pad `(kh/2, kw/2)`.
    CausalRepeatFirst,
    /// LTX non-causal 3D (`LTX-2.3` Conv3d decoder): repeat first frame `kt/2` on front and last frame `kt/2` on back.
    SymmetricRepeatEnds,
}

#[allow(clippy::too_many_arguments)]
fn exec_conv3d_ndhwc_tiled_gpu(
    backend: &CudaBackend,
    spec: &Conv3dNdhwcSpec,
    w_base: *const u8,
    x_ndhwc: &[u16], // [B, T, H, W, C_in] BF16 bits
    b: usize,
    t: usize,
    h: usize,
    w: usize,
    t_pad_mode: TemporalPad3d,
    im2col_vmm: &VmmAllocation,
    out_vmm: &VmmAllocation,
) -> Result<Vec<u16>> {
    let m = b * t * h * w;
    let k_col = spec.kt * spec.kh * spec.kw * spec.c_in;
    let stream = backend.compute_stream();

    if spec.kt == 1 && spec.kh == 1 && spec.kw == 1 {
        im2col_vmm.copy_from_host_async(0, bytemuck::cast_slice::<_, u8>(x_ndhwc), stream)?;
        unsafe {
            let lin = LinearBf16Spec {
                in_dim: spec.c_in,
                out_dim: spec.c_out,
                w_bf16_off: spec.w_bf16_off,
                b_f32_off: spec.b_f32_off,
            };
            exec_linear_bf16(
                backend,
                &lin,
                w_base,
                im2col_vmm.as_ptr(),
                out_vmm.ptr_offset(0),
                std::ptr::null(),
                0.0,
                m,
            )?;
        }
        let mut out = vec![0u16; m * spec.c_out];
        out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut::<_, u8>(&mut out), stream)?;
        backend.sync_compute()?;
        return Ok(out);
    }

    let max_tile_rows = ((im2col_vmm.len_bytes() / (k_col * 2).max(1)).max(64) & !63)
        .min(m)
        .max(1);
    let mut col_host = vec![0u16; max_tile_rows * k_col];
    let pad_h = (spec.kh / 2) as isize;
    let pad_w = (spec.kw / 2) as isize;
    let front_t = match t_pad_mode {
        TemporalPad3d::CausalRepeatFirst => (spec.kt - 1) as isize,
        TemporalPad3d::ZeroSymmetric | TemporalPad3d::SymmetricRepeatEnds => (spec.kt / 2) as isize,
    };
    let hw = h * w;
    let thw = t * hw;

    let mut row_off = 0usize;
    while row_off < m {
        let take = (m - row_off).min(max_tile_rows);
        col_host[..take * k_col]
            .par_chunks_mut(k_col)
            .enumerate()
            .for_each(|(ri, dst_row)| {
                let g_row = row_off + ri;
                let bi = g_row / thw;
                let rem_t = g_row % thw;
                let ti = (rem_t / hw) as isize;
                let rem_hw = rem_t % hw;
                let yi = (rem_hw / w) as isize;
                let xi = (rem_hw % w) as isize;

                for dt in 0..spec.kt {
                    let raw_t = ti + (dt as isize) - front_t;
                    let src_t_opt: Option<usize> = match t_pad_mode {
                        TemporalPad3d::ZeroSymmetric => {
                            if raw_t >= 0 && (raw_t as usize) < t {
                                Some(raw_t as usize)
                            } else {
                                None
                            }
                        }
                        TemporalPad3d::CausalRepeatFirst | TemporalPad3d::SymmetricRepeatEnds => {
                            Some(raw_t.clamp(0, (t as isize) - 1) as usize)
                        }
                    };
                    for dy in 0..spec.kh {
                        let sy = yi + (dy as isize) - pad_h;
                        for dx in 0..spec.kw {
                            let sx = xi + (dx as isize) - pad_w;
                            let kv = (dt * spec.kh + dy) * spec.kw + dx;
                            let dst_slice = &mut dst_row[kv * spec.c_in..(kv + 1) * spec.c_in];
                            if let Some(st_idx) = src_t_opt {
                                if sy >= 0 && (sy as usize) < h && sx >= 0 && (sx as usize) < w {
                                    let src_base = (((bi * t + st_idx) * h + (sy as usize)) * w
                                        + (sx as usize))
                                        * spec.c_in;
                                    dst_slice
                                        .copy_from_slice(&x_ndhwc[src_base..src_base + spec.c_in]);
                                    continue;
                                }
                            }
                            dst_slice.fill(0);
                        }
                    }
                }
            });

        im2col_vmm.copy_from_host_async(
            0,
            bytemuck::cast_slice::<_, u8>(&col_host[..take * k_col]),
            stream,
        )?;
        unsafe {
            let out_tile = out_vmm.ptr_offset(row_off * spec.c_out * 2);
            backend.gemm_float_raw(
                im2col_vmm.as_ptr(),
                w_base.add(spec.w_bf16_off) as *const c_void,
                std::ptr::null(),
                out_tile,
                take,
                spec.c_out,
                k_col,
                DType::BF16,
                1.0,
                0.0,
            )?;
            if let Some(bo) = spec.b_f32_off {
                dk_bias_add_residual_bf16(
                    out_tile,
                    w_base.add(bo) as *const f32,
                    std::ptr::null(),
                    take as i64,
                    spec.c_out as i32,
                    0.0,
                    stream,
                );
            }
        }
        backend.sync_compute()?;
        row_off += take;
    }

    let mut out = vec![0u16; m * spec.c_out];
    out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut::<_, u8>(&mut out), stream)?;
    backend.sync_compute()?;
    Ok(out)
}

fn pixel_norm_silu_ndhwc_bf16(x: &[u16], c: usize, eps: f32) -> Vec<u16> {
    let mut out = vec![0u16; x.len()];
    out.par_chunks_mut(c)
        .zip(x.par_chunks(c))
        .for_each(|(dst, src)| {
            let mut sq_sum = 0.0f32;
            for &bits in src {
                let v = bf16::from_bits(bits).to_f32();
                sq_sum += v * v;
            }
            let inv_rms = 1.0f32 / ((sq_sum / (c as f32)) + eps).sqrt();
            for (d, &bits) in dst.iter_mut().zip(src.iter()) {
                let xn = bf16::from_bits(bits).to_f32() * inv_rms;
                let y = xn / (1.0f32 + (-xn).exp());
                *d = bf16::from_f32(y).to_bits();
            }
        });
    out
}

/// LTX `patchify(patch_size_hw = 4, patch_size_t = 1)` (`r`-before-`q`: `"b c f (h q) (w r) -> b f h w (c r q)"`).
fn ltx_patchify_4x4_to_ndhwc_bf16(
    x_bcthw: &[f32], // [B, 3, T, H, W] in [-1, 1]
    b: usize,
    t: usize,
    h: usize,
    w: usize,
) -> Vec<u16> {
    let hp = h / 4;
    let wp = w / 4;
    let mut out = vec![0u16; b * t * hp * wp * 48];
    for bi in 0..b {
        for fi in 0..t {
            for hy in 0..hp {
                for wx in 0..wp {
                    let dst_base = (((bi * t + fi) * hp + hy) * wp + wx) * 48;
                    for ci in 0..3 {
                        for r in 0..4 {
                            for q in 0..4 {
                                let ch48 = (ci * 4 + r) * 4 + q;
                                let v = x_bcthw[(((bi * 3 + ci) * t + fi) * h + (hy * 4 + q)) * w
                                    + (wx * 4 + r)];
                                out[dst_base + ch48] = bf16::from_f32(v).to_bits();
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// LTX `unpatchify(patch_size_hw = 4, patch_size_t = 1)` (`"b f h w (c r q) -> b c f (h q) (w r)"`).
fn ltx_unpatchify_4x4_from_ndhwc_bf16(
    x_ndhwc: &[u16], // [B, T, H_p, W_p, 48]
    b: usize,
    t: usize,
    hp: usize,
    wp: usize,
) -> Vec<f32> {
    let h = hp * 4;
    let w = wp * 4;
    let mut out = vec![0.0f32; b * 3 * t * h * w];
    for bi in 0..b {
        for fi in 0..t {
            for hy in 0..hp {
                for wx in 0..wp {
                    let src_base = (((bi * t + fi) * hp + hy) * wp + wx) * 48;
                    for ci in 0..3 {
                        for r in 0..4 {
                            for q in 0..4 {
                                let ch48 = (ci * 4 + r) * 4 + q;
                                let v = bf16::from_bits(x_ndhwc[src_base + ch48]).to_f32();
                                out[(((bi * 3 + ci) * t + fi) * h + (hy * 4 + q)) * w
                                    + (wx * 4 + r)] = v;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

// ============================================================================
// 1. `LtxVideoVaeEngine` (`LTX-2.4/2.5 NADiffusionDecoder` & `LTX-2.3 Conv3d`)
// ============================================================================

#[derive(Debug, Clone)]
struct DetNaBlockSpec {
    dim: usize,
    heads: usize,
    mlp_dim: usize,
    kernel: [usize; 3],
    norm1_bf16_off: usize,
    qkv: LinearBf16Spec,
    proj: LinearBf16Spec,
    norm2_bf16_off: usize,
    w_gate_up: LinearBf16Spec,
    w_down: LinearBf16Spec,
}

#[derive(Debug, Clone)]
struct LinearPixelShuffleUpSpec {
    c_out: usize,
    stride: [usize; 3],
    proj: LinearBf16Spec,
}

#[derive(Debug, Clone)]
struct DiffNaBlockSpec {
    context_proj: LinearBf16Spec,
    scale_shift_table: [[f32; 256]; 7],
    det: DetNaBlockSpec,
}

#[derive(Debug, Clone)]
struct NaDiffusionDecoderSpec {
    conv_in: LinearBf16Spec,
    det_stages: Vec<(Vec<DetNaBlockSpec>, LinearPixelShuffleUpSpec)>,
    conv_in_x_t: LinearBf16Spec,
    /// Precomputed `shared_adaln.proj(SiLU(t_embedder(sinusoidal(1000.0))))` (`[7, 256]`) at load time!
    shared_mod_t1000: [[f32; 256]; 7],
    diff_blocks: Vec<DiffNaBlockSpec>,
    norm_out_bf16_off: usize,
    conv_out: LinearBf16Spec,
}

#[derive(Debug, Clone)]
struct LtxResBlock3dSpec {
    c: usize,
    conv1: Conv3dNdhwcSpec,
    conv2: Conv3dNdhwcSpec,
}

#[derive(Debug, Clone)]
enum LtxConv3dDecStage {
    ResBlocks(Vec<LtxResBlock3dSpec>),
    DepthToSpace {
        in_c: usize,
        out_c: usize,
        stride: [usize; 3],
        mult: usize,
        conv: Conv3dNdhwcSpec,
    },
}

#[derive(Debug, Clone)]
struct LtxConv3dDecoderSpec {
    conv_in: Conv3dNdhwcSpec,
    stages: Vec<LtxConv3dDecStage>,
    conv_out: Conv3dNdhwcSpec,
}

#[derive(Debug, Clone)]
enum LtxConv3dEncStage {
    ResBlocks(Vec<LtxResBlock3dSpec>),
    SpaceToDepth {
        in_c: usize,
        out_c: usize,
        stride: [usize; 3],
        conv: Conv3dNdhwcSpec,
    },
}

#[derive(Debug, Clone)]
struct LtxConv3dEncoderSpec {
    conv_in: Conv3dNdhwcSpec,
    stages: Vec<LtxConv3dEncStage>,
    conv_out: Conv3dNdhwcSpec,
}

#[derive(Debug, Clone)]
enum LtxVideoDecoderVariant {
    NaDiffusion(NaDiffusionDecoderSpec),
    Conv3d(LtxConv3dDecoderSpec),
}

fn pack_rms_weight_bf16(
    st: &SafetensorsFile,
    key: &str,
    builder: &mut impl BlobSink,
) -> Result<usize> {
    let len = st.bf16_byte_len(key)?;
    let (off, dst) = builder.alloc_aligned_slice(len);
    st.write_bf16_into(key, dst)?;
    Ok(off)
}

fn pack_det_na_block(
    st: &SafetensorsFile,
    prefix: &str,
    kernel: [usize; 3],
    builder: &mut impl BlobSink,
) -> Result<DetNaBlockSpec> {
    let norm1_bf16_off = pack_rms_weight_bf16(st, &format!("{prefix}.norm1.weight"), builder)?;
    let qkv = pack_linear_bf16(st, &format!("{prefix}.attn.qkv"), builder)?;
    let dim = qkv.in_dim;
    let heads = dim / 64;
    let proj = pack_linear_bf16(st, &format!("{prefix}.attn.proj"), builder)?;
    let norm2_bf16_off = pack_rms_weight_bf16(st, &format!("{prefix}.norm2.weight"), builder)?;
    let (w_gate_up, mlp_dim) = pack_swiglu_cat_bf16(
        st,
        &format!("{prefix}.mlp.w_gate"),
        &format!("{prefix}.mlp.w_up"),
        builder,
    )?;
    let w_down = pack_linear_bf16(st, &format!("{prefix}.mlp.w_down"), builder)?;
    Ok(DetNaBlockSpec {
        dim,
        heads,
        mlp_dim,
        kernel,
        norm1_bf16_off,
        qkv,
        proj,
        norm2_bf16_off,
        w_gate_up,
        w_down,
    })
}

fn precompute_na_diff_shared_mod_t1000(st: &SafetensorsFile, pfx: &str) -> Result<[[f32; 256]; 7]> {
    // `sinusoidal(1000.0, dim=256, flip_sin_to_cos=True, downscale_freq_shift=0, max_period=10000)`
    let mut t_sin = [0.0f32; 256];
    let ln_max = (10000.0f64).ln();
    for i in 0..128 {
        let freq = (-ln_max * (i as f64) / 128.0).exp();
        let angle = 1000.0f64 * freq;
        t_sin[i] = angle.cos() as f32;
        t_sin[128 + i] = angle.sin() as f32;
    }
    let silu = |x: f32| x / (1.0f32 + (-x).exp());

    let w0 = st.read_f32_vec(&format!("{pfx}decoder.t_embedder.mlp.0.weight"))?; // [384, 256]
    let b0 = st.read_f32_vec(&format!("{pfx}decoder.t_embedder.mlp.0.bias"))?;
    let mut h0 = vec![0.0f32; b0.len()];
    for o in 0..b0.len() {
        let mut s = b0[o];
        for k in 0..256 {
            s += w0[o * 256 + k] * t_sin[k];
        }
        h0[o] = silu(s);
    }

    let w2 = st.read_f32_vec(&format!("{pfx}decoder.t_embedder.mlp.2.weight"))?; // [384, 384]
    let b2 = st.read_f32_vec(&format!("{pfx}decoder.t_embedder.mlp.2.bias"))?;
    let mut t_emb = vec![0.0f32; b2.len()];
    for o in 0..b2.len() {
        let mut s = b2[o];
        for k in 0..h0.len() {
            s += w2[o * h0.len() + k] * h0[k];
        }
        t_emb[o] = silu(s);
    }

    let wp = st.read_f32_vec(&format!("{pfx}decoder.shared_adaln.proj.weight"))?; // [1792, 384]
    let bp = st.read_f32_vec(&format!("{pfx}decoder.shared_adaln.proj.bias"))?;
    let mut out = [[0.0f32; 256]; 7];
    for row in 0..7 {
        for d in 0..256 {
            let o = row * 256 + d;
            let mut s = bp[o];
            for k in 0..t_emb.len() {
                s += wp[o * t_emb.len() + k] * t_emb[k];
            }
            out[row][d] = s;
        }
    }
    Ok(out)
}

/// Precomputes axial interleaved 3D RoPE `(cos, sin)` tables (`rope_split = (16, 24, 24)`, `theta = 10000.0`)
/// returning `(cos_t [T, 8], sin_t [T, 8], cos_h [H, 12], sin_h [H, 12], cos_w [W, 12], sin_w [W, 12])`.
fn build_na3d_axial_rope(
    t: usize,
    h: usize,
    w: usize,
) -> (
    Vec<[f32; 8]>,
    Vec<[f32; 8]>,
    Vec<[f32; 12]>,
    Vec<[f32; 12]>,
    Vec<[f32; 12]>,
    Vec<[f32; 12]>,
) {
    let axis_freqs_8 = |len: usize| -> (Vec<[f32; 8]>, Vec<[f32; 8]>) {
        let mut inv = [0.0f64; 8];
        for i in 0..8 {
            inv[i] = 1.0f64 / 10000.0f64.powf(((2 * i) as f64) / 16.0);
        }
        let mut c = vec![[0.0f32; 8]; len];
        let mut s = vec![[0.0f32; 8]; len];
        for p in 0..len {
            for i in 0..8 {
                let ang = (p as f64) * inv[i];
                c[p][i] = ang.cos() as f32;
                s[p][i] = ang.sin() as f32;
            }
        }
        (c, s)
    };
    let axis_freqs_12 = |len: usize| -> (Vec<[f32; 12]>, Vec<[f32; 12]>) {
        let mut inv = [0.0f64; 12];
        for i in 0..12 {
            inv[i] = 1.0f64 / 10000.0f64.powf(((2 * i) as f64) / 24.0);
        }
        let mut c = vec![[0.0f32; 12]; len];
        let mut s = vec![[0.0f32; 12]; len];
        for p in 0..len {
            for i in 0..12 {
                let ang = (p as f64) * inv[i];
                c[p][i] = ang.cos() as f32;
                s[p][i] = ang.sin() as f32;
            }
        }
        (c, s)
    };
    let (ct, st) = axis_freqs_8(t);
    let (ch, sh) = axis_freqs_12(h);
    let (cw, sw) = axis_freqs_12(w);
    (ct, st, ch, sh, cw, sw)
}

/// Applies axial interleaved 3D RoPE + exact NATTEN boundary-shifted 3D Neighborhood Attention (`head_dim = 64`).
/// Input `qkv_bf16` has layout `[B * T * H * W, 3 * C]` where `C = heads * 64` and `q, k, v` are `chunk(3, dim=-1)`.
fn exec_na3d_with_rope_bf16(
    qkv_bf16: &[u16],
    b: usize,
    t: usize,
    h: usize,
    w: usize,
    heads: usize,
    kernel: [usize; 3],
) -> Vec<u16> {
    let c = heads * 64;
    let total_tokens = b * t * h * w;
    let (ct, st, ch, sh, cw, sw) = build_na3d_axial_rope(t, h, w);

    // Unpack & apply 3D RoPE to `Q` and `K` into contiguous `[B, T, H, W, heads, 64]` `f32` for vectorization.
    let mut q_rot = vec![0.0f32; total_tokens * c];
    let mut k_rot = vec![0.0f32; total_tokens * c];
    let mut v_f32 = vec![0.0f32; total_tokens * c];

    let hw = h * w;
    let thw = t * hw;
    q_rot
        .par_chunks_mut(c)
        .zip(k_rot.par_chunks_mut(c))
        .zip(v_f32.par_chunks_mut(c))
        .enumerate()
        .for_each(|(tok, ((qd, kd), vd))| {
            let src = &qkv_bf16[tok * (3 * c)..(tok + 1) * (3 * c)];
            let qs = &src[0..c];
            let ks = &src[c..2 * c];
            let vs = &src[2 * c..3 * c];

            let rem_t = tok % thw;
            let ti = rem_t / hw;
            let rem_hw = rem_t % hw;
            let yi = rem_hw / w;
            let xi = rem_hw % w;

            let mut cos32 = [0.0f32; 32];
            let mut sin32 = [0.0f32; 32];
            cos32[0..8].copy_from_slice(&ct[ti]);
            sin32[0..8].copy_from_slice(&st[ti]);
            cos32[8..20].copy_from_slice(&ch[yi]);
            sin32[8..20].copy_from_slice(&sh[yi]);
            cos32[20..32].copy_from_slice(&cw[xi]);
            sin32[20..32].copy_from_slice(&sw[xi]);

            for hd in 0..heads {
                let base = hd * 64;
                for pair in 0..32 {
                    let e = base + 2 * pair;
                    let c_val = cos32[pair];
                    let s_val = sin32[pair];
                    let q0 = bf16::from_bits(qs[e]).to_f32();
                    let q1 = bf16::from_bits(qs[e + 1]).to_f32();
                    qd[e] = q0 * c_val - q1 * s_val;
                    qd[e + 1] = q0 * s_val + q1 * c_val;

                    let k0 = bf16::from_bits(ks[e]).to_f32();
                    let k1 = bf16::from_bits(ks[e + 1]).to_f32();
                    kd[e] = k0 * c_val - k1 * s_val;
                    kd[e + 1] = k0 * s_val + k1 * c_val;

                    vd[e] = bf16::from_bits(vs[e]).to_f32();
                    vd[e + 1] = bf16::from_bits(vs[e + 1]).to_f32();
                }
            }
        });

    let kt = kernel[0].min(t);
    let kh = kernel[1].min(h);
    let kw = kernel[2].min(w);
    let natten_start = |idx: usize, k_len: usize, dim_len: usize| -> usize {
        let half = k_len / 2;
        idx.saturating_sub(half).min(dim_len - k_len)
    };

    let mut out_bf16 = vec![0u16; total_tokens * c];
    out_bf16
        .par_chunks_mut(c)
        .enumerate()
        .for_each(|(tok, out_row)| {
            let bi = tok / thw;
            let rem_t = tok % thw;
            let ti = rem_t / hw;
            let rem_hw = rem_t % hw;
            let yi = rem_hw / w;
            let xi = rem_hw % w;

            let t0 = natten_start(ti, kt, t);
            let y0 = natten_start(yi, kh, h);
            let x0 = natten_start(xi, kw, w);
            let q_tok = &q_rot[tok * c..(tok + 1) * c];

            for hd in 0..heads {
                let q_h = &q_tok[hd * 64..(hd + 1) * 64];
                let mut m_max = f32::NEG_INFINITY;
                let mut l_sum = 0.0f32;
                let mut acc = [0.0f32; 64];

                for nt in t0..(t0 + kt) {
                    for ny in y0..(y0 + kh) {
                        let row_base = ((bi * t + nt) * h + ny) * w;
                        for nx in x0..(x0 + kw) {
                            let n_tok = row_base + nx;
                            let k_h = &k_rot[n_tok * c + hd * 64..n_tok * c + (hd + 1) * 64];
                            let v_h = &v_f32[n_tok * c + hd * 64..n_tok * c + (hd + 1) * 64];

                            let mut dot = 0.0f32;
                            for d in 0..64 {
                                dot += q_h[d] * k_h[d];
                            }
                            let score = dot * 0.125f32;
                            if score > m_max {
                                let rescale = (m_max - score).exp();
                                l_sum = l_sum * rescale + 1.0f32;
                                for d in 0..64 {
                                    acc[d] = acc[d] * rescale + v_h[d];
                                }
                                m_max = score;
                            } else {
                                let w_exp = (score - m_max).exp();
                                l_sum += w_exp;
                                for d in 0..64 {
                                    acc[d] += w_exp * v_h[d];
                                }
                            }
                        }
                    }
                }
                let inv_l = 1.0f32 / l_sum.max(1e-20);
                for d in 0..64 {
                    out_row[hd * 64 + d] = bf16::from_f32(acc[d] * inv_l).to_bits();
                }
            }
        });

    out_bf16
}

pub struct LtxVideoVaeEngine {
    backend: Arc<CudaBackend>,
    latent_mean: [f32; 128],
    latent_std: [f32; 128],
    decoder: LtxVideoDecoderVariant,
    encoder: Option<LtxConv3dEncoderSpec>,
    weights_vmm: VmmAllocation,
    weights_mirror: Option<(PinnedHostBuffer, usize)>,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    parked: bool,
}

impl LtxVideoVaeEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let path = ckpt_path.as_ref();
        let st = SafetensorsFile::open(path)
            .with_context(|| format!("Failed to open LTX Video VAE {:?}", path))?;
        let pfx = if st.contains("per_channel_statistics.mean-of-means") {
            ""
        } else if st.contains("vae.per_channel_statistics.mean-of-means") {
            "vae."
        } else {
            bail!(
                "Missing per_channel_statistics.mean-of-means in {}",
                path.display()
            )
        };

        let mean_v = st.read_f32_vec(&format!("{pfx}per_channel_statistics.mean-of-means"))?;
        let std_v = st.read_f32_vec(&format!("{pfx}per_channel_statistics.std-of-means"))?;
        if mean_v.len() != 128 || std_v.len() != 128 {
            bail!(
                "Expected 128-ch LTX video VAE statistics, got {}/{}",
                mean_v.len(),
                std_v.len()
            );
        }
        let mut latent_mean = [0.0f32; 128];
        let mut latent_std = [0.0f32; 128];
        latent_mean.copy_from_slice(&mean_v);
        latent_std.copy_from_slice(&std_v);

        let mut builder = BlobBuilder::with_capacity(512 << 20);

        // Pack Shared 3D Causal Encoder if present
        let encoder = if has_conv_pfx(&st, &format!("{pfx}encoder.conv_in")) {
            let conv_in =
                pack_conv3d_ndhwc_bf16(&st, &format!("{pfx}encoder.conv_in"), &mut builder)?;
            let stride_table: &[(usize, [usize; 3], usize)] = &[
                (1, [1, 2, 2], 256),
                (3, [2, 1, 1], 512),
                (5, [2, 2, 2], 1024),
                (7, [2, 2, 2], 1024),
            ];
            let mut stages = Vec::new();
            let mut cur_c = conv_in.c_out;
            let mut si = 0usize;
            loop {
                let res0 = format!("{pfx}encoder.down_blocks.{si}.res_blocks.0.conv1");
                let ds_conv = format!("{pfx}encoder.down_blocks.{si}.conv");
                if has_conv_pfx(&st, &res0) {
                    let mut rbs = Vec::new();
                    let mut ri = 0usize;
                    while has_conv_pfx(
                        &st,
                        &format!("{pfx}encoder.down_blocks.{si}.res_blocks.{ri}.conv1"),
                    ) {
                        let c1 = pack_conv3d_ndhwc_bf16(
                            &st,
                            &format!("{pfx}encoder.down_blocks.{si}.res_blocks.{ri}.conv1"),
                            &mut builder,
                        )?;
                        let c2 = pack_conv3d_ndhwc_bf16(
                            &st,
                            &format!("{pfx}encoder.down_blocks.{si}.res_blocks.{ri}.conv2"),
                            &mut builder,
                        )?;
                        cur_c = c2.c_out;
                        rbs.push(LtxResBlock3dSpec {
                            c: cur_c,
                            conv1: c1,
                            conv2: c2,
                        });
                        ri += 1;
                    }
                    stages.push(LtxConv3dEncStage::ResBlocks(rbs));
                } else if has_conv_pfx(&st, &ds_conv) {
                    let conv = pack_conv3d_ndhwc_bf16(
                        &st,
                        &format!("{pfx}encoder.down_blocks.{si}.conv"),
                        &mut builder,
                    )?;
                    let (_, stride, out_c) = stride_table
                        .iter()
                        .copied()
                        .find(|(idx, _, _)| *idx == si)
                        .unwrap_or((si, [2, 2, 2], conv.c_out * 8));
                    stages.push(LtxConv3dEncStage::SpaceToDepth {
                        in_c: cur_c,
                        out_c,
                        stride,
                        conv,
                    });
                    cur_c = out_c;
                } else {
                    break;
                }
                si += 1;
            }
            let conv_out =
                pack_conv3d_ndhwc_bf16(&st, &format!("{pfx}encoder.conv_out"), &mut builder)?;
            Some(LtxConv3dEncoderSpec {
                conv_in,
                stages,
                conv_out,
            })
        } else {
            None
        };

        // Pack Decoder (`NADiffusionDecoder` in LTX-2.4/2.5 vs `Conv3d` in LTX-2.3)
        let decoder = if st.contains(&format!("{pfx}decoder.det_stages.0.0.attn.qkv.weight")) {
            let conv_in = pack_linear_bf16(&st, &format!("{pfx}decoder.conv_in"), &mut builder)?;
            let stage_cfg: &[([usize; 3], [usize; 3])] = &[
                ([3, 7, 7], [1, 2, 2]),
                ([3, 7, 7], [2, 1, 1]),
                ([3, 5, 5], [2, 2, 2]),
                ([3, 5, 5], [2, 2, 2]),
            ];
            let mut det_stages = Vec::with_capacity(4);
            for (si, &(kern, stride)) in stage_cfg.iter().enumerate() {
                let mut blks = Vec::new();
                let mut bi = 0usize;
                while st.contains(&format!(
                    "{pfx}decoder.det_stages.{si}.{bi}.attn.qkv.weight"
                )) {
                    blks.push(pack_det_na_block(
                        &st,
                        &format!("{pfx}decoder.det_stages.{si}.{bi}"),
                        kern,
                        &mut builder,
                    )?);
                    bi += 1;
                }
                let proj = pack_linear_bf16(
                    &st,
                    &format!("{pfx}decoder.upsamples.{si}.proj"),
                    &mut builder,
                )?;
                let p_vol = stride[0] * stride[1] * stride[2];
                let c_out = proj.out_dim / p_vol;
                det_stages.push((
                    blks,
                    LinearPixelShuffleUpSpec {
                        c_out,
                        stride,
                        proj,
                    },
                ));
            }

            let conv_in_x_t =
                pack_linear_bf16(&st, &format!("{pfx}decoder.conv_in_x_t"), &mut builder)?;
            let shared_mod_t1000 = precompute_na_diff_shared_mod_t1000(&st, pfx)?;

            let mut diff_blocks = Vec::new();
            let mut di = 0usize;
            while st.contains(&format!("{pfx}decoder.diff_blocks.{di}.attn.qkv.weight")) {
                let dp = format!("{pfx}decoder.diff_blocks.{di}");
                let context_proj =
                    pack_linear_bf16(&st, &format!("{dp}.context_proj"), &mut builder)?;
                let sst_vec = st.read_f32_vec(&format!("{dp}.scale_shift_table"))?;
                let mut sst = [[0.0f32; 256]; 7];
                for r in 0..7 {
                    sst[r].copy_from_slice(&sst_vec[r * 256..(r + 1) * 256]);
                }
                let det = pack_det_na_block(&st, &dp, [11, 11, 11], &mut builder)?;
                diff_blocks.push(DiffNaBlockSpec {
                    context_proj,
                    scale_shift_table: sst,
                    det,
                });
                di += 1;
            }
            let norm_out_bf16_off =
                pack_rms_weight_bf16(&st, &format!("{pfx}decoder.norm_out.weight"), &mut builder)?;
            let conv_out = pack_linear_bf16(&st, &format!("{pfx}decoder.conv_out"), &mut builder)?;

            LtxVideoDecoderVariant::NaDiffusion(NaDiffusionDecoderSpec {
                conv_in,
                det_stages,
                conv_in_x_t,
                shared_mod_t1000,
                diff_blocks,
                norm_out_bf16_off,
                conv_out,
            })
        } else if has_conv_pfx(&st, &format!("{pfx}decoder.up_blocks.0.res_blocks.0.conv1")) {
            let conv_in =
                pack_conv3d_ndhwc_bf16(&st, &format!("{pfx}decoder.conv_in"), &mut builder)?;
            let up_table: &[(usize, [usize; 3], usize)] = &[
                (1, [2, 2, 2], 2),
                (3, [2, 2, 2], 1),
                (5, [2, 1, 1], 2),
                (7, [1, 2, 2], 2),
            ];
            let mut stages = Vec::new();
            let mut cur_c = conv_in.c_out;
            let mut si = 0usize;
            loop {
                let res0 = format!("{pfx}decoder.up_blocks.{si}.res_blocks.0.conv1");
                let up_conv = format!("{pfx}decoder.up_blocks.{si}.conv");
                if has_conv_pfx(&st, &res0) {
                    let mut rbs = Vec::new();
                    let mut ri = 0usize;
                    while has_conv_pfx(
                        &st,
                        &format!("{pfx}decoder.up_blocks.{si}.res_blocks.{ri}.conv1"),
                    ) {
                        let c1 = pack_conv3d_ndhwc_bf16(
                            &st,
                            &format!("{pfx}decoder.up_blocks.{si}.res_blocks.{ri}.conv1"),
                            &mut builder,
                        )?;
                        let c2 = pack_conv3d_ndhwc_bf16(
                            &st,
                            &format!("{pfx}decoder.up_blocks.{si}.res_blocks.{ri}.conv2"),
                            &mut builder,
                        )?;
                        cur_c = c2.c_out;
                        rbs.push(LtxResBlock3dSpec {
                            c: cur_c,
                            conv1: c1,
                            conv2: c2,
                        });
                        ri += 1;
                    }
                    stages.push(LtxConv3dDecStage::ResBlocks(rbs));
                } else if has_conv_pfx(&st, &up_conv) {
                    let conv = pack_conv3d_ndhwc_bf16(
                        &st,
                        &format!("{pfx}decoder.up_blocks.{si}.conv"),
                        &mut builder,
                    )?;
                    let (_, stride, mult) = up_table
                        .iter()
                        .copied()
                        .find(|(idx, _, _)| *idx == si)
                        .unwrap_or((si, [2, 2, 2], 1));
                    let p_vol = stride[0] * stride[1] * stride[2];
                    let out_c = conv.c_out / p_vol;
                    stages.push(LtxConv3dDecStage::DepthToSpace {
                        in_c: cur_c,
                        out_c,
                        stride,
                        mult,
                        conv,
                    });
                    cur_c = out_c;
                } else {
                    break;
                }
                si += 1;
            }
            let conv_out =
                pack_conv3d_ndhwc_bf16(&st, &format!("{pfx}decoder.conv_out"), &mut builder)?;
            LtxVideoDecoderVariant::Conv3d(LtxConv3dDecoderSpec {
                conv_in,
                stages,
                conv_out,
            })
        } else {
            bail!(
                "Unrecognized LTX Video VAE decoder layout in {}",
                path.display()
            );
        };

        let weights_vmm = upload_blob_vmm(backend, &st, builder)?;
        let weights_mirror = None;

        Ok(Self {
            backend: Arc::clone(backend),
            latent_mean,
            latent_std,
            decoder,
            encoder,
            weights_vmm,
            weights_mirror,
            scratch_vmm: None,
            scratch_cap: 0,
            parked: false,
        })
    }

    pub fn latent_mean(&self) -> &[f32; 128] {
        &self.latent_mean
    }

    pub fn latent_std(&self) -> &[f32; 128] {
        &self.latent_std
    }

    pub fn is_na_diffusion_decoder(&self) -> bool {
        matches!(self.decoder, LtxVideoDecoderVariant::NaDiffusion(_))
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            self.scratch_vmm = None;
            let alloc = VmmAllocation::alloc(&self.backend, aligned)?;
            self.scratch_cap = aligned;
            self.scratch_vmm = Some(alloc);
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    /// Decodes normalized `[B, 128, T_lat, H_lat, W_lat]` LTX latents into `[B, 3, 8*(T_lat-1)+1, 32*H_lat, 32*W_lat]`
    /// RGB video in `[-1, 1]`.
    pub fn decode_host_f32(
        &mut self,
        z_bcthw: &[f32],
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        if z_bcthw.len() != b * 128 * t_lat * h_lat * w_lat {
            bail!(
                "LtxVideoVaeEngine::decode_host_f32 expected {} floats, got {}",
                b * 128 * t_lat * h_lat * w_lat,
                z_bcthw.len()
            );
        }
        match self.decoder.clone() {
            LtxVideoDecoderVariant::NaDiffusion(na) => {
                self.decode_na_diffusion_inner(&na, z_bcthw, b, t_lat, h_lat, w_lat)
            }
            LtxVideoDecoderVariant::Conv3d(c3d) => {
                self.decode_conv3d_inner(&c3d, z_bcthw, b, t_lat, h_lat, w_lat)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decode_tiled_3d_f32(
        &mut self,
        z_bcthw: &[f32],
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        tile_t: usize,
        tile_h: usize,
        tile_w: usize,
        overlap_t: usize,
        overlap_h: usize,
        overlap_w: usize,
    ) -> Result<Vec<f32>> {
        let t_vid = 8 * t_lat.saturating_sub(1) + 1;
        crate::tiled_nd::tiled_scale_multidim_f32(
            z_bcthw,
            &[b, 128, t_lat, h_lat, w_lat],
            &[t_vid, h_lat * 32, w_lat * 32],
            3,
            &[tile_t.max(1), tile_h.max(4), tile_w.max(4)],
            &[overlap_t, overlap_h, overlap_w],
            &[if t_lat == 1 { 1.0 } else { 8.0 }, 32.0, 32.0],
            |tile_in, t_sh| {
                let (tb, _, tt, th, tw) = (t_sh[0], t_sh[1], t_sh[2], t_sh[3], t_sh[4]);
                let to = 8 * tt.saturating_sub(1) + 1;
                let out = self.decode_host_f32(tile_in, tb, tt, th, tw)?;
                Ok((out, vec![to, th * 32, tw * 32]))
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_det_na_block_gpu_hybrid(
        backend: &CudaBackend,
        blk: &DetNaBlockSpec,
        w_base: *const u8,
        x_dev: *mut c_void,
        norm_dev: *mut c_void,
        qkv_dev: *mut c_void,
        mlp_dev: *mut c_void,
        mod_scale_shift_msa: Option<(&[f32; 256], &[f32; 256])>,
        mod_scale_shift_mlp: Option<(&[f32; 256], &[f32; 256])>,
        b: usize,
        t: usize,
        h: usize,
        w: usize,
        qkv_host: &mut Vec<u16>,
    ) -> Result<()> {
        let stream = backend.compute_stream();
        let _ = stream;
        let rows = b * t * h * w;
        let c = blk.dim;

        dk_rms_norm_bf16(
            x_dev,
            w_base.add(blk.norm1_bf16_off) as *const c_void,
            norm_dev,
            rows as i64,
            c as i64,
            1e-6,
            0,
            stream,
        );
        if let Some((scale_msa, shift_msa)) = mod_scale_shift_msa {
            let elems = rows * c;
            if qkv_host.len() < elems {
                qkv_host.resize(elems, 0);
            }
            backend.d2h_copy_sync(
                std::slice::from_raw_parts_mut(
                    (bytemuck::cast_slice_mut::<_, u8>(&mut qkv_host[..elems]).as_mut_ptr()
                        as *mut c_void) as *mut u8,
                    elems * 2,
                ),
                norm_dev,
            )?;
            backend.sync_compute()?;
            qkv_host[..elems].par_chunks_mut(c).for_each(|row| {
                for d in 0..c {
                    let v = bf16::from_bits(row[d]).to_f32();
                    row[d] = bf16::from_f32(v * (1.0f32 + scale_msa[d]) + shift_msa[d]).to_bits();
                }
            });
            backend.h2d_copy_sync(
                norm_dev,
                std::slice::from_raw_parts(
                    (bytemuck::cast_slice::<_, u8>(&qkv_host[..elems]).as_ptr() as *const c_void)
                        as *const u8,
                    elems * 2,
                ),
            )?;
        }

        exec_linear_bf16(
            backend,
            &blk.qkv,
            w_base,
            norm_dev,
            qkv_dev,
            std::ptr::null(),
            0.0,
            rows,
        )?;
        let qkv_elems = rows * 3 * c;
        if qkv_host.len() < qkv_elems {
            qkv_host.resize(qkv_elems, 0);
        }
        backend.d2h_copy_sync(
            std::slice::from_raw_parts_mut(
                (bytemuck::cast_slice_mut::<_, u8>(&mut qkv_host[..qkv_elems]).as_mut_ptr()
                    as *mut c_void) as *mut u8,
                qkv_elems * 2,
            ),
            qkv_dev,
        )?;
        backend.sync_compute()?;

        let na_out =
            exec_na3d_with_rope_bf16(&qkv_host[..qkv_elems], b, t, h, w, blk.heads, blk.kernel);
        backend.h2d_copy_sync(
            norm_dev,
            std::slice::from_raw_parts(
                (bytemuck::cast_slice::<_, u8>(&na_out).as_ptr() as *const c_void) as *const u8,
                na_out.len() * 2,
            ),
        )?;
        exec_linear_bf16(
            backend, &blk.proj, w_base, norm_dev, x_dev, x_dev, 1.0, rows,
        )?;

        dk_rms_norm_bf16(
            x_dev,
            w_base.add(blk.norm2_bf16_off) as *const c_void,
            norm_dev,
            rows as i64,
            c as i64,
            1e-6,
            0,
            stream,
        );
        if let Some((scale_mlp, shift_mlp)) = mod_scale_shift_mlp {
            let elems = rows * c;
            backend.d2h_copy_sync(
                std::slice::from_raw_parts_mut(
                    (bytemuck::cast_slice_mut::<_, u8>(&mut qkv_host[..elems]).as_mut_ptr()
                        as *mut c_void) as *mut u8,
                    elems * 2,
                ),
                norm_dev,
            )?;
            backend.sync_compute()?;
            qkv_host[..elems].par_chunks_mut(c).for_each(|row| {
                for d in 0..c {
                    let v = bf16::from_bits(row[d]).to_f32();
                    row[d] = bf16::from_f32(v * (1.0f32 + scale_mlp[d]) + shift_mlp[d]).to_bits();
                }
            });
            backend.h2d_copy_sync(
                norm_dev,
                std::slice::from_raw_parts(
                    (bytemuck::cast_slice::<_, u8>(&qkv_host[..elems]).as_ptr() as *const c_void)
                        as *const u8,
                    elems * 2,
                ),
            )?;
        }

        exec_linear_bf16(
            backend,
            &blk.w_gate_up,
            w_base,
            norm_dev,
            mlp_dev,
            std::ptr::null(),
            0.0,
            rows,
        )?;
        dk_swiglu_bf16(mlp_dev, qkv_dev, rows as i64, blk.mlp_dim as i64, stream);
        exec_linear_bf16(
            backend,
            &blk.w_down,
            w_base,
            qkv_dev,
            x_dev,
            x_dev,
            1.0,
            rows,
        )?;
        Ok(())
    }

    fn decode_na_diffusion_inner(
        &mut self,
        na: &NaDiffusionDecoderSpec,
        z_bcthw: &[f32],
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        // 1. Un-normalize + permute `[B, 128, T_lat, H_lat, W_lat]` -> `[B, T_lat + 2, H_lat, W_lat, 128]` BF16
        let pad_lat = 2usize;
        let mut cur_t = t_lat + pad_lat;
        let mut cur_h = h_lat;
        let mut cur_w = w_lat;
        let mut z_pad = vec![0u16; b * cur_t * cur_h * cur_w * 128];
        for bi in 0..b {
            for ti in 0..cur_t {
                let src_t = ti.min(t_lat - 1);
                for y in 0..cur_h {
                    for x in 0..cur_w {
                        let dst_base = (((bi * cur_t + ti) * cur_h + y) * cur_w + x) * 128;
                        for ci in 0..128 {
                            let v = z_bcthw
                                [(((bi * 128 + ci) * t_lat + src_t) * h_lat + y) * w_lat + x];
                            let unnorm = v * self.latent_std[ci] + self.latent_mean[ci];
                            z_pad[dst_base + ci] = bf16::from_f32(unnorm).to_bits();
                        }
                    }
                }
            }
        }

        let max_t_grid = 8 * cur_t;
        let max_h_grid = 8 * h_lat;
        let max_w_grid = 8 * w_lat;
        let max_rows = b * max_t_grid * max_h_grid * max_w_grid;
        let align = |v: usize| (v + 4095) & !4095;
        let max_x_bytes = align(
            (b * cur_t * h_lat * w_lat * 2048 * 2)
                .max(b * cur_t * 2 * h_lat * 2 * w_lat * 1024 * 2)
                .max(max_rows * 512 * 2),
        );
        let max_big_bytes = align(
            (b * cur_t * h_lat * w_lat * 16384 * 2)
                .max(b * cur_t * 2 * h_lat * 2 * w_lat * 8192 * 2)
                .max(max_rows * 4096 * 2),
        );
        let ctx_bytes = align(max_rows * 256 * 2);
        let total_ws = max_x_bytes * 2 + max_big_bytes * 2 + ctx_bytes;
        let ws_base = self.ensure_scratch(total_ws)?;
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();
        let _ = stream;
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let mut host_staging: Vec<u16> = Vec::new();

        unsafe {
            let mut x_dev = ws_base as *mut c_void;
            let norm_dev = ws_base.add(max_x_bytes) as *mut c_void;
            let qkv_dev = ws_base.add(max_x_bytes * 2) as *mut c_void;
            let mlp_dev = ws_base.add(max_x_bytes * 2 + max_big_bytes) as *mut c_void;
            let ctx_dev = ws_base.add(max_x_bytes * 2 + max_big_bytes * 2) as *mut c_void;

            backend.h2d_copy_sync(
                norm_dev,
                std::slice::from_raw_parts(
                    (bytemuck::cast_slice::<_, u8>(&z_pad).as_ptr() as *const c_void) as *const u8,
                    z_pad.len() * 2,
                ),
            )?;
            exec_linear_bf16(
                &backend,
                &na.conv_in,
                w_base,
                norm_dev,
                x_dev,
                std::ptr::null(),
                0.0,
                b * cur_t * cur_h * cur_w,
            )?;

            for (blks, up) in &na.det_stages {
                for blk in blks {
                    Self::exec_det_na_block_gpu_hybrid(
                        &backend,
                        blk,
                        w_base,
                        x_dev,
                        norm_dev,
                        qkv_dev,
                        mlp_dev,
                        None,
                        None,
                        b,
                        cur_t,
                        cur_h,
                        cur_w,
                        &mut host_staging,
                    )?;
                }

                // `LinearPixelShuffleUpsample`: `proj` -> `"b t h w (c p1 p2 p3) -> b (t p1) (h p2) (w p3) c"`
                let rows = b * cur_t * cur_h * cur_w;
                exec_linear_bf16(
                    &backend,
                    &up.proj,
                    w_base,
                    x_dev,
                    qkv_dev,
                    std::ptr::null(),
                    0.0,
                    rows,
                )?;
                let proj_elems = rows * up.proj.out_dim;
                if host_staging.len() < proj_elems {
                    host_staging.resize(proj_elems, 0);
                }
                backend.d2h_copy_sync(
                    std::slice::from_raw_parts_mut(
                        (bytemuck::cast_slice_mut::<_, u8>(&mut host_staging[..proj_elems])
                            .as_mut_ptr() as *mut c_void) as *mut u8,
                        proj_elems * 2,
                    ),
                    qkv_dev,
                )?;
                backend.sync_compute()?;

                let [p1, p2, p3] = up.stride;
                let full_nt = cur_t * p1;
                let trim_t0 = usize::from(p1 == 2);
                let next_t = full_nt - trim_t0;
                let next_h = cur_h * p2;
                let next_w = cur_w * p3;
                let co = up.c_out;
                let mut shuffled = vec![0u16; b * next_t * next_h * next_w * co];

                for bi in 0..b {
                    for ti in 0..cur_t {
                        for yi in 0..cur_h {
                            for xi in 0..cur_w {
                                let src = &host_staging[(((bi * cur_t + ti) * cur_h + yi) * cur_w
                                    + xi)
                                    * up.proj.out_dim
                                    ..(((bi * cur_t + ti) * cur_h + yi) * cur_w + xi + 1)
                                        * up.proj.out_dim];
                                for c_i in 0..co {
                                    for s1 in 0..p1 {
                                        let ot_raw = ti * p1 + s1;
                                        if ot_raw < trim_t0 {
                                            continue;
                                        }
                                        let ot = ot_raw - trim_t0;
                                        for s2 in 0..p2 {
                                            let oy = yi * p2 + s2;
                                            for s3 in 0..p3 {
                                                let ox = xi * p3 + s3;
                                                let src_ch = ((c_i * p1 + s1) * p2 + s2) * p3 + s3;
                                                shuffled[(((bi * next_t + ot) * next_h + oy)
                                                    * next_w
                                                    + ox)
                                                    * co
                                                    + c_i] = src[src_ch];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                cur_t = next_t;
                cur_h = next_h;
                cur_w = next_w;
                backend.h2d_copy_sync(
                    x_dev,
                    std::slice::from_raw_parts(
                        (bytemuck::cast_slice::<_, u8>(&shuffled).as_ptr() as *const c_void)
                            as *const u8,
                        shuffled.len() * 2,
                    ),
                )?;
            }

            // Crop trailing `crop_frames = pad_lat * 8 = 16` frames -> `T_out = 8 * (T_lat - 1) + 1`!
            let crop_frames = pad_lat * 8;
            let t_out = cur_t - crop_frames;
            let frame_ctx_bytes = cur_h * cur_w * 256 * 2;
            for bi in 0..b {
                dinkster_hal::d2d_copy_async(
                    (ctx_dev as *mut u8).add(bi * t_out * frame_ctx_bytes) as *mut c_void,
                    (x_dev as *const u8).add(bi * cur_t * frame_ctx_bytes) as *const c_void,
                    t_out * frame_ctx_bytes,
                    stream,
                )?;
            }
            cur_t = t_out;
            let diff_rows = b * cur_t * cur_h * cur_w;

            // Stage 4: Single-step `x0` diffusion from fixed `seed = 0` pixel noise `[B, 3, T_out, 32*H_lat, 32*W_lat]`
            let mut gen0 = TorchCpuGenerator::manual_seed(0);
            let px_noise = gen0.randn_vec_f32(b * 3 * cur_t * (cur_h * 4) * (cur_w * 4));
            let x_t_patched =
                ltx_patchify_4x4_to_ndhwc_bf16(&px_noise, b, cur_t, cur_h * 4, cur_w * 4);
            backend.h2d_copy_sync(
                norm_dev,
                std::slice::from_raw_parts(
                    (bytemuck::cast_slice::<_, u8>(&x_t_patched).as_ptr() as *const c_void)
                        as *const u8,
                    x_t_patched.len() * 2,
                ),
            )?;
            exec_linear_bf16(
                &backend,
                &na.conv_in_x_t,
                w_base,
                norm_dev,
                x_dev,
                std::ptr::null(),
                0.0,
                diff_rows,
            )?;

            for dblk in &na.diff_blocks {
                // `x = x + context_proj(context)`
                exec_linear_bf16(
                    &backend,
                    &dblk.context_proj,
                    w_base,
                    ctx_dev,
                    x_dev,
                    x_dev,
                    1.0,
                    diff_rows,
                )?;
                let mut scale_msa = [0.0f32; 256];
                let mut shift_msa = [0.0f32; 256];
                let mut scale_mlp = [0.0f32; 256];
                let mut shift_mlp = [0.0f32; 256];
                for d in 0..256 {
                    scale_msa[d] = na.shared_mod_t1000[0][d] + dblk.scale_shift_table[0][d];
                    shift_msa[d] = na.shared_mod_t1000[1][d] + dblk.scale_shift_table[1][d];
                    scale_mlp[d] = na.shared_mod_t1000[3][d] + dblk.scale_shift_table[3][d];
                    shift_mlp[d] = na.shared_mod_t1000[4][d] + dblk.scale_shift_table[4][d];
                }
                Self::exec_det_na_block_gpu_hybrid(
                    &backend,
                    &dblk.det,
                    w_base,
                    x_dev,
                    norm_dev,
                    qkv_dev,
                    mlp_dev,
                    Some((&scale_msa, &shift_msa)),
                    Some((&scale_mlp, &shift_mlp)),
                    b,
                    cur_t,
                    cur_h,
                    cur_w,
                    &mut host_staging,
                )?;
            }

            dk_rms_norm_bf16(
                x_dev,
                w_base.add(na.norm_out_bf16_off) as *const c_void,
                norm_dev,
                diff_rows as i64,
                256,
                1e-6,
                0,
                stream,
            );
            exec_linear_bf16(
                &backend,
                &na.conv_out,
                w_base,
                norm_dev,
                qkv_dev,
                std::ptr::null(),
                0.0,
                diff_rows,
            )?;

            let out_48_elems = diff_rows * 48;
            let mut out_48 = vec![0u16; out_48_elems];
            backend.d2h_copy_sync(
                std::slice::from_raw_parts_mut(
                    (bytemuck::cast_slice_mut::<_, u8>(&mut out_48).as_mut_ptr() as *mut c_void)
                        as *mut u8,
                    out_48_elems * 2,
                ),
                qkv_dev,
            )?;
            backend.sync_compute()?;
            let _ = &mut x_dev;
            Ok(ltx_unpatchify_4x4_from_ndhwc_bf16(
                &out_48, b, cur_t, cur_h, cur_w,
            ))
        }
    }

    fn decode_conv3d_inner(
        &mut self,
        c3d: &LtxConv3dDecoderSpec,
        z_bcthw: &[f32],
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        let mut cur_t = t_lat;
        let mut cur_h = h_lat;
        let mut cur_w = w_lat;
        let mut cur = vec![0u16; b * cur_t * cur_h * cur_w * 128];
        for bi in 0..b {
            for ti in 0..cur_t {
                for y in 0..cur_h {
                    for x in 0..cur_w {
                        let dst_base = (((bi * cur_t + ti) * cur_h + y) * cur_w + x) * 128;
                        for ci in 0..128 {
                            let v =
                                z_bcthw[(((bi * 128 + ci) * t_lat + ti) * h_lat + y) * w_lat + x];
                            cur[dst_base + ci] =
                                bf16::from_f32(v * self.latent_std[ci] + self.latent_mean[ci])
                                    .to_bits();
                        }
                    }
                }
            }
        }

        let max_out_bytes = (b * (8 * t_lat) * (8 * h_lat) * (8 * w_lat) * 512 * 2)
            .max(b * t_lat * h_lat * w_lat * 4096 * 2)
            .max(16 << 20);
        let im2col_vmm = VmmAllocation::alloc(&self.backend, IM2COL_TILE_CAP_BYTES)?;
        let out_vmm = VmmAllocation::alloc(&self.backend, max_out_bytes)?;
        let w_base = self.weights_vmm.as_ptr() as *const u8;

        cur = exec_conv3d_ndhwc_tiled_gpu(
            &self.backend,
            &c3d.conv_in,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            TemporalPad3d::SymmetricRepeatEnds,
            &im2col_vmm,
            &out_vmm,
        )?;

        for stg in &c3d.stages {
            match stg {
                LtxConv3dDecStage::ResBlocks(rbs) => {
                    for rb in rbs {
                        let h1 = pixel_norm_silu_ndhwc_bf16(&cur, rb.c, 1e-8);
                        let c1 = exec_conv3d_ndhwc_tiled_gpu(
                            &self.backend,
                            &rb.conv1,
                            w_base,
                            &h1,
                            b,
                            cur_t,
                            cur_h,
                            cur_w,
                            TemporalPad3d::SymmetricRepeatEnds,
                            &im2col_vmm,
                            &out_vmm,
                        )?;
                        let h2 = pixel_norm_silu_ndhwc_bf16(&c1, rb.c, 1e-8);
                        let c2 = exec_conv3d_ndhwc_tiled_gpu(
                            &self.backend,
                            &rb.conv2,
                            w_base,
                            &h2,
                            b,
                            cur_t,
                            cur_h,
                            cur_w,
                            TemporalPad3d::SymmetricRepeatEnds,
                            &im2col_vmm,
                            &out_vmm,
                        )?;
                        cur.par_iter_mut()
                            .zip(c2.par_iter())
                            .for_each(|(x_s, &r_s)| {
                                *x_s = bf16::from_f32(
                                    bf16::from_bits(*x_s).to_f32() + bf16::from_bits(r_s).to_f32(),
                                )
                                .to_bits();
                            });
                    }
                }
                LtxConv3dDecStage::DepthToSpace {
                    in_c,
                    out_c,
                    stride,
                    mult,
                    conv,
                } => {
                    let conv_out = exec_conv3d_ndhwc_tiled_gpu(
                        &self.backend,
                        conv,
                        w_base,
                        &cur,
                        b,
                        cur_t,
                        cur_h,
                        cur_w,
                        TemporalPad3d::SymmetricRepeatEnds,
                        &im2col_vmm,
                        &out_vmm,
                    )?;
                    let [st, sh, sw] = *stride;
                    let p_vol = st * sh * sw;
                    let base_short_c = *in_c / p_vol;
                    let trim_t0 = usize::from(st == 2);
                    let next_t = cur_t * st - trim_t0;
                    let next_h = cur_h * sh;
                    let next_w = cur_w * sw;
                    let mut next = vec![0u16; b * next_t * next_h * next_w * (*out_c)];

                    for bi in 0..b {
                        for ti in 0..cur_t {
                            for yi in 0..cur_h {
                                for xi in 0..cur_w {
                                    let idx_in = ((bi * cur_t + ti) * cur_h + yi) * cur_w + xi;
                                    let s_in = &cur[idx_in * (*in_c)..(idx_in + 1) * (*in_c)];
                                    let m_in =
                                        &conv_out[idx_in * conv.c_out..(idx_in + 1) * conv.c_out];
                                    for s1 in 0..st {
                                        let ot_raw = ti * st + s1;
                                        if ot_raw < trim_t0 {
                                            continue;
                                        }
                                        let ot = ot_raw - trim_t0;
                                        for s2 in 0..sh {
                                            let oy = yi * sh + s2;
                                            for s3 in 0..sw {
                                                let ox = xi * sw + s3;
                                                let dst = &mut next[(((bi * next_t + ot) * next_h
                                                    + oy)
                                                    * next_w
                                                    + ox)
                                                    * (*out_c)
                                                    ..(((bi * next_t + ot) * next_h + oy)
                                                        * next_w
                                                        + ox
                                                        + 1)
                                                        * (*out_c)];
                                                for co in 0..(*out_c) {
                                                    let main_ch =
                                                        ((co * st + s1) * sh + s2) * sw + s3;
                                                    let short_base = co % base_short_c;
                                                    let short_ch =
                                                        ((short_base * st + s1) * sh + s2) * sw
                                                            + s3;
                                                    let _ = mult;
                                                    let sum = bf16::from_bits(m_in[main_ch])
                                                        .to_f32()
                                                        + bf16::from_bits(s_in[short_ch]).to_f32();
                                                    dst[co] = bf16::from_f32(sum).to_bits();
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    cur = next;
                    cur_t = next_t;
                    cur_h = next_h;
                    cur_w = next_w;
                }
            }
        }

        let tail = pixel_norm_silu_ndhwc_bf16(&cur, c3d.conv_out.c_in, 1e-8);
        let out_48 = exec_conv3d_ndhwc_tiled_gpu(
            &self.backend,
            &c3d.conv_out,
            w_base,
            &tail,
            b,
            cur_t,
            cur_h,
            cur_w,
            TemporalPad3d::SymmetricRepeatEnds,
            &im2col_vmm,
            &out_vmm,
        )?;
        Ok(ltx_unpatchify_4x4_from_ndhwc_bf16(
            &out_48, b, cur_t, cur_h, cur_w,
        ))
    }

    /// Encodes `[B, 3, T_px, H_px, W_px]` RGB video in `[-1, 1]` (`T_px = 8*k + 1`, `H_px, W_px % 32 == 0`)
    /// into normalized `[B, 128, (T_px-1)/8 + 1, H_px/32, W_px/32]` LTX latents.
    pub fn encode_host_f32(
        &mut self,
        x_bcthw: &[f32],
        b: usize,
        t_px: usize,
        h_px: usize,
        w_px: usize,
    ) -> Result<Vec<f32>> {
        let Some(enc) = self.encoder.clone() else {
            bail!("LTX Video VAE checkpoint does not contain encoder weights");
        };
        if x_bcthw.len() != b * 3 * t_px * h_px * w_px {
            bail!(
                "LtxVideoVaeEngine::encode_host_f32 expected {} floats, got {}",
                b * 3 * t_px * h_px * w_px,
                x_bcthw.len()
            );
        }
        if h_px % 32 != 0 || w_px % 32 != 0 {
            bail!("LTX Video VAE encode requires H ({h_px}) and W ({w_px}) divisible by 32");
        }
        if self.parked {
            self.resume_on_gpu(0)?;
        }

        let mut cur_t = t_px;
        let mut cur_h = h_px / 4;
        let mut cur_w = w_px / 4;
        let mut cur = ltx_patchify_4x4_to_ndhwc_bf16(x_bcthw, b, t_px, h_px, w_px);

        let max_out_bytes = (b * cur_t * cur_h * cur_w * 256 * 2)
            .max(b * cur_t * (cur_h / 2).max(1) * (cur_w / 2).max(1) * 512 * 2)
            .max(16 << 20);
        let im2col_vmm = VmmAllocation::alloc(&self.backend, IM2COL_TILE_CAP_BYTES)?;
        let out_vmm = VmmAllocation::alloc(&self.backend, max_out_bytes)?;
        let w_base = self.weights_vmm.as_ptr() as *const u8;

        cur = exec_conv3d_ndhwc_tiled_gpu(
            &self.backend,
            &enc.conv_in,
            w_base,
            &cur,
            b,
            cur_t,
            cur_h,
            cur_w,
            TemporalPad3d::CausalRepeatFirst,
            &im2col_vmm,
            &out_vmm,
        )?;

        for stg in &enc.stages {
            match stg {
                LtxConv3dEncStage::ResBlocks(rbs) => {
                    for rb in rbs {
                        let h1 = pixel_norm_silu_ndhwc_bf16(&cur, rb.c, 1e-8);
                        let c1 = exec_conv3d_ndhwc_tiled_gpu(
                            &self.backend,
                            &rb.conv1,
                            w_base,
                            &h1,
                            b,
                            cur_t,
                            cur_h,
                            cur_w,
                            TemporalPad3d::CausalRepeatFirst,
                            &im2col_vmm,
                            &out_vmm,
                        )?;
                        let h2 = pixel_norm_silu_ndhwc_bf16(&c1, rb.c, 1e-8);
                        let c2 = exec_conv3d_ndhwc_tiled_gpu(
                            &self.backend,
                            &rb.conv2,
                            w_base,
                            &h2,
                            b,
                            cur_t,
                            cur_h,
                            cur_w,
                            TemporalPad3d::CausalRepeatFirst,
                            &im2col_vmm,
                            &out_vmm,
                        )?;
                        cur.par_iter_mut().zip(c2.par_iter()).for_each(|(xs, &rs)| {
                            *xs = bf16::from_f32(
                                bf16::from_bits(*xs).to_f32() + bf16::from_bits(rs).to_f32(),
                            )
                            .to_bits();
                        });
                    }
                }
                LtxConv3dEncStage::SpaceToDepth {
                    in_c,
                    out_c,
                    stride,
                    conv,
                } => {
                    let [st, sh, sw] = *stride;
                    let (x_pad, pad_t) = if st == 2 {
                        let nt = cur_t + 1;
                        let frame_elems = cur_h * cur_w * (*in_c);
                        let mut p = vec![0u16; b * nt * frame_elems];
                        for bi in 0..b {
                            let src_b =
                                &cur[bi * cur_t * frame_elems..(bi + 1) * cur_t * frame_elems];
                            let dst_b = &mut p[bi * nt * frame_elems..(bi + 1) * nt * frame_elems];
                            dst_b[..frame_elems].copy_from_slice(&src_b[..frame_elems]);
                            dst_b[frame_elems..].copy_from_slice(src_b);
                        }
                        (p, nt)
                    } else {
                        (cur, cur_t)
                    };

                    let conv_res = exec_conv3d_ndhwc_tiled_gpu(
                        &self.backend,
                        conv,
                        w_base,
                        &x_pad,
                        b,
                        pad_t,
                        cur_h,
                        cur_w,
                        TemporalPad3d::CausalRepeatFirst,
                        &im2col_vmm,
                        &out_vmm,
                    )?;

                    let next_t = pad_t / st;
                    let next_h = cur_h / sh;
                    let next_w = cur_w / sw;
                    let p_vol = st * sh * sw;
                    let group_sz = ((*in_c) * p_vol) / (*out_c);
                    let inv_g = 1.0f32 / (group_sz as f32);
                    let conv_c = conv.c_out;
                    let mut next = vec![0u16; b * next_t * next_h * next_w * (*out_c)];

                    for bi in 0..b {
                        for ot in 0..next_t {
                            for oy in 0..next_h {
                                for ox in 0..next_w {
                                    let dst = &mut next[(((bi * next_t + ot) * next_h + oy)
                                        * next_w
                                        + ox)
                                        * (*out_c)
                                        ..(((bi * next_t + ot) * next_h + oy) * next_w + ox + 1)
                                            * (*out_c)];
                                    for co in 0..(*out_c) {
                                        let cc = co / p_vol;
                                        let rem_p = co % p_vol;
                                        let s1 = rem_p / (sh * sw);
                                        let s2 = (rem_p / sw) % sh;
                                        let s3 = rem_p % sw;
                                        let c_idx = (((bi * pad_t + (ot * st + s1)) * cur_h
                                            + (oy * sh + s2))
                                            * cur_w
                                            + (ox * sw + s3))
                                            * conv_c
                                            + cc;
                                        let mut g_sum = 0.0f32;
                                        for g in 0..group_sz {
                                            let flat_ch = co * group_sz + g;
                                            let sc = flat_ch / p_vol;
                                            let sr = flat_ch % p_vol;
                                            let ds1 = sr / (sh * sw);
                                            let ds2 = (sr / sw) % sh;
                                            let ds3 = sr % sw;
                                            let s_idx = (((bi * pad_t + (ot * st + ds1)) * cur_h
                                                + (oy * sh + ds2))
                                                * cur_w
                                                + (ox * sw + ds3))
                                                * (*in_c)
                                                + sc;
                                            g_sum += bf16::from_bits(x_pad[s_idx]).to_f32();
                                        }
                                        let val = bf16::from_bits(conv_res[c_idx]).to_f32()
                                            + g_sum * inv_g;
                                        dst[co] = bf16::from_f32(val).to_bits();
                                    }
                                }
                            }
                        }
                    }
                    cur = next;
                    cur_t = next_t;
                    cur_h = next_h;
                    cur_w = next_w;
                }
            }
        }

        let tail = pixel_norm_silu_ndhwc_bf16(&cur, enc.conv_out.c_in, 1e-8);
        let raw_129 = exec_conv3d_ndhwc_tiled_gpu(
            &self.backend,
            &enc.conv_out,
            w_base,
            &tail,
            b,
            cur_t,
            cur_h,
            cur_w,
            TemporalPad3d::CausalRepeatFirst,
            &im2col_vmm,
            &out_vmm,
        )?;

        let out_c = enc.conv_out.c_out;
        let mut z_out = vec![0.0f32; b * 128 * cur_t * cur_h * cur_w];
        for bi in 0..b {
            for ti in 0..cur_t {
                for yi in 0..cur_h {
                    for xi in 0..cur_w {
                        let src_base = (((bi * cur_t + ti) * cur_h + yi) * cur_w + xi) * out_c;
                        for ci in 0..128 {
                            let m = bf16::from_bits(raw_129[src_base + ci]).to_f32();
                            z_out[(((bi * 128 + ci) * cur_t + ti) * cur_h + yi) * cur_w + xi] =
                                (m - self.latent_mean[ci]) / self.latent_std[ci];
                        }
                    }
                }
            }
        }
        Ok(z_out)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "ltx_video_vae",
            self.weights_vmm.len_bytes(),
            scratch_estimate_bytes.max(self.scratch_cap),
            Vec::new(),
        )
    }
}

impl ParkableStage for LtxVideoVaeEngine {
    fn stage_name(&self) -> &str {
        "ltx_video_vae"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let mut freed = 0usize;
        if let Some(ws) = self.scratch_vmm.take() {
            freed += ws.mapped_bytes();
            self.scratch_cap = 0;
        }
        freed += park_vmm_with_mirror(
            &self.backend,
            &mut self.weights_vmm,
            &mut self.weights_mirror,
        )?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.weights_vmm.mapped_bytes());
        }
        let mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.weights_mirror)?;
        self.parked = false;
        Ok(mapped)
    }
}

// ============================================================================
// 2. `LtxLatentUpscalerEngine` (Spatial `2x` & Temporal `2x`)
// ============================================================================

#[derive(Debug, Clone)]
struct LtxUpscalerResBlock {
    conv1: Conv3dNdhwcSpec,
    norm1: GroupNormSpec,
    conv2: Conv3dNdhwcSpec,
    norm2: GroupNormSpec,
}

#[derive(Debug, Clone)]
enum LtxMidUpsampler {
    Spatial2x(Conv2dNhwcSpec),
    Temporal2x(Conv3dNdhwcSpec),
}

pub struct LtxLatentUpscalerEngine {
    backend: Arc<CudaBackend>,
    initial_conv: Conv3dNdhwcSpec,
    initial_norm: GroupNormSpec,
    pre_blocks: Vec<LtxUpscalerResBlock>,
    mid: LtxMidUpsampler,
    post_blocks: Vec<LtxUpscalerResBlock>,
    final_conv: Conv3dNdhwcSpec,
    weights_vmm: VmmAllocation,
    weights_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,
}

impl LtxLatentUpscalerEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        let mut builder = BlobBuilder::with_capacity(256 << 20);

        let initial_conv = pack_conv3d_ndhwc_bf16(&st, "initial_conv", &mut builder)?;
        let initial_norm = pack_groupnorm_f32(&st, "initial_norm", 32, 1e-5, &mut builder)?;

        let pack_rb_list =
            |list_name: &str, b: &mut BlobBuilder| -> Result<Vec<LtxUpscalerResBlock>> {
                let mut out = Vec::new();
                let mut i = 0usize;
                while st.contains(&format!("{list_name}.{i}.conv1.weight")) {
                    let p = format!("{list_name}.{i}");
                    out.push(LtxUpscalerResBlock {
                        conv1: pack_conv3d_ndhwc_bf16(&st, &format!("{p}.conv1"), b)?,
                        norm1: pack_groupnorm_f32(&st, &format!("{p}.norm1"), 32, 1e-5, b)?,
                        conv2: pack_conv3d_ndhwc_bf16(&st, &format!("{p}.conv2"), b)?,
                        norm2: pack_groupnorm_f32(&st, &format!("{p}.norm2"), 32, 1e-5, b)?,
                    });
                    i += 1;
                }
                Ok(out)
            };

        let pre_blocks = pack_rb_list("res_blocks", &mut builder)?;
        let up_pfx = if st.contains("upsampler.0.weight") {
            "upsampler.0"
        } else if st.contains("upsampler.conv.weight") {
            "upsampler.conv"
        } else {
            bail!("Missing upsampler.0.weight / upsampler.conv.weight in LTX latent upscaler");
        };
        let up_meta = st.meta(&format!("{up_pfx}.weight"))?;
        let mid = if up_meta.shape.len() == 4 {
            LtxMidUpsampler::Spatial2x(pack_conv2d_nhwc_bf16(&st, up_pfx, &mut builder)?)
        } else {
            LtxMidUpsampler::Temporal2x(pack_conv3d_ndhwc_bf16(&st, up_pfx, &mut builder)?)
        };
        let post_blocks = pack_rb_list("post_upsample_res_blocks", &mut builder)?;
        let final_conv = pack_conv3d_ndhwc_bf16(&st, "final_conv", &mut builder)?;

        let weights_vmm = upload_blob_vmm(backend, &st, builder)?;
        let weights_mirror = None;

        Ok(Self {
            backend: Arc::clone(backend),
            initial_conv,
            initial_norm,
            pre_blocks,
            mid,
            post_blocks,
            final_conv,
            weights_vmm,
            weights_mirror,
            parked: false,
        })
    }

    pub fn is_temporal(&self) -> bool {
        matches!(self.mid, LtxMidUpsampler::Temporal2x(_))
    }

    /// Upscales normalized `[B, 128, F, H, W]` LTX latents (`(F, 2*H, 2*W)` for spatial `2x`,
    /// `(2*F - 1, H, W)` for temporal `2x`), wrapping `video_vae` `(latent_mean, latent_std)`.
    pub fn upscale_host_f32(
        &mut self,
        z_bcthw: &[f32],
        b: usize,
        f_in: usize,
        h_in: usize,
        w_in: usize,
        latent_stats: Option<(&[f32; 128], &[f32; 128])>,
    ) -> Result<(Vec<f32>, [usize; 5])> {
        if z_bcthw.len() != b * 128 * f_in * h_in * w_in {
            bail!("LtxLatentUpscalerEngine input len mismatch");
        }
        if self.parked {
            self.resume_on_gpu(0)?;
        }

        let mut cur = vec![0u16; b * f_in * h_in * w_in * 128];
        for bi in 0..b {
            for ti in 0..f_in {
                for y in 0..h_in {
                    for x in 0..w_in {
                        let dst_base = (((bi * f_in + ti) * h_in + y) * w_in + x) * 128;
                        for ci in 0..128 {
                            let mut v =
                                z_bcthw[(((bi * 128 + ci) * f_in + ti) * h_in + y) * w_in + x];
                            if let Some((mean, std)) = latent_stats {
                                v = v * std[ci] + mean[ci];
                            }
                            cur[dst_base + ci] = bf16::from_f32(v).to_bits();
                        }
                    }
                }
            }
        }

        let (f_out, h_out, w_out) = if self.is_temporal() {
            ((2 * f_in).saturating_sub(1).max(1), h_in, w_in)
        } else {
            (f_in, h_in * 2, w_in * 2)
        };
        let max_vox = (b * f_out * h_out * w_out).max(b * f_in * h_in * w_in);
        let im2col_vmm = VmmAllocation::alloc(&self.backend, IM2COL_TILE_CAP_BYTES)?;
        let out_vmm = VmmAllocation::alloc(&self.backend, (max_vox * 4096 * 2).max(16 << 20))?;
        let gn_vmm = VmmAllocation::alloc(&self.backend, (max_vox * 1024 * 2).max(4 << 20))?;
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let stream = self.backend.compute_stream();

        let run_gn = |buf: &[u16],
                      gn: &GroupNormSpec,
                      n_b: usize,
                      fhw: usize,
                      apply_silu: bool|
         -> Result<Vec<u16>> {
            out_vmm.copy_from_host_async(0, bytemuck::cast_slice::<_, u8>(buf), stream)?;
            unsafe {
                dk_groupnorm_silu_nhwc_bf16(
                    out_vmm.as_ptr(),
                    w_base.add(gn.w_f32_off) as *const f32,
                    w_base.add(gn.b_f32_off) as *const f32,
                    gn_vmm.ptr_offset(0),
                    n_b as i32,
                    fhw as i32,
                    gn.channels as i32,
                    gn.num_groups as i32,
                    gn.eps,
                    i32::from(apply_silu),
                    stream,
                );
            }
            let mut dst = vec![0u16; buf.len()];
            gn_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut::<_, u8>(&mut dst), stream)?;
            self.backend.sync_compute()?;
            Ok(dst)
        };

        let run_resblocks = |mut x: Vec<u16>,
                             blocks: &[LtxUpscalerResBlock],
                             ft: usize,
                             ht: usize,
                             wt: usize|
         -> Result<Vec<u16>> {
            for rb in blocks {
                let c1 = exec_conv3d_ndhwc_tiled_gpu(
                    &self.backend,
                    &rb.conv1,
                    w_base,
                    &x,
                    b,
                    ft,
                    ht,
                    wt,
                    TemporalPad3d::ZeroSymmetric,
                    &im2col_vmm,
                    &out_vmm,
                )?;
                let h1 = run_gn(&c1, &rb.norm1, b, ft * ht * wt, true)?;
                let c2 = exec_conv3d_ndhwc_tiled_gpu(
                    &self.backend,
                    &rb.conv2,
                    w_base,
                    &h1,
                    b,
                    ft,
                    ht,
                    wt,
                    TemporalPad3d::ZeroSymmetric,
                    &im2col_vmm,
                    &out_vmm,
                )?;
                let mut h2 = run_gn(&c2, &rb.norm2, b, ft * ht * wt, false)?;
                h2.par_iter_mut().zip(x.par_iter()).for_each(|(d, &r)| {
                    let s = bf16::from_bits(*d).to_f32() + bf16::from_bits(r).to_f32();
                    *d = bf16::from_f32(s / (1.0f32 + (-s).exp())).to_bits();
                });
                x = h2;
            }
            Ok(x)
        };

        cur = exec_conv3d_ndhwc_tiled_gpu(
            &self.backend,
            &self.initial_conv,
            w_base,
            &cur,
            b,
            f_in,
            h_in,
            w_in,
            TemporalPad3d::ZeroSymmetric,
            &im2col_vmm,
            &out_vmm,
        )?;
        cur = run_gn(&cur, &self.initial_norm, b, f_in * h_in * w_in, true)?;
        cur = run_resblocks(cur, &self.pre_blocks, f_in, h_in, w_in)?;

        cur = match &self.mid {
            LtxMidUpsampler::Spatial2x(c2d) => {
                gn_vmm.copy_from_host_async(0, bytemuck::cast_slice::<_, u8>(&cur), stream)?;
                unsafe {
                    exec_conv2d_nhwc_bf16(
                        &self.backend,
                        c2d,
                        w_base,
                        gn_vmm.as_ptr(),
                        im2col_vmm.ptr_offset(0),
                        out_vmm.ptr_offset(0),
                        std::ptr::null(),
                        0.0,
                        b * f_in,
                        h_in,
                        w_in,
                        h_in,
                        w_in,
                        1,
                        1,
                        1,
                        1,
                    )?;
                }
                let mut raw4096 = vec![0u16; b * f_in * h_in * w_in * 4096];
                out_vmm.copy_to_host_async(
                    0,
                    bytemuck::cast_slice_mut::<_, u8>(&mut raw4096),
                    stream,
                )?;
                self.backend.sync_compute()?;
                // PixelShuffle(2): `[BF, H, W, 1024 * 2 * 2]` -> `[BF, 2*H, 2*W, 1024]`
                let mut shuf = vec![0u16; b * f_in * h_out * w_out * 1024];
                for bf in 0..(b * f_in) {
                    for y in 0..h_in {
                        for x in 0..w_in {
                            let src = &raw4096[((bf * h_in + y) * w_in + x) * 4096
                                ..((bf * h_in + y) * w_in + x + 1) * 4096];
                            for co in 0..1024 {
                                for sy in 0..2 {
                                    for sx in 0..2 {
                                        let ch = (co * 2 + sy) * 2 + sx;
                                        shuf[(((bf * h_out + (2 * y + sy)) * w_out
                                            + (2 * x + sx))
                                            * 1024)
                                            + co] = src[ch];
                                    }
                                }
                            }
                        }
                    }
                }
                shuf
            }
            LtxMidUpsampler::Temporal2x(c3d) => {
                let raw2048 = exec_conv3d_ndhwc_tiled_gpu(
                    &self.backend,
                    c3d,
                    w_base,
                    &cur,
                    b,
                    f_in,
                    h_in,
                    w_in,
                    TemporalPad3d::ZeroSymmetric,
                    &im2col_vmm,
                    &out_vmm,
                )?;
                // Rearrange `"b f h w (c 2) -> b (f 2) h w c"` and drop frame 0 (`[:, 1:]`)!
                let mut shuf = vec![0u16; b * f_out * h_in * w_in * 1024];
                for bi in 0..b {
                    for ti in 0..f_in {
                        for st_i in 0..2 {
                            let ot_raw = ti * 2 + st_i;
                            if ot_raw == 0 && f_in * 2 > 1 {
                                continue;
                            }
                            let ot = if f_in * 2 > 1 { ot_raw - 1 } else { 0 };
                            for pix in 0..(h_in * w_in) {
                                let src = &raw2048[((bi * f_in + ti) * (h_in * w_in) + pix) * 2048
                                    ..((bi * f_in + ti) * (h_in * w_in) + pix + 1) * 2048];
                                let dst = &mut shuf[((bi * f_out + ot) * (h_in * w_in) + pix) * 1024
                                    ..((bi * f_out + ot) * (h_in * w_in) + pix + 1) * 1024];
                                for co in 0..1024 {
                                    dst[co] = src[co * 2 + st_i];
                                }
                            }
                        }
                    }
                }
                shuf
            }
        };

        cur = run_resblocks(cur, &self.post_blocks, f_out, h_out, w_out)?;
        let z_raw = exec_conv3d_ndhwc_tiled_gpu(
            &self.backend,
            &self.final_conv,
            w_base,
            &cur,
            b,
            f_out,
            h_out,
            w_out,
            TemporalPad3d::ZeroSymmetric,
            &im2col_vmm,
            &out_vmm,
        )?;

        let mut z_out = vec![0.0f32; b * 128 * f_out * h_out * w_out];
        for bi in 0..b {
            for ti in 0..f_out {
                for y in 0..h_out {
                    for x in 0..w_out {
                        let src_base = (((bi * f_out + ti) * h_out + y) * w_out + x) * 128;
                        for ci in 0..128 {
                            let mut v = bf16::from_bits(z_raw[src_base + ci]).to_f32();
                            if let Some((mean, std)) = latent_stats {
                                v = (v - mean[ci]) / std[ci];
                            }
                            z_out[(((bi * 128 + ci) * f_out + ti) * h_out + y) * w_out + x] = v;
                        }
                    }
                }
            }
        }
        Ok((z_out, [b, 128, f_out, h_out, w_out]))
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "ltx_latent_upscaler",
            self.weights_vmm.len_bytes(),
            scratch_estimate_bytes,
            Vec::new(),
        )
    }
}

impl ParkableStage for LtxLatentUpscalerEngine {
    fn stage_name(&self) -> &str {
        "ltx_latent_upscaler"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let freed = park_vmm_with_mirror(
            &self.backend,
            &mut self.weights_vmm,
            &mut self.weights_mirror,
        )?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.weights_vmm.mapped_bytes());
        }
        let mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.weights_mirror)?;
        self.parked = false;
        Ok(mapped)
    }
}

// ============================================================================
// 3. `LtxAudioVaeEngine` (`CausalAudioAutoencoder` + `VocoderWithBWE` 48 kHz)
// ============================================================================

#[derive(Debug, Clone)]
struct LtxAudioRes2dSpec {
    in_c: usize,
    out_c: usize,
    conv1: Conv2dNhwcSpec,
    conv2: Conv2dNhwcSpec,
    shortcut: Option<Conv2dNhwcSpec>,
}

#[derive(Debug, Clone)]
struct LtxAudioVae2dSpec {
    mean_of_means: [f32; 128],
    std_of_means: [f32; 128],
    dec_conv_in: Conv2dNhwcSpec,
    dec_mid1: LtxAudioRes2dSpec,
    dec_mid2: LtxAudioRes2dSpec,
    /// Ordered in execution order `up.2 -> up.1 -> up.0`.
    dec_ups: Vec<(Vec<LtxAudioRes2dSpec>, Option<Conv2dNhwcSpec>)>,
    dec_conv_out: Conv2dNhwcSpec,
    enc: Option<LtxAudioEnc2dSpec>,
}

#[derive(Debug, Clone)]
struct LtxAudioEnc2dSpec {
    conv_in: Conv2dNhwcSpec,
    downs: Vec<(Vec<LtxAudioRes2dSpec>, Option<Conv2dNhwcSpec>)>,
    mid1: LtxAudioRes2dSpec,
    mid2: LtxAudioRes2dSpec,
    conv_out: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
struct VocoderSnakeAct1dSpec {
    alpha_f32_off: usize,
    beta_f32_off: usize,
    up_filter_exp_off: usize, // [ch, 1, k_up]
    up_k: usize,
    down_filter_exp_off: usize, // [ch, 1, k_down]
    down_k: usize,
}

#[derive(Debug, Clone)]
struct VocoderAmpBlock1Spec {
    ch: usize,
    k: usize,
    convs1: [(usize, usize); 3],
    convs2: [(usize, usize); 3],
    acts1: [VocoderSnakeAct1dSpec; 3],
    acts2: [VocoderSnakeAct1dSpec; 3],
}

#[derive(Debug, Clone)]
struct BigVGanStageSpec {
    rate: usize,
    kernel: usize,
    in_ch: usize,
    out_ch: usize,
    up_w_off: usize,
    up_b_off: usize,
    resblocks: [VocoderAmpBlock1Spec; 3],
}

#[derive(Debug, Clone)]
struct BigVGanNetSpec {
    conv_pre_w: usize,
    conv_pre_b: usize,
    initial_ch: usize,
    stages: Vec<BigVGanStageSpec>,
    final_ch: usize,
    act_post: VocoderSnakeAct1dSpec,
    conv_post_w: usize,
    conv_post_b: Option<usize>,
}

#[derive(Debug, Clone)]
struct VocoderBweSpec {
    base_16k: BigVGanNetSpec,
    bwe_48k: Option<BigVGanNetSpec>,
    stft_forward_basis_off: Option<usize>,   // [514, 1, 512]
    mel_basis: Option<Vec<f32>>,             // [64, 257]
    resampler_filter_exp_off: Option<usize>, // [2, 1, 43]
    resampler_k: usize,
}

fn pack_audio_res2d(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<LtxAudioRes2dSpec> {
    let conv1 = pack_conv2d_audio_bf16(st, &format!("{prefix}.conv1"), builder)?;
    let conv2 = pack_conv2d_audio_bf16(st, &format!("{prefix}.conv2"), builder)?;
    let shortcut = if has_conv_pfx(st, &format!("{prefix}.nin_shortcut")) {
        Some(pack_conv2d_audio_bf16(
            st,
            &format!("{prefix}.nin_shortcut"),
            builder,
        )?)
    } else {
        None
    };
    Ok(LtxAudioRes2dSpec {
        in_c: conv1.c_in,
        out_c: conv2.c_out,
        conv1,
        conv2,
        shortcut,
    })
}

fn pack_vocoder_snake_act1d(
    st: &SafetensorsFile,
    pfx: &str,
    ch: usize,
    b: &mut BlobBuilder,
) -> Result<VocoderSnakeAct1dSpec> {
    let alpha_key = if st.contains(&format!("{pfx}.act.alpha")) {
        format!("{pfx}.act.alpha")
    } else {
        format!("{pfx}.alpha")
    };
    let beta_key = if st.contains(&format!("{pfx}.act.beta")) {
        format!("{pfx}.act.beta")
    } else {
        format!("{pfx}.beta")
    };
    let alpha_f32_off = b.push_pod(&st.read_f32_vec(&alpha_key)?);
    let beta_f32_off = b.push_pod(&st.read_f32_vec(&beta_key)?);

    let up_f = st.read_f32_vec(&format!("{pfx}.upsample.filter"))?;
    let up_k = up_f.len();
    let mut up_exp = Vec::with_capacity(ch * up_k);
    for _ in 0..ch {
        up_exp.extend_from_slice(&up_f);
    }
    let up_filter_exp_off = b.push_pod(&up_exp);

    let down_key = if st.contains(&format!("{pfx}.downsample.lowpass.filter")) {
        format!("{pfx}.downsample.lowpass.filter")
    } else {
        format!("{pfx}.downsample.filter")
    };
    let down_f = st.read_f32_vec(&down_key)?;
    let down_k = down_f.len();
    let mut down_exp = Vec::with_capacity(ch * down_k);
    for _ in 0..ch {
        down_exp.extend_from_slice(&down_f);
    }
    let down_filter_exp_off = b.push_pod(&down_exp);

    Ok(VocoderSnakeAct1dSpec {
        alpha_f32_off,
        beta_f32_off,
        up_filter_exp_off,
        up_k,
        down_filter_exp_off,
        down_k,
    })
}

fn pack_bigvgan_net(
    st: &SafetensorsFile,
    pfx: &str,
    b: &mut BlobBuilder,
) -> Result<BigVGanNetSpec> {
    let pre_meta = st.meta(&format!("{pfx}.conv_pre.weight"))?;
    let initial_ch = pre_meta.shape[0];
    let conv_pre_w = b.push_pod(&st.read_f32_vec(&format!("{pfx}.conv_pre.weight"))?);
    let conv_pre_b = b.push_pod(&st.read_f32_vec(&format!("{pfx}.conv_pre.bias"))?);

    let mut stages = Vec::new();
    let mut cur_ch = initial_ch;
    let mut i = 0usize;
    loop {
        let up_pfx = if st.contains(&format!("{pfx}.ups.{i}.0.weight")) {
            format!("{pfx}.ups.{i}.0")
        } else if st.contains(&format!("{pfx}.ups.{i}.weight")) {
            format!("{pfx}.ups.{i}")
        } else {
            break;
        };
        let up_w_key = format!("{up_pfx}.weight");
        let up_meta = st.meta(&up_w_key)?;
        // ConvTranspose1d weight: `[in_ch, out_ch, K]`; `stride = K / 2` (or `5` when `K == 11`, `6` when `K == 12`)
        let out_ch = up_meta.shape[1];
        let kernel = up_meta.shape[2];
        let rate = match kernel {
            12 => 6,
            11 | 10 | 9 => 5,
            4 => 2,
            other => other / 2,
        };
        let up_w_off = b.push_pod(&st.read_f32_vec(&up_w_key)?);
        let up_b_off = b.push_pod(&st.read_f32_vec(&format!("{up_pfx}.bias"))?);

        let res_ks = [3usize, 7, 11];
        let mut rbs_vec = Vec::with_capacity(3);
        for (j, &rk) in res_ks.iter().enumerate() {
            let r_idx = 3 * i + j;
            let rp = format!("{pfx}.resblocks.{r_idx}");
            let mut convs1 = [(0usize, 0usize); 3];
            let mut convs2 = [(0usize, 0usize); 3];
            for d_i in 0..3 {
                convs1[d_i] = (
                    b.push_pod(&st.read_f32_vec(&format!("{rp}.convs1.{d_i}.weight"))?),
                    b.push_pod(&st.read_f32_vec(&format!("{rp}.convs1.{d_i}.bias"))?),
                );
                convs2[d_i] = (
                    b.push_pod(&st.read_f32_vec(&format!("{rp}.convs2.{d_i}.weight"))?),
                    b.push_pod(&st.read_f32_vec(&format!("{rp}.convs2.{d_i}.bias"))?),
                );
            }
            let act_pfx = |idx: usize| {
                if st.contains(&format!("{rp}.activations.{idx}.act.alpha"))
                    || st.contains(&format!("{rp}.activations.{idx}.alpha"))
                {
                    format!("{rp}.activations.{idx}")
                } else if idx % 2 == 0 {
                    format!("{rp}.acts1.{}", idx / 2)
                } else {
                    format!("{rp}.acts2.{}", idx / 2)
                }
            };
            let acts1 = [
                pack_vocoder_snake_act1d(st, &act_pfx(0), out_ch, b)?,
                pack_vocoder_snake_act1d(st, &act_pfx(2), out_ch, b)?,
                pack_vocoder_snake_act1d(st, &act_pfx(4), out_ch, b)?,
            ];
            let acts2 = [
                pack_vocoder_snake_act1d(st, &act_pfx(1), out_ch, b)?,
                pack_vocoder_snake_act1d(st, &act_pfx(3), out_ch, b)?,
                pack_vocoder_snake_act1d(st, &act_pfx(5), out_ch, b)?,
            ];
            rbs_vec.push(VocoderAmpBlock1Spec {
                ch: out_ch,
                k: rk,
                convs1,
                convs2,
                acts1,
                acts2,
            });
        }
        stages.push(BigVGanStageSpec {
            rate,
            kernel,
            in_ch: cur_ch,
            out_ch,
            up_w_off,
            up_b_off,
            resblocks: rbs_vec.try_into().ok().unwrap(),
        });
        cur_ch = out_ch;
        i += 1;
    }

    let post_act_pfx = if st.contains(&format!("{pfx}.act_post.act.alpha"))
        || st.contains(&format!("{pfx}.act_post.alpha"))
    {
        format!("{pfx}.act_post")
    } else {
        format!("{pfx}.activation_post")
    };
    let act_post = pack_vocoder_snake_act1d(st, &post_act_pfx, cur_ch, b)?;
    let conv_post_w = b.push_pod(&st.read_f32_vec(&format!("{pfx}.conv_post.weight"))?);
    let conv_post_b = if st.contains(&format!("{pfx}.conv_post.bias")) {
        Some(b.push_pod(&st.read_f32_vec(&format!("{pfx}.conv_post.bias"))?))
    } else {
        None
    };

    Ok(BigVGanNetSpec {
        conv_pre_w,
        conv_pre_b,
        initial_ch,
        stages,
        final_ch: cur_ch,
        act_post,
        conv_post_w,
        conv_post_b,
    })
}

pub struct LtxAudioDecodeResult {
    /// Planar stereo waveform `[B, 2, L_samples]` in `[-1, 1]`.
    pub waveform_planar: Vec<f32>,
    pub batch: usize,
    pub channels: usize,
    pub num_samples: usize,
    pub sample_rate: u32,
}

pub struct LtxAudioVaeEngine {
    backend: Arc<CudaBackend>,
    audio_vae: LtxAudioVae2dSpec,
    vocoder: Option<VocoderBweSpec>,
    weights_vmm: VmmAllocation,
    weights_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,
}

impl LtxAudioVaeEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let path = ckpt_path.as_ref();
        let st = SafetensorsFile::open(path)
            .with_context(|| format!("Failed to open LTX Audio VAE {:?}", path))?;
        let ap = if has_conv_pfx(&st, "audio_vae.decoder.conv_in") {
            "audio_vae."
        } else if has_conv_pfx(&st, "decoder.conv_in") {
            ""
        } else {
            bail!(
                "Missing audio_vae.decoder.conv_in.weight in {}",
                path.display()
            )
        };

        let mm = st.read_f32_vec(&format!("{ap}per_channel_statistics.mean-of-means"))?;
        let sm = st.read_f32_vec(&format!("{ap}per_channel_statistics.std-of-means"))?;
        if mm.len() != 128 || sm.len() != 128 {
            bail!("Expected 128-ch LTX Audio VAE statistics");
        }
        let mut mean_of_means = [0.0f32; 128];
        let mut std_of_means = [0.0f32; 128];
        mean_of_means.copy_from_slice(&mm);
        std_of_means.copy_from_slice(&sm);

        let mut builder = BlobBuilder::with_capacity(256 << 20);
        let dec_conv_in =
            pack_conv2d_audio_bf16(&st, &format!("{ap}decoder.conv_in"), &mut builder)?;
        let dec_mid1 = pack_audio_res2d(&st, &format!("{ap}decoder.mid.block_1"), &mut builder)?;
        let dec_mid2 = pack_audio_res2d(&st, &format!("{ap}decoder.mid.block_2"), &mut builder)?;

        let mut num_up = 0usize;
        while has_conv_pfx(&st, &format!("{ap}decoder.up.{num_up}.block.0.conv1")) {
            num_up += 1;
        }
        let mut dec_ups = Vec::with_capacity(num_up);
        for lvl in (0..num_up).rev() {
            let mut blks = Vec::new();
            let mut bi = 0usize;
            while has_conv_pfx(&st, &format!("{ap}decoder.up.{lvl}.block.{bi}.conv1")) {
                blks.push(pack_audio_res2d(
                    &st,
                    &format!("{ap}decoder.up.{lvl}.block.{bi}"),
                    &mut builder,
                )?);
                bi += 1;
            }
            let up_conv = if has_conv_pfx(&st, &format!("{ap}decoder.up.{lvl}.upsample.conv")) {
                Some(pack_conv2d_audio_bf16(
                    &st,
                    &format!("{ap}decoder.up.{lvl}.upsample.conv"),
                    &mut builder,
                )?)
            } else {
                None
            };
            dec_ups.push((blks, up_conv));
        }
        let dec_conv_out =
            pack_conv2d_audio_bf16(&st, &format!("{ap}decoder.conv_out"), &mut builder)?;

        let enc = if has_conv_pfx(&st, &format!("{ap}encoder.conv_in")) {
            let conv_in =
                pack_conv2d_audio_bf16(&st, &format!("{ap}encoder.conv_in"), &mut builder)?;
            let mut downs = Vec::new();
            let mut lvl = 0usize;
            while has_conv_pfx(&st, &format!("{ap}encoder.down.{lvl}.block.0.conv1")) {
                let mut blks = Vec::new();
                let mut bi = 0usize;
                while has_conv_pfx(&st, &format!("{ap}encoder.down.{lvl}.block.{bi}.conv1")) {
                    blks.push(pack_audio_res2d(
                        &st,
                        &format!("{ap}encoder.down.{lvl}.block.{bi}"),
                        &mut builder,
                    )?);
                    bi += 1;
                }
                let ds = if has_conv_pfx(&st, &format!("{ap}encoder.down.{lvl}.downsample.conv")) {
                    Some(pack_conv2d_audio_bf16(
                        &st,
                        &format!("{ap}encoder.down.{lvl}.downsample.conv"),
                        &mut builder,
                    )?)
                } else {
                    None
                };
                downs.push((blks, ds));
                lvl += 1;
            }
            let mid1 = pack_audio_res2d(&st, &format!("{ap}encoder.mid.block_1"), &mut builder)?;
            let mid2 = pack_audio_res2d(&st, &format!("{ap}encoder.mid.block_2"), &mut builder)?;
            let conv_out =
                pack_conv2d_audio_bf16(&st, &format!("{ap}encoder.conv_out"), &mut builder)?;
            Some(LtxAudioEnc2dSpec {
                conv_in,
                downs,
                mid1,
                mid2,
                conv_out,
            })
        } else {
            None
        };

        let vocoder = if st.contains("vocoder.vocoder.conv_pre.weight") {
            let base_16k = pack_bigvgan_net(&st, "vocoder.vocoder", &mut builder)?;
            let (bwe_48k, stft_off, mel_b, res_off, res_k) =
                if st.contains("vocoder.bwe_generator.conv_pre.weight") {
                    let bwe = pack_bigvgan_net(&st, "vocoder.bwe_generator", &mut builder)?;
                    let stft = builder
                        .push_pod(&st.read_f32_vec("vocoder.mel_stft.stft_fn.forward_basis")?);
                    let mb = st.read_f32_vec("vocoder.mel_stft.mel_basis")?;
                    let rf: Vec<f32> = if st.contains("vocoder.resampler.filter") {
                        st.read_f32_vec("vocoder.resampler.filter")?
                    } else {
                        // `UpSample1d(ratio=3, persistent=False, window_type="hann")` (`vocoder.py:94-108`)
                        let ratio = 3.0f64;
                        let rolloff = 0.99f64;
                        let lpf_w = 6.0f64;
                        let width = (lpf_w / rolloff).ceil() as usize; // 7
                        let ks = 2 * width * 3 + 1; // 43
                        let pi = std::f64::consts::PI;
                        (0..ks)
                            .map(|idx| {
                                let t = ((idx as f64) / ratio - (width as f64)) * rolloff;
                                let tc = t.clamp(-lpf_w, lpf_w);
                                let win = (tc * pi / lpf_w / 2.0).cos().powi(2);
                                let sinc = if t.abs() < 1e-12 {
                                    1.0
                                } else {
                                    (pi * t).sin() / (pi * t)
                                };
                                (sinc * win * rolloff / ratio) as f32
                            })
                            .collect()
                    };
                    let rk = rf.len();
                    let mut rf_exp = Vec::with_capacity(2 * rk);
                    rf_exp.extend_from_slice(&rf);
                    rf_exp.extend_from_slice(&rf);
                    let ro = builder.push_pod(&rf_exp);
                    (Some(bwe), Some(stft), Some(mb), Some(ro), rk)
                } else {
                    (None, None, None, None, 0)
                };
            Some(VocoderBweSpec {
                base_16k,
                bwe_48k,
                stft_forward_basis_off: stft_off,
                mel_basis: mel_b,
                resampler_filter_exp_off: res_off,
                resampler_k: res_k,
            })
        } else {
            None
        };

        let weights_vmm = upload_blob_vmm(backend, &st, builder)?;
        let weights_mirror = None;

        Ok(Self {
            backend: Arc::clone(backend),
            audio_vae: LtxAudioVae2dSpec {
                mean_of_means,
                std_of_means,
                dec_conv_in,
                dec_mid1,
                dec_mid2,
                dec_ups,
                dec_conv_out,
                enc,
            },
            vocoder,
            weights_vmm,
            weights_mirror,
            parked: false,
        })
    }

    /// Executes a 2D Causal Conv (`causality_axis = height = T_mel`: `pad = (left=1, right=1, top=2, bottom=0)` for `3x3`)
    /// by zero-padding `top = kh - 1` rows on GPU (`memset` + `d2d_copy` offset) and launching `exec_conv2d_nhwc_bf16(..., pad_top=0, pad_left=kw/2)`!
    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_causal_conv2d_mel_nhwc(
        backend: &CudaBackend,
        spec: &Conv2dNhwcSpec,
        w_base: *const u8,
        x_nhwc: *const c_void, // [B, T, F, C_in]
        pad_buf: *mut c_void,  // >= [B, T + kh - 1, F + 1, C_in]
        im2col_buf: *mut c_void,
        out_nhwc: *mut c_void,
        resid_nhwc: *const c_void,
        resid_scale: f32,
        b: usize,
        t_in: usize,
        f_in: usize,
        stride: usize,
    ) -> Result<(usize, usize)> {
        let stream = backend.compute_stream();
        let _ = stream;
        if spec.kh == 1 && spec.kw == 1 && stride == 1 {
            exec_conv2d_nhwc_bf16(
                backend,
                spec,
                w_base,
                x_nhwc,
                im2col_buf,
                out_nhwc,
                resid_nhwc,
                resid_scale,
                b,
                t_in,
                f_in,
                t_in,
                f_in,
                1,
                1,
                0,
                0,
            )?;
            return Ok((t_in, f_in));
        }

        // For `stride == 1`: `pad = (left=1, right=1, top=2, bottom=0)` -> `t_pad = t_in + 2`, `pad_left = 1`!
        // For `stride == 2` (`Downsample2D`): `pad = (left=0, right=1, top=2, bottom=0)` -> `t_pad = t_in + 2`, `pad_left = 0`!
        let top_pad = spec.kh - 1;
        let t_pad = t_in + top_pad;
        let row_bytes = f_in * spec.c_in * 2;
        dinkster_hal::memset_async(pad_buf, 0, b * t_pad * row_bytes, stream)?;
        for bi in 0..b {
            let dst = (pad_buf as *mut u8).add((bi * t_pad + top_pad) * row_bytes) as *mut c_void;
            let src = (x_nhwc as *const u8).add(bi * t_in * row_bytes) as *const c_void;
            dinkster_hal::d2d_copy_async(dst, src, t_in * row_bytes, stream)?;
        }

        let (t_out, f_out, pad_left) = if stride == 2 {
            (t_in / 2, f_in / 2, 0i32)
        } else {
            (t_in, f_in, (spec.kw / 2) as i32)
        };
        exec_conv2d_nhwc_bf16(
            backend,
            spec,
            w_base,
            pad_buf,
            im2col_buf,
            out_nhwc,
            resid_nhwc,
            resid_scale,
            b,
            t_pad,
            f_in,
            t_out,
            f_out,
            stride,
            stride,
            0,
            pad_left,
        )?;
        Ok((t_out, f_out))
    }

    unsafe fn pixel_norm_silu_gpu_via_host(
        backend: &CudaBackend,
        src_bf16: *const c_void,
        dst_bf16: *mut c_void,
        elems: usize,
        c: usize,
    ) -> Result<()> {
        let stream = backend.compute_stream();
        let _ = stream;
        let mut h = vec![0u16; elems];
        backend.d2h_copy_sync(
            std::slice::from_raw_parts_mut(
                (bytemuck::cast_slice_mut::<_, u8>(&mut h).as_mut_ptr() as *mut c_void) as *mut u8,
                elems * 2,
            ),
            src_bf16,
        )?;
        backend.sync_compute()?;
        let normed = pixel_norm_silu_ndhwc_bf16(&h, c, 1e-6);
        backend.h2d_copy_sync(
            dst_bf16,
            std::slice::from_raw_parts(
                (bytemuck::cast_slice::<_, u8>(&normed).as_ptr() as *const c_void) as *const u8,
                elems * 2,
            ),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_audio_res2d(
        backend: &CudaBackend,
        rb: &LtxAudioRes2dSpec,
        w_base: *const u8,
        x_in: *const c_void,
        tmp1: *mut c_void,
        tmp2: *mut c_void,
        pad_buf: *mut c_void,
        im2col: *mut c_void,
        out: *mut c_void,
        b: usize,
        t: usize,
        f: usize,
    ) -> Result<()> {
        Self::pixel_norm_silu_gpu_via_host(backend, x_in, tmp1, b * t * f * rb.in_c, rb.in_c)?;
        Self::exec_causal_conv2d_mel_nhwc(
            backend,
            &rb.conv1,
            w_base,
            tmp1,
            pad_buf,
            im2col,
            tmp2,
            std::ptr::null(),
            0.0,
            b,
            t,
            f,
            1,
        )?;
        Self::pixel_norm_silu_gpu_via_host(backend, tmp2, tmp1, b * t * f * rb.out_c, rb.out_c)?;
        let skip_ptr = if let Some(sc) = &rb.shortcut {
            Self::exec_causal_conv2d_mel_nhwc(
                backend,
                sc,
                w_base,
                x_in,
                pad_buf,
                im2col,
                tmp2,
                std::ptr::null(),
                0.0,
                b,
                t,
                f,
                1,
            )?;
            tmp2 as *const c_void
        } else {
            x_in
        };
        Self::exec_causal_conv2d_mel_nhwc(
            backend, &rb.conv2, w_base, tmp1, pad_buf, im2col, out, skip_ptr, 1.0, b, t, f, 1,
        )?;
        Ok(())
    }

    /// Decodes `[B, 8, T_lat, 16]` (or `[B, T_lat, 128]`) LTX audio latents into `[B, 2, T_lat*4 - 3, 64]` log-mel.
    pub fn decode_mel_host_f32(
        &mut self,
        z_audio: &[f32],
        b: usize,
        t_lat: usize,
        is_packed_bt128: bool,
    ) -> Result<(Vec<f32>, [usize; 4])> {
        if z_audio.len() != b * t_lat * 128 {
            bail!(
                "LtxAudioVaeEngine::decode_mel_host_f32 expected {} floats, got {}",
                b * t_lat * 128,
                z_audio.len()
            );
        }
        if self.parked {
            self.resume_on_gpu(0)?;
        }

        // Un-normalize via `AudioPatchifier` `[B, T_lat, (C=8, F=16)]` -> `[B, 8, T_lat, 16]`
        let mut z_nchw = vec![0.0f32; b * 8 * t_lat * 16];
        for bi in 0..b {
            for ti in 0..t_lat {
                for ci in 0..8 {
                    for fi in 0..16 {
                        let ch128 = ci * 16 + fi;
                        let raw = if is_packed_bt128 {
                            z_audio[(bi * t_lat + ti) * 128 + ch128]
                        } else {
                            z_audio[(((bi * 8 + ci) * t_lat + ti) * 16) + fi]
                        };
                        let unnorm = raw * self.audio_vae.std_of_means[ch128]
                            + self.audio_vae.mean_of_means[ch128];
                        z_nchw[(((bi * 8 + ci) * t_lat + ti) * 16) + fi] = unnorm;
                    }
                }
            }
        }

        let max_t = (t_lat * 4 + 8).max(16);
        let max_f = 64usize;
        let slot_bytes = ((b * max_t * max_f * 512 * 2) + 4095) & !4095;
        let ws = VmmAllocation::alloc(
            &self.backend,
            slot_bytes * 5 + IM2COL_TILE_CAP_BYTES + (b * 8 * max_t * max_f * 4),
        )?;
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();
        let _ = stream;
        let w_base = self.weights_vmm.as_ptr() as *const u8;

        let target_t = (t_lat * 4).saturating_sub(3).max(1);
        let mel_out = unsafe {
            let mut cur = ws.ptr_offset(0);
            let mut nxt = ws.ptr_offset(slot_bytes);
            let tmp1 = ws.ptr_offset(slot_bytes * 2);
            let tmp2 = ws.ptr_offset(slot_bytes * 3);
            let pad_buf = ws.ptr_offset(slot_bytes * 4);
            let im2col = ws.ptr_offset(slot_bytes * 5);
            let io_f32 = ws.ptr_offset(slot_bytes * 5 + IM2COL_TILE_CAP_BYTES);

            backend.h2d_copy_sync(
                io_f32,
                std::slice::from_raw_parts(
                    (bytemuck::cast_slice::<_, u8>(&z_nchw).as_ptr() as *const c_void) as *const u8,
                    z_nchw.len() * 4,
                ),
            )?;
            let mut cur_t = t_lat;
            let mut cur_f = 16usize;
            dk_nchw_to_nhwc_bf16(io_f32, cur, b as i32, 8, (cur_t * cur_f) as i32, 0, stream);

            Self::exec_causal_conv2d_mel_nhwc(
                &backend,
                &self.audio_vae.dec_conv_in,
                w_base,
                cur,
                pad_buf,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b,
                cur_t,
                cur_f,
                1,
            )?;
            std::mem::swap(&mut cur, &mut nxt);

            Self::exec_audio_res2d(
                &backend,
                &self.audio_vae.dec_mid1,
                w_base,
                cur,
                tmp1,
                tmp2,
                pad_buf,
                im2col,
                nxt,
                b,
                cur_t,
                cur_f,
            )?;
            std::mem::swap(&mut cur, &mut nxt);
            Self::exec_audio_res2d(
                &backend,
                &self.audio_vae.dec_mid2,
                w_base,
                cur,
                tmp1,
                tmp2,
                pad_buf,
                im2col,
                nxt,
                b,
                cur_t,
                cur_f,
            )?;
            std::mem::swap(&mut cur, &mut nxt);

            for (blks, up_opt) in &self.audio_vae.dec_ups {
                for rb in blks {
                    Self::exec_audio_res2d(
                        &backend, rb, w_base, cur, tmp1, tmp2, pad_buf, im2col, nxt, b, cur_t,
                        cur_f,
                    )?;
                    std::mem::swap(&mut cur, &mut nxt);
                }
                if let Some(up_c) = up_opt {
                    dk_upsample2x_nearest_nhwc_bf16(
                        cur,
                        tmp1,
                        b as i32,
                        cur_t as i32,
                        cur_f as i32,
                        up_c.c_in as i32,
                        stream,
                    );
                    let up_t = cur_t * 2;
                    let up_f = cur_f * 2;
                    Self::exec_causal_conv2d_mel_nhwc(
                        &backend,
                        up_c,
                        w_base,
                        tmp1,
                        pad_buf,
                        im2col,
                        nxt,
                        std::ptr::null(),
                        0.0,
                        b,
                        up_t,
                        up_f,
                        1,
                    )?;
                    // Drop first causal time frame `h[:, :, 1:, :]`!
                    let next_t = (up_t - 1).max(1);
                    let row_bytes = up_f * up_c.c_out * 2;
                    let trim_off = usize::from(up_t > 1);
                    for bi in 0..b {
                        dinkster_hal::d2d_copy_async(
                            (cur as *mut u8).add(bi * next_t * row_bytes) as *mut c_void,
                            (nxt as *const u8).add((bi * up_t + trim_off) * row_bytes)
                                as *const c_void,
                            next_t * row_bytes,
                            stream,
                        )?;
                    }
                    cur_t = next_t;
                    cur_f = up_f;
                }
            }

            let c_last = self.audio_vae.dec_conv_out.c_in;
            Self::pixel_norm_silu_gpu_via_host(
                &backend,
                cur,
                tmp1,
                b * cur_t * cur_f * c_last,
                c_last,
            )?;
            Self::exec_causal_conv2d_mel_nhwc(
                &backend,
                &self.audio_vae.dec_conv_out,
                w_base,
                tmp1,
                pad_buf,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b,
                cur_t,
                cur_f,
                1,
            )?;
            dk_nhwc_bf16_to_nchw(nxt, io_f32, b as i32, 2, (cur_t * cur_f) as i32, 0, stream);
            let raw_elems = b * 2 * cur_t * cur_f;
            let mut raw = vec![0.0f32; raw_elems];
            backend.d2h_copy_sync(
                std::slice::from_raw_parts_mut(
                    (bytemuck::cast_slice_mut::<_, u8>(&mut raw).as_mut_ptr() as *mut c_void)
                        as *mut u8,
                    raw_elems * 4,
                ),
                io_f32,
            )?;
            backend.sync_compute()?;

            let mut adjusted = vec![0.0f32; b * 2 * target_t * 64];
            let copy_t = cur_t.min(target_t);
            let copy_f = cur_f.min(64);
            for bi in 0..b {
                for ch in 0..2 {
                    for ti in 0..copy_t {
                        for fi in 0..copy_f {
                            adjusted[(((bi * 2 + ch) * target_t + ti) * 64) + fi] =
                                raw[(((bi * 2 + ch) * cur_t + ti) * cur_f) + fi];
                        }
                    }
                }
            }
            adjusted
        };
        Ok((mel_out, [b, 2, target_t, 64]))
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_upsample1d_replicate_gpu(
        x_ptr: *const f32,      // [B, C, L]
        filter_exp: *const f32, // [C, 1, K]
        pad_buf: *mut f32,      // >= [B, C, L + 2*pad]
        full_buf: *mut f32,     // >= [B, C, (L + 2*pad - 1)*R + K]
        out_ptr: *mut f32,      // [B, C, L * R]
        b: usize,
        c: usize,
        lin: usize,
        ratio: usize,
        k: usize,
        backend: &CudaBackend,
        stream: *mut c_void,
    ) -> Result<()> {
        // Exact `UpSample1d` (`filter.py:53-76`):
        // `pad = K // R - 1`; `pad_left = pad * R + (K - R) // 2`;
        // `x_pad = F.pad(x, (pad, pad), mode="replicate")`;
        // `y_full = R * F.conv_transpose1d(x_pad, filter.expand(C,1,K), stride=R, padding=0, groups=C)`;
        // `out = y_full[..., pad_left : pad_left + L * R]`.
        let pad = (k / ratio).saturating_sub(1);
        let pad_left = pad * ratio + (k - ratio) / 2;
        let l_pad = lin + 2 * pad;
        let l_full = (l_pad - 1) * ratio + k;

        let mut host_in = vec![0.0f32; b * c * lin];
        backend.d2h_copy_sync(
            std::slice::from_raw_parts_mut(
                (host_in.as_mut_ptr() as *mut c_void) as *mut u8,
                host_in.len() * 4,
            ),
            x_ptr as *const c_void,
        )?;
        let mut host_pad = vec![0.0f32; b * c * l_pad];
        for bc in 0..(b * c) {
            let s = &host_in[bc * lin..(bc + 1) * lin];
            let d = &mut host_pad[bc * l_pad..(bc + 1) * l_pad];
            for p in 0..pad {
                d[p] = s[0];
            }
            d[pad..pad + lin].copy_from_slice(s);
            for p in 0..pad {
                d[pad + lin + p] = s[lin - 1];
            }
        }
        backend.h2d_copy_sync(
            pad_buf as *mut c_void,
            std::slice::from_raw_parts(
                (host_pad.as_ptr() as *const c_void) as *const u8,
                host_pad.len() * 4,
            ),
        )?;

        dk_conv_transpose1d_f32(
            pad_buf,
            filter_exp,
            std::ptr::null(),
            full_buf,
            b as i32,
            c as i32,
            l_pad as i32,
            c as i32,
            l_full as i32,
            k as i32,
            ratio as i32,
            0,
            c as i32,
            ratio as f32,
            stream,
        );

        let l_out = lin * ratio;
        for bc in 0..(b * c) {
            dinkster_hal::d2d_copy_async(
                out_ptr.add(bc * l_out) as *mut c_void,
                full_buf.add(bc * l_full + pad_left) as *const c_void,
                l_out * 4,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_vocoder_snake_act1d_gpu(
        x: *const f32,
        out: *mut f32,
        tmp_pad: *mut f32,
        tmp_full: *mut f32,
        tmp_2x: *mut f32,
        act: &VocoderSnakeAct1dSpec,
        w_base: *const u8,
        b: usize,
        ch: usize,
        lin: usize,
        backend: &CudaBackend,
        stream: *mut c_void,
    ) -> Result<()> {
        Self::exec_upsample1d_replicate_gpu(
            x,
            w_base.add(act.up_filter_exp_off) as *const f32,
            tmp_pad,
            tmp_full,
            tmp_2x,
            b,
            ch,
            lin,
            2,
            act.up_k,
            backend,
            stream,
        )?;
        dk_snake_f32(
            tmp_2x,
            w_base.add(act.alpha_f32_off) as *const f32,
            w_base.add(act.beta_f32_off) as *const f32,
            tmp_2x,
            b as i32,
            ch as i32,
            (2 * lin) as i32,
            1,
            stream,
        );
        let pad_left = (act.down_k / 2) - usize::from(act.down_k % 2 == 0);
        dk_conv1d_f32(
            tmp_2x,
            w_base.add(act.down_filter_exp_off) as *const f32,
            std::ptr::null(),
            out,
            b as i32,
            ch as i32,
            (2 * lin) as i32,
            ch as i32,
            lin as i32,
            act.down_k as i32,
            2,
            pad_left as i32,
            1,
            ch as i32,
            1, // replicate pad!
            stream,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_bigvgan_net_gpu(
        net: &BigVGanNetSpec,
        w_base: *const u8,
        mel_in_128: &[f32], // [B, 128, T_in]
        b: usize,
        t_in: usize,
        clamp_final: bool,
        backend: &Arc<CudaBackend>,
    ) -> Result<(Vec<f32>, usize)> {
        let stream = backend.compute_stream();
        let _ = stream;
        let total_factor: usize = net.stages.iter().map(|s| s.rate).product();
        let max_1x = b
            * (net.initial_ch * t_in)
                .max((net.initial_ch / 2) * 6 * t_in)
                .max((net.initial_ch / 4) * 30 * t_in)
                .max(net.final_ch * total_factor * t_in);
        let max_2x = 2 * max_1x + b * net.initial_ch * 64;
        let align = |v: usize| (v + 255) & !255;
        let slot = align(max_1x * 4);
        let slot2x = align(max_2x * 4);
        let ws = VmmAllocation::alloc(backend, slot * 5 + slot2x * 3)?;

        let x_ptr = ws.ptr_offset(0) as *mut f32;
        let xs_ptr = ws.ptr_offset(slot) as *mut f32;
        let cur_ptr = ws.ptr_offset(slot * 2) as *mut f32;
        let xt_ptr = ws.ptr_offset(slot * 3) as *mut f32;
        let tmp_ptr = ws.ptr_offset(slot * 4) as *mut f32;
        let tmp2x_ptr = ws.ptr_offset(slot * 5) as *mut f32;
        let tmp_pad_ptr = ws.ptr_offset(slot * 5 + slot2x) as *mut f32;
        let tmp_full_ptr = ws.ptr_offset(slot * 5 + slot2x * 2) as *mut f32;

        ws.upload_slice(0, mel_in_128, stream)?;
        dk_conv1d_f32(
            x_ptr,
            w_base.add(net.conv_pre_w) as *const f32,
            w_base.add(net.conv_pre_b) as *const f32,
            tmp_ptr,
            b as i32,
            128,
            t_in as i32,
            net.initial_ch as i32,
            t_in as i32,
            7,
            1,
            3,
            1,
            1,
            0,
            stream,
        );
        dinkster_hal::d2d_copy_async(
            x_ptr as *mut c_void,
            tmp_ptr as *const c_void,
            b * net.initial_ch * t_in * 4,
            stream,
        )?;

        let mut cur_l = t_in;
        let res_dils = [1usize, 3, 5];
        for stg in &net.stages {
            let next_l = cur_l * stg.rate;
            dk_conv_transpose1d_f32(
                x_ptr,
                w_base.add(stg.up_w_off) as *const f32,
                w_base.add(stg.up_b_off) as *const f32,
                tmp_ptr,
                b as i32,
                stg.in_ch as i32,
                cur_l as i32,
                stg.out_ch as i32,
                next_l as i32,
                stg.kernel as i32,
                stg.rate as i32,
                ((stg.kernel - stg.rate) / 2) as i32,
                1,
                1.0,
                stream,
            );
            cur_l = next_l;
            let stage_elems = b * stg.out_ch * cur_l;
            dinkster_hal::d2d_copy_async(
                x_ptr as *mut c_void,
                tmp_ptr as *const c_void,
                stage_elems * 4,
                stream,
            )?;

            for (j, rb) in stg.resblocks.iter().enumerate() {
                dinkster_hal::d2d_copy_async(
                    cur_ptr as *mut c_void,
                    x_ptr as *const c_void,
                    stage_elems * 4,
                    stream,
                )?;
                for d_i in 0..3 {
                    let dil = res_dils[d_i];
                    let pad1 = (rb.k * dil - dil) / 2;
                    let pad2 = (rb.k - 1) / 2;
                    Self::exec_vocoder_snake_act1d_gpu(
                        cur_ptr,
                        xt_ptr,
                        tmp_pad_ptr,
                        tmp_full_ptr,
                        tmp2x_ptr,
                        &rb.acts1[d_i],
                        w_base,
                        b,
                        rb.ch,
                        cur_l,
                        backend,
                        stream,
                    )?;
                    let (c1w, c1b) = rb.convs1[d_i];
                    dk_conv1d_f32(
                        xt_ptr,
                        w_base.add(c1w) as *const f32,
                        w_base.add(c1b) as *const f32,
                        tmp_ptr,
                        b as i32,
                        rb.ch as i32,
                        cur_l as i32,
                        rb.ch as i32,
                        cur_l as i32,
                        rb.k as i32,
                        1,
                        pad1 as i32,
                        dil as i32,
                        1,
                        0,
                        stream,
                    );
                    Self::exec_vocoder_snake_act1d_gpu(
                        tmp_ptr,
                        xt_ptr,
                        tmp_pad_ptr,
                        tmp_full_ptr,
                        tmp2x_ptr,
                        &rb.acts2[d_i],
                        w_base,
                        b,
                        rb.ch,
                        cur_l,
                        backend,
                        stream,
                    )?;
                    let (c2w, c2b) = rb.convs2[d_i];
                    dk_conv1d_f32(
                        xt_ptr,
                        w_base.add(c2w) as *const f32,
                        w_base.add(c2b) as *const f32,
                        tmp_ptr,
                        b as i32,
                        rb.ch as i32,
                        cur_l as i32,
                        rb.ch as i32,
                        cur_l as i32,
                        rb.k as i32,
                        1,
                        pad2 as i32,
                        1,
                        1,
                        0,
                        stream,
                    );
                    dk_add_inplace_f32(cur_ptr, tmp_ptr, stage_elems as i64, stream);
                }
                if j == 0 {
                    dinkster_hal::d2d_copy_async(
                        xs_ptr as *mut c_void,
                        cur_ptr as *const c_void,
                        stage_elems * 4,
                        stream,
                    )?;
                } else {
                    dk_add_inplace_f32(xs_ptr, cur_ptr, stage_elems as i64, stream);
                }
            }
            dk_clamp_scale_f32(xs_ptr, 1.0 / 3.0, -1e30, 1e30, stage_elems as i64, stream);
            dinkster_hal::d2d_copy_async(
                x_ptr as *mut c_void,
                xs_ptr as *const c_void,
                stage_elems * 4,
                stream,
            )?;
        }

        Self::exec_vocoder_snake_act1d_gpu(
            x_ptr,
            xt_ptr,
            tmp_pad_ptr,
            tmp_full_ptr,
            tmp2x_ptr,
            &net.act_post,
            w_base,
            b,
            net.final_ch,
            cur_l,
            backend,
            stream,
        )?;
        let post_b = net
            .conv_post_b
            .map(|o| w_base.add(o) as *const f32)
            .unwrap_or(std::ptr::null());
        dk_conv1d_f32(
            xt_ptr,
            w_base.add(net.conv_post_w) as *const f32,
            post_b,
            x_ptr,
            b as i32,
            net.final_ch as i32,
            cur_l as i32,
            2,
            cur_l as i32,
            7,
            1,
            3,
            1,
            1,
            0,
            stream,
        );
        let out_elems = b * 2 * cur_l;
        if clamp_final {
            dk_clamp_scale_f32(x_ptr, 1.0, -1.0, 1.0, out_elems as i64, stream);
        }
        backend.sync_compute()?;
        let wav = ws.download_vec::<f32>(0, out_elems)?;
        Ok((wav, cur_l))
    }

    /// Decodes `[B, 8, T_lat, 16]` (or `[B, T_lat, 128]`) LTX audio latents all the way through
    /// `audio_vae.decoder` + `VocoderWithBWE` into `48 kHz` stereo waveform (`[B, 2, L_48k]`).
    pub fn decode_waveform_host_f32(
        &mut self,
        z_audio: &[f32],
        b: usize,
        t_lat: usize,
        is_packed_bt128: bool,
    ) -> Result<LtxAudioDecodeResult> {
        let (mel_b2tf, [_, _, t_mel, _]) =
            self.decode_mel_host_f32(z_audio, b, t_lat, is_packed_bt128)?;
        let Some(voc) = self.vocoder.clone() else {
            bail!("LTX Audio VAE checkpoint does not bundle vocoder.* weights");
        };

        // Transpose `[B, 2, T_mel, 64]` -> `[B, 128, T_mel]`
        let mut mel_128 = vec![0.0f32; b * 128 * t_mel];
        for bi in 0..b {
            for ch in 0..2 {
                for fi in 0..64 {
                    let dst_c = ch * 64 + fi;
                    for ti in 0..t_mel {
                        mel_128[(bi * 128 + dst_c) * t_mel + ti] =
                            mel_b2tf[(((bi * 2 + ch) * t_mel + ti) * 64) + fi];
                    }
                }
            }
        }

        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();
        let _ = stream;
        let w_base = self.weights_vmm.as_ptr() as *const u8;

        unsafe {
            let (x_low, t_low) = Self::exec_bigvgan_net_gpu(
                &voc.base_16k,
                w_base,
                &mel_128,
                b,
                t_mel,
                true,
                &backend,
            )?;

            let Some(ref bwe_net) = voc.bwe_48k else {
                return Ok(LtxAudioDecodeResult {
                    waveform_planar: x_low,
                    batch: b,
                    channels: 2,
                    num_samples: t_low,
                    sample_rate: 16000,
                });
            };

            let rem = (80 - (t_low % 80)) % 80;
            let t_padded = t_low + rem;
            let mut x_low_pad = vec![0.0f32; b * 2 * t_padded];
            for bc in 0..(b * 2) {
                x_low_pad[bc * t_padded..bc * t_padded + t_low]
                    .copy_from_slice(&x_low[bc * t_low..(bc + 1) * t_low]);
            }

            // Causal STFT (`left_pad = 432, right_pad = 0, stride = 80, k = 512`) -> `[B*2, 514, T_bwe]`
            let t_bwe = t_padded / 80;
            let l_stft_in = 432 + t_padded;
            let mut stft_in = vec![0.0f32; b * 2 * l_stft_in];
            for bc in 0..(b * 2) {
                stft_in[bc * l_stft_in + 432..(bc + 1) * l_stft_in]
                    .copy_from_slice(&x_low_pad[bc * t_padded..(bc + 1) * t_padded]);
            }
            let stft_ws = VmmAllocation::alloc(
                &backend,
                ((stft_in.len() + b * 2 * 514 * t_bwe) * 4).max(4 << 20),
            )?;
            let stft_in_ptr = stft_ws.ptr_offset(0) as *mut f32;
            let stft_out_ptr = stft_ws.ptr_offset(stft_in.len() * 4) as *mut f32;
            stft_ws.upload_slice(0, &stft_in, stream)?;
            dk_conv1d_f32(
                stft_in_ptr,
                w_base.add(voc.stft_forward_basis_off.unwrap()) as *const f32,
                std::ptr::null(),
                stft_out_ptr,
                (b * 2) as i32,
                1,
                l_stft_in as i32,
                514,
                t_bwe as i32,
                512,
                80,
                0,
                1,
                1,
                0,
                stream,
            );
            backend.sync_compute()?;
            let spec = stft_ws.download_vec::<f32>(stft_in.len() * 4, b * 2 * 514 * t_bwe)?;
            let mel_basis = voc.mel_basis.as_ref().unwrap(); // [64, 257]

            let mut mel_bwe_128 = vec![0.0f32; b * 128 * t_bwe];
            for bi in 0..b {
                for ch in 0..2 {
                    let bc = bi * 2 + ch;
                    let sp_bc = &spec[bc * 514 * t_bwe..(bc + 1) * 514 * t_bwe];
                    for ti in 0..t_bwe {
                        let mut mag = [0.0f32; 257];
                        for f_bin in 0..257 {
                            let re = sp_bc[f_bin * t_bwe + ti];
                            let im = sp_bc[(257 + f_bin) * t_bwe + ti];
                            mag[f_bin] = (re * re + im * im).sqrt();
                        }
                        for m_bin in 0..64 {
                            let mb_row = &mel_basis[m_bin * 257..(m_bin + 1) * 257];
                            let mut s = 0.0f32;
                            for f_bin in 0..257 {
                                s += mb_row[f_bin] * mag[f_bin];
                            }
                            mel_bwe_128[(bi * 128 + ch * 64 + m_bin) * t_bwe + ti] =
                                s.max(1e-5).ln();
                        }
                    }
                }
            }

            let (residual_48k, t_res) = Self::exec_bigvgan_net_gpu(
                bwe_net,
                w_base,
                &mel_bwe_128,
                b,
                t_bwe,
                false,
                &backend,
            )?;

            // `skip = vocoder.resampler(x_low_pad)` (`ratio = 3`, `filter: [1, 1, 43]`)
            let rk = voc.resampler_k;
            let res_ws =
                VmmAllocation::alloc(&backend, (b * 2 * (t_padded * 4 + 256) * 16).max(4 << 20))?;
            let r_in = res_ws.ptr_offset(0) as *mut f32;
            let off1 = ((b * 2 * t_padded * 4) + 255) & !255;
            let r_pad = res_ws.ptr_offset(off1) as *mut f32;
            let off2 = off1 + (((b * 2 * (t_padded + 64) * 4) + 255) & !255);
            let r_full = res_ws.ptr_offset(off2) as *mut f32;
            let off3 = off2 + (((b * 2 * (t_padded * 3 + 256) * 4) + 255) & !255);
            let r_out = res_ws.ptr_offset(off3) as *mut f32;
            res_ws.upload_slice(0, &x_low_pad, stream)?;
            Self::exec_upsample1d_replicate_gpu(
                r_in,
                w_base.add(voc.resampler_filter_exp_off.unwrap()) as *const f32,
                r_pad,
                r_full,
                r_out,
                b,
                2,
                t_padded,
                3,
                rk,
                &backend,
                stream,
            )?;
            backend.sync_compute()?;
            let skip_48k = res_ws.download_vec::<f32>(off3, b * 2 * t_padded * 3)?;

            let target_48k = (t_low * 3).min(t_res).min(t_padded * 3);
            let mut out_48k = vec![0.0f32; b * 2 * target_48k];
            for bi in 0..b {
                let mut sum = 0.0f64;
                let mut sum_sq = 0.0f64;
                let count = (2 * target_48k) as f64;
                for ch in 0..2 {
                    let bc = bi * 2 + ch;
                    for s in 0..target_48k {
                        let v = (residual_48k[bc * t_res + s] + skip_48k[bc * (t_padded * 3) + s])
                            .clamp(-1.0, 1.0);
                        out_48k[bc * target_48k + s] = v;
                        sum += v as f64;
                        sum_sq += (v as f64) * (v as f64);
                    }
                }
                let mean = sum / count.max(1.0);
                let var = (sum_sq / count.max(1.0) - mean * mean).max(0.0);
                let limiter = ((var.sqrt() * 5.0) as f32).max(1.0);
                if limiter > 1.0 {
                    for v in &mut out_48k[bi * 2 * target_48k..(bi + 1) * 2 * target_48k] {
                        *v /= limiter;
                    }
                }
            }

            Ok(LtxAudioDecodeResult {
                waveform_planar: out_48k,
                batch: b,
                channels: 2,
                num_samples: target_48k,
                sample_rate: 48000,
            })
        }
    }

    /// Encodes `[B, 2, T_mel, 64]` log-mel spectrogram into normalized `[B, 8, T_lat, 16]` LTX audio latents.
    pub fn encode_mel_host_f32(
        &mut self,
        log_mel_b2tf: &[f32],
        b: usize,
        t_mel: usize,
    ) -> Result<(Vec<f32>, [usize; 4])> {
        let Some(enc) = self.audio_vae.enc.clone() else {
            bail!("LTX Audio VAE checkpoint does not contain encoder weights");
        };
        if log_mel_b2tf.len() != b * 2 * t_mel * 64 {
            bail!("LtxAudioVaeEngine::encode_mel_host_f32 expected [B, 2, T_mel, 64]");
        }
        if self.parked {
            self.resume_on_gpu(0)?;
        }

        let max_t = t_mel + 8;
        let slot_bytes = ((b * max_t * 64 * 512 * 2) + 4095) & !4095;
        let ws = VmmAllocation::alloc(
            &self.backend,
            slot_bytes * 5 + IM2COL_TILE_CAP_BYTES + (b * 16 * max_t * 64 * 4),
        )?;
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();
        let _ = stream;
        let w_base = self.weights_vmm.as_ptr() as *const u8;

        unsafe {
            let mut cur = ws.ptr_offset(0);
            let mut nxt = ws.ptr_offset(slot_bytes);
            let tmp1 = ws.ptr_offset(slot_bytes * 2);
            let tmp2 = ws.ptr_offset(slot_bytes * 3);
            let pad_buf = ws.ptr_offset(slot_bytes * 4);
            let im2col = ws.ptr_offset(slot_bytes * 5);
            let io_f32 = ws.ptr_offset(slot_bytes * 5 + IM2COL_TILE_CAP_BYTES);

            backend.h2d_copy_sync(
                io_f32,
                std::slice::from_raw_parts(
                    (bytemuck::cast_slice::<_, u8>(log_mel_b2tf).as_ptr() as *const c_void)
                        as *const u8,
                    log_mel_b2tf.len() * 4,
                ),
            )?;
            let mut cur_t = t_mel;
            let mut cur_f = 64usize;
            dk_nchw_to_nhwc_bf16(io_f32, cur, b as i32, 2, (cur_t * cur_f) as i32, 0, stream);

            Self::exec_causal_conv2d_mel_nhwc(
                &backend,
                &enc.conv_in,
                w_base,
                cur,
                pad_buf,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b,
                cur_t,
                cur_f,
                1,
            )?;
            std::mem::swap(&mut cur, &mut nxt);

            for (blks, ds_opt) in &enc.downs {
                for rb in blks {
                    Self::exec_audio_res2d(
                        &backend, rb, w_base, cur, tmp1, tmp2, pad_buf, im2col, nxt, b, cur_t,
                        cur_f,
                    )?;
                    std::mem::swap(&mut cur, &mut nxt);
                }
                if let Some(ds) = ds_opt {
                    let (nt, nf) = Self::exec_causal_conv2d_mel_nhwc(
                        &backend,
                        ds,
                        w_base,
                        cur,
                        pad_buf,
                        im2col,
                        nxt,
                        std::ptr::null(),
                        0.0,
                        b,
                        cur_t,
                        cur_f,
                        2,
                    )?;
                    std::mem::swap(&mut cur, &mut nxt);
                    cur_t = nt;
                    cur_f = nf;
                }
            }

            Self::exec_audio_res2d(
                &backend, &enc.mid1, w_base, cur, tmp1, tmp2, pad_buf, im2col, nxt, b, cur_t, cur_f,
            )?;
            std::mem::swap(&mut cur, &mut nxt);
            Self::exec_audio_res2d(
                &backend, &enc.mid2, w_base, cur, tmp1, tmp2, pad_buf, im2col, nxt, b, cur_t, cur_f,
            )?;
            std::mem::swap(&mut cur, &mut nxt);

            Self::pixel_norm_silu_gpu_via_host(
                &backend,
                cur,
                tmp1,
                b * cur_t * cur_f * enc.conv_out.c_in,
                enc.conv_out.c_in,
            )?;
            Self::exec_causal_conv2d_mel_nhwc(
                &backend,
                &enc.conv_out,
                w_base,
                tmp1,
                pad_buf,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b,
                cur_t,
                cur_f,
                1,
            )?;
            dk_nhwc_bf16_to_nchw(
                nxt,
                io_f32,
                b as i32,
                enc.conv_out.c_out as i32,
                (cur_t * cur_f) as i32,
                0,
                stream,
            );
            let out_elems = b * enc.conv_out.c_out * cur_t * cur_f;
            let mut moments = vec![0.0f32; out_elems];
            backend.d2h_copy_sync(
                std::slice::from_raw_parts_mut(
                    (bytemuck::cast_slice_mut::<_, u8>(&mut moments).as_mut_ptr() as *mut c_void)
                        as *mut u8,
                    out_elems * 4,
                ),
                io_f32,
            )?;
            backend.sync_compute()?;

            let mut z_norm = vec![0.0f32; b * 8 * cur_t * cur_f];
            for bi in 0..b {
                for ci in 0..8 {
                    for ti in 0..cur_t {
                        for fi in 0..cur_f {
                            let ch128 = ci * cur_f + fi;
                            let m = moments
                                [(((bi * enc.conv_out.c_out + ci) * cur_t + ti) * cur_f) + fi];
                            z_norm[(((bi * 8 + ci) * cur_t + ti) * cur_f) + fi] =
                                (m - self.audio_vae.mean_of_means[ch128])
                                    / self.audio_vae.std_of_means[ch128];
                        }
                    }
                }
            }
            Ok((z_norm, [b, 8, cur_t, cur_f]))
        }
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "ltx_audio_vae",
            self.weights_vmm.len_bytes(),
            scratch_estimate_bytes,
            Vec::new(),
        )
    }
}

impl ParkableStage for LtxAudioVaeEngine {
    fn stage_name(&self) -> &str {
        "ltx_audio_vae"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let freed = park_vmm_with_mirror(
            &self.backend,
            &mut self.weights_vmm,
            &mut self.weights_mirror,
        )?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.weights_vmm.mapped_bytes());
        }
        let mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.weights_mirror)?;
        self.parked = false;
        Ok(mapped)
    }
}
