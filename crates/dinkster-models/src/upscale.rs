//! Native Pixel & Video Super-Resolution Engines (`crates/dinkster-models/src/upscale.rs`):
//! 1. `PixelUpscaleEngine` (`ParkableStage` + `ExactFootprint` + `tiled_nd` overlap-feathered tiling):
//!    - `ESRGAN / RealESRGAN / BSRGAN` (`RRDBNet`, old-arch `model.*` & new-arch `conv_first`/`body.*`,
//!      `ESRGAN+` `conv1x1`, and `PixelUnshuffle(2/4)` `2x`/`1x` models) on GPU Tensor-Core NHWC `BF16`.
//!    - `SPAN` (`Swift Parameter-free Attention Network`, e.g. `4x-ClearRealityV1.safetensors`) with
//!      exact load-time `Conv3XC` (`1x1 -> 3x3 -> 1x1 + sk`) `3x3` structural re-parameterization.
//!    - `RealPLKSR` (`Partial Large Kernel SR`, e.g. `1xDeJPG_realplksr_otf.safetensors`) with `DCCM` (`Mish`),
//!      partial `17x17` `PLKConv2d`, `EA` sigmoid gate, and `GroupNorm(4)`.
//!    - `SwinIR / HAT` windowed-transformer SR (`RSTB` / `RHAG` `W-MSA` & `SW-MSA` + `CAB` + `OCAB`).
//! 2. `SeedVr2RestorerEngine` (`SeedVR2` `3B` & `7B` `NaDiT` Video/Image Diffusion Upscaler):
//!    - Supports `BF16`/`FP16`, `FP8`, and `INT8 ConvRot` checkpoints on `BlockStreamer`, `(4, 3, 3)`
//!      `720pwin`/`720pswin` shifted 3D joint attention on `flash_attn_bf16_checked`, bundled
//!      `positive_conditioning`/`negative_conditioning`, `SeedVr2VaeEngine`, and exact `wavelet`,
//!      `lab` (D65 CIELAB histogram matching), and `adain` post-decode color transfer.

use crate::autoencoder_kl::{
    exec_conv2d_nhwc_bf16, pack_conv2d_nhwc_bf16, pack_groupnorm_f32, Conv2dNhwcSpec,
    GroupNormSpec, IM2COL_TILE_CAP_BYTES,
};
use crate::tiled_nd::{should_auto_tile_vmm, tiled_scale_multidim_f32};
use crate::video_vae_ext::SeedVr2VaeEngine;
use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_cast_bf16_to_f32, dk_cast_f32_to_bf16, dk_concat_last_dim_bf16, dk_groupnorm_silu_nhwc_bf16,
    dk_nchw_to_nhwc_bf16, dk_nhwc_bf16_to_nchw, dk_relu_bf16, dk_rms_norm_bf16, dk_scale_bf16,
    dk_scaled_add_bf16, dk_silu_bf16, dk_swiglu_bf16, dk_upsample2x_nearest_nhwc_bf16,
    flash_attn_bf16_checked, has_cutlass_int8, EpilogueMode, InputAct,
};
use dinkster_nn::orchestrator::{
    park_vmm_with_mirror, resume_vmm_from_mirror, ExactFootprint, ParkableStage,
};
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, par_copy_bytes,
    BlobBuilder, BlobSink, BlockStreamer, LinearScratch, LinearSpec,
};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::{prepare_seed_noise_f32, SeedNoiseMode};
use half::bf16;
use rayon::prelude::*;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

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
        let mut off = 0usize;
        while off < blob_vec.len() {
            let take = (blob_vec.len() - off).min(chunk_cap);
            par_copy_bytes(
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

unsafe fn apply_lrelu_gpu_bf16(
    backend: &CudaBackend,
    buf: *mut c_void,
    tmp: *mut c_void,
    elems: usize,
    neg_slope: f32,
) {
    let stream = backend.compute_stream();
    let n = elems as i64;
    // Exact identity: `LeakyReLU(x, a) = a * x + (1 - a) * ReLU(x)`
    let _ = dinkster_hal::d2d_copy_async(tmp, buf as *const c_void, elems * 2, stream);
    dk_relu_bf16(tmp, tmp, n, stream);
    dk_scale_bf16(buf, neg_slope, n, stream);
    dk_scaled_add_bf16(buf, tmp as *const c_void, 1.0f32 - neg_slope, n, stream);
}

fn pack_raw_conv2d_f32_to_nhwc_bf16(
    w_oihw: &[f32],
    bias_opt: Option<&[f32]>,
    c_out: usize,
    c_in: usize,
    kh: usize,
    kw: usize,
    builder: &mut impl BlobSink,
) -> Conv2dNhwcSpec {
    assert_eq!(w_oihw.len(), c_out * c_in * kh * kw);
    let mut w_ohwi = vec![bf16::ZERO; w_oihw.len()];
    let k_plane = kh * kw;
    for co in 0..c_out {
        for ci in 0..c_in {
            for ky in 0..kh {
                for kx in 0..kw {
                    let src = ((co * c_in + ci) * kh + ky) * kw + kx;
                    let dst = ((co * k_plane + (ky * kw + kx)) * c_in) + ci;
                    w_ohwi[dst] = bf16::from_f32(w_oihw[src]);
                }
            }
        }
    }
    let w_bf16_off = builder.push_pod(&w_ohwi);
    let bias_f32_off = bias_opt.map(|b| builder.push_pod(b));
    Conv2dNhwcSpec {
        c_in,
        c_out,
        kh,
        kw,
        w_bf16_off,
        bias_f32_off,
    }
}

fn pixel_shuffle_nchw(x: &[f32], b: usize, c_out: usize, r: usize, h: usize, w: usize) -> Vec<f32> {
    let c_in = c_out * r * r;
    assert_eq!(x.len(), b * c_in * h * w);
    let oh = h * r;
    let ow = w * r;
    let mut out = vec![0.0f32; b * c_out * oh * ow];
    for bi in 0..b {
        for co in 0..c_out {
            for ry in 0..r {
                for rx in 0..r {
                    let ci = (co * r + ry) * r + rx;
                    for y in 0..h {
                        let src_row =
                            &x[((bi * c_in + ci) * h + y) * w..((bi * c_in + ci) * h + y + 1) * w];
                        let dy = y * r + ry;
                        let dst_base = ((bi * c_out + co) * oh + dy) * ow + rx;
                        for x_i in 0..w {
                            out[dst_base + x_i * r] = src_row[x_i];
                        }
                    }
                }
            }
        }
    }
    out
}

fn pixel_unshuffle_nchw_reflect_pad(
    x: &[f32],
    b: usize,
    c: usize,
    h: usize,
    w: usize,
    r: usize,
) -> (Vec<f32>, usize, usize) {
    let pad_h = (r - (h % r)) % r;
    let pad_w = (r - (w % r)) % r;
    let hp = h + pad_h;
    let wp = w + pad_w;
    let hl = hp / r;
    let wl = wp / r;
    let c_out = c * r * r;
    let mut out = vec![0.0f32; b * c_out * hl * wl];
    let refl = |idx: usize, len: usize| -> usize {
        if idx < len {
            idx
        } else if len > 1 {
            (2 * len - 2).saturating_sub(idx).min(len - 1)
        } else {
            0
        }
    };
    for bi in 0..b {
        for ci in 0..c {
            for ry in 0..r {
                for rx in 0..r {
                    let co = (ci * r + ry) * r + rx;
                    for yl in 0..hl {
                        let sy = refl(yl * r + ry, h);
                        for xl in 0..wl {
                            let sx = refl(xl * r + rx, w);
                            out[((bi * c_out + co) * hl + yl) * wl + xl] =
                                x[((bi * c + ci) * h + sy) * w + sx];
                        }
                    }
                }
            }
        }
    }
    (out, hl, wl)
}

// ============================================================================
// 1. `PixelUpscaleEngine` (`ESRGAN`/`RRDBNet`, `SPAN`, `RealPLKSR`, `SwinIR`/`HAT`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelUpscalerArchKind {
    EsrganRrdb,
    Span,
    RealPlksr,
    SwinIrHat,
}

impl PixelUpscalerArchKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EsrganRrdb => "esrgan_rrdb",
            Self::Span => "span",
            Self::RealPlksr => "realplksr",
            Self::SwinIrHat => "swinir_hat",
        }
    }
}

#[derive(Debug, Clone)]
struct RdbSpec {
    convs: [Conv2dNhwcSpec; 5],
    conv1x1: Option<Conv2dNhwcSpec>,
}

#[derive(Debug, Clone)]
struct RrdbBlockSpec {
    rdbs: [RdbSpec; 3],
}

#[derive(Debug, Clone)]
struct EsrganSpec {
    nf: usize,
    gc: usize,
    in_nc: usize,
    out_nc: usize,
    shuffle_factor: usize,
    true_scale: usize,
    fea_conv: Conv2dNhwcSpec,
    blocks: Vec<RrdbBlockSpec>,
    trunk_conv: Conv2dNhwcSpec,
    upconvs: Vec<Conv2dNhwcSpec>,
    hr_conv: Conv2dNhwcSpec,
    conv_last: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
struct SpabSpec {
    c1: Conv2dNhwcSpec,
    c2: Conv2dNhwcSpec,
    c3: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
struct SpanSpec {
    in_ch: usize,
    out_ch: usize,
    nf: usize,
    scale: usize,
    use_norm: bool,
    conv_1: Conv2dNhwcSpec,
    blocks: [SpabSpec; 6],
    conv_2: Conv2dNhwcSpec,
    conv_cat: Conv2dNhwcSpec,
    upsampler_conv: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
struct PlkBlockSpec {
    pdim: usize,
    lk_k: usize,
    layer_norm: Option<(Vec<f32>, Vec<f32>)>,
    cm0: Conv2dNhwcSpec,
    cm2: Conv2dNhwcSpec,
    lk_w_oihw: Vec<f32>,
    lk_b: Vec<f32>,
    ea_conv: Option<Conv2dNhwcSpec>,
    refine: Conv2dNhwcSpec,
    group_norm: Option<GroupNormSpec>,
}

#[derive(Debug, Clone)]
struct RealPlksrSpec {
    in_ch: usize,
    out_ch: usize,
    dim: usize,
    scale: usize,
    conv_in: Conv2dNhwcSpec,
    blocks: Vec<PlkBlockSpec>,
    conv_out: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
struct SwinAttnBlockSpec {
    num_heads: usize,
    shift_size: usize,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    qkv_w: Vec<f32>, // [3*dim, dim]
    qkv_b: Vec<f32>,
    rel_pos_bias_table: Vec<f32>, // [(2W-1)^2, heads]
    proj_w: Vec<f32>,             // [dim, dim]
    proj_b: Vec<f32>,
    cab: Option<(
        Conv2dNhwcSpec,
        Conv2dNhwcSpec,
        Conv2dNhwcSpec,
        Conv2dNhwcSpec,
        f32,
    )>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    fc1_w: Vec<f32>, // [mlp_dim, dim]
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>, // [dim, mlp_dim]
    fc2_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct SwinResidualGroupSpec {
    blocks: Vec<SwinAttnBlockSpec>,
    ocab: Option<OcaBlockSpec>,
    res_conv: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
struct OcaBlockSpec {
    num_heads: usize,
    overlap_win_size: usize,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    qkv_w: Vec<f32>,
    qkv_b: Vec<f32>,
    rel_pos_bias_table: Vec<f32>,
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct SwinIrHatSpec {
    in_ch: usize,
    out_ch: usize,
    embed_dim: usize,
    window_size: usize,
    scale: usize,
    img_range: f32,
    mean: [f32; 3],
    conv_first: Conv2dNhwcSpec,
    groups: Vec<SwinResidualGroupSpec>,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    conv_after_body: Conv2dNhwcSpec,
    conv_before_upsample: Option<Conv2dNhwcSpec>,
    upsample_convs: Vec<Conv2dNhwcSpec>,
    conv_last: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
enum PixelUpscalerBody {
    Esrgan(EsrganSpec),
    Span(SpanSpec),
    RealPlksr(RealPlksrSpec),
    SwinIrHat(SwinIrHatSpec),
}

pub struct PixelUpscaleEngine {
    backend: Arc<CudaBackend>,
    arch: PixelUpscalerArchKind,
    scale: usize,
    in_channels: usize,
    out_channels: usize,
    body: PixelUpscalerBody,
    weights_vmm: VmmAllocation,
    weights_mirror: Option<(PinnedHostBuffer, usize)>,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    parked: bool,
}

/// Folds `Conv3XC` (`conv.0` `1x1` -> `conv.1` `3x3` -> `conv.2` `1x1` + `sk` `1x1`) into an exact
/// single `3x3` `Conv2dNhwcSpec` matching `spandrel/architectures/SPAN/__arch/span.py:Conv3XC.update_params`.
fn pack_span_conv3xc(
    st: &SafetensorsFile,
    pfx: &str,
    builder: &mut impl BlobSink,
) -> Result<Conv2dNhwcSpec> {
    let k0 = format!("{pfx}.conv.0.weight");
    if st.contains(&k0) {
        let m0 = st.meta(&k0)?;
        let m1 = st.meta(&format!("{pfx}.conv.1.weight"))?;
        let m2 = st.meta(&format!("{pfx}.conv.2.weight"))?;
        let (mid0, c_in) = (m0.shape[0], m0.shape[1]);
        let mid1 = m1.shape[0];
        let c_out = m2.shape[0];

        let w1 = st.read_f32_vec(&k0)?; // [mid0, c_in, 1, 1]
        let b1 = st.read_f32_vec(&format!("{pfx}.conv.0.bias"))?;
        let w2 = st.read_f32_vec(&format!("{pfx}.conv.1.weight"))?; // [mid1, mid0, 3, 3]
        let b2 = st.read_f32_vec(&format!("{pfx}.conv.1.bias"))?;
        let w3 = st.read_f32_vec(&format!("{pfx}.conv.2.weight"))?; // [c_out, mid1, 1, 1]
        let b3 = st.read_f32_vec(&format!("{pfx}.conv.2.bias"))?;
        let sk_w = st.read_f32_vec(&format!("{pfx}.sk.weight"))?; // [c_out, c_in, 1, 1]
        let sk_b = st.read_f32_vec(&format!("{pfx}.sk.bias"))?;

        // 1) `w_mid[m1, ci, ky, kx] = sum_{m0} w2[m1, m0, ky, kx] * w1[m0, ci]`
        let mut w_mid = vec![0.0f32; mid1 * c_in * 9];
        let mut b_mid = b2;
        for m1_i in 0..mid1 {
            let mut b_acc = 0.0f64;
            for m0_i in 0..mid0 {
                let b1_v = b1[m0_i] as f64;
                for k in 0..9 {
                    let w2_v = w2[(m1_i * mid0 + m0_i) * 9 + k];
                    b_acc += (w2_v as f64) * b1_v;
                    for ci in 0..c_in {
                        w_mid[(m1_i * c_in + ci) * 9 + k] += w2_v * w1[m0_i * c_in + ci];
                    }
                }
            }
            b_mid[m1_i] += b_acc as f32;
        }

        // 2) `w_cat[co, ci, ky, kx] = sum_{m1} w3[co, m1] * w_mid[m1, ci, ky, kx] + (center ? sk_w[co, ci] : 0)`
        let mut w_cat = vec![0.0f32; c_out * c_in * 9];
        let mut b_cat = vec![0.0f32; c_out];
        for co in 0..c_out {
            let mut b_acc = b3[co] as f64 + sk_b[co] as f64;
            for m1_i in 0..mid1 {
                let w3_v = w3[co * mid1 + m1_i];
                b_acc += (w3_v as f64) * (b_mid[m1_i] as f64);
                for ci in 0..c_in {
                    for k in 0..9 {
                        w_cat[(co * c_in + ci) * 9 + k] += w3_v * w_mid[(m1_i * c_in + ci) * 9 + k];
                    }
                }
            }
            for ci in 0..c_in {
                w_cat[(co * c_in + ci) * 9 + 4] += sk_w[co * c_in + ci];
            }
            b_cat[co] = b_acc as f32;
        }
        return Ok(pack_raw_conv2d_f32_to_nhwc_bf16(
            &w_cat,
            Some(&b_cat),
            c_out,
            c_in,
            3,
            3,
            builder,
        ));
    }
    pack_conv2d_nhwc_bf16(st, &format!("{pfx}.eval_conv"), builder)
}

fn deduce_pixelshuffle_scale_and_out_ch(ps_channels: usize, in_ch: usize) -> (usize, usize) {
    for &out_ch in &[in_ch, 3usize, 1, 4] {
        if out_ch > 0 && ps_channels % out_ch == 0 {
            let r2 = ps_channels / out_ch;
            let r = (r2 as f64).sqrt().round() as usize;
            if r >= 1 && r * r == r2 {
                return (r, out_ch);
            }
        }
    }
    (1, ps_channels)
}

impl PixelUpscaleEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let path = ckpt_path.as_ref();
        let st = SafetensorsFile::open(path)
            .with_context(|| format!("open pixel upscaler checkpoint {}", path.display()))?;
        let mut builder = BlobBuilder::with_capacity(4 << 20);

        // 1. SPAN (`conv_1.sk.weight` + `block_1.c1_r` + `conv_cat.weight` + `upsampler.0.weight`)
        if st.contains("conv_1.sk.weight")
            && st.contains("conv_cat.weight")
            && st.contains("upsampler.0.weight")
        {
            let m1 = st.meta("conv_1.sk.weight")?;
            let nf = m1.shape[0];
            let in_ch = m1.shape[1];
            let up_m = st.meta("upsampler.0.weight")?;
            let (scale, out_ch) = deduce_pixelshuffle_scale_and_out_ch(up_m.shape[0], in_ch);
            let use_norm = !st.contains("no_norm");
            let conv_1 = pack_span_conv3xc(&st, "conv_1", &mut builder)?;
            let mut blocks_vec = Vec::with_capacity(6);
            for bi in 1..=6 {
                blocks_vec.push(SpabSpec {
                    c1: pack_span_conv3xc(&st, &format!("block_{bi}.c1_r"), &mut builder)?,
                    c2: pack_span_conv3xc(&st, &format!("block_{bi}.c2_r"), &mut builder)?,
                    c3: pack_span_conv3xc(&st, &format!("block_{bi}.c3_r"), &mut builder)?,
                });
            }
            let blocks: [SpabSpec; 6] = blocks_vec
                .try_into()
                .map_err(|_| anyhow::anyhow!("SPAN expected 6 SPAB blocks"))?;
            let conv_2 = pack_span_conv3xc(&st, "conv_2", &mut builder)?;
            let conv_cat = pack_conv2d_nhwc_bf16(&st, "conv_cat", &mut builder)?;
            let upsampler_conv = pack_conv2d_nhwc_bf16(&st, "upsampler.0", &mut builder)?;
            let weights_vmm = upload_blob_vmm(backend, &st, builder)?;
            return Ok(Self {
                backend: Arc::clone(backend),
                arch: PixelUpscalerArchKind::Span,
                scale,
                in_channels: in_ch,
                out_channels: out_ch,
                body: PixelUpscalerBody::Span(SpanSpec {
                    in_ch,
                    out_ch,
                    nf,
                    scale,
                    use_norm,
                    conv_1,
                    blocks,
                    conv_2,
                    conv_cat,
                    upsampler_conv,
                }),
                weights_vmm,
                weights_mirror: None,
                scratch_vmm: None,
                scratch_cap: 0,
                parked: false,
            });
        }

        // 2. RealPLKSR (`feats.0.weight` + `feats.1.lk.conv.weight` + `feats.1.refine.weight`)
        if st.contains("feats.0.weight")
            && st.contains("feats.1.lk.conv.weight")
            && st.contains("feats.1.refine.weight")
        {
            let m0 = st.meta("feats.0.weight")?;
            let dim = m0.shape[0];
            let in_ch = m0.shape[1];
            let conv_in = pack_conv2d_nhwc_bf16(&st, "feats.0", &mut builder)?;
            let mut blocks = Vec::new();
            let mut idx = 1usize;
            while st.contains(&format!("feats.{idx}.refine.weight")) {
                let bp = format!("feats.{idx}");
                let layer_norm = if st.contains(&format!("{bp}.layer_norm.weight")) {
                    Some((
                        st.read_f32_vec(&format!("{bp}.layer_norm.weight"))?,
                        st.read_f32_vec(&format!("{bp}.layer_norm.bias"))?,
                    ))
                } else {
                    None
                };
                let cm0 =
                    pack_conv2d_nhwc_bf16(&st, &format!("{bp}.channel_mixer.0"), &mut builder)?;
                let cm2 =
                    pack_conv2d_nhwc_bf16(&st, &format!("{bp}.channel_mixer.2"), &mut builder)?;
                let lkm = st.meta(&format!("{bp}.lk.conv.weight"))?;
                let pdim = lkm.shape[0];
                let lk_k = lkm.shape[2];
                let lk_w_oihw = st.read_f32_vec(&format!("{bp}.lk.conv.weight"))?;
                let lk_b = if st.contains(&format!("{bp}.lk.conv.bias")) {
                    st.read_f32_vec(&format!("{bp}.lk.conv.bias"))?
                } else {
                    vec![0.0; pdim]
                };
                let ea_conv = if st.contains(&format!("{bp}.attn.f.0.weight")) {
                    Some(pack_conv2d_nhwc_bf16(
                        &st,
                        &format!("{bp}.attn.f.0"),
                        &mut builder,
                    )?)
                } else {
                    None
                };
                let refine = pack_conv2d_nhwc_bf16(&st, &format!("{bp}.refine"), &mut builder)?;
                let group_norm = if st.contains(&format!("{bp}.norm.weight")) {
                    Some(pack_groupnorm_f32(
                        &st,
                        &format!("{bp}.norm"),
                        4,
                        1e-5,
                        &mut builder,
                    )?)
                } else {
                    None
                };
                blocks.push(PlkBlockSpec {
                    pdim,
                    lk_k,
                    layer_norm,
                    cm0,
                    cm2,
                    lk_w_oihw,
                    lk_b,
                    ea_conv,
                    refine,
                    group_norm,
                });
                idx += 1;
            }
            // Tail conv is at `feats.{idx}` or `feats.{idx + 1}` (after parameterless `Dropout2d`)
            let tail_idx = if st.contains(&format!("feats.{idx}.weight")) {
                idx
            } else {
                idx + 1
            };
            let tail_m = st.meta(&format!("feats.{tail_idx}.weight"))?;
            let (scale, out_ch) = deduce_pixelshuffle_scale_and_out_ch(tail_m.shape[0], in_ch);
            let conv_out = pack_conv2d_nhwc_bf16(&st, &format!("feats.{tail_idx}"), &mut builder)?;
            let weights_vmm = upload_blob_vmm(backend, &st, builder)?;
            return Ok(Self {
                backend: Arc::clone(backend),
                arch: PixelUpscalerArchKind::RealPlksr,
                scale,
                in_channels: in_ch,
                out_channels: out_ch,
                body: PixelUpscalerBody::RealPlksr(RealPlksrSpec {
                    in_ch,
                    out_ch,
                    dim,
                    scale,
                    conv_in,
                    blocks,
                    conv_out,
                }),
                weights_vmm,
                weights_mirror: None,
                scratch_vmm: None,
                scratch_cap: 0,
                parked: false,
            });
        }

        // 3. SwinIR / HAT (`layers.0.residual_group.blocks.0.attn.qkv.weight` + `conv_first.weight`)
        if st.contains("conv_first.weight")
            && st.contains("layers.0.residual_group.blocks.0.attn.qkv.weight")
        {
            let cf_m = st.meta("conv_first.weight")?;
            let embed_dim = cf_m.shape[0];
            let in_ch = cf_m.shape[1];
            let conv_first = pack_conv2d_nhwc_bf16(&st, "conv_first", &mut builder)?;
            let mean_vec = if st.contains("mean") {
                st.read_f32_vec("mean")?
            } else {
                vec![0.0, 0.0, 0.0]
            };
            let mean = [
                mean_vec.first().copied().unwrap_or(0.0),
                mean_vec.get(1).copied().unwrap_or(0.0),
                mean_vec.get(2).copied().unwrap_or(0.0),
            ];
            let rpb0 =
                st.meta("layers.0.residual_group.blocks.0.attn.relative_position_bias_table")?;
            let num_heads = rpb0.shape[1];
            let window_size = (((rpb0.shape[0] as f64).sqrt().round() as usize) + 1) / 2;

            let mut groups = Vec::new();
            let mut gi = 0usize;
            while st.contains(&format!(
                "layers.{gi}.residual_group.blocks.0.attn.qkv.weight"
            )) {
                let mut blks = Vec::new();
                let mut bi = 0usize;
                while st.contains(&format!(
                    "layers.{gi}.residual_group.blocks.{bi}.attn.qkv.weight"
                )) {
                    let bp = format!("layers.{gi}.residual_group.blocks.{bi}");
                    let cab = if st.contains(&format!("{bp}.conv_block.cab.0.weight")) {
                        Some((
                            pack_conv2d_nhwc_bf16(
                                &st,
                                &format!("{bp}.conv_block.cab.0"),
                                &mut builder,
                            )?,
                            pack_conv2d_nhwc_bf16(
                                &st,
                                &format!("{bp}.conv_block.cab.2"),
                                &mut builder,
                            )?,
                            pack_conv2d_nhwc_bf16(
                                &st,
                                &format!("{bp}.conv_block.cab.3.attention.1"),
                                &mut builder,
                            )?,
                            pack_conv2d_nhwc_bf16(
                                &st,
                                &format!("{bp}.conv_block.cab.3.attention.3"),
                                &mut builder,
                            )?,
                            0.01f32,
                        ))
                    } else {
                        None
                    };
                    blks.push(SwinAttnBlockSpec {
                        num_heads,
                        shift_size: if bi % 2 == 1 { window_size / 2 } else { 0 },
                        norm1_w: st.read_f32_vec(&format!("{bp}.norm1.weight"))?,
                        norm1_b: st.read_f32_vec(&format!("{bp}.norm1.bias"))?,
                        qkv_w: st.read_f32_vec(&format!("{bp}.attn.qkv.weight"))?,
                        qkv_b: if st.contains(&format!("{bp}.attn.qkv.bias")) {
                            st.read_f32_vec(&format!("{bp}.attn.qkv.bias"))?
                        } else {
                            vec![0.0; 3 * embed_dim]
                        },
                        rel_pos_bias_table: st
                            .read_f32_vec(&format!("{bp}.attn.relative_position_bias_table"))?,
                        proj_w: st.read_f32_vec(&format!("{bp}.attn.proj.weight"))?,
                        proj_b: st.read_f32_vec(&format!("{bp}.attn.proj.bias"))?,
                        cab,
                        norm2_w: st.read_f32_vec(&format!("{bp}.norm2.weight"))?,
                        norm2_b: st.read_f32_vec(&format!("{bp}.norm2.bias"))?,
                        fc1_w: st.read_f32_vec(&format!("{bp}.mlp.fc1.weight"))?,
                        fc1_b: st.read_f32_vec(&format!("{bp}.mlp.fc1.bias"))?,
                        fc2_w: st.read_f32_vec(&format!("{bp}.mlp.fc2.weight"))?,
                        fc2_b: st.read_f32_vec(&format!("{bp}.mlp.fc2.bias"))?,
                    });
                    bi += 1;
                }
                let ocab = if st.contains(&format!("layers.{gi}.overlap_attn.qkv.weight")) {
                    let op = format!("layers.{gi}.overlap_attn");
                    let orpb = st.meta(&format!("{op}.relative_position_bias_table"))?;
                    let o_heads = orpb.shape[1];
                    let sum_minus_1 = (orpb.shape[0] as f64).sqrt().round() as usize;
                    let overlap_win_size = (sum_minus_1 + 1).saturating_sub(window_size);
                    Some(OcaBlockSpec {
                        num_heads: o_heads,
                        overlap_win_size,
                        norm1_w: st.read_f32_vec(&format!("{op}.norm1.weight"))?,
                        norm1_b: st.read_f32_vec(&format!("{op}.norm1.bias"))?,
                        qkv_w: st.read_f32_vec(&format!("{op}.qkv.weight"))?,
                        qkv_b: if st.contains(&format!("{op}.qkv.bias")) {
                            st.read_f32_vec(&format!("{op}.qkv.bias"))?
                        } else {
                            vec![0.0; 3 * embed_dim]
                        },
                        rel_pos_bias_table: st
                            .read_f32_vec(&format!("{op}.relative_position_bias_table"))?,
                        proj_w: st.read_f32_vec(&format!("{op}.proj.weight"))?,
                        proj_b: st.read_f32_vec(&format!("{op}.proj.bias"))?,
                        norm2_w: st.read_f32_vec(&format!("{op}.norm2.weight"))?,
                        norm2_b: st.read_f32_vec(&format!("{op}.norm2.bias"))?,
                        fc1_w: st.read_f32_vec(&format!("{op}.mlp.fc1.weight"))?,
                        fc1_b: st.read_f32_vec(&format!("{op}.mlp.fc1.bias"))?,
                        fc2_w: st.read_f32_vec(&format!("{op}.mlp.fc2.weight"))?,
                        fc2_b: st.read_f32_vec(&format!("{op}.mlp.fc2.bias"))?,
                    })
                } else {
                    None
                };
                let res_conv =
                    pack_conv2d_nhwc_bf16(&st, &format!("layers.{gi}.conv"), &mut builder)?;
                groups.push(SwinResidualGroupSpec {
                    blocks: blks,
                    ocab,
                    res_conv,
                });
                gi += 1;
            }
            let norm_w = st.read_f32_vec("norm.weight")?;
            let norm_b = st.read_f32_vec("norm.bias")?;
            let conv_after_body = if st.contains("conv_after_body.weight") {
                pack_conv2d_nhwc_bf16(&st, "conv_after_body", &mut builder)?
            } else {
                pack_conv2d_nhwc_bf16(&st, "conv_after_body.0", &mut builder)?
            };
            let conv_before_upsample = if st.contains("conv_before_upsample.0.weight") {
                Some(pack_conv2d_nhwc_bf16(
                    &st,
                    "conv_before_upsample.0",
                    &mut builder,
                )?)
            } else {
                None
            };
            let mut upsample_convs = Vec::new();
            let mut scale = 1usize;
            for ui in (0..8).step_by(2) {
                let uk = format!("upsample.{ui}.weight");
                if st.contains(&uk) {
                    let um = st.meta(&uk)?;
                    let r = ((um.shape[0] / um.shape[1]) as f64).sqrt().round() as usize;
                    scale *= r.max(1);
                    upsample_convs.push(pack_conv2d_nhwc_bf16(
                        &st,
                        &format!("upsample.{ui}"),
                        &mut builder,
                    )?);
                }
            }
            let cl_m = st.meta("conv_last.weight")?;
            let out_ch = cl_m.shape[0];
            let conv_last = pack_conv2d_nhwc_bf16(&st, "conv_last", &mut builder)?;
            let weights_vmm = upload_blob_vmm(backend, &st, builder)?;
            return Ok(Self {
                backend: Arc::clone(backend),
                arch: PixelUpscalerArchKind::SwinIrHat,
                scale,
                in_channels: in_ch,
                out_channels: out_ch,
                body: PixelUpscalerBody::SwinIrHat(SwinIrHatSpec {
                    in_ch,
                    out_ch,
                    embed_dim,
                    window_size,
                    scale,
                    img_range: 1.0,
                    mean,
                    conv_first,
                    groups,
                    norm_w,
                    norm_b,
                    conv_after_body,
                    conv_before_upsample,
                    upsample_convs,
                    conv_last,
                }),
                weights_vmm,
                weights_mirror: None,
                scratch_vmm: None,
                scratch_cap: 0,
                parked: false,
            });
        }

        // 4. ESRGAN / RealESRGAN / BSRGAN (`RRDBNet` old-arch `model.0` or new-arch `conv_first`)
        let is_old =
            st.contains("model.0.weight") && st.contains("model.1.sub.0.RDB1.conv1.0.weight");
        let is_new = st.contains("conv_first.weight")
            && (st.contains("body.0.rdb1.conv1.weight")
                || st.contains("RRDB_trunk.0.RDB1.conv1.weight"));
        if is_old || is_new {
            let fea_pfx = if is_old { "model.0" } else { "conv_first" };
            let fea_m = st.meta(&format!("{fea_pfx}.weight"))?;
            let nf = fea_m.shape[0];
            let raw_in_nc = fea_m.shape[1];
            let fea_conv = pack_conv2d_nhwc_bf16(&st, fea_pfx, &mut builder)?;

            let mut blocks = Vec::new();
            let mut bi = 0usize;
            let mut gc = 32usize;
            loop {
                let probe = if is_old {
                    format!("model.1.sub.{bi}.RDB1.conv1.0.weight")
                } else if st.contains(&format!("body.{bi}.rdb1.conv1.weight")) {
                    format!("body.{bi}.rdb1.conv1.weight")
                } else {
                    format!("RRDB_trunk.{bi}.RDB1.conv1.weight")
                };
                if !st.contains(&probe) {
                    break;
                }
                if bi == 0 {
                    gc = st.meta(&probe)?.shape[0];
                }
                let mut rdb_vec = Vec::with_capacity(3);
                for ri in 1..=3 {
                    let rpfx = if is_old {
                        format!("model.1.sub.{bi}.RDB{ri}")
                    } else if st.contains(&format!("body.{bi}.rdb{ri}.conv1.weight")) {
                        format!("body.{bi}.rdb{ri}")
                    } else {
                        format!("RRDB_trunk.{bi}.RDB{ri}")
                    };
                    let mut convs_vec = Vec::with_capacity(5);
                    for ci in 1..=5 {
                        let cpfx = if is_old {
                            format!("{rpfx}.conv{ci}.0")
                        } else {
                            format!("{rpfx}.conv{ci}")
                        };
                        convs_vec.push(pack_conv2d_nhwc_bf16(&st, &cpfx, &mut builder)?);
                    }
                    let c1x1_pfx = if is_old {
                        format!("{rpfx}.conv1x1.0")
                    } else {
                        format!("{rpfx}.conv1x1")
                    };
                    let conv1x1 = if st.contains(&format!("{c1x1_pfx}.weight")) {
                        Some(pack_conv2d_nhwc_bf16(&st, &c1x1_pfx, &mut builder)?)
                    } else if st.contains(&format!("{rpfx}.conv1x1.weight")) {
                        Some(pack_conv2d_nhwc_bf16(
                            &st,
                            &format!("{rpfx}.conv1x1"),
                            &mut builder,
                        )?)
                    } else {
                        None
                    };
                    let convs: [Conv2dNhwcSpec; 5] = convs_vec
                        .try_into()
                        .map_err(|_| anyhow::anyhow!("RDB expected 5 convs"))?;
                    rdb_vec.push(RdbSpec { convs, conv1x1 });
                }
                let rdbs: [RdbSpec; 3] = rdb_vec
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("RRDB expected 3 RDBs"))?;
                blocks.push(RrdbBlockSpec { rdbs });
                bi += 1;
            }
            let nb = blocks.len();
            let trunk_pfx = if is_old {
                format!("model.1.sub.{nb}")
            } else if st.contains("conv_body.weight") {
                "conv_body".to_string()
            } else {
                "trunk_conv".to_string()
            };
            let trunk_conv = pack_conv2d_nhwc_bf16(&st, &trunk_pfx, &mut builder)?;

            let mut upconvs = Vec::new();
            if is_old {
                // Old-arch indices: `model.3`, `model.6`, `model.9`... until `HRconv` (`hr_idx`) and `conv_last` (`hr_idx + 2`)
                let mut max_model_idx = 0usize;
                for k in st.tensor_names() {
                    if let Some(rest) = k.strip_prefix("model.") {
                        if let Some(num_s) = rest.split('.').next() {
                            if let Ok(n) = num_s.parse::<usize>() {
                                max_model_idx = max_model_idx.max(n);
                            }
                        }
                    }
                }
                // `conv_last` is `model.{max_model_idx}`, `hr_conv` is `model.{max_model_idx - 2}`
                let hr_idx = max_model_idx.saturating_sub(2);
                let mut u_idx = 3usize;
                while u_idx < hr_idx {
                    if st.contains(&format!("model.{u_idx}.weight")) {
                        upconvs.push(pack_conv2d_nhwc_bf16(
                            &st,
                            &format!("model.{u_idx}"),
                            &mut builder,
                        )?);
                    }
                    u_idx += 3;
                }
                let hr_conv = pack_conv2d_nhwc_bf16(&st, &format!("model.{hr_idx}"), &mut builder)?;
                let conv_last =
                    pack_conv2d_nhwc_bf16(&st, &format!("model.{max_model_idx}"), &mut builder)?;
                let out_nc = conv_last.c_out;
                let internal_scale = 1usize << upconvs.len();
                let (shuffle_factor, in_nc) = if raw_in_nc == out_nc * 4 && internal_scale >= 2 {
                    (2usize, out_nc)
                } else if raw_in_nc == out_nc * 16 && internal_scale >= 4 {
                    (4usize, out_nc)
                } else {
                    (1usize, raw_in_nc)
                };
                let true_scale = (internal_scale / shuffle_factor).max(1);
                let weights_vmm = upload_blob_vmm(backend, &st, builder)?;
                return Ok(Self {
                    backend: Arc::clone(backend),
                    arch: PixelUpscalerArchKind::EsrganRrdb,
                    scale: true_scale,
                    in_channels: in_nc,
                    out_channels: out_nc,
                    body: PixelUpscalerBody::Esrgan(EsrganSpec {
                        nf,
                        gc,
                        in_nc,
                        out_nc,
                        shuffle_factor,
                        true_scale,
                        fea_conv,
                        blocks,
                        trunk_conv,
                        upconvs,
                        hr_conv,
                        conv_last,
                    }),
                    weights_vmm,
                    weights_mirror: None,
                    scratch_vmm: None,
                    scratch_cap: 0,
                    parked: false,
                });
            } else {
                let mut ui = 1usize;
                loop {
                    let up_p = if st.contains(&format!("conv_up{ui}.weight")) {
                        Some(format!("conv_up{ui}"))
                    } else if st.contains(&format!("upconv{ui}.weight")) {
                        Some(format!("upconv{ui}"))
                    } else {
                        None
                    };
                    if let Some(p) = up_p {
                        upconvs.push(pack_conv2d_nhwc_bf16(&st, &p, &mut builder)?);
                        ui += 1;
                    } else {
                        break;
                    }
                }
                let hr_pfx = if st.contains("conv_hr.weight") {
                    "conv_hr"
                } else {
                    "HRconv"
                };
                let hr_conv = pack_conv2d_nhwc_bf16(&st, hr_pfx, &mut builder)?;
                let conv_last = pack_conv2d_nhwc_bf16(&st, "conv_last", &mut builder)?;
                let out_nc = conv_last.c_out;
                let internal_scale = 1usize << upconvs.len();
                let (shuffle_factor, in_nc) = if raw_in_nc == out_nc * 4 && internal_scale >= 2 {
                    (2usize, out_nc)
                } else if raw_in_nc == out_nc * 16 && internal_scale >= 4 {
                    (4usize, out_nc)
                } else {
                    (1usize, raw_in_nc)
                };
                let true_scale = (internal_scale / shuffle_factor).max(1);
                let weights_vmm = upload_blob_vmm(backend, &st, builder)?;
                return Ok(Self {
                    backend: Arc::clone(backend),
                    arch: PixelUpscalerArchKind::EsrganRrdb,
                    scale: true_scale,
                    in_channels: in_nc,
                    out_channels: out_nc,
                    body: PixelUpscalerBody::Esrgan(EsrganSpec {
                        nf,
                        gc,
                        in_nc,
                        out_nc,
                        shuffle_factor,
                        true_scale,
                        fea_conv,
                        blocks,
                        trunk_conv,
                        upconvs,
                        hr_conv,
                        conv_last,
                    }),
                    weights_vmm,
                    weights_mirror: None,
                    scratch_vmm: None,
                    scratch_cap: 0,
                    parked: false,
                });
            }
        }

        bail!(
            "Unsupported pixel upscaler checkpoint `{}` (expected ESRGAN/RRDBNet, SPAN, RealPLKSR, or SwinIR/HAT)",
            path.display()
        )
    }

    pub fn arch(&self) -> PixelUpscalerArchKind {
        self.arch
    }

    pub fn scale(&self) -> usize {
        self.scale
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    pub fn exact_footprint(&self, tile_hw: usize) -> ExactFootprint {
        let out_hw = tile_hw * self.scale;
        let est_scratch = out_hw * out_hw * 256 * 2 * 4 + IM2COL_TILE_CAP_BYTES;
        ExactFootprint::new(
            "pixel_upscaler",
            self.weights_vmm.len_bytes(),
            est_scratch,
            Vec::new(),
        )
    }

    fn ensure_scratch(&mut self, bytes: usize) -> Result<*mut c_void> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        let req = bytes.max(4 << 20);
        if self.scratch_cap < req || self.scratch_vmm.is_none() {
            self.scratch_vmm = None;
            let alloc = VmmAllocation::alloc(&self.backend, req)?;
            self.scratch_cap = alloc.mapped_bytes();
            self.scratch_vmm = Some(alloc);
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_mut_ptr())
    }

    /// Upscales `[B, C_in, H, W]` in `[0, 1]` to `[B, C_out, H * scale, W * scale]` in `[0, 1]`,
    /// automatically tiling with overlap feathering (`tile_size = 512, overlap = 32` by default)
    /// whenever `tiled` is true, `H`/`W > tile_size`, or VMM headroom requires tiling.
    pub fn upscale_nchw_01(
        &mut self,
        img_01: &[f32],
        b: usize,
        h: usize,
        w: usize,
        tile_size_opt: Option<usize>,
        overlap_opt: Option<usize>,
        force_tiled: bool,
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        let expected = b * self.in_channels * h * w;
        if img_01.len() != expected {
            bail!(
                "PixelUpscaleEngine: input len {} != expected {} ([{}, {}, {}, {}])",
                img_01.len(),
                expected,
                b,
                self.in_channels,
                h,
                w
            );
        }
        let tile = tile_size_opt.unwrap_or(512).max(64);
        let overlap = overlap_opt.unwrap_or(32).min(tile / 2);
        let full_est =
            (b * (h * self.scale) * (w * self.scale) * 128 * 2 * 5) + IM2COL_TILE_CAP_BYTES;
        let use_tiling = force_tiled
            || tile_size_opt.is_some() && (h > tile || w > tile)
            || (self.arch == PixelUpscalerArchKind::SwinIrHat && (h > 256 || w > 256))
            || should_auto_tile_vmm(&self.backend, full_est, 512 << 20, false);

        let oh = h * self.scale;
        let ow = w * self.scale;
        let out_c = self.out_channels;

        let mut out = if use_tiling && (h > tile || w > tile) {
            let s = self.scale as f64;
            let sc = self.scale;
            tiled_scale_multidim_f32(
                img_01,
                &[b, self.in_channels, h, w],
                &[oh, ow],
                out_c,
                &[tile.min(h), tile.min(w)],
                &[overlap, overlap],
                &[s, s],
                |tile_in, t_sh| {
                    let (tb, _, th, tw) = (t_sh[0], t_sh[1], t_sh[2], t_sh[3]);
                    let y = self.forward_untiled_nchw(tile_in, tb, th, tw)?;
                    Ok((y, vec![th * sc, tw * sc]))
                },
            )?
        } else {
            self.forward_untiled_nchw(img_01, b, h, w)?
        };

        for v in &mut out {
            *v = v.clamp(0.0, 1.0);
        }
        Ok((out, vec![b, out_c, oh, ow]))
    }

    fn forward_untiled_nchw(
        &mut self,
        x: &[f32],
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>> {
        match self.body.clone() {
            PixelUpscalerBody::Esrgan(spec) => self.exec_esrgan_gpu(&spec, x, b, h, w),
            PixelUpscalerBody::Span(spec) => self.exec_span_gpu(&spec, x, b, h, w),
            PixelUpscalerBody::RealPlksr(spec) => self.exec_realplksr_gpu(&spec, x, b, h, w),
            PixelUpscalerBody::SwinIrHat(spec) => self.exec_swinir_hat_gpu(&spec, x, b, h, w),
        }
    }

    fn exec_esrgan_gpu(
        &mut self,
        spec: &EsrganSpec,
        x_nchw: &[f32],
        b: usize,
        orig_h: usize,
        orig_w: usize,
    ) -> Result<Vec<f32>> {
        let (x_feed, h0, w0) = if spec.shuffle_factor > 1 {
            pixel_unshuffle_nchw_reflect_pad(
                x_nchw,
                b,
                spec.in_nc,
                orig_h,
                orig_w,
                spec.shuffle_factor,
            )
        } else {
            (x_nchw.to_vec(), orig_h, orig_w)
        };
        let internal_scale = 1usize << spec.upconvs.len();
        let max_hw = (h0 * internal_scale) * (w0 * internal_scale);
        let max_cat_c = spec.nf + 4 * spec.gc;
        let align = |n: usize| (n + 255) & !255;

        let slot_nf = align(b * max_hw * spec.nf.max(spec.fea_conv.c_in) * 2);
        let slot_cat = align(b * h0 * w0 * max_cat_c * 2);
        let slot_gc = align(b * h0 * w0 * spec.gc * 2);
        let im2col_b = align(IM2COL_TILE_CAP_BYTES.max(8 << 20));
        let io_f32_b = align((x_feed.len().max(b * spec.out_nc * max_hw)) * 4);
        let total_ws = slot_nf * 4 + slot_cat * 2 + slot_gc * 3 + im2col_b + io_f32_b;
        let ws_base = self.ensure_scratch(total_ws)? as *mut u8;
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();

        unsafe {
            let fea_orig = ws_base as *mut c_void;
            let trunk = ws_base.add(slot_nf) as *mut c_void;
            let rdb_u = ws_base.add(slot_nf * 2) as *mut c_void;
            let tmp_nf = ws_base.add(slot_nf * 3) as *mut c_void;
            let mut cat_cur = ws_base.add(slot_nf * 4) as *mut c_void;
            let mut cat_nxt = ws_base.add(slot_nf * 4 + slot_cat) as *mut c_void;
            let gc_out = ws_base.add(slot_nf * 4 + slot_cat * 2) as *mut c_void;
            let gc_tmp = ws_base.add(slot_nf * 4 + slot_cat * 2 + slot_gc) as *mut c_void;
            let gc_x2 = ws_base.add(slot_nf * 4 + slot_cat * 2 + slot_gc * 2) as *mut c_void;
            let im2col = ws_base.add(slot_nf * 4 + slot_cat * 2 + slot_gc * 3) as *mut c_void;
            let io_f32 =
                ws_base.add(slot_nf * 4 + slot_cat * 2 + slot_gc * 3 + im2col_b) as *mut c_void;

            backend.h2d_copy_sync(io_f32, bytemuck::cast_slice::<_, u8>(&x_feed))?;
            dk_nchw_to_nhwc_bf16(
                io_f32,
                trunk,
                b as i32,
                spec.fea_conv.c_in as i32,
                (h0 * w0) as i32,
                0,
                stream,
            );
            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.fea_conv,
                w_base,
                trunk,
                im2col,
                fea_orig,
                std::ptr::null(),
                0.0,
                b,
                h0,
                w0,
                h0,
                w0,
                1,
                1,
                1,
                1,
            )?;
            let nf_bytes = b * h0 * w0 * spec.nf * 2;
            let rows = (b * h0 * w0) as i64;
            dinkster_hal::d2d_copy_async(trunk, fea_orig, nf_bytes, stream)?;

            for blk in &spec.blocks {
                dinkster_hal::d2d_copy_async(rdb_u, trunk, nf_bytes, stream)?;
                for rdb in &blk.rdbs {
                    dinkster_hal::d2d_copy_async(cat_cur, rdb_u, nf_bytes, stream)?;
                    let mut cur_c = spec.nf;
                    for ci in 0..4 {
                        exec_conv2d_nhwc_bf16(
                            &backend,
                            &rdb.convs[ci],
                            w_base,
                            cat_cur,
                            im2col,
                            gc_out,
                            std::ptr::null(),
                            0.0,
                            b,
                            h0,
                            w0,
                            h0,
                            w0,
                            1,
                            1,
                            1,
                            1,
                        )?;
                        apply_lrelu_gpu_bf16(&backend, gc_out, gc_tmp, b * h0 * w0 * spec.gc, 0.2);
                        if ci == 1 {
                            if let Some(c1x1) = &rdb.conv1x1 {
                                exec_conv2d_nhwc_bf16(
                                    &backend,
                                    c1x1,
                                    w_base,
                                    rdb_u,
                                    im2col,
                                    gc_tmp,
                                    std::ptr::null(),
                                    0.0,
                                    b,
                                    h0,
                                    w0,
                                    h0,
                                    w0,
                                    1,
                                    1,
                                    0,
                                    0,
                                )?;
                                dk_scaled_add_bf16(
                                    gc_out,
                                    gc_tmp,
                                    1.0,
                                    (b * h0 * w0 * spec.gc) as i64,
                                    stream,
                                );
                            }
                            if rdb.conv1x1.is_some() {
                                dinkster_hal::d2d_copy_async(
                                    gc_x2,
                                    gc_out,
                                    b * h0 * w0 * spec.gc * 2,
                                    stream,
                                )?;
                            }
                        } else if ci == 3 && rdb.conv1x1.is_some() {
                            dk_scaled_add_bf16(
                                gc_out,
                                gc_x2,
                                1.0,
                                (b * h0 * w0 * spec.gc) as i64,
                                stream,
                            );
                        }
                        dk_concat_last_dim_bf16(
                            cat_cur,
                            cur_c as i32,
                            gc_out,
                            spec.gc as i32,
                            cat_nxt,
                            rows,
                            stream,
                        );
                        cur_c += spec.gc;
                        std::mem::swap(&mut cat_cur, &mut cat_nxt);
                    }
                    // `conv5` has NO activation; `rdb_u = rdb_u + 0.2 * conv5(cat_cur)`
                    exec_conv2d_nhwc_bf16(
                        &backend,
                        &rdb.convs[4],
                        w_base,
                        cat_cur,
                        im2col,
                        tmp_nf,
                        std::ptr::null(),
                        0.0,
                        b,
                        h0,
                        w0,
                        h0,
                        w0,
                        1,
                        1,
                        1,
                        1,
                    )?;
                    dk_scaled_add_bf16(rdb_u, tmp_nf, 0.2, (b * h0 * w0 * spec.nf) as i64, stream);
                }
                // Outer RRDB residual: `trunk = trunk + 0.2 * (rdb_u - trunk)`!
                // Wait: in RRDB: `out = rdb3(rdb2(rdb1(x))); return out * 0.2 + x * 0.8`?
                // NO! In `RRDB.forward(x)`:
                // `out = self.RDB1(x); out = self.RDB2(out); out = self.RDB3(out); return out * 0.2 + x`!
                // Notice `out * 0.2 + x` multiplies `out` (which already contains `x`!) by `0.2` and ADDS `x` (`1.2 * x + 0.2 * delta`)?
                // YES! `RRDB.forward` in ESRGAN literally does `return out.mul(0.2) + x`!
                // Wait: `trunk` IS `x`, and `rdb_u` IS `out`! So `trunk = trunk + 0.2 * rdb_u`!
                dk_scaled_add_bf16(trunk, rdb_u, 0.2, (b * h0 * w0 * spec.nf) as i64, stream);
            }

            // `fea = fea_orig + trunk_conv(trunk)`
            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.trunk_conv,
                w_base,
                trunk,
                im2col,
                tmp_nf,
                fea_orig,
                1.0,
                b,
                h0,
                w0,
                h0,
                w0,
                1,
                1,
                1,
                1,
            )?;
            let mut cur_ptr = tmp_nf;
            let mut nxt_ptr = trunk;
            let mut cur_h = h0;
            let mut cur_w = w0;
            for up in &spec.upconvs {
                dk_upsample2x_nearest_nhwc_bf16(
                    cur_ptr,
                    rdb_u,
                    b as i32,
                    cur_h as i32,
                    cur_w as i32,
                    spec.nf as i32,
                    stream,
                );
                cur_h *= 2;
                cur_w *= 2;
                exec_conv2d_nhwc_bf16(
                    &backend,
                    up,
                    w_base,
                    rdb_u,
                    im2col,
                    nxt_ptr,
                    std::ptr::null(),
                    0.0,
                    b,
                    cur_h,
                    cur_w,
                    cur_h,
                    cur_w,
                    1,
                    1,
                    1,
                    1,
                )?;
                apply_lrelu_gpu_bf16(&backend, nxt_ptr, rdb_u, b * cur_h * cur_w * spec.nf, 0.2);
                std::mem::swap(&mut cur_ptr, &mut nxt_ptr);
            }

            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.hr_conv,
                w_base,
                cur_ptr,
                im2col,
                nxt_ptr,
                std::ptr::null(),
                0.0,
                b,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                1,
                1,
            )?;
            apply_lrelu_gpu_bf16(&backend, nxt_ptr, rdb_u, b * cur_h * cur_w * spec.nf, 0.2);

            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.conv_last,
                w_base,
                nxt_ptr,
                im2col,
                cur_ptr,
                std::ptr::null(),
                0.0,
                b,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                1,
                1,
            )?;
            dk_nhwc_bf16_to_nchw(
                cur_ptr,
                io_f32,
                b as i32,
                spec.out_nc as i32,
                (cur_h * cur_w) as i32,
                0,
                stream,
            );
            let full_elems = b * spec.out_nc * cur_h * cur_w;
            let mut full_out = vec![0.0f32; full_elems];
            backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut full_out), io_f32)?;

            let th = orig_h * spec.true_scale;
            let tw = orig_w * spec.true_scale;
            if th == cur_h && tw == cur_w {
                Ok(full_out)
            } else {
                let mut cropped = vec![0.0f32; b * spec.out_nc * th * tw];
                for bc in 0..(b * spec.out_nc) {
                    for y in 0..th {
                        cropped[(bc * th + y) * tw..(bc * th + y + 1) * tw].copy_from_slice(
                            &full_out[(bc * cur_h + y) * cur_w..(bc * cur_h + y) * cur_w + tw],
                        );
                    }
                }
                Ok(cropped)
            }
        }
    }

    fn exec_span_gpu(
        &mut self,
        spec: &SpanSpec,
        x_nchw: &[f32],
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>> {
        let mut x_pre = x_nchw.to_vec();
        if spec.use_norm && spec.in_ch == 3 {
            let rgb_mean = [0.4488f32, 0.4371, 0.4040];
            let hw = h * w;
            for bi in 0..b {
                for c in 0..3 {
                    let m = rgb_mean[c];
                    for v in &mut x_pre[(bi * 3 + c) * hw..(bi * 3 + c + 1) * hw] {
                        *v = (*v - m) * 255.0;
                    }
                }
            }
        }
        let hw = h * w;
        let ps_ch = spec.upsampler_conv.c_out;
        let align = |n: usize| (n + 255) & !255;
        let slot_nf = align(b * hw * spec.nf.max(ps_ch) * 2);
        let slot_4nf = align(b * hw * spec.nf * 4 * 2);
        let im2col_b = align(IM2COL_TILE_CAP_BYTES.max(8 << 20));
        let io_f32_b = align((x_pre.len().max(b * ps_ch * hw)) * 4);
        let total_ws = slot_nf * 7 + slot_4nf + im2col_b + io_f32_b;
        let ws_base = self.ensure_scratch(total_ws)? as *mut u8;
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();

        unsafe {
            let out_feat = ws_base as *mut c_void;
            let out_b1 = ws_base.add(slot_nf) as *mut c_void;
            let out_b5_2 = ws_base.add(slot_nf * 2) as *mut c_void;
            let cur = ws_base.add(slot_nf * 3) as *mut c_void;
            let nxt = ws_base.add(slot_nf * 4) as *mut c_void;
            let tmp1 = ws_base.add(slot_nf * 5) as *mut c_void;
            let tmp2 = ws_base.add(slot_nf * 6) as *mut c_void;
            let cat_buf = ws_base.add(slot_nf * 7) as *mut c_void;
            let im2col = ws_base.add(slot_nf * 7 + slot_4nf) as *mut c_void;
            let io_f32 = ws_base.add(slot_nf * 7 + slot_4nf + im2col_b) as *mut c_void;

            backend.h2d_copy_sync(io_f32, bytemuck::cast_slice::<_, u8>(&x_pre))?;
            dk_nchw_to_nhwc_bf16(
                io_f32,
                cur,
                b as i32,
                spec.in_ch as i32,
                hw as i32,
                0,
                stream,
            );
            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.conv_1,
                w_base,
                cur,
                im2col,
                out_feat,
                std::ptr::null(),
                0.0,
                b,
                h,
                w,
                h,
                w,
                1,
                1,
                1,
                1,
            )?;
            let nf_elems = b * hw * spec.nf;
            let nf_bytes = nf_elems * 2;
            dinkster_hal::d2d_copy_async(cur, out_feat, nf_bytes, stream)?;

            let mut host_x = vec![0u16; nf_elems];
            let mut host_o3 = vec![0u16; nf_elems];
            for (bi, blk) in spec.blocks.iter().enumerate() {
                exec_conv2d_nhwc_bf16(
                    &backend,
                    &blk.c1,
                    w_base,
                    cur,
                    im2col,
                    tmp1,
                    std::ptr::null(),
                    0.0,
                    b,
                    h,
                    w,
                    h,
                    w,
                    1,
                    1,
                    1,
                    1,
                )?;
                if bi == 5 {
                    // Save pre-SiLU `out1` of `block_6` into `out_b5_2`!
                    dinkster_hal::d2d_copy_async(out_b5_2, tmp1, nf_bytes, stream)?;
                }
                dk_silu_bf16(tmp1, tmp1, nf_elems as i64, stream);
                exec_conv2d_nhwc_bf16(
                    &backend,
                    &blk.c2,
                    w_base,
                    tmp1,
                    im2col,
                    tmp2,
                    std::ptr::null(),
                    0.0,
                    b,
                    h,
                    w,
                    h,
                    w,
                    1,
                    1,
                    1,
                    1,
                )?;
                dk_silu_bf16(tmp2, tmp2, nf_elems as i64, stream);
                exec_conv2d_nhwc_bf16(
                    &backend,
                    &blk.c3,
                    w_base,
                    tmp2,
                    im2col,
                    nxt,
                    std::ptr::null(),
                    0.0,
                    b,
                    h,
                    w,
                    h,
                    w,
                    1,
                    1,
                    1,
                    1,
                )?;
                // `sim_att = sigmoid(out3) - 0.5; out = (out3 + x) * sim_att`
                backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut host_x), cur)?;
                backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut host_o3), nxt)?;
                host_o3
                    .par_iter_mut()
                    .zip(host_x.par_iter())
                    .for_each(|(o3_b, &x_b)| {
                        let o3 = bf16::from_bits(*o3_b).to_f32();
                        let xv = bf16::from_bits(x_b).to_f32();
                        let sim_att = (1.0f32 / (1.0f32 + (-o3).exp())) - 0.5f32;
                        *o3_b = bf16::from_f32((o3 + xv) * sim_att).to_bits();
                    });
                backend.h2d_copy_sync(cur, bytemuck::cast_slice::<_, u8>(&host_o3))?;
                if bi == 0 {
                    dinkster_hal::d2d_copy_async(out_b1, cur, nf_bytes, stream)?;
                }
            }

            // `out_b6 = conv_2(out_b6)`
            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.conv_2,
                w_base,
                cur,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b,
                h,
                w,
                h,
                w,
                1,
                1,
                1,
                1,
            )?;
            let rows = (b * hw) as i64;
            // `cat([out_feature, out_b6, out_b1, out_b5_2], dim=C)`
            dk_concat_last_dim_bf16(
                out_feat,
                spec.nf as i32,
                nxt,
                spec.nf as i32,
                tmp1,
                rows,
                stream,
            );
            dk_concat_last_dim_bf16(
                out_b1,
                spec.nf as i32,
                out_b5_2,
                spec.nf as i32,
                tmp2,
                rows,
                stream,
            );
            // Note: `tmp1` and `tmp2` each hold `2 * nf` channels (`<= 2 * slot_nf` fits when we stage via `cat_buf`):
            // Let's make sure `tmp1` and `tmp2` don't overlap when `2 * nf > ps_ch`: do 3 sequential concats into `cat_buf` / `cat_tmp`!
            let mut host_f = vec![0u16; nf_elems];
            let mut host_6 = vec![0u16; nf_elems];
            let mut host_1 = vec![0u16; nf_elems];
            let mut host_52 = vec![0u16; nf_elems];
            backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut host_f), out_feat)?;
            backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut host_6), nxt)?;
            backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut host_1), out_b1)?;
            backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut host_52), out_b5_2)?;
            let mut cat_host = vec![0u16; nf_elems * 4];
            let nf = spec.nf;
            for p in 0..(b * hw) {
                let d = &mut cat_host[p * 4 * nf..(p + 1) * 4 * nf];
                d[0..nf].copy_from_slice(&host_f[p * nf..(p + 1) * nf]);
                d[nf..2 * nf].copy_from_slice(&host_6[p * nf..(p + 1) * nf]);
                d[2 * nf..3 * nf].copy_from_slice(&host_1[p * nf..(p + 1) * nf]);
                d[3 * nf..4 * nf].copy_from_slice(&host_52[p * nf..(p + 1) * nf]);
            }
            backend.h2d_copy_sync(cat_buf, bytemuck::cast_slice::<_, u8>(&cat_host))?;

            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.conv_cat,
                w_base,
                cat_buf,
                im2col,
                cur,
                std::ptr::null(),
                0.0,
                b,
                h,
                w,
                h,
                w,
                1,
                1,
                0,
                0,
            )?;
            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.upsampler_conv,
                w_base,
                cur,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                b,
                h,
                w,
                h,
                w,
                1,
                1,
                1,
                1,
            )?;
            dk_nhwc_bf16_to_nchw(nxt, io_f32, b as i32, ps_ch as i32, hw as i32, 0, stream);
            let mut ps_nchw = vec![0.0f32; b * ps_ch * hw];
            backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut ps_nchw), io_f32)?;
            Ok(pixel_shuffle_nchw(
                &ps_nchw,
                b,
                spec.out_ch,
                spec.scale,
                h,
                w,
            ))
        }
    }

    fn exec_realplksr_gpu(
        &mut self,
        spec: &RealPlksrSpec,
        x_nchw: &[f32],
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>> {
        let hw = h * w;
        let ps_ch = spec.conv_out.c_out;
        let align = |n: usize| (n + 255) & !255;
        let slot_2d = align(b * hw * (spec.dim * 2).max(ps_ch) * 2);
        let im2col_b = align(IM2COL_TILE_CAP_BYTES.max(8 << 20));
        let io_f32_b = align((x_nchw.len().max(b * ps_ch * hw)) * 4);
        let total_ws = slot_2d * 4 + im2col_b + io_f32_b;
        let ws_base = self.ensure_scratch(total_ws)? as *mut u8;
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();

        unsafe {
            let mut cur = ws_base as *mut c_void;
            let mut skip = ws_base.add(slot_2d) as *mut c_void;
            let tmp1 = ws_base.add(slot_2d * 2) as *mut c_void;
            let tmp2 = ws_base.add(slot_2d * 3) as *mut c_void;
            let im2col = ws_base.add(slot_2d * 4) as *mut c_void;
            let io_f32 = ws_base.add(slot_2d * 4 + im2col_b) as *mut c_void;

            backend.h2d_copy_sync(io_f32, bytemuck::cast_slice::<_, u8>(x_nchw))?;
            dk_nchw_to_nhwc_bf16(
                io_f32,
                tmp1,
                b as i32,
                spec.in_ch as i32,
                hw as i32,
                0,
                stream,
            );
            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.conv_in,
                w_base,
                tmp1,
                im2col,
                cur,
                std::ptr::null(),
                0.0,
                b,
                h,
                w,
                h,
                w,
                1,
                1,
                1,
                1,
            )?;

            let dim = spec.dim;
            let dim_elems = b * hw * dim;
            let mut host_2d = vec![0u16; b * hw * dim * 2];
            let mut host_ea = vec![0u16; dim_elems];

            for blk in &spec.blocks {
                dinkster_hal::d2d_copy_async(skip, cur, dim_elems * 2, stream)?;

                if let Some((ln_w, ln_b)) = &blk.layer_norm {
                    backend.d2h_copy_sync(
                        bytemuck::cast_slice_mut::<_, u8>(&mut host_2d[..dim_elems]),
                        cur,
                    )?;
                    host_2d[..dim_elems].par_chunks_mut(dim).for_each(|row| {
                        let mut m = 0.0f32;
                        for &u in row.iter() {
                            m += bf16::from_bits(u).to_f32();
                        }
                        m /= dim as f32;
                        let mut var = 0.0f32;
                        for &u in row.iter() {
                            let d = bf16::from_bits(u).to_f32() - m;
                            var += d * d;
                        }
                        let inv = 1.0f32 / (var / (dim as f32) + 1e-6).sqrt();
                        for c in 0..dim {
                            let v =
                                (bf16::from_bits(row[c]).to_f32() - m) * inv * ln_w[c] + ln_b[c];
                            row[c] = bf16::from_f32(v).to_bits();
                        }
                    });
                    backend
                        .h2d_copy_sync(cur, bytemuck::cast_slice::<_, u8>(&host_2d[..dim_elems]))?;
                }

                // 1) `DCCM`: `Conv3x3(dim -> 2*dim) -> Mish -> Conv3x3(2*dim -> dim)`
                exec_conv2d_nhwc_bf16(
                    &backend,
                    &blk.cm0,
                    w_base,
                    cur,
                    im2col,
                    tmp1,
                    std::ptr::null(),
                    0.0,
                    b,
                    h,
                    w,
                    h,
                    w,
                    1,
                    1,
                    1,
                    1,
                )?;
                let elems2 = b * hw * dim * 2;
                backend.d2h_copy_sync(
                    bytemuck::cast_slice_mut::<_, u8>(&mut host_2d[..elems2]),
                    tmp1,
                )?;
                host_2d[..elems2].par_iter_mut().for_each(|u| {
                    let x = bf16::from_bits(*u).to_f32();
                    let sp = if x > 20.0 { x } else { (1.0f32 + x.exp()).ln() };
                    *u = bf16::from_f32(x * sp.tanh()).to_bits();
                });
                backend.h2d_copy_sync(tmp1, bytemuck::cast_slice::<_, u8>(&host_2d[..elems2]))?;
                exec_conv2d_nhwc_bf16(
                    &backend,
                    &blk.cm2,
                    w_base,
                    tmp1,
                    im2col,
                    tmp2,
                    std::ptr::null(),
                    0.0,
                    b,
                    h,
                    w,
                    h,
                    w,
                    1,
                    1,
                    1,
                    1,
                )?;

                // 2) `PLKConv2d`: partial `17x17` conv on first `pdim` channels (`pdim = 16`)
                backend.d2h_copy_sync(
                    bytemuck::cast_slice_mut::<_, u8>(&mut host_2d[..dim_elems]),
                    tmp2,
                )?;
                let pdim = blk.pdim;
                let k = blk.lk_k;
                let pad = (k / 2) as isize;
                let mut lk_out = host_2d[..dim_elems].to_vec();
                lk_out
                    .par_chunks_mut(w * dim)
                    .enumerate()
                    .for_each(|(by_idx, dst_row)| {
                        let bi = by_idx / h;
                        let y = (by_idx % h) as isize;
                        for x_i in 0..w {
                            let xi = x_i as isize;
                            for co in 0..pdim {
                                let mut acc = blk.lk_b[co];
                                for ky in 0..k {
                                    let sy = y + (ky as isize) - pad;
                                    if sy < 0 || sy >= (h as isize) {
                                        continue;
                                    }
                                    for kx in 0..k {
                                        let sx = xi + (kx as isize) - pad;
                                        if sx < 0 || sx >= (w as isize) {
                                            continue;
                                        }
                                        let src_base =
                                            ((bi * h + (sy as usize)) * w + (sx as usize)) * dim;
                                        let w_base_k = ((co * pdim) * k + ky) * k + kx;
                                        for ci in 0..pdim {
                                            let xv =
                                                bf16::from_bits(host_2d[src_base + ci]).to_f32();
                                            let wv = blk.lk_w_oihw[w_base_k + ci * k * k];
                                            acc += xv * wv;
                                        }
                                    }
                                }
                                dst_row[x_i * dim + co] = bf16::from_f32(acc).to_bits();
                            }
                        }
                    });
                backend.h2d_copy_sync(tmp2, bytemuck::cast_slice::<_, u8>(&lk_out))?;

                // 3) `EA`: `x = x * sigmoid(ea_conv(x))`
                if let Some(ea) = &blk.ea_conv {
                    exec_conv2d_nhwc_bf16(
                        &backend,
                        ea,
                        w_base,
                        tmp2,
                        im2col,
                        tmp1,
                        std::ptr::null(),
                        0.0,
                        b,
                        h,
                        w,
                        h,
                        w,
                        1,
                        1,
                        1,
                        1,
                    )?;
                    backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut host_ea), tmp1)?;
                    lk_out
                        .par_iter_mut()
                        .zip(host_ea.par_iter())
                        .for_each(|(xv_b, &gv_b)| {
                            let xv = bf16::from_bits(*xv_b).to_f32();
                            let gv = bf16::from_bits(gv_b).to_f32();
                            let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                            *xv_b = bf16::from_f32(xv * sig).to_bits();
                        });
                    backend.h2d_copy_sync(tmp2, bytemuck::cast_slice::<_, u8>(&lk_out))?;
                }

                // 4) `refine` (`1x1`) + `GroupNorm(4)` + `+ skip`
                if let Some(gn) = &blk.group_norm {
                    exec_conv2d_nhwc_bf16(
                        &backend,
                        &blk.refine,
                        w_base,
                        tmp2,
                        im2col,
                        tmp1,
                        std::ptr::null(),
                        0.0,
                        b,
                        h,
                        w,
                        h,
                        w,
                        1,
                        1,
                        0,
                        0,
                    )?;
                    dk_groupnorm_silu_nhwc_bf16(
                        tmp1,
                        w_base.add(gn.w_f32_off) as *const f32,
                        w_base.add(gn.b_f32_off) as *const f32,
                        cur,
                        b as i32,
                        hw as i32,
                        dim as i32,
                        gn.num_groups as i32,
                        gn.eps,
                        0, // no SiLU!
                        stream,
                    );
                    dk_scaled_add_bf16(cur, skip, 1.0, dim_elems as i64, stream);
                } else {
                    exec_conv2d_nhwc_bf16(
                        &backend,
                        &blk.refine,
                        w_base,
                        tmp2,
                        im2col,
                        tmp1,
                        skip,
                        1.0,
                        b,
                        h,
                        w,
                        h,
                        w,
                        1,
                        1,
                        0,
                        0,
                    )?;
                    std::mem::swap(&mut cur, &mut skip);
                    dinkster_hal::d2d_copy_async(cur, tmp1, dim_elems * 2, stream)?;
                }
            }

            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.conv_out,
                w_base,
                cur,
                im2col,
                tmp1,
                std::ptr::null(),
                0.0,
                b,
                h,
                w,
                h,
                w,
                1,
                1,
                1,
                1,
            )?;
            dk_nhwc_bf16_to_nchw(tmp1, io_f32, b as i32, ps_ch as i32, hw as i32, 0, stream);
            let mut feats_out = vec![0.0f32; b * ps_ch * hw];
            backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut feats_out), io_f32)?;

            // `feats(x) + repeat_interleave(x, s^2, dim=1)` -> `PixelShuffle(s)`
            let r2 = spec.scale * spec.scale;
            if spec.in_ch * r2 == ps_ch {
                for bi in 0..b {
                    for ci in 0..spec.in_ch {
                        let src =
                            &x_nchw[(bi * spec.in_ch + ci) * hw..(bi * spec.in_ch + ci + 1) * hw];
                        for rep in 0..r2 {
                            let dst = &mut feats_out[(bi * ps_ch + ci * r2 + rep) * hw
                                ..(bi * ps_ch + ci * r2 + rep + 1) * hw];
                            for p in 0..hw {
                                dst[p] += src[p];
                            }
                        }
                    }
                }
            }
            Ok(pixel_shuffle_nchw(
                &feats_out,
                b,
                spec.out_ch,
                spec.scale,
                h,
                w,
            ))
        }
    }

    fn exec_swinir_hat_gpu(
        &mut self,
        spec: &SwinIrHatSpec,
        x_nchw: &[f32],
        b: usize,
        orig_h: usize,
        orig_w: usize,
    ) -> Result<Vec<f32>> {
        let ws = spec.window_size.max(1);
        let mult = if spec.groups.first().and_then(|g| g.ocab.as_ref()).is_some() {
            ws * 2
        } else {
            ws
        };
        let pad_h = (mult - (orig_h % mult)) % mult;
        let pad_w = (mult - (orig_w % mult)) % mult;
        let hp = orig_h + pad_h;
        let wp = orig_w + pad_w;
        let refl = |idx: usize, len: usize| -> usize {
            if idx < len {
                idx
            } else if len > 1 {
                (2 * len - 2).saturating_sub(idx).min(len - 1)
            } else {
                0
            }
        };
        let mut x_pad = vec![0.0f32; b * spec.in_ch * hp * wp];
        for bi in 0..b {
            for c in 0..spec.in_ch {
                let m = if spec.in_ch == 3 { spec.mean[c] } else { 0.0 };
                for y in 0..hp {
                    let sy = refl(y, orig_h);
                    for x_i in 0..wp {
                        let sx = refl(x_i, orig_w);
                        let v = x_nchw[((bi * spec.in_ch + c) * orig_h + sy) * orig_w + sx];
                        x_pad[((bi * spec.in_ch + c) * hp + y) * wp + x_i] =
                            (v - m) * spec.img_range;
                    }
                }
            }
        }

        let dim = spec.embed_dim;
        let hw = hp * wp;
        let align = |n: usize| (n + 255) & !255;
        let max_up_hw = (hp * spec.scale) * (wp * spec.scale);
        let slot_b = align((b * max_up_hw * dim.max(256)) * 2);
        let im2col_b = align(IM2COL_TILE_CAP_BYTES.max(8 << 20));
        let io_f32_b = align((b * dim.max(256) * max_up_hw) * 4);
        let total_ws = slot_b * 3 + im2col_b + io_f32_b;
        let ws_base = self.ensure_scratch(total_ws)? as *mut u8;
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();

        let layernorm_rows = |src: &[f32], nw: &[f32], nb: &[f32], d: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; src.len()];
            out.par_chunks_mut(d)
                .zip(src.par_chunks(d))
                .for_each(|(dst, row)| {
                    let mut m = 0.0f32;
                    for &v in row {
                        m += v;
                    }
                    m /= d as f32;
                    let mut var = 0.0f32;
                    for &v in row {
                        let df = v - m;
                        var += df * df;
                    }
                    let inv = 1.0f32 / (var / (d as f32) + 1e-5).sqrt();
                    for c in 0..d {
                        dst[c] = (row[c] - m) * inv * nw[c] + nb[c];
                    }
                });
            out
        };

        let linear_f32 =
            |x_in: &[f32], w_mat: &[f32], b_vec: &[f32], in_d: usize, out_d: usize| -> Vec<f32> {
                let rows = x_in.len() / in_d;
                let mut y = vec![0.0f32; rows * out_d];
                y.par_chunks_mut(out_d)
                    .zip(x_in.par_chunks(in_d))
                    .for_each(|(dst, r_in)| {
                        for o in 0..out_d {
                            let w_row = &w_mat[o * in_d..(o + 1) * in_d];
                            let mut acc = b_vec[o];
                            for k in 0..in_d {
                                acc += r_in[k] * w_row[k];
                            }
                            dst[o] = acc;
                        }
                    });
                y
            };

        unsafe {
            let f0_dev = ws_base as *mut c_void;
            let tmp1 = ws_base.add(slot_b) as *mut c_void;
            let tmp2 = ws_base.add(slot_b * 2) as *mut c_void;
            let im2col = ws_base.add(slot_b * 3) as *mut c_void;
            let io_f32 = ws_base.add(slot_b * 3 + im2col_b) as *mut c_void;

            backend.h2d_copy_sync(io_f32, bytemuck::cast_slice::<_, u8>(&x_pad))?;
            dk_nchw_to_nhwc_bf16(
                io_f32,
                tmp1,
                b as i32,
                spec.in_ch as i32,
                hw as i32,
                0,
                stream,
            );
            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.conv_first,
                w_base,
                tmp1,
                im2col,
                f0_dev,
                std::ptr::null(),
                0.0,
                b,
                hp,
                wp,
                hp,
                wp,
                1,
                1,
                1,
                1,
            )?;

            // Download `f0` as NHWC `[B, Hp, Wp, dim]` F32
            dk_cast_bf16_to_f32(f0_dev, io_f32 as *mut f32, (b * hw * dim) as i64, stream);
            let mut x_cur = vec![0.0f32; b * hw * dim];
            backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut x_cur), io_f32)?;

            for grp in &spec.groups {
                let grp_res = x_cur.clone();
                for blk in &grp.blocks {
                    let shortcut = x_cur.clone();
                    let normed1 = layernorm_rows(&x_cur, &blk.norm1_w, &blk.norm1_b, dim);

                    // Optional HAT `CAB` branch on `normed1`
                    let cab_feat = if let Some((c0, c2, ca1, ca3, scale_cab)) = &blk.cab {
                        backend.h2d_copy_sync(io_f32, bytemuck::cast_slice::<_, u8>(&normed1))?;
                        dk_cast_f32_to_bf16(
                            io_f32 as *const f32,
                            tmp1,
                            (b * hw * dim) as i64,
                            stream,
                        );
                        let mid_c = c0.c_out;
                        exec_conv2d_nhwc_bf16(
                            &backend,
                            c0,
                            w_base,
                            tmp1,
                            im2col,
                            tmp2,
                            std::ptr::null(),
                            0.0,
                            b,
                            hp,
                            wp,
                            hp,
                            wp,
                            1,
                            1,
                            1,
                            1,
                        )?;
                        let mut mid_f32 = vec![0.0f32; b * hw * mid_c];
                        dk_cast_bf16_to_f32(tmp2, io_f32 as *mut f32, mid_f32.len() as i64, stream);
                        backend.d2h_copy_sync(
                            bytemuck::cast_slice_mut::<_, u8>(&mut mid_f32),
                            io_f32,
                        )?;
                        mid_f32.par_iter_mut().for_each(|v| {
                            let x = *v;
                            *v = 0.5
                                * x
                                * (1.0 + (0.7978845608f32 * (x + 0.044715 * x * x * x)).tanh());
                        });
                        backend.h2d_copy_sync(io_f32, bytemuck::cast_slice::<_, u8>(&mid_f32))?;
                        dk_cast_f32_to_bf16(
                            io_f32 as *const f32,
                            tmp2,
                            mid_f32.len() as i64,
                            stream,
                        );
                        exec_conv2d_nhwc_bf16(
                            &backend,
                            c2,
                            w_base,
                            tmp2,
                            im2col,
                            tmp1,
                            std::ptr::null(),
                            0.0,
                            b,
                            hp,
                            wp,
                            hp,
                            wp,
                            1,
                            1,
                            1,
                            1,
                        )?;
                        let mut cab_out = vec![0.0f32; b * hw * dim];
                        dk_cast_bf16_to_f32(tmp1, io_f32 as *mut f32, cab_out.len() as i64, stream);
                        backend.d2h_copy_sync(
                            bytemuck::cast_slice_mut::<_, u8>(&mut cab_out),
                            io_f32,
                        )?;
                        // ChannelAttention (`AdaptiveAvgPool2d(1) -> ca1 -> ReLU -> ca3 -> Sigmoid`)
                        for bi in 0..b {
                            let slice = &mut cab_out[bi * hw * dim..(bi + 1) * hw * dim];
                            let mut avg = vec![0.0f32; dim];
                            for p in 0..hw {
                                for c in 0..dim {
                                    avg[c] += slice[p * dim + c];
                                }
                            }
                            for c in 0..dim {
                                avg[c] /= hw as f32;
                            }
                            backend.h2d_copy_sync(io_f32, bytemuck::cast_slice::<_, u8>(&avg))?;
                            dk_cast_f32_to_bf16(io_f32 as *const f32, tmp1, dim as i64, stream);
                            exec_conv2d_nhwc_bf16(
                                &backend,
                                ca1,
                                w_base,
                                tmp1,
                                im2col,
                                tmp2,
                                std::ptr::null(),
                                0.0,
                                1,
                                1,
                                1,
                                1,
                                1,
                                1,
                                1,
                                0,
                                0,
                            )?;
                            dk_relu_bf16(tmp2, tmp2, ca1.c_out as i64, stream);
                            exec_conv2d_nhwc_bf16(
                                &backend,
                                ca3,
                                w_base,
                                tmp2,
                                im2col,
                                tmp1,
                                std::ptr::null(),
                                0.0,
                                1,
                                1,
                                1,
                                1,
                                1,
                                1,
                                1,
                                0,
                                0,
                            )?;
                            dk_cast_bf16_to_f32(tmp1, io_f32 as *mut f32, dim as i64, stream);
                            let mut gates = vec![0.0f32; dim];
                            backend.d2h_copy_sync(
                                bytemuck::cast_slice_mut::<_, u8>(&mut gates),
                                io_f32,
                            )?;
                            for g in &mut gates {
                                *g = (*scale_cab) * (1.0f32 / (1.0f32 + (-*g).exp()));
                            }
                            for p in 0..hw {
                                for c in 0..dim {
                                    slice[p * dim + c] *= gates[c];
                                }
                            }
                        }
                        Some(cab_out)
                    } else {
                        None
                    };

                    // Cyclic shift `(-shift, -shift)` + Window MSA (`W-MSA` / `SW-MSA`)
                    let sh = blk.shift_size;
                    let mut shifted = vec![0.0f32; b * hw * dim];
                    for bi in 0..b {
                        for y in 0..hp {
                            let sy = (y + sh) % hp;
                            for x_i in 0..wp {
                                let sx = (x_i + sh) % wp;
                                shifted[((bi * hp + y) * wp + x_i) * dim
                                    ..((bi * hp + y) * wp + x_i + 1) * dim]
                                    .copy_from_slice(
                                        &normed1[((bi * hp + sy) * wp + sx) * dim
                                            ..((bi * hp + sy) * wp + sx + 1) * dim],
                                    );
                            }
                        }
                    }

                    // Build attention mask for SW-MSA
                    let nh_w = hp / ws;
                    let nw_w = wp / ws;
                    let n_win_per_b = nh_w * nw_w;
                    let w2 = ws * ws;
                    let mut img_mask = vec![0i32; hp * wp];
                    if sh > 0 {
                        let h_slices = [(0usize, hp - ws), (hp - ws, hp - sh), (hp - sh, hp)];
                        let w_slices = [(0usize, wp - ws), (wp - ws, wp - sh), (wp - sh, wp)];
                        let mut cnt = 0i32;
                        for &(hs, he) in &h_slices {
                            for &(ws0, we0) in &w_slices {
                                for yy in hs..he {
                                    for xx in ws0..we0 {
                                        img_mask[yy * wp + xx] = cnt;
                                    }
                                }
                                cnt += 1;
                            }
                        }
                    }

                    // Partition windows `[B * nh_w * nw_w, w2, dim]`
                    let total_win = b * n_win_per_b;
                    let mut win_tokens = vec![0.0f32; total_win * w2 * dim];
                    for bi in 0..b {
                        for wy in 0..nh_w {
                            for wx in 0..nw_w {
                                let wi = (bi * nh_w + wy) * nw_w + wx;
                                for py in 0..ws {
                                    for px in 0..ws {
                                        let src_off =
                                            ((bi * hp + wy * ws + py) * wp + (wx * ws + px)) * dim;
                                        let dst_off = ((wi * ws + py) * ws + px) * dim;
                                        win_tokens[dst_off..dst_off + dim]
                                            .copy_from_slice(&shifted[src_off..src_off + dim]);
                                    }
                                }
                            }
                        }
                    }

                    let qkv = linear_f32(&win_tokens, &blk.qkv_w, &blk.qkv_b, dim, 3 * dim);
                    let hd = dim / blk.num_heads;
                    let scale_q = (hd as f32).powf(-0.5);
                    let mut win_out = vec![0.0f32; total_win * w2 * dim];
                    win_out
                        .par_chunks_mut(w2 * dim)
                        .enumerate()
                        .for_each(|(wi, dst_win)| {
                            let w_mod = wi % n_win_per_b;
                            let wy = w_mod / nw_w;
                            let wx = w_mod % nw_w;
                            let qkv_w = &qkv[wi * w2 * 3 * dim..(wi + 1) * w2 * 3 * dim];
                            for h_i in 0..blk.num_heads {
                                for qi in 0..w2 {
                                    let qy = qi / ws;
                                    let qx = qi % ws;
                                    let mask_q = img_mask[(wy * ws + qy) * wp + (wx * ws + qx)];
                                    let q_slice = &qkv_w
                                        [qi * 3 * dim + h_i * hd..qi * 3 * dim + (h_i + 1) * hd];
                                    let mut scores = vec![0.0f32; w2];
                                    let mut max_s = f32::NEG_INFINITY;
                                    for ki in 0..w2 {
                                        let ky = ki / ws;
                                        let kx = ki % ws;
                                        let mask_k = img_mask[(wy * ws + ky) * wp + (wx * ws + kx)];
                                        if sh > 0 && mask_q != mask_k {
                                            scores[ki] = -100.0;
                                            continue;
                                        }
                                        let k_slice = &qkv_w[ki * 3 * dim + dim + h_i * hd
                                            ..ki * 3 * dim + dim + (h_i + 1) * hd];
                                        let mut dot = 0.0f32;
                                        for d_i in 0..hd {
                                            dot += q_slice[d_i] * k_slice[d_i];
                                        }
                                        let ry = (qy + ws - 1) - ky;
                                        let rx = (qx + ws - 1) - kx;
                                        let r_idx = ry * (2 * ws - 1) + rx;
                                        let bias =
                                            blk.rel_pos_bias_table[r_idx * blk.num_heads + h_i];
                                        let s = dot * scale_q + bias;
                                        scores[ki] = s;
                                        if s > max_s {
                                            max_s = s;
                                        }
                                    }
                                    let mut sum_e = 0.0f32;
                                    for s in &mut scores {
                                        *s = (*s - max_s).exp();
                                        sum_e += *s;
                                    }
                                    let inv_e = 1.0f32 / sum_e.max(1e-12);
                                    for d_i in 0..hd {
                                        let mut acc = 0.0f32;
                                        for ki in 0..w2 {
                                            let v_val =
                                                qkv_w[ki * 3 * dim + 2 * dim + h_i * hd + d_i];
                                            acc += scores[ki] * inv_e * v_val;
                                        }
                                        dst_win[qi * dim + h_i * hd + d_i] = acc;
                                    }
                                }
                            }
                        });
                    let attn_proj = linear_f32(&win_out, &blk.proj_w, &blk.proj_b, dim, dim);

                    // Unpartition windows + reverse cyclic shift `(+sh, +sh)`
                    for bi in 0..b {
                        for wy in 0..nh_w {
                            for wx in 0..nw_w {
                                let wi = (bi * nh_w + wy) * nw_w + wx;
                                for py in 0..ws {
                                    for px in 0..ws {
                                        let y_sh = wy * ws + py;
                                        let x_sh = wx * ws + px;
                                        let orig_y = (y_sh + hp - sh) % hp;
                                        let orig_x = (x_sh + wp - sh) % wp;
                                        let dst_off = ((bi * hp + orig_y) * wp + orig_x) * dim;
                                        let src_off = ((wi * ws + py) * ws + px) * dim;
                                        for c in 0..dim {
                                            x_cur[dst_off + c] =
                                                shortcut[dst_off + c] + attn_proj[src_off + c];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(cab_v) = cab_feat {
                        for i in 0..x_cur.len() {
                            x_cur[i] += cab_v[i];
                        }
                    }

                    // MLP (`norm2 -> fc1 -> GELU -> fc2`)
                    let normed2 = layernorm_rows(&x_cur, &blk.norm2_w, &blk.norm2_b, dim);
                    let mlp_dim = blk.fc1_b.len();
                    let mut h_mlp = linear_f32(&normed2, &blk.fc1_w, &blk.fc1_b, dim, mlp_dim);
                    h_mlp.par_iter_mut().for_each(|v| {
                        let x = *v;
                        *v =
                            0.5 * x * (1.0 + (0.7978845608f32 * (x + 0.044715 * x * x * x)).tanh());
                    });
                    let mlp_out = linear_f32(&h_mlp, &blk.fc2_w, &blk.fc2_b, mlp_dim, dim);
                    for i in 0..x_cur.len() {
                        x_cur[i] += mlp_out[i];
                    }
                }

                // Optional HAT `OCAB` (Overlapping Cross-Attention Block)
                if let Some(oca) = &grp.ocab {
                    let shortcut = x_cur.clone();
                    let normed1 = layernorm_rows(&x_cur, &oca.norm1_w, &oca.norm1_b, dim);
                    let qkv_all = linear_f32(&normed1, &oca.qkv_w, &oca.qkv_b, dim, 3 * dim);
                    let ows = oca.overlap_win_size;
                    let pad_ov = (ows - ws) / 2;
                    let nh_w = hp / ws;
                    let nw_w = wp / ws;
                    let w2 = ws * ws;
                    let ow2 = ows * ows;
                    let hd = dim / oca.num_heads;
                    let scale_q = (hd as f32).powf(-0.5);
                    let mut oca_attn = vec![0.0f32; b * hw * dim];

                    for bi in 0..b {
                        let qkv_b = &qkv_all[bi * hw * 3 * dim..(bi + 1) * hw * 3 * dim];
                        let out_b = &mut oca_attn[bi * hw * dim..(bi + 1) * hw * dim];
                        for wy in 0..nh_w {
                            for wx in 0..nw_w {
                                for h_i in 0..oca.num_heads {
                                    for qi in 0..w2 {
                                        let qy = qi / ws;
                                        let qx = qi % ws;
                                        let gy = wy * ws + qy;
                                        let gx = wx * ws + qx;
                                        let q_slice = &qkv_b[(gy * wp + gx) * 3 * dim + h_i * hd
                                            ..(gy * wp + gx) * 3 * dim + (h_i + 1) * hd];
                                        let mut scores = vec![0.0f32; ow2];
                                        let mut max_s = f32::NEG_INFINITY;
                                        for ki in 0..ow2 {
                                            let ky = ki / ows;
                                            let kx = ki % ows;
                                            let kgy = (wy * ws + ky) as isize - (pad_ov as isize);
                                            let kgx = (wx * ws + kx) as isize - (pad_ov as isize);
                                            if kgy < 0
                                                || kgy >= (hp as isize)
                                                || kgx < 0
                                                || kgx >= (wp as isize)
                                            {
                                                scores[ki] = -1e9;
                                                continue;
                                            }
                                            let k_slice = &qkv_b[((kgy as usize) * wp
                                                + (kgx as usize))
                                                * 3
                                                * dim
                                                + dim
                                                + h_i * hd
                                                ..((kgy as usize) * wp + (kgx as usize)) * 3 * dim
                                                    + dim
                                                    + (h_i + 1) * hd];
                                            let mut dot = 0.0f32;
                                            for d_i in 0..hd {
                                                dot += q_slice[d_i] * k_slice[d_i];
                                            }
                                            let ry = (qy + ows - 1) - ky;
                                            let rx = (qx + ows - 1) - kx;
                                            let r_idx = ry * (ws + ows - 1) + rx;
                                            let bias =
                                                oca.rel_pos_bias_table[r_idx * oca.num_heads + h_i];
                                            let s = dot * scale_q + bias;
                                            scores[ki] = s;
                                            if s > max_s {
                                                max_s = s;
                                            }
                                        }
                                        let mut sum_e = 0.0f32;
                                        for s in &mut scores {
                                            *s = (*s - max_s).exp();
                                            sum_e += *s;
                                        }
                                        let inv_e = 1.0f32 / sum_e.max(1e-12);
                                        for d_i in 0..hd {
                                            let mut acc = 0.0f32;
                                            for ki in 0..ow2 {
                                                let ky = ki / ows;
                                                let kx = ki % ows;
                                                let kgy =
                                                    (wy * ws + ky) as isize - (pad_ov as isize);
                                                let kgx =
                                                    (wx * ws + kx) as isize - (pad_ov as isize);
                                                if kgy >= 0
                                                    && kgy < (hp as isize)
                                                    && kgx >= 0
                                                    && kgx < (wp as isize)
                                                {
                                                    let v_val = qkv_b[((kgy as usize) * wp
                                                        + (kgx as usize))
                                                        * 3
                                                        * dim
                                                        + 2 * dim
                                                        + h_i * hd
                                                        + d_i];
                                                    acc += scores[ki] * inv_e * v_val;
                                                }
                                            }
                                            out_b[(gy * wp + gx) * dim + h_i * hd + d_i] = acc;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let oca_proj = linear_f32(&oca_attn, &oca.proj_w, &oca.proj_b, dim, dim);
                    for i in 0..x_cur.len() {
                        x_cur[i] = shortcut[i] + oca_proj[i];
                    }
                    let normed2 = layernorm_rows(&x_cur, &oca.norm2_w, &oca.norm2_b, dim);
                    let mlp_dim = oca.fc1_b.len();
                    let mut h_mlp = linear_f32(&normed2, &oca.fc1_w, &oca.fc1_b, dim, mlp_dim);
                    h_mlp.par_iter_mut().for_each(|v| {
                        let x = *v;
                        *v =
                            0.5 * x * (1.0 + (0.7978845608f32 * (x + 0.044715 * x * x * x)).tanh());
                    });
                    let mlp_out = linear_f32(&h_mlp, &oca.fc2_w, &oca.fc2_b, mlp_dim, dim);
                    for i in 0..x_cur.len() {
                        x_cur[i] += mlp_out[i];
                    }
                }

                // Group residual `res_conv` + `grp_res`
                backend.h2d_copy_sync(io_f32, bytemuck::cast_slice::<_, u8>(&x_cur))?;
                dk_cast_f32_to_bf16(io_f32 as *const f32, tmp1, x_cur.len() as i64, stream);
                exec_conv2d_nhwc_bf16(
                    &backend,
                    &grp.res_conv,
                    w_base,
                    tmp1,
                    im2col,
                    tmp2,
                    std::ptr::null(),
                    0.0,
                    b,
                    hp,
                    wp,
                    hp,
                    wp,
                    1,
                    1,
                    1,
                    1,
                )?;
                dk_cast_bf16_to_f32(tmp2, io_f32 as *mut f32, x_cur.len() as i64, stream);
                backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut x_cur), io_f32)?;
                for i in 0..x_cur.len() {
                    x_cur[i] += grp_res[i];
                }
            }

            let x_norm = layernorm_rows(&x_cur, &spec.norm_w, &spec.norm_b, dim);
            backend.h2d_copy_sync(io_f32, bytemuck::cast_slice::<_, u8>(&x_norm))?;
            dk_cast_f32_to_bf16(io_f32 as *const f32, tmp1, x_norm.len() as i64, stream);
            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.conv_after_body,
                w_base,
                tmp1,
                im2col,
                tmp2,
                f0_dev,
                1.0,
                b,
                hp,
                wp,
                hp,
                wp,
                1,
                1,
                1,
                1,
            )?;

            let mut cur_dev = tmp2;
            let mut nxt_dev = tmp1;
            let mut cur_c = dim;
            if let Some(cbu) = &spec.conv_before_upsample {
                exec_conv2d_nhwc_bf16(
                    &backend,
                    cbu,
                    w_base,
                    cur_dev,
                    im2col,
                    nxt_dev,
                    std::ptr::null(),
                    0.0,
                    b,
                    hp,
                    wp,
                    hp,
                    wp,
                    1,
                    1,
                    1,
                    1,
                )?;
                cur_c = cbu.c_out;
                apply_lrelu_gpu_bf16(&backend, nxt_dev, cur_dev, b * hp * wp * cur_c, 0.2);
                std::mem::swap(&mut cur_dev, &mut nxt_dev);
            }

            let mut cur_h = hp;
            let mut cur_w = wp;
            for up_c in &spec.upsample_convs {
                exec_conv2d_nhwc_bf16(
                    &backend,
                    up_c,
                    w_base,
                    cur_dev,
                    im2col,
                    nxt_dev,
                    std::ptr::null(),
                    0.0,
                    b,
                    cur_h,
                    cur_w,
                    cur_h,
                    cur_w,
                    1,
                    1,
                    1,
                    1,
                )?;
                let r = ((up_c.c_out / cur_c) as f64).sqrt().round() as usize;
                dk_nhwc_bf16_to_nchw(
                    nxt_dev,
                    io_f32,
                    b as i32,
                    up_c.c_out as i32,
                    (cur_h * cur_w) as i32,
                    0,
                    stream,
                );
                let mut stage_nchw = vec![0.0f32; b * up_c.c_out * cur_h * cur_w];
                backend
                    .d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut stage_nchw), io_f32)?;
                let shuf = pixel_shuffle_nchw(&stage_nchw, b, cur_c, r, cur_h, cur_w);
                cur_h *= r;
                cur_w *= r;
                backend.h2d_copy_sync(io_f32, bytemuck::cast_slice::<_, u8>(&shuf))?;
                dk_nchw_to_nhwc_bf16(
                    io_f32,
                    cur_dev,
                    b as i32,
                    cur_c as i32,
                    (cur_h * cur_w) as i32,
                    0,
                    stream,
                );
            }

            exec_conv2d_nhwc_bf16(
                &backend,
                &spec.conv_last,
                w_base,
                cur_dev,
                im2col,
                nxt_dev,
                std::ptr::null(),
                0.0,
                b,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                1,
                1,
            )?;
            dk_nhwc_bf16_to_nchw(
                nxt_dev,
                io_f32,
                b as i32,
                spec.out_ch as i32,
                (cur_h * cur_w) as i32,
                0,
                stream,
            );
            let mut full_out = vec![0.0f32; b * spec.out_ch * cur_h * cur_w];
            backend.d2h_copy_sync(bytemuck::cast_slice_mut::<_, u8>(&mut full_out), io_f32)?;

            let th = orig_h * spec.scale;
            let tw = orig_w * spec.scale;
            let mut out = vec![0.0f32; b * spec.out_ch * th * tw];
            for bi in 0..b {
                for c in 0..spec.out_ch {
                    let m = if spec.out_ch == 3 { spec.mean[c] } else { 0.0 };
                    for y in 0..th {
                        for x_i in 0..tw {
                            let v = full_out[((bi * spec.out_ch + c) * cur_h + y) * cur_w + x_i];
                            out[((bi * spec.out_ch + c) * th + y) * tw + x_i] =
                                v / spec.img_range + m;
                        }
                    }
                }
            }
            Ok(out)
        }
    }
}

impl ParkableStage for PixelUpscaleEngine {
    fn stage_name(&self) -> &str {
        "pixel_upscaler"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        self.backend.sync_compute()?;
        let mut freed = 0usize;
        if let Some(mut s) = self.scratch_vmm.take() {
            freed += s.unmap();
        }
        self.scratch_cap = 0;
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
// 2. `SeedVR2` (`3B` & `7B` `NaDiT` + `wavelet` / `lab` / `adain` Color Transfer)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeedVr2ColorFixMode {
    None,
    Wavelet,
    Lab,
    AdaIn,
}

impl SeedVr2ColorFixMode {
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(Self::None),
            "wavelet" => Ok(Self::Wavelet),
            "lab" | "" => Ok(Self::Lab),
            "adain" => Ok(Self::AdaIn),
            other => bail!("Unknown SeedVR2 color_fix `{other}` (expected lab|wavelet|adain|none)"),
        }
    }
}

/// Bilinear resize on `[N, C, H, W]` (`align_corners = false`, matching `F.interpolate(..., mode='bilinear', align_corners=False)`).
pub fn resize_bilinear_nchw_f32(
    src: &[f32],
    n: usize,
    c: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    if in_h == out_h && in_w == out_w {
        return src.to_vec();
    }
    let mut dst = vec![0.0f32; n * c * out_h * out_w];
    let scale_y = (in_h as f32) / (out_h as f32);
    let scale_x = (in_w as f32) / (out_w as f32);
    dst.par_chunks_mut(out_h * out_w)
        .enumerate()
        .for_each(|(nc, plane)| {
            let s_plane = &src[nc * in_h * in_w..(nc + 1) * in_h * in_w];
            for oy in 0..out_h {
                let fy = ((oy as f32) + 0.5) * scale_y - 0.5;
                let y0 = fy.floor() as isize;
                let wy = fy - (y0 as f32);
                let yc0 = y0.clamp(0, (in_h - 1) as isize) as usize;
                let yc1 = (y0 + 1).clamp(0, (in_h - 1) as isize) as usize;
                for ox in 0..out_w {
                    let fx = ((ox as f32) + 0.5) * scale_x - 0.5;
                    let x0 = fx.floor() as isize;
                    let wx = fx - (x0 as f32);
                    let xc0 = x0.clamp(0, (in_w - 1) as isize) as usize;
                    let xc1 = (x0 + 1).clamp(0, (in_w - 1) as isize) as usize;
                    let v00 = s_plane[yc0 * in_w + xc0];
                    let v01 = s_plane[yc0 * in_w + xc1];
                    let v10 = s_plane[yc1 * in_w + xc0];
                    let v11 = s_plane[yc1 * in_w + xc1];
                    let top = v00 + wx * (v01 - v00);
                    let bot = v10 + wx * (v11 - v10);
                    plane[oy * out_w + ox] = top + wy * (bot - top);
                }
            }
        });
    dst
}

fn wavelet_blur_nchw(
    img: &[f32],
    _n: usize,
    _c: usize,
    h: usize,
    w: usize,
    mut radius: usize,
) -> Vec<f32> {
    let max_safe = (h.min(w) / 8).max(1);
    if radius > max_safe {
        radius = max_safe;
    }
    let r = radius as isize;
    const K: [[f32; 3]; 3] = [
        [0.0625, 0.125, 0.0625],
        [0.125, 0.25, 0.125],
        [0.0625, 0.125, 0.0625],
    ];
    let mut out = vec![0.0f32; img.len()];
    out.par_chunks_mut(h * w)
        .enumerate()
        .for_each(|(nc, dst_plane)| {
            let s_plane = &img[nc * h * w..(nc + 1) * h * w];
            for y in 0..h {
                for x in 0..w {
                    let mut acc = 0.0f32;
                    for ky in 0..3isize {
                        let sy = ((y as isize) + (ky - 1) * r).clamp(0, (h - 1) as isize) as usize;
                        for kx in 0..3isize {
                            let sx =
                                ((x as isize) + (kx - 1) * r).clamp(0, (w - 1) as isize) as usize;
                            acc += s_plane[sy * w + sx] * K[ky as usize][kx as usize];
                        }
                    }
                    dst_plane[y * w + x] = acc;
                }
            }
        });
    out
}

fn wavelet_decomposition_nchw(
    img: &[f32],
    n: usize,
    c: usize,
    h: usize,
    w: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut high = vec![0.0f32; img.len()];
    let mut cur = img.to_vec();
    for lvl in 0..5usize {
        let low = wavelet_blur_nchw(&cur, n, c, h, w, 1usize << lvl);
        for i in 0..high.len() {
            high[i] += cur[i] - low[i];
        }
        cur = low;
    }
    (high, cur)
}

/// Exact `comfy/ldm/seedvr/color_fix.py` (`wavelet`, `lab`, `adain`) on `[N, 3, H, W]` in `[-1, 1]`.
pub fn apply_seedvr2_color_fix_pm1(
    sr_pm1: &[f32],
    lq_upscaled_pm1: &[f32],
    n: usize,
    h: usize,
    w: usize,
    mode: SeedVr2ColorFixMode,
    luminance_weight: f32,
) -> Vec<f32> {
    if mode == SeedVr2ColorFixMode::None {
        return sr_pm1.to_vec();
    }
    if mode == SeedVr2ColorFixMode::AdaIn {
        let hw = h * w;
        let mut out = sr_pm1.to_vec();
        for nc in 0..(n * 3) {
            let s = &mut out[nc * hw..(nc + 1) * hw];
            let r = &lq_upscaled_pm1[nc * hw..(nc + 1) * hw];
            let (mut ms, mut mr) = (0.0f64, 0.0f64);
            for i in 0..hw {
                ms += s[i] as f64;
                mr += r[i] as f64;
            }
            ms /= hw as f64;
            mr /= hw as f64;
            let (mut vs, mut vr) = (0.0f64, 0.0f64);
            for i in 0..hw {
                let ds = (s[i] as f64) - ms;
                let dr = (r[i] as f64) - mr;
                vs += ds * ds;
                vr += dr * dr;
            }
            let std_s = (vs / (hw as f64)).sqrt() + 1e-5;
            let std_r = (vr / (hw as f64)).sqrt() + 1e-5;
            for v in s.iter_mut() {
                *v = ((((*v as f64 - ms) / std_s) * std_r + mr) as f32).clamp(-1.0, 1.0);
            }
        }
        return out;
    }

    let (sr_high, _) = wavelet_decomposition_nchw(sr_pm1, n, 3, h, w);
    let (_, lq_low) = wavelet_decomposition_nchw(lq_upscaled_pm1, n, 3, h, w);
    let mut wav_pm1 = vec![0.0f32; sr_pm1.len()];
    for i in 0..wav_pm1.len() {
        wav_pm1[i] = (sr_high[i] + lq_low[i]).clamp(-1.0, 1.0);
    }
    if mode == SeedVr2ColorFixMode::Wavelet {
        return wav_pm1;
    }

    // `SeedVr2ColorFixMode::Lab` (`D65` CIELAB histogram matching)
    const DELTA: f32 = 6.0 / 29.0;
    const KAPPA: f32 = (29.0 / 3.0) * (29.0 / 3.0) * (29.0 / 3.0);
    const XN: f32 = 0.95047;
    const ZN: f32 = 1.08883;

    let rgb_pm1_to_lab = |pm1: &[f32]| -> [Vec<f32>; 3] {
        let hw = h * w;
        let total = n * hw;
        let mut l_ch = vec![0.0f32; total];
        let mut a_ch = vec![0.0f32; total];
        let mut b_ch = vec![0.0f32; total];
        for bi in 0..n {
            for p in 0..hw {
                let mut rgb = [0.0f32; 3];
                for c in 0..3 {
                    let s = ((pm1[(bi * 3 + c) * hw + p] + 1.0) * 0.5).clamp(0.0, 1.0);
                    rgb[c] = if s > 0.04045 {
                        ((s + 0.055) / 1.055).powf(2.4)
                    } else {
                        s / 12.92
                    };
                }
                let x = (0.4124564 * rgb[0] + 0.3575761 * rgb[1] + 0.1804375 * rgb[2]) / XN;
                let y = 0.2126729 * rgb[0] + 0.7151522 * rgb[1] + 0.0721750 * rgb[2];
                let z = (0.0193339 * rgb[0] + 0.1191920 * rgb[1] + 0.9503041 * rgb[2]) / ZN;
                let f = |t: f32| -> f32 {
                    if t > DELTA * DELTA * DELTA {
                        t.cbrt()
                    } else {
                        (t * KAPPA + 16.0) / 116.0
                    }
                };
                let (fx, fy, fz) = (f(x), f(y), f(z));
                let idx = bi * hw + p;
                l_ch[idx] = 116.0 * fy - 16.0;
                a_ch[idx] = 500.0 * (fx - fy);
                b_ch[idx] = 200.0 * (fy - fz);
            }
        }
        [l_ch, a_ch, b_ch]
    };

    let hist_match_1d = |src: &[f32], rfr: &[f32]| -> Vec<f32> {
        let len = src.len();
        let mut src_idx: Vec<usize> = (0..len).collect();
        src_idx.sort_by(|&i, &j| src[i].total_cmp(&src[j]));
        let mut ref_sorted = rfr.to_vec();
        ref_sorted.sort_by(|a, b| a.total_cmp(b));
        let mut out = vec![0.0f32; len];
        for (rank, &orig_i) in src_idx.iter().enumerate() {
            out[orig_i] = ref_sorted[rank];
        }
        out
    };

    let [c_l, c_a, c_b] = rgb_pm1_to_lab(&wav_pm1);
    let [s_l, s_a, s_b] = rgb_pm1_to_lab(lq_upscaled_pm1);
    let m_a = hist_match_1d(&c_a, &s_a);
    let m_b = hist_match_1d(&c_b, &s_b);
    let m_l = if luminance_weight < 1.0 {
        let matched = hist_match_1d(&c_l, &s_l);
        c_l.iter()
            .zip(matched.iter())
            .map(|(&cl, &ml)| cl * luminance_weight + ml * (1.0 - luminance_weight))
            .collect()
    } else {
        c_l
    };

    let hw = h * w;
    let mut out_pm1 = vec![0.0f32; wav_pm1.len()];
    for bi in 0..n {
        for p in 0..hw {
            let idx = bi * hw + p;
            let fy = (m_l[idx] + 16.0) / 116.0;
            let fx = m_a[idx] / 500.0 + fy;
            let fz = fy - m_b[idx] / 200.0;
            let finv = |f: f32| -> f32 {
                if f > DELTA {
                    f * f * f
                } else {
                    (116.0 * f - 16.0) / KAPPA
                }
            };
            let x = finv(fx) * XN;
            let y = finv(fy);
            let z = finv(fz) * ZN;
            let r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
            let g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
            let b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
            for (c, lin) in [r_lin, g_lin, b_lin].into_iter().enumerate() {
                let srgb = if lin > 0.0031308 {
                    1.055 * lin.max(0.0).powf(1.0 / 2.4) - 0.055
                } else {
                    12.92 * lin
                };
                out_pm1[(bi * 3 + c) * hw + p] =
                    (srgb.clamp(0.0, 1.0) * 2.0 - 1.0).clamp(-1.0, 1.0);
            }
        }
    }
    out_pm1
}

#[derive(Clone)]
struct SeedVrBranchSpec {
    ada_attn_shift: Vec<f32>,
    ada_attn_scale: Vec<f32>,
    ada_attn_gate: Vec<f32>,
    ada_mlp_shift: Option<Vec<f32>>,
    ada_mlp_scale: Option<Vec<f32>>,
    ada_mlp_gate: Option<Vec<f32>>,
    norm_q_off: usize,
    norm_k_off: usize,
    proj_qkv: LinearSpec,
    proj_out: LinearSpec,
    mlp_gate_or_in: Option<LinearSpec>, // `SwiGLU`: combined `[proj_in_gate, proj_in]`; `Normal`: `proj_in`
    mlp_out: Option<LinearSpec>,
}

struct SeedVrBlockSpec {
    is_last_layer: bool,
    is_swiglu: bool,
    shifted_window: bool,
    rope_freqs: Vec<f32>,
    vid: SeedVrBranchSpec,
    txt: Option<SeedVrBranchSpec>,
}

fn estimate_seedvr_branch_bytes(
    st: &SafetensorsFile,
    bi: usize,
    tag: &str,
    has_mlp: bool,
    is_swiglu: bool,
) -> Result<usize> {
    let mut total =
        estimate_packed_linear_bytes(st, &format!("blocks.{bi}.attn.proj_qkv.{tag}"), DType::BF16)?
            + estimate_packed_linear_bytes(
                st,
                &format!("blocks.{bi}.attn.proj_out.{tag}"),
                DType::BF16,
            )?
            + 65536;
    if has_mlp {
        if is_swiglu {
            total += estimate_packed_linear_bytes(
                st,
                &format!("blocks.{bi}.mlp.{tag}.proj_in_gate"),
                DType::BF16,
            )? + estimate_packed_linear_bytes(
                st,
                &format!("blocks.{bi}.mlp.{tag}.proj_in"),
                DType::BF16,
            )?;
        } else {
            total += estimate_packed_linear_bytes(
                st,
                &format!("blocks.{bi}.mlp.{tag}.proj_in"),
                DType::BF16,
            )?;
        }
        total += estimate_packed_linear_bytes(
            st,
            &format!("blocks.{bi}.mlp.{tag}.proj_out"),
            DType::BF16,
        )?;
    }
    Ok(total + (1 << 20))
}

fn pack_seedvr_branch(
    st: &SafetensorsFile,
    bi: usize,
    tag: &str,
    has_mlp: bool,
    is_swiglu: bool,
    b: &mut impl BlobSink,
) -> Result<SeedVrBranchSpec> {
    let ada_pfx = format!("blocks.{bi}.ada.{tag}");
    let ada_attn_shift = st.read_f32_vec(&format!("{ada_pfx}.attn_shift"))?;
    let ada_attn_scale = st.read_f32_vec(&format!("{ada_pfx}.attn_scale"))?;
    let ada_attn_gate = st.read_f32_vec(&format!("{ada_pfx}.attn_gate"))?;
    let (ada_mlp_shift, ada_mlp_scale, ada_mlp_gate) = if has_mlp {
        (
            Some(st.read_f32_vec(&format!("{ada_pfx}.mlp_shift"))?),
            Some(st.read_f32_vec(&format!("{ada_pfx}.mlp_scale"))?),
            Some(st.read_f32_vec(&format!("{ada_pfx}.mlp_gate"))?),
        )
    } else {
        (None, None, None)
    };
    let norm_q_off =
        b.push_aligned(&st.read_bf16_bytes(&format!("blocks.{bi}.attn.norm_q.{tag}.weight"))?);
    let norm_k_off =
        b.push_aligned(&st.read_bf16_bytes(&format!("blocks.{bi}.attn.norm_k.{tag}.weight"))?);
    let proj_qkv = pack_linear(
        st,
        &format!("blocks.{bi}.attn.proj_qkv.{tag}"),
        DType::BF16,
        None,
        b,
    )?;
    let proj_out = pack_linear(
        st,
        &format!("blocks.{bi}.attn.proj_out.{tag}"),
        DType::BF16,
        None,
        b,
    )?;
    let (mlp_gate_or_in, mlp_out) = if has_mlp {
        let m_in = if is_swiglu {
            pack_combined_linears(
                st,
                &[
                    &format!("blocks.{bi}.mlp.{tag}.proj_in_gate"),
                    &format!("blocks.{bi}.mlp.{tag}.proj_in"),
                ],
                DType::BF16,
                b,
            )?
        } else {
            pack_linear(
                st,
                &format!("blocks.{bi}.mlp.{tag}.proj_in"),
                DType::BF16,
                None,
                b,
            )?
        };
        let m_out = pack_linear(
            st,
            &format!("blocks.{bi}.mlp.{tag}.proj_out"),
            DType::BF16,
            None,
            b,
        )?;
        (Some(m_in), Some(m_out))
    } else {
        (None, None)
    };
    Ok(SeedVrBranchSpec {
        ada_attn_shift,
        ada_attn_scale,
        ada_attn_gate,
        ada_mlp_shift,
        ada_mlp_scale,
        ada_mlp_gate,
        norm_q_off,
        norm_k_off,
        proj_qkv,
        proj_out,
        mlp_gate_or_in,
        mlp_out,
    })
}

fn pack_seedvr_block(
    st: &SafetensorsFile,
    bi: usize,
    num_layers: usize,
    is_7b: bool,
    is_swiglu: bool,
    b: &mut impl BlobSink,
) -> Result<SeedVrBlockSpec> {
    let shared_weights = st.contains(&format!("blocks.{bi}.attn.proj_qkv.all.weight"));
    let is_last_layer = (bi + 1 == num_layers) && !is_7b;
    let rope_freqs = st.read_f32_vec(&format!("blocks.{bi}.attn.rope.rope.freqs"))?;
    if shared_weights {
        let vid = pack_seedvr_branch(st, bi, "all", true, is_swiglu, b)?;
        Ok(SeedVrBlockSpec {
            is_last_layer,
            is_swiglu,
            shifted_window: bi % 2 == 1,
            rope_freqs,
            vid,
            txt: None,
        })
    } else {
        let vid = pack_seedvr_branch(st, bi, "vid", true, is_swiglu, b)?;
        let txt = if is_last_layer && !st.contains(&format!("blocks.{bi}.ada.txt.attn_shift")) {
            // Last layer when `vid_only = True` on `mlp`/`ada`, while `attn` still has `.txt`!
            let norm_q_off = b
                .push_aligned(&st.read_bf16_bytes(&format!("blocks.{bi}.attn.norm_q.txt.weight"))?);
            let norm_k_off = b
                .push_aligned(&st.read_bf16_bytes(&format!("blocks.{bi}.attn.norm_k.txt.weight"))?);
            let proj_qkv = pack_linear(
                st,
                &format!("blocks.{bi}.attn.proj_qkv.txt"),
                DType::BF16,
                None,
                b,
            )?;
            let proj_out = pack_linear(
                st,
                &format!("blocks.{bi}.attn.proj_out.txt"),
                DType::BF16,
                None,
                b,
            )?;
            Some(SeedVrBranchSpec {
                ada_attn_shift: Vec::new(),
                ada_attn_scale: Vec::new(),
                ada_attn_gate: Vec::new(),
                ada_mlp_shift: None,
                ada_mlp_scale: None,
                ada_mlp_gate: None,
                norm_q_off,
                norm_k_off,
                proj_qkv,
                proj_out,
                mlp_gate_or_in: None,
                mlp_out: None,
            })
        } else {
            Some(pack_seedvr_branch(
                st,
                bi,
                "txt",
                !is_last_layer,
                is_swiglu,
                b,
            )?)
        };
        Ok(SeedVrBlockSpec {
            is_last_layer,
            is_swiglu,
            shifted_window: bi % 2 == 1,
            rope_freqs,
            vid,
            txt,
        })
    }
}

fn seedvr_windows_3d(
    t: usize,
    h: usize,
    w: usize,
    shifted: bool,
) -> Vec<(
    std::ops::Range<usize>,
    std::ops::Range<usize>,
    std::ops::Range<usize>,
)> {
    const REF_AREA: f64 = (45 * 80) as f64;
    const MAX_T_WIN: usize = 30;
    let scale = (REF_AREA / ((h * w).max(1) as f64)).sqrt();
    let resized_h = ((h as f64) * scale).round() as usize;
    let resized_w = ((w as f64) * scale).round() as usize;
    let wh = resized_h.div_ceil(3).max(1);
    let ww = resized_w.div_ceil(3).max(1);
    let wt = t.min(MAX_T_WIN).div_ceil(4).max(1);

    if !shifted {
        let (nt, nh, nw) = (t.div_ceil(wt), h.div_ceil(wh), w.div_ceil(ww));
        let mut out = Vec::new();
        for iw in 0..nw {
            let w0 = iw * ww;
            let w1 = ((iw + 1) * ww).min(w);
            if w1 <= w0 {
                continue;
            }
            for ih in 0..nh {
                let h0 = ih * wh;
                let h1 = ((ih + 1) * wh).min(h);
                if h1 <= h0 {
                    continue;
                }
                for it in 0..nt {
                    let t0 = it * wt;
                    let t1 = ((it + 1) * wt).min(t);
                    if t1 > t0 {
                        out.push((t0..t1, h0..h1, w0..w1));
                    }
                }
            }
        }
        out
    } else {
        let st = if wt < t { 0.5f64 } else { 0.0 };
        let sh = if wh < h { 0.5f64 } else { 0.0 };
        let sw = if ww < w { 0.5f64 } else { 0.0 };
        let nt = if st > 0.0 {
            (((t as f64) - st) / (wt as f64)).ceil() as usize + 1
        } else {
            1
        };
        let nh = if sh > 0.0 {
            (((h as f64) - sh) / (wh as f64)).ceil() as usize + 1
        } else {
            1
        };
        let nw = if sw > 0.0 {
            (((w as f64) - sw) / (ww as f64)).ceil() as usize + 1
        } else {
            1
        };
        let mut out = Vec::new();
        for iw in 0..nw {
            let w0 = (((iw as f64 - sw) * (ww as f64)) as isize).max(0) as usize;
            let w1 =
                (((iw as f64 - sw + 1.0) * (ww as f64)) as isize).clamp(0, w as isize) as usize;
            if w1 <= w0 {
                continue;
            }
            for ih in 0..nh {
                let h0 = (((ih as f64 - sh) * (wh as f64)) as isize).max(0) as usize;
                let h1 =
                    (((ih as f64 - sh + 1.0) * (wh as f64)) as isize).clamp(0, h as isize) as usize;
                if h1 <= h0 {
                    continue;
                }
                for it in 0..nt {
                    let t0 = (((it as f64 - st) * (wt as f64)) as isize).max(0) as usize;
                    let t1 = (((it as f64 - st + 1.0) * (wt as f64)) as isize).clamp(0, t as isize)
                        as usize;
                    if t1 > t0 {
                        out.push((t0..t1, h0..h1, w0..w1));
                    }
                }
            }
        }
        out
    }
}

pub struct SeedVr2RestorerEngine {
    backend: Arc<CudaBackend>,
    ckpt_path: PathBuf,
    is_7b: bool,
    vid_dim: usize,
    heads: usize,
    head_dim: usize,
    mlp_hidden: usize,
    num_layers: usize,
    pos_cond_f32: Vec<f32>,
    pos_tokens: usize,
    neg_cond_f32: Vec<f32>,
    neg_tokens: usize,
    txt_in_w: Vec<f32>, // [vid_dim, 5120]
    txt_in_b: Vec<f32>,
    emb_in_w: Vec<f32>, // [vid_dim, 256]
    emb_in_b: Vec<f32>,
    emb_hid_w_b: Option<(Vec<f32>, Vec<f32>)>,
    emb_out_w: Vec<f32>, // [6*vid_dim, vid_dim]
    emb_out_b: Vec<f32>,
    vid_in_w: Vec<f32>, // [vid_dim, 132]
    vid_in_b: Vec<f32>,
    vid_out_norm_ada: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>, // (norm_w, out_scale, out_shift)
    vid_out_w: Vec<f32>,                                      // [64, vid_dim]
    vid_out_b: Vec<f32>,
    specs: Vec<SeedVrBlockSpec>,
    streamer: BlockStreamer,
    ws_vmm: Option<VmmAllocation>,
    ws_cap: usize,
    parked: bool,
}

impl SeedVr2RestorerEngine {
    pub fn load(backend: &Arc<CudaBackend>, dit_ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let path = dit_ckpt_path.as_ref();
        let st = SafetensorsFile::open(path)
            .with_context(|| format!("open SeedVR2 NaDiT checkpoint {}", path.display()))?;
        if !st.contains("vid_in.proj.weight") || !st.contains("blocks.0.ada.vid.attn_scale") {
            bail!(
                "Checkpoint `{}` is not a SeedVR2 NaDiT archive",
                path.display()
            );
        }
        let vid_in_m = st.meta("vid_in.proj.weight")?;
        let vid_dim = vid_in_m.shape[0];
        let is_7b = vid_dim == 3072;
        let head_dim = 128usize;
        let heads = vid_dim / head_dim;
        let is_swiglu = st.contains("blocks.0.mlp.vid.proj_in_gate.weight")
            || st.contains("blocks.0.mlp.all.proj_in_gate.weight");
        let mlp_m = if st.contains("blocks.0.mlp.vid.proj_in.weight") {
            st.meta("blocks.0.mlp.vid.proj_in.weight")?
        } else {
            st.meta("blocks.0.mlp.all.proj_in.weight")?
        };
        let mlp_hidden = mlp_m.shape[0];

        let mut num_layers = 0usize;
        while st.contains(&format!("blocks.{num_layers}.attn.proj_qkv.vid.weight"))
            || st.contains(&format!("blocks.{num_layers}.attn.proj_qkv.all.weight"))
        {
            num_layers += 1;
        }

        let pos_m = st.meta("positive_conditioning")?;
        let pos_tokens = pos_m.shape[0];
        let pos_cond_f32 = st.read_f32_vec("positive_conditioning")?;
        let (neg_tokens, neg_cond_f32) = if st.contains("negative_conditioning") {
            let nm = st.meta("negative_conditioning")?;
            (nm.shape[0], st.read_f32_vec("negative_conditioning")?)
        } else {
            (pos_tokens, pos_cond_f32.clone())
        };

        let txt_in_w = st.read_f32_vec("txt_in.weight")?;
        let txt_in_b = st.read_f32_vec("txt_in.bias")?;
        let emb_in_w = st.read_f32_vec("emb_in.proj_in.weight")?;
        let emb_in_b = st.read_f32_vec("emb_in.proj_in.bias")?;
        let emb_hid_w_b = if st.contains("emb_in.proj_hid.weight") {
            Some((
                st.read_f32_vec("emb_in.proj_hid.weight")?,
                st.read_f32_vec("emb_in.proj_hid.bias")?,
            ))
        } else {
            None
        };
        let emb_out_w = st.read_f32_vec("emb_in.proj_out.weight")?;
        let emb_out_b = st.read_f32_vec("emb_in.proj_out.bias")?;
        let vid_in_w = st.read_f32_vec("vid_in.proj.weight")?;
        let vid_in_b = st.read_f32_vec("vid_in.proj.bias")?;
        let vid_out_norm_ada = if st.contains("vid_out_norm.weight") {
            Some((
                st.read_f32_vec("vid_out_norm.weight")?,
                st.read_f32_vec("vid_out_ada.out_scale")?,
                st.read_f32_vec("vid_out_ada.out_shift")?,
            ))
        } else {
            None
        };
        let vid_out_w = st.read_f32_vec("vid_out.proj.weight")?;
        let vid_out_b = st.read_f32_vec("vid_out.proj.bias")?;

        let mut block_caps = Vec::with_capacity(num_layers);
        for bi in 0..num_layers {
            let shared = st.contains(&format!("blocks.{bi}.attn.proj_qkv.all.weight"));
            let is_last = (bi + 1 == num_layers) && !is_7b;
            let cap = if shared {
                estimate_seedvr_branch_bytes(&st, bi, "all", true, is_swiglu)?
            } else {
                estimate_seedvr_branch_bytes(&st, bi, "vid", true, is_swiglu)?
                    + estimate_seedvr_branch_bytes(&st, bi, "txt", !is_last, is_swiglu)?
            };
            block_caps.push(cap);
        }

        let headroom = 1536 << 20;
        let (specs, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            headroom,
            |bi, sw| pack_seedvr_block(&st, bi, num_layers, is_7b, is_swiglu, sw),
            |bi| {
                let mut bb = BlobBuilder::with_capacity(block_caps[bi]);
                let sp = pack_seedvr_block(&st, bi, num_layers, is_7b, is_swiglu, &mut bb)?;
                Ok((sp, bb.finish_vec()))
            },
        )?;
        if backend.memory_telemetry().is_integrated {
            let _ = st.evict_os_page_cache();
        }

        Ok(Self {
            backend: Arc::clone(backend),
            ckpt_path: path.to_path_buf(),
            is_7b,
            vid_dim,
            heads,
            head_dim,
            mlp_hidden,
            num_layers,
            pos_cond_f32,
            pos_tokens,
            neg_cond_f32,
            neg_tokens,
            txt_in_w,
            txt_in_b,
            emb_in_w,
            emb_in_b,
            emb_hid_w_b,
            emb_out_w,
            emb_out_b,
            vid_in_w,
            vid_in_b,
            vid_out_norm_ada,
            vid_out_w,
            vid_out_b,
            specs,
            streamer,
            ws_vmm: None,
            ws_cap: 0,
            parked: false,
        })
    }

    pub fn ckpt_path(&self) -> &Path {
        &self.ckpt_path
    }

    pub fn is_7b(&self) -> bool {
        self.is_7b
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    fn eval_timestep_emb(&self, timestep: f32) -> Vec<f32> {
        // `get_timestep_embedding(timestep, 256, flip_sin_to_cos=False, downscale_freq_shift=0)`
        // `half = 128`, `freqs = exp(-ln(10000) * i / 128)`, `[sin, cos]`!
        let half = 128usize;
        let mut sin_cos = vec![0.0f32; 256];
        for i in 0..half {
            let freq = (-(10000.0f32.ln()) * (i as f32) / (half as f32)).exp();
            let ang = timestep * freq;
            sin_cos[i] = ang.sin();
            sin_cos[half + i] = ang.cos();
        }
        let lin_silu =
            |x: &[f32], w: &[f32], b: &[f32], out_d: usize, apply_silu: bool| -> Vec<f32> {
                let in_d = x.len();
                let mut y = vec![0.0f32; out_d];
                y.par_iter_mut().enumerate().for_each(|(o, dst)| {
                    let mut acc = b[o];
                    let wr = &w[o * in_d..(o + 1) * in_d];
                    for k in 0..in_d {
                        acc += x[k] * wr[k];
                    }
                    if apply_silu {
                        acc = acc / (1.0f32 + (-acc).exp());
                    }
                    *dst = acc;
                });
                y
            };
        let mut h = lin_silu(&sin_cos, &self.emb_in_w, &self.emb_in_b, self.vid_dim, true);
        if let Some((hw, hb)) = &self.emb_hid_w_b {
            h = lin_silu(&h, hw, hb, self.vid_dim, true);
        }
        lin_silu(
            &h,
            &self.emb_out_w,
            &self.emb_out_b,
            6 * self.vid_dim,
            false,
        )
    }

    /// Predicts flow velocity `v = x_t - x_0` for latent `[1, 16, T_lat, H_lat, W_lat]` given
    /// `cond_17ch` (`cat([lq_latent (16ch), ones_mask (1ch)])`, `[1, 17, T_lat, H_lat, W_lat]`)
    /// at continuous flow `sigma in (0, 1]` (`timestep = sigma * 1000.0`).
    pub fn forward_velocity_5d(
        &mut self,
        x_noisy_16ch: &[f32],
        cond_17ch: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        sigma: f32,
        use_negative_cond: bool,
    ) -> Result<Vec<f32>> {
        if self.parked {
            self.resume_on_gpu(256 << 20)?;
        }
        if h_lat % 2 != 0 || w_lat % 2 != 0 {
            bail!(
                "SeedVR2 NaDiT requires even latent (H_lat={}, W_lat={}) for (1, 2, 2) patchify",
                h_lat,
                w_lat
            );
        }
        let spatial_lat = t_lat * h_lat * w_lat;
        if x_noisy_16ch.len() != 16 * spatial_lat || cond_17ch.len() != 17 * spatial_lat {
            bail!(
                "SeedVR2 NaDiT shape mismatch: x={} (expected {}), cond={} (expected {})",
                x_noisy_16ch.len(),
                16 * spatial_lat,
                cond_17ch.len(),
                17 * spatial_lat
            );
        }

        let hp = h_lat / 2;
        let wp = w_lat / 2;
        let l_vid = t_lat * hp * wp;
        let (raw_txt, l_txt) = if use_negative_cond {
            (&self.neg_cond_f32, self.neg_tokens)
        } else {
            (&self.pos_cond_f32, self.pos_tokens)
        };
        let dim = self.vid_dim;

        // 1) `txt = txt_in(raw_txt)` -> BF16 `[l_txt, dim]`
        let mut txt_bf16 = vec![0u16; l_txt * dim];
        txt_bf16
            .par_chunks_mut(dim)
            .enumerate()
            .for_each(|(ti, dst)| {
                let src = &raw_txt[ti * 5120..(ti + 1) * 5120];
                for o in 0..dim {
                    let wr = &self.txt_in_w[o * 5120..(o + 1) * 5120];
                    let mut acc = self.txt_in_b[o];
                    for k in 0..5120 {
                        acc += src[k] * wr[k];
                    }
                    dst[o] = bf16::from_f32(acc).to_bits();
                }
            });

        // 2) Patchify `(1, 2, 2)` over `33` channels (`132 -> dim`) -> BF16 `[l_vid, dim]`
        // Exact order from `NaPatchIn.forward`: `(T, hp, 2, wp, 2, 33) -> permute(T, hp, wp, 1, 2, 2, 33)`
        let mut vid_bf16 = vec![0u16; l_vid * dim];
        vid_bf16
            .par_chunks_mut(dim)
            .enumerate()
            .for_each(|(p_idx, dst)| {
                let tf = p_idx / (hp * wp);
                let rem = p_idx % (hp * wp);
                let py = rem / wp;
                let px = rem % wp;
                let mut patch = [0.0f32; 132];
                let mut k_idx = 0usize;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let y = py * 2 + dy;
                        let x = px * 2 + dx;
                        let v_off = (tf * h_lat + y) * w_lat + x;
                        for c in 0..16 {
                            patch[k_idx] = x_noisy_16ch[c * spatial_lat + v_off];
                            k_idx += 1;
                        }
                        for c in 0..17 {
                            patch[k_idx] = cond_17ch[c * spatial_lat + v_off];
                            k_idx += 1;
                        }
                    }
                }
                for o in 0..dim {
                    let wr = &self.vid_in_w[o * 132..(o + 1) * 132];
                    let mut acc = self.vid_in_b[o];
                    for k in 0..132 {
                        acc += patch[k] * wr[k];
                    }
                    dst[o] = bf16::from_f32(acc).to_bits();
                }
            });

        // 3) Timestep embedding `emb: [dim, 2, 3]` -> `(attn_shift, attn_scale, attn_gate, mlp_shift, mlp_scale, mlp_gate)`
        let emb = self.eval_timestep_emb(sigma * 1000.0);
        let mut emb_attn_shift = vec![0.0f32; dim];
        let mut emb_attn_scale = vec![0.0f32; dim];
        let mut emb_attn_gate = vec![0.0f32; dim];
        let mut emb_mlp_shift = vec![0.0f32; dim];
        let mut emb_mlp_scale = vec![0.0f32; dim];
        let mut emb_mlp_gate = vec![0.0f32; dim];
        for d in 0..dim {
            let base = d * 6;
            emb_attn_shift[d] = emb[base];
            emb_attn_scale[d] = emb[base + 1];
            emb_attn_gate[d] = emb[base + 2];
            emb_mlp_shift[d] = emb[base + 3];
            emb_mlp_scale[d] = emb[base + 4];
            emb_mlp_gate[d] = emb[base + 5];
        }

        // 4) Precompute even (`720pwin`) and odd (`720pswin`) window index maps
        let wins_even = seedvr_windows_3d(t_lat, hp, wp, false);
        let wins_odd = seedvr_windows_3d(t_lat, hp, wp, true);
        let max_wins = wins_even.len().max(wins_odd.len()).max(1);
        let max_total_win_tok = l_vid + max_wins * l_txt;
        let max_tok = l_vid.max(l_txt).max(max_total_win_tok);
        let max_mlp_wide = if self.specs[0].is_swiglu {
            2 * self.mlp_hidden
        } else {
            self.mlp_hidden
        };

        let align = |n: usize| (n + 255) & !255;
        let cutlass_scratch = if has_cutlass_int8() {
            32 << 20
        } else {
            (max_tok * max_mlp_wide * 4).max(32 << 20)
        };
        let off_vid = 0usize;
        let off_txt = align(off_vid + l_vid * dim * 2);
        let off_norm_v = align(off_txt + l_txt * dim * 2);
        let off_norm_t = align(off_norm_v + l_vid * dim * 2);
        let off_qkv_v = align(off_norm_t + l_txt * dim * 2);
        let off_qkv_t = align(off_qkv_v + l_vid * 3 * dim * 2);
        let off_win_q = align(off_qkv_t + l_txt * 3 * dim * 2);
        let off_win_k = align(off_win_q + max_total_win_tok * dim * 2);
        let off_win_v = align(off_win_k + max_total_win_tok * dim * 2);
        let off_win_o = align(off_win_v + max_total_win_tok * dim * 2);
        let off_mlp_wide = align(off_win_o + max_total_win_tok * dim * 2);
        let off_mlp_mid = align(off_mlp_wide + max_tok * max_mlp_wide * 2);
        let off_qi8 = align(off_mlp_mid + max_tok * self.mlp_hidden * 2);
        let off_rsc = align(off_qi8 + max_tok * max_mlp_wide);
        let off_ci32 = align(off_rsc + max_tok * 4);
        let off_act = align(off_ci32 + cutlass_scratch);
        let req_ws = align(off_act + max_tok * max_mlp_wide * 2 + (4 << 20));

        if self.ws_cap < req_ws || self.ws_vmm.is_none() {
            self.ws_vmm = None;
            let alloc = VmmAllocation::alloc(&self.backend, req_ws)?;
            self.ws_cap = alloc.mapped_bytes();
            self.ws_vmm = Some(alloc);
        }
        let ws = self.ws_vmm.as_ref().unwrap();
        let stream = self.backend.compute_stream();
        ws.upload_slice(off_vid, &vid_bf16, stream)?;
        ws.upload_slice(off_txt, &txt_bf16, stream)?;

        let specs_ref = &self.specs;
        let is_7b = self.is_7b;
        let heads = self.heads;
        let head_dim = self.head_dim;
        let mlp_hidden = self.mlp_hidden;

        let apply_rms_adaln_host = |src_bf16: &[u16],
                                    shift_a: &[f32],
                                    scale_a: &[f32],
                                    shift_b: &[f32],
                                    scale_b: &[f32]|
         -> Vec<u16> {
            let mut out = vec![0u16; src_bf16.len()];
            out.par_chunks_mut(dim)
                .zip(src_bf16.par_chunks(dim))
                .for_each(|(dst, row)| {
                    let mut ms = 0.0f32;
                    for &u in row {
                        let v = bf16::from_bits(u).to_f32();
                        ms += v * v;
                    }
                    let inv = 1.0f32 / (ms / (dim as f32) + 1e-5).sqrt();
                    for d in 0..dim {
                        let n_v = bf16::from_bits(row[d]).to_f32() * inv;
                        let sc = if scale_b.is_empty() {
                            1.0
                        } else {
                            scale_a[d] + scale_b[d]
                        };
                        let sh = if shift_b.is_empty() {
                            0.0
                        } else {
                            shift_a[d] + shift_b[d]
                        };
                        dst[d] = bf16::from_f32(n_v * sc + sh).to_bits();
                    }
                });
            out
        };

        let apply_gate_residual_host =
            |resid: &mut [u16], delta: &[u16], gate_a: &[f32], gate_b: &[f32]| {
                resid
                    .par_chunks_mut(dim)
                    .zip(delta.par_chunks(dim))
                    .for_each(|(r_row, d_row)| {
                        for d in 0..dim {
                            let g = if gate_b.is_empty() {
                                1.0
                            } else {
                                gate_a[d] + gate_b[d]
                            };
                            let v = bf16::from_bits(r_row[d]).to_f32()
                                + bf16::from_bits(d_row[d]).to_f32() * g;
                            r_row[d] = bf16::from_f32(v).to_bits();
                        }
                    });
            };

        // Run all `num_layers` blocks through `BlockStreamer` (`graph_sig = None` since window gather/RoPE runs dynamically)
        self.streamer.run_all(None, |bi, blob_ptr, be| {
            let sp = &specs_ref[bi];
            let st_stream = be.compute_stream();
            let scratch = LinearScratch {
                q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
                row_scales: ws.ptr_offset(off_rsc) as *mut f32,
                c_i32: ws.ptr_offset(off_ci32) as *mut i32,
                act_buf: ws.ptr_offset(off_act),
            };
            let v_br = &sp.vid;
            let t_br = sp.txt.as_ref().unwrap_or(&sp.vid);

            let mut cur_vid = ws.download_vec::<u16>(off_vid, l_vid * dim)?;
            let mut cur_txt = ws.download_vec::<u16>(off_txt, l_txt * dim)?;

            // 1) `attn_norm` + `ada(in)` -> `proj_qkv` on Tensor Cores
            let v_normed = apply_rms_adaln_host(
                &cur_vid,
                &emb_attn_shift,
                &emb_attn_scale,
                &v_br.ada_attn_shift,
                &v_br.ada_attn_scale,
            );
            let t_normed = apply_rms_adaln_host(
                &cur_txt,
                &emb_attn_shift,
                &emb_attn_scale,
                &t_br.ada_attn_shift,
                &t_br.ada_attn_scale,
            );
            ws.upload_slice(off_norm_v, &v_normed, st_stream)?;
            ws.upload_slice(off_norm_t, &t_normed, st_stream)?;

            unsafe {
                exec_linear(
                    be,
                    &v_br.proj_qkv,
                    blob_ptr,
                    ws.ptr_offset(off_norm_v),
                    l_vid,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(off_qkv_v),
                    &scratch,
                )?;
                exec_linear(
                    be,
                    &t_br.proj_qkv,
                    blob_ptr,
                    ws.ptr_offset(off_norm_t),
                    l_txt,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(off_qkv_t),
                    &scratch,
                )?;
            }
            be.sync_compute()?;
            let v_qkv = ws.download_vec::<u16>(off_qkv_v, l_vid * 3 * dim)?;
            let t_qkv = ws.download_vec::<u16>(off_qkv_t, l_txt * 3 * dim)?;

            // Read `norm_q` / `norm_k` weights (`[head_dim]` BF16) from `blob_ptr`
            let mut v_nq_bf = vec![0u16; head_dim];
            let mut v_nk_bf = vec![0u16; head_dim];
            let mut t_nq_bf = vec![0u16; head_dim];
            let mut t_nk_bf = vec![0u16; head_dim];
            unsafe {
                let base = blob_ptr as *const u8;
                be.d2h_copy_sync(
                    bytemuck::cast_slice_mut::<_, u8>(&mut v_nq_bf),
                    base.add(v_br.norm_q_off) as *const c_void,
                )?;
                be.d2h_copy_sync(
                    bytemuck::cast_slice_mut::<_, u8>(&mut v_nk_bf),
                    base.add(v_br.norm_k_off) as *const c_void,
                )?;
                be.d2h_copy_sync(
                    bytemuck::cast_slice_mut::<_, u8>(&mut t_nq_bf),
                    base.add(t_br.norm_q_off) as *const c_void,
                )?;
                be.d2h_copy_sync(
                    bytemuck::cast_slice_mut::<_, u8>(&mut t_nk_bf),
                    base.add(t_br.norm_k_off) as *const c_void,
                )?;
            }
            let v_nq: Vec<f32> = v_nq_bf
                .iter()
                .map(|&u| bf16::from_bits(u).to_f32())
                .collect();
            let v_nk: Vec<f32> = v_nk_bf
                .iter()
                .map(|&u| bf16::from_bits(u).to_f32())
                .collect();
            let t_nq: Vec<f32> = t_nq_bf
                .iter()
                .map(|&u| bf16::from_bits(u).to_f32())
                .collect();
            let t_nk: Vec<f32> = t_nk_bf
                .iter()
                .map(|&u| bf16::from_bits(u).to_f32())
                .collect();

            let rms_head_inplace = |vec_hd: &mut [f32], w_hd: &[f32]| {
                for h_i in 0..heads {
                    let sl = &mut vec_hd[h_i * head_dim..(h_i + 1) * head_dim];
                    let mut ms = 0.0f32;
                    for &v in sl.iter() {
                        ms += v * v;
                    }
                    let inv = 1.0f32 / (ms / (head_dim as f32) + 1e-5).sqrt();
                    for d in 0..head_dim {
                        sl[d] = sl[d] * inv * w_hd[d];
                    }
                }
            };

            // Pre-normalize text Q, K (+ `mmrope3d` on 3B!)
            let f_len = sp.rope_freqs.len(); // `21` on 3B (`rot_d = 126`), `10` on 7B (`rot_d = 60`)
            let mut txt_q = vec![0.0f32; l_txt * dim];
            let mut txt_k = vec![0.0f32; l_txt * dim];
            let mut txt_v_bf = vec![0u16; l_txt * dim];
            for ti in 0..l_txt {
                let row = &t_qkv[ti * 3 * dim..(ti + 1) * 3 * dim];
                for d in 0..dim {
                    txt_q[ti * dim + d] = bf16::from_bits(row[d]).to_f32();
                    txt_k[ti * dim + d] = bf16::from_bits(row[dim + d]).to_f32();
                    txt_v_bf[ti * dim + d] = row[2 * dim + d];
                }
                rms_head_inplace(&mut txt_q[ti * dim..(ti + 1) * dim], &t_nq);
                rms_head_inplace(&mut txt_k[ti * dim..(ti + 1) * dim], &t_nk);
                if !is_7b {
                    // `mmrope3d` repeats `pos = ti` across all 3 axes!
                    for axis in 0..3 {
                        for fi in 0..f_len {
                            let ang = (ti as f32) * sp.rope_freqs[fi];
                            let (cs, sn) = (ang.cos(), ang.sin());
                            let pair_off = (axis * f_len + fi) * 2;
                            for h_i in 0..heads {
                                let base = ti * dim + h_i * head_dim + pair_off;
                                let (q0, q1) = (txt_q[base], txt_q[base + 1]);
                                txt_q[base] = q0 * cs - q1 * sn;
                                txt_q[base + 1] = q0 * sn + q1 * cs;
                                let (k0, k1) = (txt_k[base], txt_k[base + 1]);
                                txt_k[base] = k0 * cs - k1 * sn;
                                txt_k[base + 1] = k0 * sn + k1 * cs;
                            }
                        }
                    }
                }
            }
            let txt_q_bf: Vec<u16> = txt_q.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
            let txt_k_bf: Vec<u16> = txt_k.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();

            let wins = if sp.shifted_window {
                &wins_odd
            } else {
                &wins_even
            };
            let n_wins = wins.len();
            let mut vid_attn_out = vec![0u16; l_vid * dim];
            let mut txt_attn_acc = vec![0.0f32; l_txt * dim];

            for (rt, rh, rw) in wins {
                let (wt, wh, ww) = (rt.len(), rh.len(), rw.len());
                let w_vid_len = wt * wh * ww;
                let seq_len = w_vid_len + l_txt;
                let mut q_seq = vec![0u16; seq_len * dim];
                let mut k_seq = vec![0u16; seq_len * dim];
                let mut v_seq = vec![0u16; seq_len * dim];

                let pixel_pos = |i: usize, n: usize| -> f32 {
                    if n <= 1 {
                        -1.0
                    } else {
                        -1.0 + 2.0 * (i as f32) / ((n - 1) as f32)
                    }
                };

                let mut tok_i = 0usize;
                for (lt_i, gt) in rt.clone().enumerate() {
                    for (lh_i, gh) in rh.clone().enumerate() {
                        for (lw_i, gw) in rw.clone().enumerate() {
                            let g_idx = (gt * hp + gh) * wp + gw;
                            let row = &v_qkv[g_idx * 3 * dim..(g_idx + 1) * 3 * dim];
                            let mut qv = vec![0.0f32; dim];
                            let mut kv = vec![0.0f32; dim];
                            for d in 0..dim {
                                qv[d] = bf16::from_bits(row[d]).to_f32();
                                kv[d] = bf16::from_bits(row[dim + d]).to_f32();
                                v_seq[tok_i * dim + d] = row[2 * dim + d];
                            }
                            rms_head_inplace(&mut qv, &v_nq);
                            rms_head_inplace(&mut kv, &v_nk);

                            let coords = if is_7b {
                                [
                                    pixel_pos(lt_i, wt),
                                    pixel_pos(lh_i, wh),
                                    pixel_pos(lw_i, ww),
                                ]
                            } else {
                                [(l_txt + lt_i) as f32, lh_i as f32, lw_i as f32]
                            };
                            for axis in 0..3 {
                                for fi in 0..f_len {
                                    // Note: in `RotaryEmbedding(freqs_for='pixel')`, `plain_rope` recomputes
                                    // `linspace(1.0, 128.0, f_len) * pi` (which equals `sp.rope_freqs[fi]`)!
                                    let ang = coords[axis] * sp.rope_freqs[fi];
                                    let (cs, sn) = (ang.cos(), ang.sin());
                                    let pair_off = (axis * f_len + fi) * 2;
                                    for h_i in 0..heads {
                                        let base = h_i * head_dim + pair_off;
                                        let (q0, q1) = (qv[base], qv[base + 1]);
                                        qv[base] = q0 * cs - q1 * sn;
                                        qv[base + 1] = q0 * sn + q1 * cs;
                                        let (k0, k1) = (kv[base], kv[base + 1]);
                                        kv[base] = k0 * cs - k1 * sn;
                                        kv[base + 1] = k0 * sn + k1 * cs;
                                    }
                                }
                            }
                            for d in 0..dim {
                                q_seq[tok_i * dim + d] = bf16::from_f32(qv[d]).to_bits();
                                k_seq[tok_i * dim + d] = bf16::from_f32(kv[d]).to_bits();
                            }
                            tok_i += 1;
                        }
                    }
                }
                q_seq[w_vid_len * dim..].copy_from_slice(&txt_q_bf);
                k_seq[w_vid_len * dim..].copy_from_slice(&txt_k_bf);
                v_seq[w_vid_len * dim..].copy_from_slice(&txt_v_bf);

                ws.upload_slice(off_win_q, &q_seq, st_stream)?;
                ws.upload_slice(off_win_k, &k_seq, st_stream)?;
                ws.upload_slice(off_win_v, &v_seq, st_stream)?;
                unsafe {
                    flash_attn_bf16_checked(
                        ws.ptr_offset(off_win_q),
                        seq_len * dim,
                        dim,
                        ws.ptr_offset(off_win_k),
                        seq_len * dim,
                        dim,
                        ws.ptr_offset(off_win_v),
                        seq_len * dim,
                        dim,
                        ws.ptr_offset(off_win_o),
                        1,
                        seq_len,
                        seq_len,
                        heads,
                        heads,
                        head_dim,
                        false,
                        st_stream,
                    )?;
                }
                be.sync_compute()?;
                let win_out = ws.download_vec::<u16>(off_win_o, seq_len * dim)?;

                let mut ti_r = 0usize;
                for gt in rt.clone() {
                    for gh in rh.clone() {
                        for gw in rw.clone() {
                            let g_idx = (gt * hp + gh) * wp + gw;
                            vid_attn_out[g_idx * dim..(g_idx + 1) * dim]
                                .copy_from_slice(&win_out[ti_r * dim..(ti_r + 1) * dim]);
                            ti_r += 1;
                        }
                    }
                }
                for ti in 0..l_txt {
                    let row = &win_out[(w_vid_len + ti) * dim..(w_vid_len + ti + 1) * dim];
                    for d in 0..dim {
                        txt_attn_acc[ti * dim + d] += bf16::from_bits(row[d]).to_f32();
                    }
                }
            }

            let inv_nw = 1.0f32 / (n_wins as f32);
            let txt_attn_out: Vec<u16> = txt_attn_acc
                .iter()
                .map(|&v| bf16::from_f32(v * inv_nw).to_bits())
                .collect();

            ws.upload_slice(off_norm_v, &vid_attn_out, st_stream)?;
            ws.upload_slice(off_norm_t, &txt_attn_out, st_stream)?;
            unsafe {
                exec_linear(
                    be,
                    &v_br.proj_out,
                    blob_ptr,
                    ws.ptr_offset(off_norm_v),
                    l_vid,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(off_qkv_v),
                    &scratch,
                )?;
                exec_linear(
                    be,
                    &t_br.proj_out,
                    blob_ptr,
                    ws.ptr_offset(off_norm_t),
                    l_txt,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(off_qkv_t),
                    &scratch,
                )?;
            }
            be.sync_compute()?;
            let v_proj_d = ws.download_vec::<u16>(off_qkv_v, l_vid * dim)?;
            let t_proj_d = ws.download_vec::<u16>(off_qkv_t, l_txt * dim)?;
            apply_gate_residual_host(&mut cur_vid, &v_proj_d, &emb_attn_gate, &v_br.ada_attn_gate);
            if !sp.is_last_layer {
                apply_gate_residual_host(
                    &mut cur_txt,
                    &t_proj_d,
                    &emb_attn_gate,
                    &t_br.ada_attn_gate,
                );
            }

            // 2) `mlp_norm` + `ada(in)` -> `MLP` (`SwiGLU` or `GELU("tanh")`) -> `ada(out)` + residual
            let v_mlp_in = apply_rms_adaln_host(
                &cur_vid,
                &emb_mlp_shift,
                &emb_mlp_scale,
                v_br.ada_mlp_shift.as_ref().unwrap(),
                v_br.ada_mlp_scale.as_ref().unwrap(),
            );
            ws.upload_slice(off_norm_v, &v_mlp_in, st_stream)?;
            unsafe {
                exec_linear(
                    be,
                    v_br.mlp_gate_or_in.as_ref().unwrap(),
                    blob_ptr,
                    ws.ptr_offset(off_norm_v),
                    l_vid,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(off_mlp_wide),
                    &scratch,
                )?;
                if sp.is_swiglu {
                    dk_swiglu_bf16(
                        ws.ptr_offset(off_mlp_wide),
                        ws.ptr_offset(off_mlp_mid),
                        l_vid as i64,
                        mlp_hidden as i64,
                        st_stream,
                    );
                    exec_linear(
                        be,
                        v_br.mlp_out.as_ref().unwrap(),
                        blob_ptr,
                        ws.ptr_offset(off_mlp_mid),
                        l_vid,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(off_qkv_v),
                        &scratch,
                    )?;
                } else {
                    exec_linear(
                        be,
                        v_br.mlp_out.as_ref().unwrap(),
                        blob_ptr,
                        ws.ptr_offset(off_mlp_wide),
                        l_vid,
                        DType::BF16,
                        InputAct::GeluTanh,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(off_qkv_v),
                        &scratch,
                    )?;
                }
            }
            be.sync_compute()?;
            let v_mlp_d = ws.download_vec::<u16>(off_qkv_v, l_vid * dim)?;
            apply_gate_residual_host(
                &mut cur_vid,
                &v_mlp_d,
                &emb_mlp_gate,
                v_br.ada_mlp_gate.as_ref().unwrap(),
            );

            if !sp.is_last_layer {
                if let (Some(ms_b), Some(mc_b), Some(mg_b), Some(m_in), Some(m_out)) = (
                    &t_br.ada_mlp_shift,
                    &t_br.ada_mlp_scale,
                    &t_br.ada_mlp_gate,
                    &t_br.mlp_gate_or_in,
                    &t_br.mlp_out,
                ) {
                    let t_mlp_in =
                        apply_rms_adaln_host(&cur_txt, &emb_mlp_shift, &emb_mlp_scale, ms_b, mc_b);
                    ws.upload_slice(off_norm_t, &t_mlp_in, st_stream)?;
                    unsafe {
                        exec_linear(
                            be,
                            m_in,
                            blob_ptr,
                            ws.ptr_offset(off_norm_t),
                            l_txt,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            ws.ptr_offset(off_mlp_wide),
                            &scratch,
                        )?;
                        if sp.is_swiglu {
                            dk_swiglu_bf16(
                                ws.ptr_offset(off_mlp_wide),
                                ws.ptr_offset(off_mlp_mid),
                                l_txt as i64,
                                mlp_hidden as i64,
                                st_stream,
                            );
                            exec_linear(
                                be,
                                m_out,
                                blob_ptr,
                                ws.ptr_offset(off_mlp_mid),
                                l_txt,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                0.0,
                                EpilogueMode::None,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null(),
                                ws.ptr_offset(off_qkv_t),
                                &scratch,
                            )?;
                        } else {
                            exec_linear(
                                be,
                                m_out,
                                blob_ptr,
                                ws.ptr_offset(off_mlp_wide),
                                l_txt,
                                DType::BF16,
                                InputAct::GeluTanh,
                                std::ptr::null(),
                                0.0,
                                EpilogueMode::None,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null(),
                                ws.ptr_offset(off_qkv_t),
                                &scratch,
                            )?;
                        }
                    }
                    be.sync_compute()?;
                    let t_mlp_d = ws.download_vec::<u16>(off_qkv_t, l_txt * dim)?;
                    apply_gate_residual_host(&mut cur_txt, &t_mlp_d, &emb_mlp_gate, mg_b);
                }
            }

            ws.upload_slice(off_vid, &cur_vid, st_stream)?;
            ws.upload_slice(off_txt, &cur_txt, st_stream)?;
            let _ = dk_rms_norm_bf16 as *const () as usize;
            Ok(())
        })?;

        let final_vid = ws.download_vec::<u16>(off_vid, l_vid * dim)?;

        // 5) Optional `vid_out_norm` + `vid_out_ada` (`idx=0` aliases `emb_attn_shift`/`emb_attn_scale`, per `model.py:1001`!)
        let mut out_vid_f32 = vec![0.0f32; l_vid * dim];
        if let Some((nw, out_sc, out_sh)) = &self.vid_out_norm_ada {
            out_vid_f32
                .par_chunks_mut(dim)
                .zip(final_vid.par_chunks(dim))
                .for_each(|(dst, row)| {
                    let mut ms = 0.0f32;
                    for &u in row {
                        let v = bf16::from_bits(u).to_f32();
                        ms += v * v;
                    }
                    let inv = 1.0f32 / (ms / (dim as f32) + 1e-5).sqrt();
                    for d in 0..dim {
                        let normed = bf16::from_bits(row[d]).to_f32() * inv * nw[d];
                        dst[d] = normed * (emb_attn_scale[d] + out_sc[d])
                            + (emb_attn_shift[d] + out_sh[d]);
                    }
                });
        } else {
            out_vid_f32
                .par_iter_mut()
                .zip(final_vid.par_iter())
                .for_each(|(d, &u)| *d = bf16::from_bits(u).to_f32());
        }

        // 6) `vid_out.proj` (`dim -> 64`) + unpatchify `(1, 2, 2)` -> `[1, 16, T_lat, H_lat, W_lat]`
        let mut vel_5d = vec![0.0f32; 16 * spatial_lat];
        let patches: Vec<[f32; 64]> = out_vid_f32
            .par_chunks(dim)
            .map(|row| {
                let mut p = [0.0f32; 64];
                for o in 0..64 {
                    let wr = &self.vid_out_w[o * dim..(o + 1) * dim];
                    let mut acc = self.vid_out_b[o];
                    for k in 0..dim {
                        acc += row[k] * wr[k];
                    }
                    p[o] = acc;
                }
                p
            })
            .collect();

        for (p_idx, patch) in patches.iter().enumerate() {
            let tf = p_idx / (hp * wp);
            let rem = p_idx % (hp * wp);
            let py = rem / wp;
            let px = rem % wp;
            let mut k_idx = 0usize;
            for dy in 0..2 {
                for dx in 0..2 {
                    let y = py * 2 + dy;
                    let x = px * 2 + dx;
                    let v_off = (tf * h_lat + y) * w_lat + x;
                    for c in 0..16 {
                        vel_5d[c * spatial_lat + v_off] = patch[k_idx];
                        k_idx += 1;
                    }
                }
            }
        }
        Ok(vel_5d)
    }

    /// End-to-end `SeedVR2` video/image restoration (`[1, 3, T_vid, H_in, W_in]` in `[0, 1]` ->
    /// `[1, 3, T_vid, H_out, W_out]` in `[0, 1]`):
    /// 1. Bilinearly upscales LQ frames to `(H_out, W_out)` (padded to multiples of `16`),
    /// 2. Parks `NaDiT` while `SeedVr2VaeEngine` encodes LQ frames -> `[1, 16, T_lat, H_lat, W_lat]`,
    /// 3. Runs `steps` (`default = 1`) Euler flow steps seeded via `SeedNoiseMode` (`ComfyCpuTorch` default),
    /// 4. Parks `NaDiT` while `SeedVr2VaeEngine` decodes restored latents, and applies `color_fix` (`lab` default).
    #[allow(clippy::too_many_arguments)]
    pub fn restore_video_01(
        &mut self,
        vae: &mut SeedVr2VaeEngine,
        lq_bcthw_01: &[f32],
        t_vid: usize,
        in_h: usize,
        in_w: usize,
        out_h: usize,
        out_w: usize,
        steps: usize,
        cfg_scale: f32,
        seed: u64,
        seed_mode: SeedNoiseMode,
        color_fix: SeedVr2ColorFixMode,
    ) -> Result<(Vec<f32>, [usize; 5])> {
        if lq_bcthw_01.len() != 3 * t_vid * in_h * in_w {
            bail!(
                "SeedVR2 restore_video_01: input len {} != expected {}",
                lq_bcthw_01.len(),
                3 * t_vid * in_h * in_w
            );
        }
        let pad_h = (16 - (out_h % 16)) % 16;
        let pad_w = (16 - (out_w % 16)) % 16;
        let hp = out_h + pad_h;
        let wp = out_w + pad_w;
        // Pad temporal `T` to `4*k + 1` by repeating last frame if needed
        let t_rem = (t_vid.saturating_sub(1)) % 4;
        let pad_t = if t_vid == 1 || t_rem == 0 {
            0
        } else {
            4 - t_rem
        };
        let tp = t_vid + pad_t;

        // Convert `[1, 3, T_vid, in_h, in_w]` `[0, 1]` -> per-frame `[tp, 3, in_h, in_w]` `[-1, 1]` -> bilinear `(hp, wp)`
        let mut lq_tchw_pm1 = vec![0.0f32; tp * 3 * in_h * in_w];
        for tf in 0..tp {
            let sf = tf.min(t_vid - 1);
            for c in 0..3 {
                let src = &lq_bcthw_01
                    [(c * t_vid + sf) * in_h * in_w..(c * t_vid + sf + 1) * in_h * in_w];
                let dst =
                    &mut lq_tchw_pm1[(tf * 3 + c) * in_h * in_w..(tf * 3 + c + 1) * in_h * in_w];
                for p in 0..(in_h * in_w) {
                    dst[p] = (src[p] * 2.0 - 1.0).clamp(-1.0, 1.0);
                }
            }
        }
        let up_tchw_pm1 = resize_bilinear_nchw_f32(&lq_tchw_pm1, tp, 3, in_h, in_w, hp, wp);

        // Permute `[tp, 3, hp, wp]` -> `[1, 3, tp, hp, wp]` for `SeedVr2VaeEngine::encode`
        let mut up_bcthw_pm1 = vec![0.0f32; 3 * tp * hp * wp];
        for tf in 0..tp {
            for c in 0..3 {
                up_bcthw_pm1[(c * tp + tf) * hp * wp..(c * tp + tf + 1) * hp * wp].copy_from_slice(
                    &up_tchw_pm1[(tf * 3 + c) * hp * wp..(tf * 3 + c + 1) * hp * wp],
                );
            }
        }

        // Park DiT while VAE encodes LQ frames!
        self.park_to_host()?;
        vae.resume_on_gpu(256 << 20)?;
        let lq_lat = vae.encode_host_f32(&up_bcthw_pm1, 1, tp, hp, wp)?;
        vae.park_to_host()?;
        self.resume_on_gpu(256 << 20)?;

        let t_lat = if tp == 1 { 1 } else { 1 + (tp - 1) / 4 };
        let h_lat = hp / 8;
        let w_lat = wp / 8;
        let spatial_lat = t_lat * h_lat * w_lat;
        let mut cond_17ch = Vec::with_capacity(17 * spatial_lat);
        cond_17ch.extend_from_slice(&lq_lat);
        cond_17ch.resize(17 * spatial_lat, 1.0f32);

        let mut x = prepare_seed_noise_f32(&[1, 16, t_lat, h_lat, w_lat], seed, seed_mode, None)?;
        let n_steps = steps.max(1);
        for s_i in 0..n_steps {
            let sigma = 1.0f32 - (s_i as f32) / (n_steps as f32);
            let sigma_next = 1.0f32 - ((s_i + 1) as f32) / (n_steps as f32);
            let mut vel =
                self.forward_velocity_5d(&x, &cond_17ch, t_lat, h_lat, w_lat, sigma, false)?;
            if (cfg_scale - 1.0).abs() > 1e-5 {
                let un_vel =
                    self.forward_velocity_5d(&x, &cond_17ch, t_lat, h_lat, w_lat, sigma, true)?;
                for (vp, &vu) in vel.iter_mut().zip(un_vel.iter()) {
                    *vp = vu + cfg_scale * (*vp - vu);
                }
            }
            let dt = sigma_next - sigma;
            for (xv, &vv) in x.iter_mut().zip(vel.iter()) {
                *xv += dt * vv;
            }
        }

        // Park DiT while VAE decodes restored latents!
        self.park_to_host()?;
        vae.resume_on_gpu(256 << 20)?;
        let sr_bcthw_pm1 = vae.decode_host_f32(&x, 1, t_lat, h_lat, w_lat)?;

        // Permute `[1, 3, tp, hp, wp]` -> `[t_vid, 3, hp, wp]` for post color transfer, then crop `(out_h, out_w)`
        let mut sr_tchw = vec![0.0f32; t_vid * 3 * hp * wp];
        let lq_tchw_trim = &up_tchw_pm1[..t_vid * 3 * hp * wp];
        for tf in 0..t_vid {
            for c in 0..3 {
                sr_tchw[(tf * 3 + c) * hp * wp..(tf * 3 + c + 1) * hp * wp].copy_from_slice(
                    &sr_bcthw_pm1[(c * tp + tf) * hp * wp..(c * tp + tf + 1) * hp * wp],
                );
            }
        }
        let fixed_tchw =
            apply_seedvr2_color_fix_pm1(&sr_tchw, lq_tchw_trim, t_vid, hp, wp, color_fix, 0.8);

        let mut out_bcthw_01 = vec![0.0f32; 3 * t_vid * out_h * out_w];
        for tf in 0..t_vid {
            for c in 0..3 {
                for y in 0..out_h {
                    let src_row = &fixed_tchw
                        [((tf * 3 + c) * hp + y) * wp..((tf * 3 + c) * hp + y) * wp + out_w];
                    let dst_row = &mut out_bcthw_01[((c * t_vid + tf) * out_h + y) * out_w
                        ..((c * t_vid + tf) * out_h + y + 1) * out_w];
                    for x_i in 0..out_w {
                        dst_row[x_i] = ((src_row[x_i] + 1.0) * 0.5).clamp(0.0, 1.0);
                    }
                }
            }
        }
        Ok((out_bcthw_01, [1, 3, t_vid, out_h, out_w]))
    }
}

impl ParkableStage for SeedVr2RestorerEngine {
    fn stage_name(&self) -> &str {
        "seedvr2_nadit"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        self.backend.sync_all()?;
        let mut freed = 0usize;
        if let Some(mut w) = self.ws_vmm.take() {
            freed += w.unmap();
        }
        self.ws_cap = 0;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.streamer.mapped_vmm_bytes());
        }
        let mapped = self
            .streamer
            .resume_from_pinned_host(headroom_bytes.max(512 << 20))?;
        self.parked = false;
        Ok(mapped)
    }
}
