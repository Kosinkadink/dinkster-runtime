//! Native Vision Encoders, `IP-Adapter`, `Flux.1-Redux`, `USO Style Reference`, and `Reference-Only`:
//.
//! 1. `VisionEncoderEngine` (`ParkableStage`):
//!    - Auto-detects `CLIP-ViT-H-14` (`clip_vision_h`, 32L, `1280`, `gelu`, `proj=1024`),
//!      `CLIP-ViT-bigG-14` (`clip_vision_g`, 48L, `1664`, `gelu`, `proj=1280`),
//!      `CLIP-ViT-L-14` (`224` & `336`, 24L, `1024`, `quick_gelu`, `proj=768`), and
//!      `SigLIP-So400M` (`sigclip_vision_patch14_384` `729` tok & `512` `1024` tok, 27L, `1152`, `gelu_tanh`).
//!    - Supports both HuggingFace (`vision_model.*`) and OpenCLIP (`visual.transformer.resblocks.*`) layouts.
//!    - Returns `last_hidden_state`, `penultimate_hidden_states` (`layer -2`), `image_embeds`, and
//!      `uso_hidden_states` (`[layer -20, layer -11, layer -2]` for `USOStyleReference`).
//! 2. `FluxReduxProjector` (`flux1-redux-dev.safetensors`) & `UsoStyleProjector` (`uso-flux1-projector-v1.safetensors`).
//! 3. `IpAdapterEngine` (`UnetAttentionHook`, `ParkableStage`):
//!    - Standard `IP-Adapter` (`ImageProjModel`), `IP-Adapter-Plus` (`PerceiverResampler`), & `IP-Adapter-Full`
//!      across `SD1.5` and `SDXL` with full 2D `ControlScheduleDeviceTable` modulation, per-block curves,
//!      `PositiveOnly` lane scoping, spatial `weight_mask`, and multi-IP-Adapter stacking.
//! 4. `ReferenceOnlyEngine` (`UnetAttentionHook`, `ParkableStage`):
//!    - `Advanced-ControlNet` `reference_attn`, `reference_adain`, and `reference_attn+adain` (`Write` + `Read`
//!      self-attention K/V banking + single-kernel `dk_adain_spatial_blend_bf16` spatial AdaIN + `style_fidelity`).

use crate::unet::{ConvUNetEngine, UnetAttentionHook};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, VmmAllocation};
use dinkster_kernels::{
    dk_adain_spatial_blend_bf16, dk_add_inplace_f32, dk_cast_bf16_to_f32, dk_cast_f32_to_bf16,
    dk_copy_2d_strided_bf16, dk_gelu_exact_bf16, dk_layer_norm_f32, dk_layernorm_adaln_bf16,
    dk_patchify_2d_nchw_f32, dk_scale_bf16, dk_scaled_add_bf16, dk_silu_bf16, dk_strided_sdpa_f32,
    dk_vision_act_f32, flash_attn_bf16_checked, EpilogueMode, InputAct,
};
use dinkster_nn::control_slots::{
    ControlMaskVolume, ControlScheduleDeviceTable, ControlSlotEnvelope,
};
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::shared_host::{DiskBlockRepacker, DiskSourceStamp, SharedHostWeights};
use dinkster_nn::{
    exec_linear, pack_linear, BlobSink, BlockStreamer, LinearScratch, LinearSpec, WindowBlobSink,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const VISION_LN_EPS: f32 = 1e-5;

fn pack_f32_vec(st: &SafetensorsFile, key: &str, sink: &mut impl BlobSink) -> Result<usize> {
    let (off, dst) = sink.alloc_aligned_slice(st.meta(key)?.numel() * 4);
    if !dst.is_empty() {
        dst.copy_from_slice(bytemuck::cast_slice(&st.read_f32_vec(key)?));
    }
    Ok(off)
}

#[derive(Debug, Clone, Copy)]
struct DenseF32Linear {
    out_features: usize,
    in_features: usize,
    w_off: usize,
    bias_off: Option<usize>,
}

fn pack_positions(
    st: &SafetensorsFile,
    pos: &str,
    class: Option<&str>,
    dim: usize,
    sink: &mut impl BlobSink,
) -> Result<(usize, usize)> {
    let n = st.meta(pos)?.numel();
    anyhow::ensure!(
        dim > 0 && n >= dim && n % dim == 0,
        "invalid position table {pos}"
    );
    let (off, dst) = sink.alloc_aligned_slice(n * 4);
    if !dst.is_empty() {
        let mut values = st.read_f32_vec(pos)?;
        if let Some(key) = class {
            let cls = st.read_f32_vec(key)?;
            anyhow::ensure!(cls.len() == dim, "invalid class embedding {key}");
            for (x, c) in values.iter_mut().zip(cls) {
                *x += c;
            }
        }
        dst.copy_from_slice(bytemuck::cast_slice(&values));
    }
    Ok((off, n / dim))
}

fn pack_dense_f32_linear(
    st: &SafetensorsFile,
    prefix: &str,
    sink: &mut impl BlobSink,
) -> Result<DenseF32Linear> {
    let w_key = format!("{prefix}.weight");
    let b_key = format!("{prefix}.bias");
    let shape = &st.meta(&w_key)?.shape;
    let out_features = shape[0];
    let in_features = shape[1..].iter().product();
    if st.contains(&b_key) {
        anyhow::ensure!(
            st.meta(&b_key)?.numel() == out_features,
            "invalid bias {b_key}"
        );
    }
    Ok(DenseF32Linear {
        out_features,
        in_features,
        w_off: pack_f32_vec(st, &w_key, sink)?,
        bias_off: st
            .contains(&b_key)
            .then(|| pack_f32_vec(st, &b_key, sink))
            .transpose()?,
    })
}

fn pack_combined_f32_linears(
    st: &SafetensorsFile,
    prefixes: &[&str],
    sink: &mut impl BlobSink,
) -> Result<DenseF32Linear> {
    let mut has_any_bias = false;
    let mut in_features = 0usize;
    let mut total_out = 0usize;
    for pfx in prefixes {
        let w_key = format!("{pfx}.weight");
        let b_key = format!("{pfx}.bias");
        let shape = &st.meta(&w_key)?.shape;
        let out_f = shape[0];
        let in_f: usize = shape[1..].iter().product();
        if in_features == 0 {
            in_features = in_f;
        }
        anyhow::ensure!(
            in_features == in_f,
            "inconsistent projection width for {pfx}"
        );
        has_any_bias |= st.contains(&b_key);
        total_out += out_f;
    }
    let mut pack = |field: &str, width: usize| -> Result<usize> {
        let (off, dst) = sink.alloc_aligned_slice(total_out * width * 4);
        if !dst.is_empty() {
            let mut cursor = 0;
            for pfx in prefixes {
                let key = format!("{pfx}.{field}");
                let len = st.meta(&format!("{pfx}.weight"))?.shape[0] * width * 4;
                let part = &mut dst[cursor..cursor + len];
                if st.contains(&key) {
                    let values = st.read_f32_vec(&key)?;
                    anyhow::ensure!(values.len() * 4 == len, "invalid projection {key}");
                    part.copy_from_slice(bytemuck::cast_slice(&values));
                } else {
                    part.fill(0);
                }
                cursor += len;
            }
        }
        Ok(off)
    };
    Ok(DenseF32Linear {
        out_features: total_out,
        in_features,
        w_off: pack("weight", in_features)?,
        bias_off: has_any_bias.then(|| pack("bias", 1)).transpose()?,
    })
}

#[inline]
unsafe fn exec_f32_linear(
    backend: &CudaBackend,
    spec: &DenseF32Linear,
    w_base: *const u8,
    x_f32: *const f32,
    m: usize,
    out_f32: *mut f32,
) -> Result<()> {
    let w_ptr = w_base.add(spec.w_off) as *const c_void;
    let b_ptr = spec
        .bias_off
        .map(|off| w_base.add(off) as *const c_void)
        .unwrap_or(std::ptr::null());
    backend.gemm_float_raw(
        x_f32 as *const c_void,
        w_ptr,
        b_ptr,
        out_f32 as *mut c_void,
        m,
        spec.out_features,
        spec.in_features,
        DType::F32,
        1.0,
        0.0,
    )
}

fn pack_bf16_vec(st: &SafetensorsFile, key: &str, sink: &mut impl BlobSink) -> Result<usize> {
    let n = st.bf16_byte_len(key)?;
    let (off, dst) = sink.alloc_aligned_slice(n);
    st.write_bf16_into(key, dst)?;
    Ok(off)
}

// ============================================================================
// 1. `VisionEncoderEngine` (`CLIP-ViT-H`, `CLIP-ViT-bigG`, `CLIP-ViT-L`, `SigLIP-So400M`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionActKind {
    GeluExact,
    QuickGelu,
    GeluTanh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionArchKind {
    ClipViTH14,
    ClipViTBigG14,
    ClipViTL14,
    SigLipSo400M,
}

impl VisionArchKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ClipViTH14 => "clip_vit_h_14",
            Self::ClipViTBigG14 => "clip_vit_bigg_14",
            Self::ClipViTL14 => "clip_vit_l_14",
            Self::SigLipSo400M => "siglip_so400m",
        }
    }
}

#[derive(Clone)]
struct VisionLayerSpec {
    ln1_w_off: usize,
    ln1_b_off: usize,
    qkv: DenseF32Linear,
    out_proj: DenseF32Linear,
    ln2_w_off: usize,
    ln2_b_off: usize,
    fc1: DenseF32Linear,
    fc2: DenseF32Linear,
}

#[derive(Debug, Clone)]
pub struct VisionEncodeOutput {
    pub batch_size: usize,
    pub seq_len: usize,
    pub hidden_size: usize,
    pub proj_dim: usize,
    /// `[B, S, D]` (`post_layernorm(last)` on SigLIP, raw `last` on CLIP matching `comfy/clip_vision.py:75`).
    pub last_hidden_state: Vec<f32>,
    /// `[B, S, D]` (`layer[num_layers - 2]`, used by `Wan I2V/FLF2V` `clip_fea` & `IP-Adapter-Plus`).
    pub penultimate_hidden_states: Vec<f32>,
    /// `[B, proj_dim]` on CLIP (`visual_projection(post_layernorm(x[:, 0]))`), or `[B, S * D]` on SigLIP.
    pub image_embeds: Vec<f32>,
    /// Present on `SigLIP` (`[layer[-20], layer[-11], layer[-2]]`, each `[B, S, D]`, for `UsoStyleProjector`).
    pub uso_hidden_states: Option<[Vec<f32>; 3]>,
}

/// CPU bicubic + center-crop + 8-bit round + `(x - mean) / std` preprocessor matching `comfy.clip_model.clip_preprocess`.
/// Input: `images_nhwc_f32` `[B, H, W, C]` (`C >= 3`, values in `[0, 1]`).
/// Output: `[B, 3, target_size, target_size]` NCHW `f32`.
pub fn clip_preprocess_nhwc_to_nchw_f32(
    images_nhwc_f32: &[f32],
    b: usize,
    h_in: usize,
    w_in: usize,
    c_in: usize,
    target_size: usize,
    mean: [f32; 3],
    std: [f32; 3],
    crop_center: bool,
) -> Result<Vec<f32>> {
    if c_in < 3 || images_nhwc_f32.len() < b * h_in * w_in * c_in {
        bail!(
            "clip_preprocess_nhwc_to_nchw_f32: invalid buffer len {} for [{b}, {h_in}, {w_in}, {c_in}]",
            images_nhwc_f32.len()
        );
    }
    let (scale_h, scale_w) = if h_in == target_size && w_in == target_size {
        (target_size, target_size)
    } else if crop_center {
        let sc = (target_size as f64) / (h_in.min(w_in) as f64);
        (
            ((sc * (h_in as f64)).round() as usize).max(target_size),
            ((sc * (w_in as f64)).round() as usize).max(target_size),
        )
    } else {
        (target_size, target_size)
    };
    let crop_y0 = (scale_h - target_size) / 2;
    let crop_x0 = (scale_w - target_size) / 2;

    let cubic_weight = |x_abs: f64| -> f64 {
        let a = -0.5f64;
        if x_abs < 1.0 {
            ((a + 2.0) * x_abs - (a + 3.0)) * x_abs * x_abs + 1.0
        } else if x_abs < 2.0 {
            (((x_abs - 5.0) * x_abs + 8.0) * x_abs - 4.0) * a
        } else {
            0.0
        }
    };

    let build_axis_taps = |in_len: usize, out_len: usize| -> Vec<Vec<(usize, f32)>> {
        let scale = (in_len as f64) / (out_len as f64);
        let support = if scale > 1.0 { 2.0 * scale } else { 2.0 };
        let inv_filter = if scale > 1.0 { 1.0 / scale } else { 1.0 };
        let mut all = Vec::with_capacity(out_len);
        for o in 0..out_len {
            let center = ((o as f64) + 0.5) * scale - 0.5;
            let left = (center - support).ceil() as isize;
            let right = (center + support).floor() as isize;
            let mut taps = Vec::with_capacity((right - left + 1).max(1) as usize);
            let mut w_sum = 0.0f64;
            for idx in left..=right {
                if idx < 0 || idx >= (in_len as isize) {
                    continue;
                }
                let w = cubic_weight(((idx as f64) - center).abs() * inv_filter);
                if w.abs() > 1e-12 {
                    taps.push((idx as usize, w));
                    w_sum += w;
                }
            }
            let inv_sum = if w_sum.abs() > 1e-12 {
                1.0 / w_sum
            } else {
                1.0
            };
            all.push(
                taps.into_iter()
                    .map(|(i, w)| (i, (w * inv_sum) as f32))
                    .collect(),
            );
        }
        all
    };

    let need_resize = !(h_in == target_size && w_in == target_size);
    let y_taps = if need_resize {
        build_axis_taps(h_in, scale_h)
    } else {
        Vec::new()
    };
    let x_taps = if need_resize {
        build_axis_taps(w_in, scale_w)
    } else {
        Vec::new()
    };

    let hw_out = target_size * target_size;
    let mut out = vec![0.0f32; b * 3 * hw_out];
    let mut horiz = if need_resize {
        vec![0.0f32; h_in * target_size * 3]
    } else {
        Vec::new()
    };

    for bi in 0..b {
        let img = &images_nhwc_f32[bi * h_in * w_in * c_in..(bi + 1) * h_in * w_in * c_in];
        if !need_resize {
            for y in 0..target_size {
                for x in 0..target_size {
                    let s_off = (y * w_in + x) * c_in;
                    let p = y * target_size + x;
                    for ch in 0..3 {
                        let q = (img[s_off + ch] * 255.0).clamp(0.0, 255.0).round() / 255.0;
                        out[(bi * 3 + ch) * hw_out + p] = (q - mean[ch]) / std[ch];
                    }
                }
            }
        } else {
            for y in 0..h_in {
                for xo in 0..target_size {
                    let taps = &x_taps[crop_x0 + xo];
                    let mut acc = [0.0f32; 3];
                    for &(xi, w) in taps {
                        let s_off = (y * w_in + xi) * c_in;
                        acc[0] += img[s_off] * w;
                        acc[1] += img[s_off + 1] * w;
                        acc[2] += img[s_off + 2] * w;
                    }
                    let d_off = (y * target_size + xo) * 3;
                    horiz[d_off] = acc[0];
                    horiz[d_off + 1] = acc[1];
                    horiz[d_off + 2] = acc[2];
                }
            }
            for yo in 0..target_size {
                let taps = &y_taps[crop_y0 + yo];
                for xo in 0..target_size {
                    let mut acc = [0.0f32; 3];
                    for &(yi, w) in taps {
                        let s_off = (yi * target_size + xo) * 3;
                        acc[0] += horiz[s_off] * w;
                        acc[1] += horiz[s_off + 1] * w;
                        acc[2] += horiz[s_off + 2] * w;
                    }
                    let p = yo * target_size + xo;
                    for ch in 0..3 {
                        let q = (acc[ch] * 255.0).clamp(0.0, 255.0).round() / 255.0;
                        out[(bi * 3 + ch) * hw_out + p] = (q - mean[ch]) / std[ch];
                    }
                }
            }
        }
    }
    Ok(out)
}

pub struct VisionEncoderEngine {
    backend: Arc<CudaBackend>,
    weights: BlockStreamer,
    weight_bytes: usize,
    spec: VisionSpec,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

#[derive(Clone)]
struct VisionSpec {
    arch: VisionArchKind,
    is_siglip: bool,
    act: VisionActKind,
    ln_eps: f32,
    image_size: usize,
    patch_size: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    hidden_size: usize,
    mlp_dim: usize,
    num_heads: usize,
    head_dim: usize,
    num_patches: usize,
    seq_len: usize, // `num_patches` on SigLIP, `num_patches + 1` on CLIP
    proj_dim: usize,

    patch_linear: DenseF32Linear, // `[hidden_size, 3 * patch_size * patch_size]`
    pos_offset: usize,
    pre_ln_off: Option<(usize, usize)>,
    layers: Vec<VisionLayerSpec>,
    post_ln_off: (usize, usize),
    visual_proj: Option<DenseF32Linear>, // `[proj_dim, hidden_size]`
}

impl VisionEncoderEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open VisionEncoder checkpoint {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let mut layout = WindowBlobSink::measure();
        Self::pack(st, &mut layout)?;
        let (spec, weights, weight_bytes) = BlockStreamer::build_checkpoint_block(
            backend,
            st,
            "vision_encoder.weights",
            layout,
            |st, writer| Self::pack(st, writer),
        )?;
        Ok(Self {
            backend: backend.clone(),
            weights,
            weight_bytes,
            spec,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    fn pack(st: &SafetensorsFile, builder: &mut impl BlobSink) -> Result<VisionSpec> {
        let is_openclip = st.contains("visual.transformer.resblocks.0.attn.in_proj_weight")
            || st.contains("transformer.resblocks.0.attn.in_proj_weight");
        let oc_pfx = if st.contains("visual.transformer.resblocks.0.attn.in_proj_weight") {
            "visual."
        } else {
            ""
        };

        if is_openclip {
            let conv_key = format!("{oc_pfx}conv1.weight");
            let conv_shape = &st.meta(&conv_key)?.shape;
            anyhow::ensure!(
                conv_shape.len() == 4 && conv_shape[1] == 3 && conv_shape[2] == conv_shape[3],
                "invalid OpenCLIP patch shape"
            );
            let hidden_size = conv_shape[0];
            let patch_size = conv_shape[2];
            let patch_linear = DenseF32Linear {
                out_features: hidden_size,
                in_features: 3 * patch_size * patch_size,
                w_off: pack_f32_vec(st, &conv_key, builder)?,
                bias_off: None,
            };
            let (pos_offset, seq_len) = pack_positions(
                st,
                &format!("{oc_pfx}positional_embedding"),
                Some(&format!("{oc_pfx}class_embedding")),
                hidden_size,
                builder,
            )?;
            let num_patches = seq_len - 1;
            let image_size = ((num_patches as f64).sqrt().round() as usize) * patch_size;

            let pre_ln_off = Some((
                pack_f32_vec(st, &format!("{oc_pfx}ln_pre.weight"), builder)?,
                pack_f32_vec(st, &format!("{oc_pfx}ln_pre.bias"), builder)?,
            ));
            let post_ln_off = (
                pack_f32_vec(st, &format!("{oc_pfx}ln_post.weight"), builder)?,
                pack_f32_vec(st, &format!("{oc_pfx}ln_post.bias"), builder)?,
            );

            let mut num_layers = 0usize;
            while st.contains(&format!(
                "{oc_pfx}transformer.resblocks.{num_layers}.attn.in_proj_weight"
            )) {
                num_layers += 1;
            }
            if num_layers == 0 {
                bail!("OpenCLIP vision checkpoint has 0 resblocks");
            }
            let (arch, act) = match (num_layers, hidden_size) {
                (48, _) => (VisionArchKind::ClipViTBigG14, VisionActKind::GeluExact),
                (32, _) => (VisionArchKind::ClipViTH14, VisionActKind::GeluExact),
                _ => (VisionArchKind::ClipViTL14, VisionActKind::QuickGelu),
            };
            let num_heads = 16usize;
            let head_dim = hidden_size / num_heads;
            let mut layers = Vec::with_capacity(num_layers);
            let mut mlp_dim = 0usize;
            for i in 0..num_layers {
                let rp = format!("{oc_pfx}transformer.resblocks.{i}");
                let ln1_w_off = pack_f32_vec(st, &format!("{rp}.ln_1.weight"), builder)?;
                let ln1_b_off = pack_f32_vec(st, &format!("{rp}.ln_1.bias"), builder)?;
                let w_key = format!("{rp}.attn.in_proj_weight");
                let b_key = format!("{rp}.attn.in_proj_bias");
                anyhow::ensure!(
                    st.meta(&w_key)?.shape == [3 * hidden_size, hidden_size]
                        && st.meta(&b_key)?.numel() == 3 * hidden_size,
                    "invalid OpenCLIP QKV projection {rp}"
                );
                let qkv = DenseF32Linear {
                    out_features: 3 * hidden_size,
                    in_features: hidden_size,
                    w_off: pack_f32_vec(st, &w_key, builder)?,
                    bias_off: Some(pack_f32_vec(st, &b_key, builder)?),
                };
                let out_proj = pack_dense_f32_linear(st, &format!("{rp}.attn.out_proj"), builder)?;
                let ln2_w_off = pack_f32_vec(st, &format!("{rp}.ln_2.weight"), builder)?;
                let ln2_b_off = pack_f32_vec(st, &format!("{rp}.ln_2.bias"), builder)?;
                let fc1 = pack_dense_f32_linear(st, &format!("{rp}.mlp.c_fc"), builder)?;
                let fc2 = pack_dense_f32_linear(st, &format!("{rp}.mlp.c_proj"), builder)?;
                mlp_dim = mlp_dim.max(fc1.out_features);
                layers.push(VisionLayerSpec {
                    ln1_w_off,
                    ln1_b_off,
                    qkv,
                    out_proj,
                    ln2_w_off,
                    ln2_b_off,
                    fc1,
                    fc2,
                });
            }

            let proj_key = format!("{oc_pfx}proj");
            let (visual_proj, proj_dim) = if st.contains(&proj_key) {
                // OpenCLIP `proj` is `[hidden_size, proj_dim]` -> transpose to `[proj_dim, hidden_size]` (`clip_vision.py:106`)
                let p_shape = &st.meta(&proj_key)?.shape;
                let h_d = p_shape[0];
                let p_d = p_shape[1];
                let (w_off, dst) = builder.alloc_aligned_slice(p_d * h_d * 4);
                if !dst.is_empty() {
                    let raw = st.read_f32_vec(&proj_key)?;
                    let tr = bytemuck::cast_slice_mut::<u8, f32>(dst);
                    for r in 0..h_d {
                        for c in 0..p_d {
                            tr[c * h_d + r] = raw[r * p_d + c];
                        }
                    }
                }
                (
                    Some(DenseF32Linear {
                        out_features: p_d,
                        in_features: h_d,
                        w_off,
                        bias_off: None,
                    }),
                    p_d,
                )
            } else {
                (None, hidden_size)
            };

            return Ok(VisionSpec {
                arch,
                is_siglip: false,
                act,
                ln_eps: VISION_LN_EPS,
                image_size,
                patch_size,
                image_mean: [0.48145466, 0.4578275, 0.40821073],
                image_std: [0.26862954, 0.26130258, 0.27577711],
                hidden_size,
                mlp_dim,
                num_heads,
                head_dim,
                num_patches,
                seq_len,
                proj_dim,
                patch_linear,
                pos_offset,
                pre_ln_off,
                layers,
                post_ln_off,
                visual_proj,
            });
        }

        // Standard HuggingFace / ComfyUI `vision_model.*` layout:
        let pfx = if st.contains("vision_model.encoder.layers.0.layer_norm1.weight") {
            "vision_model."
        } else if st.contains("encoder.layers.0.layer_norm1.weight") {
            ""
        } else {
            bail!(
                "Checkpoint {} does not match CLIPVision or SigLIP architecture",
                st.path().display()
            );
        };

        let pe_w_key = format!("{pfx}embeddings.patch_embedding.weight");
        let pe_shape = &st.meta(&pe_w_key)?.shape;
        let hidden_size = pe_shape[0];
        let patch_size = if pe_shape.len() == 4 {
            pe_shape[2]
        } else {
            ((pe_shape[1] / 3) as f64).sqrt().round() as usize
        };
        let patch_linear =
            pack_dense_f32_linear(st, &format!("{pfx}embeddings.patch_embedding"), builder)?;
        anyhow::ensure!(
            patch_linear.in_features == 3 * patch_size * patch_size,
            "invalid vision patch shape"
        );

        let cls_key = format!("{pfx}embeddings.class_embedding");
        let is_siglip = !st.contains(&cls_key);
        let (pos_offset, seq_len) = pack_positions(
            st,
            &format!("{pfx}embeddings.position_embedding.weight"),
            (!is_siglip).then_some(cls_key.as_str()),
            hidden_size,
            builder,
        )?;
        let num_patches = if is_siglip { seq_len } else { seq_len - 1 };
        let grid = (num_patches as f64).sqrt().round() as usize;
        // Google `SigLIP-So400M-patch14-384` has `image_size = 384` (`384 // 14 = 27`, `729` patches, right/bottom 6px unpatched by Conv2d stride=14)
        let image_size = if is_siglip && num_patches == 729 && patch_size == 14 {
            384
        } else {
            grid * patch_size
        };

        let pre_ln_off = if !is_siglip && st.contains(&format!("{pfx}pre_layrnorm.weight")) {
            Some((
                pack_f32_vec(st, &format!("{pfx}pre_layrnorm.weight"), builder)?,
                pack_f32_vec(st, &format!("{pfx}pre_layrnorm.bias"), builder)?,
            ))
        } else {
            None
        };
        let post_ln_off = (
            pack_f32_vec(st, &format!("{pfx}post_layernorm.weight"), builder)?,
            pack_f32_vec(st, &format!("{pfx}post_layernorm.bias"), builder)?,
        );

        let mut num_layers = 0usize;
        while st.contains(&format!(
            "{pfx}encoder.layers.{num_layers}.layer_norm1.weight"
        )) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("VisionEncoder has 0 encoder.layers");
        }

        let (arch, act, ln_eps, image_mean, image_std) = if is_siglip {
            (
                VisionArchKind::SigLipSo400M,
                VisionActKind::GeluTanh,
                VISION_LN_EPS,
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
            )
        } else if num_layers >= 48 {
            (
                VisionArchKind::ClipViTBigG14,
                VisionActKind::GeluExact,
                VISION_LN_EPS,
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.26130258, 0.27577711],
            )
        } else if num_layers >= 31 {
            (
                VisionArchKind::ClipViTH14,
                VisionActKind::GeluExact,
                VISION_LN_EPS,
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.26130258, 0.27577711],
            )
        } else {
            (
                VisionArchKind::ClipViTL14,
                VisionActKind::QuickGelu,
                VISION_LN_EPS,
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.26130258, 0.27577711],
            )
        };

        let num_heads = 16usize;
        let head_dim = hidden_size / num_heads;
        let mut layers = Vec::with_capacity(num_layers);
        let mut mlp_dim = 0usize;
        for i in 0..num_layers {
            let lp = format!("{pfx}encoder.layers.{i}");
            let ln1_w_off = pack_f32_vec(st, &format!("{lp}.layer_norm1.weight"), builder)?;
            let ln1_b_off = pack_f32_vec(st, &format!("{lp}.layer_norm1.bias"), builder)?;
            let qkv = pack_combined_f32_linears(
                st,
                &[
                    &format!("{lp}.self_attn.q_proj"),
                    &format!("{lp}.self_attn.k_proj"),
                    &format!("{lp}.self_attn.v_proj"),
                ],
                builder,
            )?;
            let out_proj = pack_dense_f32_linear(st, &format!("{lp}.self_attn.out_proj"), builder)?;
            let ln2_w_off = pack_f32_vec(st, &format!("{lp}.layer_norm2.weight"), builder)?;
            let ln2_b_off = pack_f32_vec(st, &format!("{lp}.layer_norm2.bias"), builder)?;
            let fc1 = pack_dense_f32_linear(st, &format!("{lp}.mlp.fc1"), builder)?;
            let fc2 = pack_dense_f32_linear(st, &format!("{lp}.mlp.fc2"), builder)?;
            mlp_dim = mlp_dim.max(fc1.out_features);
            layers.push(VisionLayerSpec {
                ln1_w_off,
                ln1_b_off,
                qkv,
                out_proj,
                ln2_w_off,
                ln2_b_off,
                fc1,
                fc2,
            });
        }

        let (visual_proj, proj_dim) = if st.contains("visual_projection.weight") {
            let vp = pack_dense_f32_linear(st, "visual_projection", builder)?;
            let pd = vp.out_features;
            (Some(vp), pd)
        } else {
            (None, hidden_size)
        };

        Ok(VisionSpec {
            arch,
            is_siglip,
            act,
            ln_eps,
            image_size,
            patch_size,
            image_mean,
            image_std,
            hidden_size,
            mlp_dim,
            num_heads,
            head_dim,
            num_patches,
            seq_len,
            proj_dim,
            patch_linear,
            pos_offset,
            pre_ln_off,
            layers,
            post_ln_off,
            visual_proj,
        })
    }

    pub fn arch(&self) -> VisionArchKind {
        self.spec.arch
    }

    pub fn is_siglip(&self) -> bool {
        self.spec.is_siglip
    }

    pub fn image_size(&self) -> usize {
        self.spec.image_size
    }

    pub fn patch_size(&self) -> usize {
        self.spec.patch_size
    }

    pub fn seq_len(&self) -> usize {
        self.spec.seq_len
    }

    pub fn hidden_size(&self) -> usize {
        self.spec.hidden_size
    }

    pub fn proj_dim(&self) -> usize {
        self.spec.proj_dim
    }

    pub fn num_layers(&self) -> usize {
        self.spec.layers.len()
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.scratch_vmm = None;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    /// Preprocesses raw `[B, H, W, C]` RGB images in `[0, 1]` via `clip_preprocess` and runs the GPU ViT!
    pub fn encode_rgb_nhwc_f32(
        &mut self,
        images_nhwc_f32: &[f32],
        b: usize,
        h_in: usize,
        w_in: usize,
        c_in: usize,
        crop_center: bool,
    ) -> Result<VisionEncodeOutput> {
        let pixel_values = clip_preprocess_nhwc_to_nchw_f32(
            images_nhwc_f32,
            b,
            h_in,
            w_in,
            c_in,
            self.spec.image_size,
            self.spec.image_mean,
            self.spec.image_std,
            crop_center,
        )?;
        self.encode_preprocessed_nchw_f32(&pixel_values, b)
    }

    /// Runs the GPU ViT directly on normalized `[B, 3, image_size, image_size]` NCHW `pixel_values`.
    pub fn encode_preprocessed_nchw_f32(
        &mut self,
        pixel_values_nchw_f32: &[f32],
        b: usize,
    ) -> Result<VisionEncodeOutput> {
        let img_sz = self.spec.image_size;
        if pixel_values_nchw_f32.len() != b * 3 * img_sz * img_sz {
            bail!(
                "encode_preprocessed_nchw_f32: expected len {}, got {}",
                b * 3 * img_sz * img_sz,
                pixel_values_nchw_f32.len()
            );
        }

        let p = self.spec.patch_size;
        let d = self.spec.hidden_size;
        let s = self.spec.seq_len;
        let np = self.spec.num_patches;
        let rows = b * s;
        let patch_feat = 3 * p * p;
        let align = |v: usize| (v + 255) & !255;

        let mut cur = 0usize;
        let off_pix_f32 = cur;
        cur += align(pixel_values_nchw_f32.len() * 4);
        let off_patches_f32 = cur;
        cur += align(b * np * patch_feat * 4);
        let off_patch_out_f32 = cur;
        cur += align(b * np * d * 4);
        let off_x = cur;
        cur += align(rows * d * 4);
        let off_penult = cur;
        cur += align(rows * d * 4);
        let off_uso_low = cur;
        cur += if self.spec.is_siglip {
            align(rows * d * 4)
        } else {
            0
        };
        let off_uso_mid = cur;
        cur += if self.spec.is_siglip {
            align(rows * d * 4)
        } else {
            0
        };
        let off_norm = cur;
        cur += align(rows * d * 4);
        let off_qkv = cur;
        cur += align(rows * 3 * d * 4);
        let off_attn = cur;
        cur += align(rows * d * 4);
        let off_mlp = cur;
        cur += align(rows * self.spec.mlp_dim * 4);
        let off_cls_f32 = cur;
        cur += align(b * d * 4);
        let off_proj_f32 = cur;
        cur += align(b * self.spec.proj_dim * 4);
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        let s_base = self.ensure_scratch(cur)?;
        let stream = self.backend.compute_stream();

        let vmm_ref = self.scratch_vmm.as_ref().unwrap();
        vmm_ref.copy_from_host_async(
            off_pix_f32,
            bytemuck::cast_slice(pixel_values_nchw_f32),
            stream,
        )?;

        let n_layers = self.spec.layers.len();
        let penult_idx = n_layers.saturating_sub(2);
        let uso_low_idx = n_layers.saturating_sub(20);
        let uso_mid_idx = n_layers.saturating_sub(11);
        let sm_scale = 1.0f32 / (self.spec.head_dim as f32).sqrt();
        let act_mode = match self.spec.act {
            VisionActKind::GeluExact => 0,
            VisionActKind::QuickGelu => 1,
            VisionActKind::GeluTanh => 2,
        };

        unsafe {
            let w_u8 = weights[0] as *const u8;

            // 1. Patchify `[B, 3, H, W]` -> `[B * np, 3 * p * p]` matching `Conv2d` weight `[D, 3, p, p]`
            dk_patchify_2d_nchw_f32(
                s_base.add(off_pix_f32) as *const f32,
                s_base.add(off_patches_f32) as *mut f32,
                b as i32,
                3,
                img_sz as i32,
                img_sz as i32,
                p as i32,
                stream,
            );

            let x_ptr = s_base.add(off_x) as *mut f32;
            exec_f32_linear(
                &self.backend,
                &self.spec.patch_linear,
                w_u8,
                s_base.add(off_patches_f32) as *const f32,
                b * np,
                s_base.add(off_patch_out_f32) as *mut f32,
            )?;
            for bi in 0..b {
                dinkster_hal::d2d_copy_async(
                    x_ptr.add(bi * s * d).cast(),
                    w_u8.add(self.spec.pos_offset).cast(),
                    s * d * 4,
                    stream,
                )?;
            }
            if self.spec.is_siglip {
                dk_add_inplace_f32(
                    x_ptr,
                    s_base.add(off_patch_out_f32) as *const f32,
                    (rows * d) as i64,
                    stream,
                );
            } else {
                for bi in 0..b {
                    let dst_patches = s_base.add(off_x + (bi * s + 1) * d * 4) as *mut f32;
                    let src_patches = s_base.add(off_patch_out_f32 + bi * np * d * 4) as *const f32;
                    dk_add_inplace_f32(dst_patches, src_patches, (np * d) as i64, stream);
                }
            }

            if let Some((pre_w, pre_b)) = self.spec.pre_ln_off {
                dk_layer_norm_f32(
                    x_ptr,
                    w_u8.add(pre_w) as *const f32,
                    w_u8.add(pre_b) as *const f32,
                    x_ptr,
                    rows as i64,
                    d as i64,
                    self.spec.ln_eps,
                    stream,
                );
            }

            // 2. Transformer encoder loop (exact FP32 matching `comfy.clip_vision` `.float()` path)
            let norm_ptr = s_base.add(off_norm) as *mut f32;
            let qkv_ptr = s_base.add(off_qkv) as *mut f32;
            let attn_ptr = s_base.add(off_attn) as *mut f32;
            let mlp_ptr = s_base.add(off_mlp) as *mut f32;

            for (li, layer) in self.spec.layers.iter().enumerate() {
                dk_layer_norm_f32(
                    x_ptr,
                    w_u8.add(layer.ln1_w_off) as *const f32,
                    w_u8.add(layer.ln1_b_off) as *const f32,
                    norm_ptr,
                    rows as i64,
                    d as i64,
                    self.spec.ln_eps,
                    stream,
                );
                exec_f32_linear(&self.backend, &layer.qkv, w_u8, norm_ptr, rows, qkv_ptr)?;
                dk_strided_sdpa_f32(
                    qkv_ptr as *const f32,
                    (3 * d) as i64,
                    qkv_ptr.add(d) as *const f32,
                    (3 * d) as i64,
                    qkv_ptr.add(2 * d) as *const f32,
                    (3 * d) as i64,
                    attn_ptr,
                    b as i32,
                    s as i32,
                    self.spec.num_heads as i32,
                    self.spec.head_dim as i32,
                    sm_scale,
                    0,
                    stream,
                );
                exec_f32_linear(
                    &self.backend,
                    &layer.out_proj,
                    w_u8,
                    attn_ptr,
                    rows,
                    norm_ptr,
                )?;
                dk_add_inplace_f32(x_ptr, norm_ptr, (rows * d) as i64, stream);

                dk_layer_norm_f32(
                    x_ptr,
                    w_u8.add(layer.ln2_w_off) as *const f32,
                    w_u8.add(layer.ln2_b_off) as *const f32,
                    norm_ptr,
                    rows as i64,
                    d as i64,
                    self.spec.ln_eps,
                    stream,
                );
                exec_f32_linear(&self.backend, &layer.fc1, w_u8, norm_ptr, rows, mlp_ptr)?;
                dk_vision_act_f32(
                    mlp_ptr,
                    mlp_ptr,
                    (rows * self.spec.mlp_dim) as i64,
                    act_mode,
                    stream,
                );
                exec_f32_linear(&self.backend, &layer.fc2, w_u8, mlp_ptr, rows, norm_ptr)?;
                dk_add_inplace_f32(x_ptr, norm_ptr, (rows * d) as i64, stream);

                if li == penult_idx {
                    dinkster_hal::d2d_copy_async(
                        s_base.add(off_penult) as *mut c_void,
                        x_ptr as *const c_void,
                        rows * d * 4,
                        stream,
                    )?;
                }
                if self.spec.is_siglip && li == uso_low_idx {
                    dinkster_hal::d2d_copy_async(
                        s_base.add(off_uso_low) as *mut c_void,
                        x_ptr as *const c_void,
                        rows * d * 4,
                        stream,
                    )?;
                }
                if self.spec.is_siglip && li == uso_mid_idx {
                    dinkster_hal::d2d_copy_async(
                        s_base.add(off_uso_mid) as *mut c_void,
                        x_ptr as *const c_void,
                        rows * d * 4,
                        stream,
                    )?;
                }
            }

            // 3. `post_layernorm` & `visual_projection`
            if self.spec.is_siglip {
                // `output_layernorm = True` (`clip_model.py:295-296`): `x = post_layernorm(x); pooled_output = x`
                dk_layer_norm_f32(
                    x_ptr,
                    w_u8.add(self.spec.post_ln_off.0) as *const f32,
                    w_u8.add(self.spec.post_ln_off.1) as *const f32,
                    x_ptr,
                    rows as i64,
                    d as i64,
                    self.spec.ln_eps,
                    stream,
                );
            } else {
                // `pooled_output = post_layernorm(x[:, 0, :])` (`clip_model.py:298`)
                for bi in 0..b {
                    dinkster_hal::d2d_copy_async(
                        s_base.add(off_cls_f32 + bi * d * 4) as *mut c_void,
                        s_base.add(off_x + bi * s * d * 4) as *const c_void,
                        d * 4,
                        stream,
                    )?;
                }
                dk_layer_norm_f32(
                    s_base.add(off_cls_f32) as *const f32,
                    w_u8.add(self.spec.post_ln_off.0) as *const f32,
                    w_u8.add(self.spec.post_ln_off.1) as *const f32,
                    s_base.add(off_cls_f32) as *mut f32,
                    b as i64,
                    d as i64,
                    self.spec.ln_eps,
                    stream,
                );
                if let Some(ref vp) = self.spec.visual_proj {
                    exec_f32_linear(
                        &self.backend,
                        vp,
                        w_u8,
                        s_base.add(off_cls_f32) as *const f32,
                        b,
                        s_base.add(off_proj_f32) as *mut f32,
                    )?;
                } else {
                    dinkster_hal::d2d_copy_async(
                        s_base.add(off_proj_f32) as *mut c_void,
                        s_base.add(off_cls_f32) as *const c_void,
                        b * d * 4,
                        stream,
                    )?;
                }
            }

            let vmm = self.scratch_vmm.as_ref().unwrap();
            let last_hidden_state = vmm.download_vec::<f32>(off_x, rows * d)?;
            let penultimate_hidden_states = vmm.download_vec::<f32>(off_penult, rows * d)?;
            let image_embeds = if self.spec.is_siglip {
                last_hidden_state.clone()
            } else {
                vmm.download_vec::<f32>(off_proj_f32, b * self.spec.proj_dim)?
            };
            let uso_hidden_states = if self.spec.is_siglip {
                let low = vmm.download_vec::<f32>(off_uso_low, rows * d)?;
                let mid = vmm.download_vec::<f32>(off_uso_mid, rows * d)?;
                Some([low, mid, penultimate_hidden_states.clone()])
            } else {
                None
            };

            Ok(VisionEncodeOutput {
                batch_size: b,
                seq_len: s,
                hidden_size: d,
                proj_dim: self.spec.proj_dim,
                last_hidden_state,
                penultimate_hidden_states,
                image_embeds,
                uso_hidden_states,
            })
        }
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes()
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "vision_encoder",
            self.weight_bytes,
            scratch_estimate_bytes.max(self.scratch_cap),
            Vec::new(),
        )
    }
}

impl ParkableStage for VisionEncoderEngine {
    fn stage_name(&self) -> &str {
        "vision_encoder"
    }
    fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let mut freed = 0usize;
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        freed += self.weights.park_to_pinned_host()?;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.weights.resume_from_pinned_host(headroom_bytes)
    }
}

// ============================================================================
// 2. `FluxReduxProjector` (`flux1-redux-dev.safetensors`) & `UsoStyleProjector` (`uso-flux1-projector-v1.safetensors`)
// ============================================================================

pub struct FluxReduxProjector {
    backend: Arc<CudaBackend>,
    weights: BlockStreamer,
    in_dim: usize,  // 1152
    mid_dim: usize, // 12288
    out_dim: usize, // 4096
    redux_up: LinearSpec,
    redux_down: LinearSpec,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl ParkableStage for FluxReduxProjector {
    fn stage_name(&self) -> &str {
        "flux_redux"
    }
    fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let scratch = self.scratch_vmm.take().map_or(0, |v| v.mapped_bytes());
        self.scratch_cap = 0;
        Ok(scratch + self.weights.park_to_pinned_host()?)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.weights.resume_from_pinned_host(headroom_bytes)
    }
}

impl FluxReduxProjector {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!("Failed to open FluxReduxProjector {:?}", ckpt_path.as_ref())
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        if !st.contains("redux_up.weight") || !st.contains("redux_down.weight") {
            bail!(
                "Checkpoint {} is not a Flux.1-Redux style model",
                st.path().display()
            );
        }
        let cap = crate::stem_capacity(st, "", &["redux_up.", "redux_down."])?;
        let (mut specs, weights) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "flux_redux.weights",
            &[cap],
            0,
            |st, _, b| {
                Ok((
                    pack_linear(st, "redux_up", DType::BF16, None, b)?,
                    pack_linear(st, "redux_down", DType::BF16, None, b)?,
                ))
            },
        )?;
        let (redux_up, redux_down) = specs.pop().context("missing Redux projections")?;
        Ok(Self {
            backend: Arc::clone(backend),
            weights,
            in_dim: redux_up.in_features,
            mid_dim: redux_up.out_features,
            out_dim: redux_down.out_features,
            redux_up,
            redux_down,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Projects `siglip_last_hidden_f32` (`[B, S, 1152]`) -> `[B, S, 4096]` (`redux_down(SiLU(redux_up(x))) * strength`).
    pub fn project_siglip_f32(
        &mut self,
        siglip_last_hidden_f32: &[f32],
        b: usize,
        s: usize,
        strength: f32,
    ) -> Result<Vec<f32>> {
        let rows = b * s;
        if siglip_last_hidden_f32.len() != rows * self.in_dim {
            bail!(
                "FluxReduxProjector::project_siglip_f32: expected len {}, got {}",
                rows * self.in_dim,
                siglip_last_hidden_f32.len()
            );
        }
        let align = |v: usize| (v + 255) & !255;
        let max_k = self.in_dim.max(self.mid_dim).max(self.out_dim);
        let mut cur = 0usize;
        let off_in_f32 = cur;
        cur += align(rows * self.in_dim * 4);
        let off_in_bf16 = cur;
        cur += align(rows * self.in_dim * 2);
        let off_mid_bf16 = cur;
        cur += align(rows * self.mid_dim * 2);
        let off_out_bf16 = cur;
        cur += align(rows * self.out_dim * 2);
        let off_out_f32 = cur;
        cur += align(rows * self.out_dim * 4);
        let off_q = cur;
        cur += align(rows * max_k);
        let off_rsc = cur;
        cur += align(rows * 4);

        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        if self.scratch_cap < cur || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, cur.max(4096))?);
            self.scratch_cap = cur.max(4096);
        }
        let vmm = self.scratch_vmm.as_ref().unwrap();
        let s_base = vmm.as_ptr() as *mut u8;
        let stream = self.backend.compute_stream();
        vmm.copy_from_host_async(
            off_in_f32,
            bytemuck::cast_slice(siglip_last_hidden_f32),
            stream,
        )?;

        unsafe {
            dk_cast_f32_to_bf16(
                s_base.add(off_in_f32) as *const f32,
                s_base.add(off_in_bf16) as *mut c_void,
                (rows * self.in_dim) as i64,
                stream,
            );
            let lscratch = LinearScratch {
                q_act_i8: s_base.add(off_q) as *mut i8,
                row_scales: s_base.add(off_rsc) as *mut f32,
                c_i32: std::ptr::null_mut(),
                act_buf: std::ptr::null_mut(),
            };
            exec_linear(
                &self.backend,
                &self.redux_up,
                weights[0],
                s_base.add(off_in_bf16) as *const c_void,
                rows,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                s_base.add(off_mid_bf16) as *mut c_void,
                &lscratch,
            )?;
            dk_silu_bf16(
                s_base.add(off_mid_bf16) as *const c_void,
                s_base.add(off_mid_bf16) as *mut c_void,
                (rows * self.mid_dim) as i64,
                stream,
            );
            exec_linear(
                &self.backend,
                &self.redux_down,
                weights[0],
                s_base.add(off_mid_bf16) as *const c_void,
                rows,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                s_base.add(off_out_bf16) as *mut c_void,
                &lscratch,
            )?;
            if (strength - 1.0).abs() > 1e-7 {
                dk_scale_bf16(
                    s_base.add(off_out_bf16) as *mut c_void,
                    strength,
                    (rows * self.out_dim) as i64,
                    stream,
                );
            }
            dk_cast_bf16_to_f32(
                s_base.add(off_out_bf16) as *const c_void,
                s_base.add(off_out_f32) as *mut f32,
                (rows * self.out_dim) as i64,
                stream,
            );
        }
        vmm.download_vec::<f32>(off_out_f32, rows * self.out_dim)
    }

    /// Appends `[B_redux, S_redux, 4096]` Redux tokens onto `[B_txt, S_txt, 4096]` T5 embeddings
    /// (`torch.cat([t5_ctx, redux_tokens], dim=1)`, matching `StyleModelApply` on Flux.1-Redux).
    pub fn append_to_t5_context_f32(
        t5_ctx_f32: &[f32],
        b_txt: usize,
        s_txt: usize,
        redux_tokens_f32: &[f32],
        b_redux: usize,
        s_redux: usize,
        txt_dim: usize,
    ) -> Result<(Vec<f32>, usize)> {
        if t5_ctx_f32.len() != b_txt * s_txt * txt_dim
            || redux_tokens_f32.len() != b_redux * s_redux * txt_dim
        {
            bail!("append_to_t5_context_f32: shape mismatch");
        }
        let s_out = s_txt + s_redux;
        let mut out = Vec::with_capacity(b_txt * s_out * txt_dim);
        for bi in 0..b_txt {
            let ri = bi % b_redux;
            out.extend_from_slice(&t5_ctx_f32[bi * s_txt * txt_dim..(bi + 1) * s_txt * txt_dim]);
            out.extend_from_slice(
                &redux_tokens_f32[ri * s_redux * txt_dim..(ri + 1) * s_redux * txt_dim],
            );
        }
        Ok((out, s_out))
    }
}

#[derive(Clone)]
struct UsoBranch {
    ln_w_off: usize,
    ln_b_off: usize,
    proj: LinearSpec, // `[hidden_size (3072), siglip_dim (1152)]`
}

/// `USO` `SigLIPMultiFeatProjModel` (`uso-flux1-projector-v1.safetensors`).
pub struct UsoStyleProjector {
    backend: Arc<CudaBackend>,
    weights: BlockStreamer,
    token_mix: Arc<SharedHostWeights>,
    siglip_tokens: usize, // 729
    style_tokens: usize,  // 64 (3 branches -> 192 total tokens!)
    siglip_dim: usize,    // 1152
    hidden_size: usize,   // 3072
    high: UsoBranch,
    mid: UsoBranch,
    low: UsoBranch,
    out_vmm: Option<VmmAllocation>, // `[B_lanes, 192, 3072]` BF16 for zero-copy `FluxEngine::set_uso_post_txt_prefix`!
    out_cap: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    cached_branch_fp: Option<u64>,
    cached_lane_scales: Vec<f32>,
}

impl ParkableStage for UsoStyleProjector {
    fn stage_name(&self) -> &str {
        "uso_style"
    }
    fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        self.cached_branch_fp = None;
        self.cached_lane_scales.clear();
        self.out_cap = 0;
        self.scratch_cap = 0;
        let output = self.out_vmm.take().map_or(0, |v| v.mapped_bytes());
        let scratch = self.scratch_vmm.take().map_or(0, |v| v.mapped_bytes());
        Ok(output + scratch + self.weights.park_to_pinned_host()?)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.weights.resume_from_pinned_host(headroom_bytes)
    }
}

impl UsoStyleProjector {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!("Failed to open UsoStyleProjector {:?}", ckpt_path.as_ref())
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = ["feature_embedder.", ""]
            .into_iter()
            .find(|p| st.contains(&format!("{p}high_projection.weight")))
            .with_context(|| {
                format!(
                    "Checkpoint {} is not a USO SigLIPMultiFeatProjModel",
                    st.path().display()
                )
            })?;

        let emb_shape = &st
            .meta(&format!("{pfx}high_embedding_linear.0.weight"))?
            .shape;
        anyhow::ensure!(
            emb_shape.len() == 2 && !emb_shape.contains(&0),
            "invalid USO token mixer dimensions"
        );
        let style_tokens = emb_shape[0];
        let siglip_tokens = emb_shape[1];
        let proj_shape = &st.meta(&format!("{pfx}high_projection.weight"))?.shape;
        let hidden_size = proj_shape[0];
        let siglip_dim = proj_shape[1];

        let source = DiskSourceStamp::capture(st.path())?;
        let names = ["high", "mid", "low"];
        let mut cap = 0;
        for name in names {
            let key = format!("{pfx}{name}_embedding_linear.0");
            anyhow::ensure!(
                st.meta(&format!("{key}.weight"))?.shape == [style_tokens, siglip_tokens]
                    && st.meta(&format!("{key}.bias"))?.numel() == style_tokens,
                "invalid USO token mixer {key}"
            );
            cap += crate::stem_capacity(
                st,
                pfx,
                &[
                    &format!("{name}_projection."),
                    &format!("{name}_layer_norm."),
                ],
            )?;
        }
        // Token mixing runs on the CPU. Keep its three matrices and biases in
        // one reloadable block, separate from the device projections.
        static MIXERS: crate::HostRegistry<SharedHostWeights> = std::sync::OnceLock::new();
        let mix_bytes = 3 * style_tokens * (siglip_tokens + 1) * 2;
        let token_mix = crate::shared_checkpoint_owner(&MIXERS, source.clone(), |stamp| {
            let host = SharedHostWeights::new(&[mix_bytes]);
            host.set_disk_repacker(Arc::new(DiskBlockRepacker {
                stamp,
                repack_fn: Box::new(move |st, _, writer| {
                    let (_, dst) = writer.alloc_aligned_slice(mix_bytes);
                    for (name, part) in names.iter().zip(dst.chunks_exact_mut(mix_bytes / 3)) {
                        let key = format!("{pfx}{name}_embedding_linear.0");
                        let (w, b) = part.split_at_mut(style_tokens * siglip_tokens * 2);
                        st.write_bf16_into(&format!("{key}.weight"), w)?;
                        st.write_bf16_into(&format!("{key}.bias"), b)?;
                    }
                    Ok(())
                }),
            }));
            host
        });
        let (mut specs, weights) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            &source.canonical_path,
            "uso_style.weights",
            &[cap],
            0,
            move |st, _, sink| {
                let mut load_branch = |name: &str| -> Result<UsoBranch> {
                    let ln_w_off =
                        pack_bf16_vec(st, &format!("{pfx}{name}_layer_norm.weight"), sink)?;
                    let ln_b_off =
                        pack_bf16_vec(st, &format!("{pfx}{name}_layer_norm.bias"), sink)?;
                    let proj = pack_linear(
                        st,
                        &format!("{pfx}{name}_projection"),
                        DType::BF16,
                        None,
                        sink,
                    )?;
                    Ok(UsoBranch {
                        ln_w_off,
                        ln_b_off,
                        proj,
                    })
                };
                Ok((
                    load_branch("high")?,
                    load_branch("mid")?,
                    load_branch("low")?,
                ))
            },
        )?;
        source.verify()?;
        let (high, mid, low) = specs.pop().context("missing USO projections")?;

        Ok(Self {
            backend: Arc::clone(backend),
            weights,
            token_mix,
            siglip_tokens,
            style_tokens,
            siglip_dim,
            hidden_size,
            high,
            mid,
            low,
            out_vmm: None,
            out_cap: 0,
            scratch_vmm: None,
            scratch_cap: 0,
            cached_branch_fp: None,
            cached_lane_scales: Vec::new(),
        })
    }

    pub fn total_style_tokens(&self) -> usize {
        3 * self.style_tokens
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Projects `uso_hidden_states` (`[low (-20), mid (-11), high (-2)]`, each `[B_img, 729, 1152]`)
    /// into `[B_lanes, 192, 3072]` BF16 (`torch.cat([high, mid, low], dim=1)`, `nodes_model_patch.py:171`)
    /// scaled per-lane by `lane_scales` (unlocking scheduled strength + `PositiveOnly` lane scoping),
    /// returning `(bf16_dev_ptr, b_lanes, 192)` for `FluxEngine::set_uso_post_txt_prefix`.
    pub fn project_to_device_bf16(
        &mut self,
        uso_layers_low_mid_high: &[Vec<f32>; 3],
        b_img: usize,
        lane_scales: &[f32],
    ) -> Result<(*const c_void, usize, usize)> {
        let st = self.style_tokens;
        let sl_tok = self.siglip_tokens;
        let sl_dim = self.siglip_dim;
        let h_dim = self.hidden_size;
        let tot_tok = 3 * st;
        let b_lanes = lane_scales.len().max(b_img).max(1);

        for (i, v) in uso_layers_low_mid_high.iter().enumerate() {
            if v.len() != b_img * sl_tok * sl_dim {
                bail!(
                    "UsoStyleProjector layer[{i}] len {} != B({b_img})*{sl_tok}*{sl_dim}",
                    v.len()
                );
            }
        }

        let input_fp = {
            let mut h = 0xcbf29ce484222325u64 ^ (b_img as u64);
            for layer in uso_layers_low_mid_high {
                let bytes: &[u8] = bytemuck::cast_slice(layer.as_slice());
                for chunk in bytes.chunks(8) {
                    let mut w = 0u64;
                    for (ci, &b) in chunk.iter().enumerate() {
                        w |= (b as u64) << (ci * 8);
                    }
                    h ^= w;
                    h = h.wrapping_mul(0x100000001b3);
                }
            }
            h
        };
        if self.cached_branch_fp == Some(input_fp)
            && self.cached_lane_scales.as_slice() == lane_scales
            && self.out_vmm.is_some()
        {
            return Ok((self.out_vmm.as_ref().unwrap().as_ptr(), b_lanes, tot_tok));
        }

        let out_bytes = (b_lanes * tot_tok * h_dim * 2).max(4096);
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        if self.out_cap < out_bytes || self.out_vmm.is_none() {
            if self.out_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.out_vmm = Some(VmmAllocation::alloc(&self.backend, out_bytes)?);
            self.out_cap = out_bytes;
        }

        let align = |v: usize| (v + 255) & !255;
        let rows_br = b_img * st;
        let mut cur = 0usize;
        let off_mix = cur;
        cur += align(rows_br * sl_dim * 2);
        let off_ln = cur;
        cur += align(rows_br * sl_dim * 2);
        let off_br_proj = cur; // `[3, B_img, 64, 3072]`
        cur += align(3 * rows_br * h_dim * 2);
        let off_q = cur;
        cur += align(rows_br * h_dim.max(sl_dim));
        let off_rsc = cur;
        cur += align(rows_br * 4);

        if self.scratch_cap < cur || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, cur.max(4096))?);
            self.scratch_cap = cur.max(4096);
            self.cached_branch_fp = None;
        }
        let svmm = self.scratch_vmm.as_ref().unwrap();
        let s_base = svmm.as_ptr() as *mut u8;
        let out_base = self.out_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let w_void = weights[0];
        let w_u8 = w_void as *const u8;
        let stream = self.backend.compute_stream();

        let need_branches = self.cached_branch_fp != Some(input_fp);
        if need_branches {
            let branch_len = st * (sl_tok + 1);
            let slices = {
                let _lock = self.token_mix.lock_save();
                let _active = self.token_mix.enter_active();
                self.token_mix.host_slices(0, 0, 3 * branch_len * 2)?
            };
            let [slice] = slices.as_slice() else {
                bail!("expected one USO token mixer block")
            };
            let mix = bytemuck::cast_slice::<u8, bf16>(slice.as_slice());
            // `[high (layer -2), mid (layer -11), low (layer -20)]` (`nodes_model_patch.py:144-171`)
            let eval_token_mix_silu_bf16 = |feat: &[f32], index: usize| -> Vec<bf16> {
                let (embed_w, embed_b) =
                    mix[index * branch_len..(index + 1) * branch_len].split_at(st * sl_tok);
                let mut out = vec![bf16::ZERO; b_img * st * sl_dim];
                for bi in 0..b_img {
                    let img_s = &feat[bi * sl_tok * sl_dim..(bi + 1) * sl_tok * sl_dim];
                    for k in 0..st {
                        let w_row = &embed_w[k * sl_tok..(k + 1) * sl_tok];
                        let bk = embed_b[k].to_f32();
                        let dst_row = &mut out[(bi * st + k) * sl_dim..(bi * st + k + 1) * sl_dim];
                        for d in 0..sl_dim {
                            let mut acc = bk;
                            for t in 0..sl_tok {
                                let x_bf = bf16::from_f32(img_s[t * sl_dim + d]).to_f32();
                                let w_bf = w_row[t].to_f32();
                                acc += x_bf * w_bf;
                            }
                            let a_bf = bf16::from_f32(acc).to_f32();
                            let silu = a_bf / (1.0 + (-a_bf).exp());
                            dst_row[d] = bf16::from_f32(silu);
                        }
                    }
                }
                out
            };

            let high_mix = eval_token_mix_silu_bf16(&uso_layers_low_mid_high[2], 0);
            let mid_mix = eval_token_mix_silu_bf16(&uso_layers_low_mid_high[1], 1);
            let low_mix = eval_token_mix_silu_bf16(&uso_layers_low_mid_high[0], 2);

            unsafe {
                let lscratch = LinearScratch {
                    q_act_i8: s_base.add(off_q) as *mut i8,
                    row_scales: s_base.add(off_rsc) as *mut f32,
                    c_i32: std::ptr::null_mut(),
                    act_buf: std::ptr::null_mut(),
                };
                let branches = [
                    (&high_mix, &self.high),
                    (&mid_mix, &self.mid),
                    (&low_mix, &self.low),
                ];
                for (bi_br, (mix_bf, br)) in branches.iter().enumerate() {
                    svmm.copy_from_host_async(off_mix, bytemuck::cast_slice(mix_bf), stream)?;
                    dk_layernorm_adaln_bf16(
                        s_base.add(off_mix) as *const c_void,
                        w_u8.add(br.ln_w_off) as *const c_void,
                        w_u8.add(br.ln_b_off) as *const c_void,
                        std::ptr::null(),
                        0,
                        0,
                        std::ptr::null(),
                        0,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        s_base.add(off_ln) as *mut c_void,
                        b_img as i32,
                        st as i32,
                        sl_dim as i32,
                        VISION_LN_EPS,
                        stream,
                    );
                    let dst_br =
                        s_base.add(off_br_proj + bi_br * rows_br * h_dim * 2) as *mut c_void;
                    exec_linear(
                        &self.backend,
                        &br.proj,
                        w_void,
                        s_base.add(off_ln) as *const c_void,
                        rows_br,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        dst_br,
                        &lscratch,
                    )?;
                }
            }
            self.cached_branch_fp = Some(input_fp);
        }

        unsafe {
            // Pack `[B_lanes, 192, 3072]` = `[high(64), mid(64), low(64)]` per lane, modulated by `lane_scales[lane]`.
            for lane in 0..b_lanes {
                let src_bi = lane % b_img;
                let sc = lane_scales.get(lane).copied().unwrap_or(1.0);
                let lane_dst = out_base.add(lane * tot_tok * h_dim * 2);
                if sc.abs() < 1e-12 {
                    dinkster_hal::memset_async(
                        lane_dst as *mut c_void,
                        0,
                        tot_tok * h_dim * 2,
                        stream,
                    )?;
                } else {
                    for bi_br in 0..3 {
                        let dst_seg = lane_dst.add(bi_br * st * h_dim * 2) as *mut c_void;
                        let src_seg = s_base
                            .add(off_br_proj + (bi_br * rows_br + src_bi * st) * h_dim * 2)
                            as *const c_void;
                        dinkster_hal::d2d_copy_async(dst_seg, src_seg, st * h_dim * 2, stream)?;
                    }
                    if (sc - 1.0).abs() > 1e-7 {
                        dk_scale_bf16(
                            lane_dst as *mut c_void,
                            sc,
                            (tot_tok * h_dim) as i64,
                            stream,
                        );
                    }
                }
            }
        }
        self.cached_lane_scales.clear();
        self.cached_lane_scales.extend_from_slice(lane_scales);
        Ok((self.out_vmm.as_ref().unwrap().as_ptr(), b_lanes, tot_tok))
    }

    pub fn download_last_projected_f32(&mut self, b_lanes: usize) -> Result<Vec<f32>> {
        let Some(ref ov) = self.out_vmm else {
            bail!("UsoStyleProjector has no projected output");
        };
        let elems = b_lanes * 3 * self.style_tokens * self.hidden_size;
        let need = (elems * 4).max(4096);
        if self.scratch_cap < need || self.scratch_vmm.is_none() {
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, need)?);
            self.scratch_cap = need;
        }
        self.cached_branch_fp = None;
        let sv = self.scratch_vmm.as_ref().unwrap();
        unsafe {
            dk_cast_bf16_to_f32(
                ov.as_ptr(),
                sv.as_ptr() as *mut f32,
                elems as i64,
                self.backend.compute_stream(),
            );
        }
        sv.download_vec::<f32>(0, elems)
    }
}

// ============================================================================
// 3. `IpAdapterEngine` (`ImageProjModel`, `PerceiverResampler` Plus, & `MLPProjModel` Full)
// ============================================================================

#[derive(Clone)]
struct PerceiverLayerSpec {
    norm1_w_off: usize,
    norm1_b_off: usize,
    norm2_w_off: usize,
    norm2_b_off: usize,
    to_q: LinearSpec,
    to_kv: LinearSpec,
    to_out: LinearSpec,
    ff_ln_w_off: usize,
    ff_ln_b_off: usize,
    ff_1: LinearSpec,
    ff_2: LinearSpec,
}

#[derive(Clone)]
enum IpProjKind {
    /// Standard `IP-Adapter` (`image_proj.proj` `[N_tok * D_cross, D_clip]` + `image_proj.norm` `LayerNorm(D_cross)`).
    Standard {
        proj: LinearSpec,
        norm_w_off: usize,
        norm_b_off: usize,
        num_tokens: usize,
    },
    /// `IP-Adapter-Full` (`MLPProjModel`: `proj.0 -> GELU -> proj.2 -> proj.3 LayerNorm`).
    FullMlp {
        proj_0: LinearSpec,
        proj_2: LinearSpec,
        norm_w_off: usize,
        norm_b_off: usize,
    },
    /// `IP-Adapter-Plus` (`Resampler`: `latents [1, N_q, D_res]`, `proj_in`, `4` `PerceiverAttention + FF` layers, `proj_out`, `norm_out`).
    Resampler {
        latents_bf16_off: usize,
        num_queries: usize,
        resampler_dim: usize,
        heads: usize,
        head_dim: usize,
        proj_in: LinearSpec,
        layers: Vec<PerceiverLayerSpec>,
        proj_out: LinearSpec,
        norm_out_w_off: usize,
        norm_out_b_off: usize,
    },
}

#[derive(Clone)]
struct IpKvLayerSpec {
    ip_odd_key: usize, // `1, 3, 5, ..., 31` (or `1..139` on SDXL)
    inner_dim: usize,
    to_k_ip: LinearSpec,
    to_v_ip: LinearSpec,
}

pub struct IpAdapterEngine {
    backend: Arc<CudaBackend>,
    weights: BlockStreamer,

    is_plus: bool,
    is_sdxl: bool,
    clip_in_dim: usize,
    output_cross_dim: usize,
    proj: IpProjKind,
    kv_layers: Vec<IpKvLayerSpec>,

    /// Map from `ConvUNetEngine` `ctx_kv_slot` -> `(kv_layer_idx, k_byte_off_in_kv_bank, v_byte_off_in_kv_bank)`
    slot_to_kv: HashMap<usize, (usize, usize, usize)>,
    kv_bank_vmm: Option<VmmAllocation>,
    kv_bank_cap: usize,
    bank_b_lanes: usize,
    bank_s_ip: usize,

    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    strength: f32,
    schedule_table: *const ControlScheduleDeviceTable,
    single_lane_is_uncond: bool,
}

unsafe impl Send for IpAdapterEngine {}

impl IpAdapterEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open IP-Adapter checkpoint {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        if !st.contains("ip_adapter.1.to_k_ip.weight") {
            bail!(
                "Checkpoint {} is not an IP-Adapter archive (missing ip_adapter.1.to_k_ip.weight)",
                st.path().display()
            );
        }
        let output_cross_dim = st.meta("ip_adapter.1.to_k_ip.weight")?.shape[1];
        let mut cap = crate::stem_capacity(st, "", &["image_proj.", "ip_adapter."])?;
        if st.contains("image_proj.latents") {
            cap += st
                .bf16_byte_len("image_proj.latents")?
                .next_multiple_of(256);
        }
        let (mut specs, weights) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "ip_adapter.weights",
            &[cap],
            0,
            move |st, _, writer| Self::pack(st, writer, output_cross_dim),
        )?;
        let (proj, clip_in_dim, kv_layers) =
            specs.pop().context("missing IP-Adapter projections")?;
        Ok(Self {
            backend: Arc::clone(backend),
            weights,
            is_plus: !matches!(proj, IpProjKind::Standard { .. }),
            is_sdxl: output_cross_dim == 2048,
            clip_in_dim,
            output_cross_dim,
            proj,
            kv_layers,
            slot_to_kv: HashMap::new(),
            kv_bank_vmm: None,
            kv_bank_cap: 0,
            bank_b_lanes: 0,
            bank_s_ip: 0,
            scratch_vmm: None,
            scratch_cap: 0,
            strength: 1.0,
            schedule_table: std::ptr::null(),
            single_lane_is_uncond: false,
        })
    }

    fn pack(
        st: &SafetensorsFile,
        b: &mut impl BlobSink,
        output_cross_dim: usize,
    ) -> Result<(IpProjKind, usize, Vec<IpKvLayerSpec>)> {
        let (proj, clip_in_dim) = if st.contains("image_proj.latents") {
            let lat_shape = &st.meta("image_proj.latents")?.shape;
            let num_queries = lat_shape[1];
            let resampler_dim = lat_shape[2];
            let latents_bf16_off = pack_bf16_vec(st, "image_proj.latents", b)?;
            let proj_in = pack_linear(st, "image_proj.proj_in", DType::BF16, None, b)?;
            let clip_in_dim = proj_in.in_features;
            let proj_out = pack_linear(st, "image_proj.proj_out", DType::BF16, None, b)?;
            let norm_out_w_off = pack_bf16_vec(st, "image_proj.norm_out.weight", b)?;
            let norm_out_b_off = pack_bf16_vec(st, "image_proj.norm_out.bias", b)?;

            let mut depth = 0usize;
            while st.contains(&format!("image_proj.layers.{depth}.0.to_q.weight")) {
                depth += 1;
            }
            let head_dim = 64usize;
            let inner_q = st.meta("image_proj.layers.0.0.to_q.weight")?.shape[0];
            let heads = inner_q / head_dim;
            let mut layers = Vec::with_capacity(depth);
            for li in 0..depth {
                let p0 = format!("image_proj.layers.{li}.0");
                let p1 = format!("image_proj.layers.{li}.1");
                let norm1_w_off = pack_bf16_vec(st, &format!("{p0}.norm1.weight"), b)?;
                let norm1_b_off = pack_bf16_vec(st, &format!("{p0}.norm1.bias"), b)?;
                let norm2_w_off = pack_bf16_vec(st, &format!("{p0}.norm2.weight"), b)?;
                let norm2_b_off = pack_bf16_vec(st, &format!("{p0}.norm2.bias"), b)?;
                let to_q = pack_linear(st, &format!("{p0}.to_q"), DType::BF16, None, b)?;
                let to_kv = pack_linear(st, &format!("{p0}.to_kv"), DType::BF16, None, b)?;
                let to_out = pack_linear(st, &format!("{p0}.to_out"), DType::BF16, None, b)?;
                let ff_ln_w_off = pack_bf16_vec(st, &format!("{p1}.0.weight"), b)?;
                let ff_ln_b_off = pack_bf16_vec(st, &format!("{p1}.0.bias"), b)?;
                let ff_1 = pack_linear(st, &format!("{p1}.1"), DType::BF16, None, b)?;
                let ff_2 = pack_linear(st, &format!("{p1}.3"), DType::BF16, None, b)?;
                layers.push(PerceiverLayerSpec {
                    norm1_w_off,
                    norm1_b_off,
                    norm2_w_off,
                    norm2_b_off,
                    to_q,
                    to_kv,
                    to_out,
                    ff_ln_w_off,
                    ff_ln_b_off,
                    ff_1,
                    ff_2,
                });
            }
            (
                IpProjKind::Resampler {
                    latents_bf16_off,
                    num_queries,
                    resampler_dim,
                    heads,
                    head_dim,
                    proj_in,
                    layers,
                    proj_out,
                    norm_out_w_off,
                    norm_out_b_off,
                },
                clip_in_dim,
            )
        } else if st.contains("image_proj.proj.3.weight") {
            let proj_0 = pack_linear(st, "image_proj.proj.0", DType::BF16, None, b)?;
            let clip_in_dim = proj_0.in_features;
            let proj_2 = pack_linear(st, "image_proj.proj.2", DType::BF16, None, b)?;
            let norm_w_off = pack_bf16_vec(st, "image_proj.proj.3.weight", b)?;
            let norm_b_off = pack_bf16_vec(st, "image_proj.proj.3.bias", b)?;
            (
                IpProjKind::FullMlp {
                    proj_0,
                    proj_2,
                    norm_w_off,
                    norm_b_off,
                },
                clip_in_dim,
            )
        } else {
            let proj = pack_linear(st, "image_proj.proj", DType::BF16, None, b)?;
            let clip_in_dim = proj.in_features;
            let num_tokens = proj.out_features / output_cross_dim;
            let norm_w_off = pack_bf16_vec(st, "image_proj.norm.weight", b)?;
            let norm_b_off = pack_bf16_vec(st, "image_proj.norm.bias", b)?;
            (
                IpProjKind::Standard {
                    proj,
                    norm_w_off,
                    norm_b_off,
                    num_tokens,
                },
                clip_in_dim,
            )
        };

        let mut odd_keys: Vec<usize> = st
            .tensor_names()
            .filter_map(|k| {
                let rest = k.strip_prefix("ip_adapter.")?;
                let num_s = rest.strip_suffix(".to_k_ip.weight")?;
                num_s.parse::<usize>().ok()
            })
            .collect();
        odd_keys.sort_unstable();
        odd_keys.dedup();
        if odd_keys.is_empty() {
            bail!("IP-Adapter has 0 to_k_ip layers");
        }

        let mut kv_layers = Vec::with_capacity(odd_keys.len());
        for &ok in &odd_keys {
            let to_k_ip = pack_linear(
                st,
                &format!("ip_adapter.{ok}.to_k_ip"),
                DType::BF16,
                None,
                b,
            )?;
            let to_v_ip = pack_linear(
                st,
                &format!("ip_adapter.{ok}.to_v_ip"),
                DType::BF16,
                None,
                b,
            )?;
            kv_layers.push(IpKvLayerSpec {
                ip_odd_key: ok,
                inner_dim: to_k_ip.out_features,
                to_k_ip,
                to_v_ip,
            });
        }

        Ok((proj, clip_in_dim, kv_layers))
    }

    pub fn is_plus(&self) -> bool {
        self.is_plus
    }

    pub fn is_sdxl(&self) -> bool {
        self.is_sdxl
    }

    pub fn clip_in_dim(&self) -> usize {
        self.clip_in_dim
    }

    pub fn num_kv_layers(&self) -> usize {
        self.kv_layers.len()
    }

    pub fn set_strength(&mut self, strength: f32) {
        self.strength = strength;
    }

    pub unsafe fn set_schedule_table(&mut self, table: *const ControlScheduleDeviceTable) {
        self.schedule_table = table;
    }

    pub fn set_single_lane_is_uncond(&mut self, is_uncond: bool) {
        self.single_lane_is_uncond = is_uncond;
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    /// Projects `[B_all, S_in, clip_in_dim]` (`S_in = 1` for standard `image_embeds`, `S_in = 257` for `Plus`
    /// `penultimate_hidden_states`) through `image_proj_model` and precomputes `(K_ip, V_ip)` for all
    /// cross-attention layers of `unet` (`[input_blocks, output_blocks, middle_block]` Diffusers order).
    pub fn prepare_for_unet(
        &mut self,
        unet: &ConvUNetEngine,
        cond_clip_f32: &[f32],
        uncond_clip_f32: Option<&[f32]>,
        b_prompt: usize,
        s_in: usize,
        has_uncond_lane: bool,
    ) -> Result<usize> {
        if cond_clip_f32.len() != b_prompt * s_in * self.clip_in_dim {
            bail!(
                "IpAdapterEngine::prepare_for_unet: cond_clip len {} != B({b_prompt})*S({s_in})*D({})",
                cond_clip_f32.len(),
                self.clip_in_dim
            );
        }
        let b_lanes = if has_uncond_lane {
            2 * b_prompt
        } else {
            b_prompt
        };
        let mut all_in = Vec::with_capacity(b_lanes * s_in * self.clip_in_dim);
        all_in.extend_from_slice(cond_clip_f32);
        if has_uncond_lane {
            if let Some(uc) = uncond_clip_f32 {
                if uc.len() == b_prompt * s_in * self.clip_in_dim {
                    all_in.extend_from_slice(uc);
                } else if uc.len() == s_in * self.clip_in_dim {
                    for _ in 0..b_prompt {
                        all_in.extend_from_slice(uc);
                    }
                } else {
                    bail!("IpAdapterEngine: invalid uncond_clip_f32 len {}", uc.len());
                }
            } else {
                all_in.resize(b_lanes * s_in * self.clip_in_dim, 0.0);
            }
        }

        // Map `unet.transformer_block_descriptors()` in `[input_blocks, output_blocks, middle_block]` order
        // matching `IPAdapterPlus.py:434-463` (`module_key = number * 2 + 1`)
        let descs = unet.transformer_block_descriptors();
        let mut ordered_slots = Vec::with_capacity(descs.len());
        for &(slot, _, _, _, ref pfx) in &descs {
            if pfx.contains("input_blocks") {
                ordered_slots.push(slot);
            }
        }
        for &(slot, _, _, _, ref pfx) in &descs {
            if pfx.contains("output_blocks") {
                ordered_slots.push(slot);
            }
        }
        for &(slot, _, _, _, ref pfx) in &descs {
            if pfx.contains("middle_block") {
                ordered_slots.push(slot);
            }
        }

        let odd_to_idx: HashMap<usize, usize> = self
            .kv_layers
            .iter()
            .enumerate()
            .map(|(i, l)| (l.ip_odd_key, i))
            .collect();

        let s_ip = match &self.proj {
            IpProjKind::Standard { num_tokens, .. } => *num_tokens,
            IpProjKind::FullMlp { .. } => s_in,
            IpProjKind::Resampler { num_queries, .. } => *num_queries,
        };

        let align = |v: usize| (v + 255) & !255;
        let mut bank_cur = 0usize;
        self.slot_to_kv.clear();
        let mut matched = 0usize;
        for (number, &unet_slot) in ordered_slots.iter().enumerate() {
            let odd_k = number * 2 + 1;
            if let Some(&kv_idx) = odd_to_idx.get(&odd_k) {
                let inner_d = self.kv_layers[kv_idx].inner_dim;
                let bytes = align(b_lanes * s_ip * inner_d * 2);
                let k_off = bank_cur;
                bank_cur += bytes;
                let v_off = bank_cur;
                bank_cur += bytes;
                self.slot_to_kv.insert(unet_slot, (kv_idx, k_off, v_off));
                matched += 1;
            }
        }
        if matched == 0 {
            bail!("IpAdapterEngine matched 0 UNet cross-attention blocks");
        }
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        if self.kv_bank_cap < bank_cur || self.kv_bank_vmm.is_none() {
            if self.kv_bank_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.kv_bank_vmm = Some(VmmAllocation::alloc(&self.backend, bank_cur.max(4096))?);
            self.kv_bank_cap = bank_cur.max(4096);
        }

        // Project `all_in` `[b_lanes, s_in, clip_in_dim]` -> `prompt_embeds` `[b_lanes, s_ip, output_cross_dim]` BF16!
        let max_dim = self.clip_in_dim.max(self.output_cross_dim).max(4096);
        let max_s = s_in.max(s_ip) + s_ip;
        let mut cur = 0usize;
        let off_in_f32 = cur;
        cur += align(all_in.len() * 4);
        let off_in_bf16 = cur;
        cur += align(b_lanes * s_in * self.clip_in_dim * 2);
        let off_x_proj = cur;
        cur += align(b_lanes * s_in * max_dim * 2);
        let off_lat = cur;
        cur += align(b_lanes * s_ip * max_dim * 2);
        let off_cat = cur;
        cur += align(b_lanes * max_s * max_dim * 2);
        let off_norm1 = cur;
        cur += align(b_lanes * max_s * max_dim * 2);
        let off_q = cur;
        cur += align(b_lanes * s_ip * max_dim * 2);
        let off_kv = cur;
        cur += align(b_lanes * max_s * 2 * max_dim * 2);
        let off_ff = cur;
        cur += align(b_lanes * s_ip * 4 * max_dim * 2);
        let off_prompt_emb = cur;
        cur += align(b_lanes * s_ip * self.output_cross_dim * 2);
        let off_qi8 = cur;
        cur += align(b_lanes * max_s * 4 * max_dim);
        let off_rsc = cur;
        cur += align(b_lanes * max_s * 4);
        let s_base = self.ensure_scratch(cur)?;
        let stream = self.backend.compute_stream();

        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_in_f32,
            bytemuck::cast_slice(&all_in),
            stream,
        )?;

        unsafe {
            let w_void = weights[0];
            let w_u8 = w_void as *const u8;
            let lscratch = LinearScratch {
                q_act_i8: s_base.add(off_qi8) as *mut i8,
                row_scales: s_base.add(off_rsc) as *mut f32,
                c_i32: std::ptr::null_mut(),
                act_buf: std::ptr::null_mut(),
            };
            dk_cast_f32_to_bf16(
                s_base.add(off_in_f32) as *const f32,
                s_base.add(off_in_bf16) as *mut c_void,
                (b_lanes * s_in * self.clip_in_dim) as i64,
                stream,
            );
            let prompt_emb_ptr = s_base.add(off_prompt_emb) as *mut c_void;

            match &self.proj {
                IpProjKind::Standard {
                    proj,
                    norm_w_off,
                    norm_b_off,
                    num_tokens,
                } => {
                    exec_linear(
                        &self.backend,
                        proj,
                        w_void,
                        s_base.add(off_in_bf16) as *const c_void,
                        b_lanes,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        prompt_emb_ptr,
                        &lscratch,
                    )?;
                    dk_layernorm_adaln_bf16(
                        prompt_emb_ptr,
                        w_u8.add(*norm_w_off) as *const c_void,
                        w_u8.add(*norm_b_off) as *const c_void,
                        std::ptr::null(),
                        0,
                        0,
                        std::ptr::null(),
                        0,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        prompt_emb_ptr,
                        b_lanes as i32,
                        *num_tokens as i32,
                        self.output_cross_dim as i32,
                        VISION_LN_EPS,
                        stream,
                    );
                }
                IpProjKind::FullMlp {
                    proj_0,
                    proj_2,
                    norm_w_off,
                    norm_b_off,
                } => {
                    let rows = b_lanes * s_in;
                    exec_linear(
                        &self.backend,
                        proj_0,
                        w_void,
                        s_base.add(off_in_bf16) as *const c_void,
                        rows,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        s_base.add(off_x_proj) as *mut c_void,
                        &lscratch,
                    )?;
                    dk_gelu_exact_bf16(
                        s_base.add(off_x_proj) as *const c_void,
                        s_base.add(off_x_proj) as *mut c_void,
                        (rows * proj_0.out_features) as i64,
                        stream,
                    );
                    exec_linear(
                        &self.backend,
                        proj_2,
                        w_void,
                        s_base.add(off_x_proj) as *const c_void,
                        rows,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        prompt_emb_ptr,
                        &lscratch,
                    )?;
                    dk_layernorm_adaln_bf16(
                        prompt_emb_ptr,
                        w_u8.add(*norm_w_off) as *const c_void,
                        w_u8.add(*norm_b_off) as *const c_void,
                        std::ptr::null(),
                        0,
                        0,
                        std::ptr::null(),
                        0,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        prompt_emb_ptr,
                        b_lanes as i32,
                        s_in as i32,
                        self.output_cross_dim as i32,
                        VISION_LN_EPS,
                        stream,
                    );
                }
                IpProjKind::Resampler {
                    latents_bf16_off,
                    num_queries,
                    resampler_dim,
                    heads,
                    head_dim,
                    proj_in,
                    layers,
                    proj_out,
                    norm_out_w_off,
                    norm_out_b_off,
                } => {
                    let rd = *resampler_dim;
                    let nq = *num_queries;
                    let inner_q = *heads * *head_dim;
                    let s_kv = s_in + nq;
                    // Repeat `self.latents` `[1, nq, rd]` across `b_lanes`
                    for bi in 0..b_lanes {
                        dinkster_hal::d2d_copy_async(
                            s_base.add(off_lat + bi * nq * rd * 2) as *mut c_void,
                            w_u8.add(*latents_bf16_off) as *const c_void,
                            nq * rd * 2,
                            stream,
                        )?;
                    }
                    // `x = proj_in(x)` (`[b_lanes, s_in, rd]`)
                    exec_linear(
                        &self.backend,
                        proj_in,
                        w_void,
                        s_base.add(off_in_bf16) as *const c_void,
                        b_lanes * s_in,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        s_base.add(off_x_proj) as *mut c_void,
                        &lscratch,
                    )?;

                    let lat_ptr = s_base.add(off_lat) as *mut c_void;
                    let x_proj_ptr = s_base.add(off_x_proj) as *const c_void;
                    let cat_ptr = s_base.add(off_cat);
                    let norm_lat_ptr = s_base.add(off_norm1) as *mut c_void;
                    let q_ptr = s_base.add(off_q) as *mut c_void;
                    let kv_ptr = s_base.add(off_kv);
                    let ff_ptr = s_base.add(off_ff) as *mut c_void;

                    for pl in layers {
                        // `x_norm = norm1(x)` -> copy into `cat[:, 0..s_in]`; `lat_norm = norm2(latents)` -> copy into `cat[:, s_in..s_kv]`
                        dk_layernorm_adaln_bf16(
                            x_proj_ptr,
                            w_u8.add(pl.norm1_w_off) as *const c_void,
                            w_u8.add(pl.norm1_b_off) as *const c_void,
                            std::ptr::null(),
                            0,
                            0,
                            std::ptr::null(),
                            0,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            ff_ptr, // temporary `[b_lanes, s_in, rd]`
                            b_lanes as i32,
                            s_in as i32,
                            rd as i32,
                            VISION_LN_EPS,
                            stream,
                        );
                        dk_layernorm_adaln_bf16(
                            lat_ptr,
                            w_u8.add(pl.norm2_w_off) as *const c_void,
                            w_u8.add(pl.norm2_b_off) as *const c_void,
                            std::ptr::null(),
                            0,
                            0,
                            std::ptr::null(),
                            0,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            norm_lat_ptr,
                            b_lanes as i32,
                            nq as i32,
                            rd as i32,
                            VISION_LN_EPS,
                            stream,
                        );
                        for bi in 0..b_lanes {
                            dinkster_hal::d2d_copy_async(
                                cat_ptr.add(bi * s_kv * rd * 2) as *mut c_void,
                                (ff_ptr as *const u8).add(bi * s_in * rd * 2) as *const c_void,
                                s_in * rd * 2,
                                stream,
                            )?;
                            dinkster_hal::d2d_copy_async(
                                cat_ptr.add((bi * s_kv + s_in) * rd * 2) as *mut c_void,
                                (norm_lat_ptr as *const u8).add(bi * nq * rd * 2) as *const c_void,
                                nq * rd * 2,
                                stream,
                            )?;
                        }
                        exec_linear(
                            &self.backend,
                            &pl.to_q,
                            w_void,
                            norm_lat_ptr,
                            b_lanes * nq,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            q_ptr,
                            &lscratch,
                        )?;
                        exec_linear(
                            &self.backend,
                            &pl.to_kv,
                            w_void,
                            cat_ptr as *const c_void,
                            b_lanes * s_kv,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            kv_ptr as *mut c_void,
                            &lscratch,
                        )?;
                        // `head_dim == 64` -> `flash_attn_bf16_checked` directly!
                        flash_attn_bf16_checked(
                            q_ptr,
                            nq * inner_q,
                            inner_q,
                            kv_ptr as *const c_void,
                            s_kv * 2 * inner_q,
                            2 * inner_q,
                            kv_ptr.add(inner_q * 2) as *const c_void,
                            s_kv * 2 * inner_q,
                            2 * inner_q,
                            norm_lat_ptr,
                            b_lanes,
                            nq,
                            s_kv,
                            *heads,
                            *heads,
                            *head_dim,
                            false,
                            stream,
                        )?;
                        exec_linear(
                            &self.backend,
                            &pl.to_out,
                            w_void,
                            norm_lat_ptr,
                            b_lanes * nq,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::AddResidual,
                            lat_ptr,
                            std::ptr::null(),
                            std::ptr::null(),
                            lat_ptr,
                            &lscratch,
                        )?;

                        // `FeedForward`: `LayerNorm -> ff_1 -> GELU_exact -> ff_2 + residual`
                        dk_layernorm_adaln_bf16(
                            lat_ptr,
                            w_u8.add(pl.ff_ln_w_off) as *const c_void,
                            w_u8.add(pl.ff_ln_b_off) as *const c_void,
                            std::ptr::null(),
                            0,
                            0,
                            std::ptr::null(),
                            0,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            norm_lat_ptr,
                            b_lanes as i32,
                            nq as i32,
                            rd as i32,
                            VISION_LN_EPS,
                            stream,
                        );
                        exec_linear(
                            &self.backend,
                            &pl.ff_1,
                            w_void,
                            norm_lat_ptr,
                            b_lanes * nq,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            ff_ptr,
                            &lscratch,
                        )?;
                        dk_gelu_exact_bf16(
                            ff_ptr,
                            ff_ptr,
                            (b_lanes * nq * pl.ff_1.out_features) as i64,
                            stream,
                        );
                        exec_linear(
                            &self.backend,
                            &pl.ff_2,
                            w_void,
                            ff_ptr,
                            b_lanes * nq,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::AddResidual,
                            lat_ptr,
                            std::ptr::null(),
                            std::ptr::null(),
                            lat_ptr,
                            &lscratch,
                        )?;
                    }

                    exec_linear(
                        &self.backend,
                        proj_out,
                        w_void,
                        lat_ptr,
                        b_lanes * nq,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        prompt_emb_ptr,
                        &lscratch,
                    )?;
                    dk_layernorm_adaln_bf16(
                        prompt_emb_ptr,
                        w_u8.add(*norm_out_w_off) as *const c_void,
                        w_u8.add(*norm_out_b_off) as *const c_void,
                        std::ptr::null(),
                        0,
                        0,
                        std::ptr::null(),
                        0,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        prompt_emb_ptr,
                        b_lanes as i32,
                        nq as i32,
                        self.output_cross_dim as i32,
                        VISION_LN_EPS,
                        stream,
                    );
                }
            }

            // Precompute `(K_ip, V_ip)` into `kv_bank_vmm` for every matched UNet cross-attention layer!
            let bank_base = self.kv_bank_vmm.as_ref().unwrap().as_ptr() as *mut u8;
            for &(kv_idx, k_off, v_off) in self.slot_to_kv.values() {
                let kvl = &self.kv_layers[kv_idx];
                exec_linear(
                    &self.backend,
                    &kvl.to_k_ip,
                    w_void,
                    prompt_emb_ptr,
                    b_lanes * s_ip,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    bank_base.add(k_off) as *mut c_void,
                    &lscratch,
                )?;
                exec_linear(
                    &self.backend,
                    &kvl.to_v_ip,
                    w_void,
                    prompt_emb_ptr,
                    b_lanes * s_ip,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    bank_base.add(v_off) as *mut c_void,
                    &lscratch,
                )?;
            }
        }
        self.backend.sync_compute()?;
        self.bank_b_lanes = b_lanes;
        self.bank_s_ip = s_ip;
        Ok(matched)
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes()
            + self
                .kv_bank_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }
}

impl UnetAttentionHook for IpAdapterEngine {
    unsafe fn accum_ip_adapter_attn2(
        &mut self,
        backend: &CudaBackend,
        blk_slot: usize,
        q_bf16: *const c_void,
        attn2_out_accum_bf16: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
        heads: usize,
        head_dim: usize,
        b_lanes: usize,
        video_frames: usize,
    ) -> Result<()> {
        let Some(&(kv_idx, k_off, v_off)) = self.slot_to_kv.get(&blk_slot) else {
            return Ok(());
        };
        let Some(ref bank) = self.kv_bank_vmm else {
            return Ok(());
        };
        if self.bank_b_lanes == 0 || self.bank_s_ip == 0 {
            return Ok(());
        }

        let bank_u8 = bank.as_ptr() as *const u8;
        let s_q = h * w;
        let s_ip = self.bank_s_ip;
        let dim = heads * head_dim;
        let out_bytes = (n * s_q * dim * 2 + 255) & !255;
        let s_base = self.ensure_scratch(out_bytes)?;
        let out_ip_ptr = s_base as *mut c_void;
        let uc_bank_off = if b_lanes == 1 && self.single_lane_is_uncond && self.bank_b_lanes >= 2 {
            (self.bank_b_lanes / 2) * s_ip * dim * 2
        } else {
            0
        };
        let eff_bank_lanes = if uc_bank_off > 0 {
            self.bank_b_lanes / 2
        } else {
            self.bank_b_lanes
        };
        let k_ip_base = bank_u8.add(k_off + uc_bank_off);
        let v_ip_base = bank_u8.add(v_off + uc_bank_off);
        let stream = backend.compute_stream();

        if n == eff_bank_lanes {
            flash_attn_bf16_checked(
                q_bf16,
                s_q * dim,
                dim,
                k_ip_base as *const c_void,
                s_ip * dim,
                dim,
                v_ip_base as *const c_void,
                s_ip * dim,
                dim,
                out_ip_ptr,
                n,
                s_q,
                s_ip,
                heads,
                heads,
                head_dim,
                false,
                stream,
            )?;
        } else if eff_bank_lanes == 1 {
            // Zero-copy `k_stride_b = 0` broadcast across all `n` frames/lanes!
            flash_attn_bf16_checked(
                q_bf16,
                s_q * dim,
                dim,
                k_ip_base as *const c_void,
                0,
                dim,
                v_ip_base as *const c_void,
                0,
                dim,
                out_ip_ptr,
                n,
                s_q,
                s_ip,
                heads,
                heads,
                head_dim,
                false,
                stream,
            )?;
        } else {
            // `AnimateDiff` / multi-frame per-CFG-lane broadcast (`n = b_lanes * frames_per_lane`)
            let frames_per_lane = (n / b_lanes.max(1)).max(1);
            for lane in 0..b_lanes {
                let bank_lane = lane % eff_bank_lanes.max(1);
                flash_attn_bf16_checked(
                    (q_bf16 as *const u8).add(lane * frames_per_lane * s_q * dim * 2)
                        as *const c_void,
                    s_q * dim,
                    dim,
                    k_ip_base.add(bank_lane * s_ip * dim * 2) as *const c_void,
                    0,
                    dim,
                    v_ip_base.add(bank_lane * s_ip * dim * 2) as *const c_void,
                    0,
                    dim,
                    (out_ip_ptr as *mut u8).add(lane * frames_per_lane * s_q * dim * 2)
                        as *mut c_void,
                    frames_per_lane,
                    s_q,
                    s_ip,
                    heads,
                    heads,
                    head_dim,
                    false,
                    stream,
                )?;
            }
        }

        let f_eff = video_frames.max(n / b_lanes.max(1)).max(1);
        if !self.schedule_table.is_null() {
            (&*self.schedule_table).accumulate_into_bf16(
                out_ip_ptr,
                f_eff * s_q * dim,
                attn2_out_accum_bf16,
                f_eff * s_q * dim,
                0,
                kv_idx,
                b_lanes,
                b_lanes,
                f_eff,
                h,
                w,
                dim,
                true,
            );
        } else if self.strength.abs() > 1e-12 {
            dk_scaled_add_bf16(
                attn2_out_accum_bf16,
                out_ip_ptr,
                self.strength,
                (n * s_q * dim) as i64,
                stream,
            );
        }
        Ok(())
    }
}

impl ParkableStage for IpAdapterEngine {
    fn stage_name(&self) -> &str {
        "ip_adapter"
    }
    fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let mut freed = 0usize;
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        if let Some(v) = self.kv_bank_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.kv_bank_cap = 0;
        freed += self.weights.park_to_pinned_host()?;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.weights.resume_from_pinned_host(headroom_bytes)
    }
}

// ============================================================================
// 4. `ReferenceOnlyEngine` (`reference_attn`, `reference_adain`, `reference_attn+adain`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceOnlyMode {
    Attn,
    Adain,
    AttnAndAdain,
}

impl ReferenceOnlyMode {
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.unwrap_or("attn_adain").to_ascii_lowercase().as_str() {
            "attn" | "reference_attn" => Self::Attn,
            "adain" | "reference_adain" => Self::Adain,
            _ => Self::AttnAndAdain,
        }
    }

    pub fn use_attn(self) -> bool {
        matches!(self, Self::Attn | Self::AttnAndAdain)
    }

    pub fn use_adain(self) -> bool {
        matches!(self, Self::Adain | Self::AttnAndAdain)
    }
}

struct BankedSlice {
    off: usize,
    b_ref: usize,
    s_or_hw: usize,
    c: usize,
}

pub struct ReferenceOnlyEngine {
    backend: Arc<CudaBackend>,
    pub mode: ReferenceOnlyMode,
    pub style_fidelity: f32,
    pub attn_strength: f32,
    pub adain_strength: f32,
    pub envelope: ControlSlotEnvelope,

    is_sdxl: bool,
    write_phase: bool,
    active_step: bool,
    cur_eff_strength: f32,
    single_lane_is_uncond: bool,
    last_banked_sigma_bits: Option<u32>,

    bank_vmm: Option<VmmAllocation>,
    bank_cap: usize,
    bank_cursor: usize,
    attn_bank: HashMap<usize, BankedSlice>,
    adain_bank: HashMap<usize, BankedSlice>,

    adain_table: ControlScheduleDeviceTable,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

unsafe impl Send for ReferenceOnlyEngine {}

impl ReferenceOnlyEngine {
    pub fn new(
        backend: &Arc<CudaBackend>,
        mode: ReferenceOnlyMode,
        style_fidelity: f32,
        attn_strength: f32,
        adain_strength: f32,
        envelope: ControlSlotEnvelope,
    ) -> Result<Self> {
        let adain_table = ControlScheduleDeviceTable::new(backend, 32 << 10)?;
        Ok(Self {
            backend: Arc::clone(backend),
            mode,
            style_fidelity: style_fidelity.clamp(0.0, 1.0),
            attn_strength,
            adain_strength,
            envelope,
            is_sdxl: false,
            write_phase: false,
            active_step: false,
            cur_eff_strength: 1.0,
            single_lane_is_uncond: false,
            last_banked_sigma_bits: None,
            bank_vmm: None,
            bank_cap: 0,
            bank_cursor: 0,
            attn_bank: HashMap::new(),
            adain_bank: HashMap::new(),
            adain_table,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    fn effective_style_fidelity(&self) -> f32 {
        // `control_reference.py:245-247`: SDXL cubes `style_fidelity` (`sf ** 3.0`)
        if self.is_sdxl {
            self.style_fidelity.powi(3)
        } else {
            self.style_fidelity
        }
    }

    pub fn set_single_lane_is_uncond(&mut self, is_uncond: bool) {
        self.single_lane_is_uncond = is_uncond;
    }

    pub fn banked_sigma_bits(&self) -> Option<u32> {
        self.last_banked_sigma_bits
    }

    pub fn invalidate_bank(&mut self) {
        self.last_banked_sigma_bits = None;
        self.active_step = false;
    }

    fn alloc_bank_slice(&mut self, bytes: usize) -> Result<usize> {
        let aligned = (bytes + 255) & !255;
        let end = self.bank_cursor + aligned;
        if end > self.bank_cap || self.bank_vmm.is_none() {
            let new_cap = end.next_power_of_two().max(64 << 20);
            let new_vmm = VmmAllocation::alloc(&self.backend, new_cap)?;
            if let Some(ref old) = self.bank_vmm {
                if self.bank_cursor > 0 {
                    unsafe {
                        dinkster_hal::d2d_copy_async(
                            new_vmm.as_ptr() as *mut c_void,
                            old.as_ptr(),
                            self.bank_cursor,
                            self.backend.compute_stream(),
                        )?;
                    }
                    self.backend.sync_compute()?;
                }
            }
            self.bank_vmm = Some(new_vmm);
            self.bank_cap = new_cap;
        }
        let off = self.bank_cursor;
        self.bank_cursor = end;
        Ok(off)
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    /// Runs the `Reference-Only` `Write` pass on `unet` at denoising step `(sigma, percent)` using
    /// `ref_latent_f32` (`[B_ref, 4, H_lat, W_lat]`; when `apply_sd_process_in == true`, scales by
    /// `0.18215` for SD1.5 or `0.13025` for SDXL, then noises via `c_in * (z_ref + sigma * noise)`
    /// matching `control_reference.py:282-283, 406-419`), banking all `attn1` and `adain` features
    /// and switching `self` into `Read` mode for the real denoising step!
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare_step_bank(
        &mut self,
        unet: &mut ConvUNetEngine,
        ref_latent_f32: &[f32],
        apply_sd_process_in: bool,
        explicit_noise_f32: Option<&[f32]>,
        seed: u64,
        sigma: f32,
        percent: f32,
        timesteps_ref: &[f32],
        pos_ctx_bf16_dev: *const c_void,
        b_ctx_pos: usize,
        l_ctx: usize,
        ctx_fp: u64,
        pos_y_adm_bf16_dev: *const c_void,
        b_ref: usize,
        h_lat: usize,
        w_lat: usize,
        b_lanes_read: usize,
    ) -> Result<bool> {
        self.is_sdxl = unet.is_sdxl();
        let (lane_scales, _block_weights, active) =
            self.envelope
                .evaluate_step_grid(percent, b_lanes_read.max(1), 1, &[0], 64, None);
        if !active {
            self.active_step = false;
            self.write_phase = false;
            return Ok(false);
        }

        let c_lat = unet.out_channels();
        let numel = b_ref * c_lat * h_lat * w_lat;
        if ref_latent_f32.len() != numel {
            bail!(
                "ReferenceOnlyEngine::prepare_step_bank: ref_latent len {} != B({b_ref})*C({c_lat})*H({h_lat})*W({w_lat})",
                ref_latent_f32.len()
            );
        }
        let sd_scale = if !apply_sd_process_in {
            1.0f32
        } else if self.is_sdxl {
            0.13025f32
        } else {
            0.18215f32
        };
        let c_in = 1.0f32 / (sigma * sigma + 1.0).sqrt();

        // `ref_noise_latents`: `sqrt_alpha * z_proc + sqrt_one_minus_alpha * noise == c_in * (z_proc + sigma * noise)`.
        let mut x_ref_in = vec![0.0f32; numel];
        if let Some(nz) = explicit_noise_f32 {
            if nz.len() < numel {
                bail!("ReferenceOnlyEngine explicit_noise_f32 too short");
            }
            for i in 0..numel {
                x_ref_in[i] = c_in * (ref_latent_f32[i] * sd_scale + sigma * nz[i]);
            }
        } else {
            // Deterministic SplitMix64 Box-Muller normal noise seeded by `(seed, sigma.to_bits())`
            let mut st = seed ^ ((sigma.to_bits() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut next_u64 = || -> u64 {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            };
            let mut i = 0usize;
            while i < numel {
                let u1 = (((next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0)) as f32;
                let u2 = ((next_u64() >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
                let r = (-2.0f32 * u1.ln()).sqrt();
                let th = std::f32::consts::TAU * u2;
                x_ref_in[i] = c_in * (ref_latent_f32[i] * sd_scale + sigma * (r * th.cos()));
                if i + 1 < numel {
                    x_ref_in[i + 1] =
                        c_in * (ref_latent_f32[i + 1] * sd_scale + sigma * (r * th.sin()));
                }
                i += 2;
            }
        }

        // Upload AdaIN per-lane scales (always >= 2 lanes `[cond, uncond]` so single-lane `CFGGuider` `uncond` can index lane 1):
        // Exact single-kernel identity (`control_reference.py:1175-1187`):
        // - cond lane (`lane == 0`): `eff_adain = lane_scales[0] * adain_strength`
        // - uncond lane (`lane >= 1`): `eff_adain_uc = lane_scales[lane] * adain_strength * (1.0 - sf_eff)`
        let sf_eff = self.effective_style_fidelity();
        let (ls_2, bw_2, _) =
            self.envelope
                .evaluate_step_grid(percent, b_lanes_read.max(2), 1, &[0], 64, None);
        let mut adain_lane_scales = Vec::with_capacity(ls_2.len());
        for (lane, &ls) in ls_2.iter().enumerate() {
            let mut v = ls * self.adain_strength;
            if lane >= 1 {
                v *= 1.0 - sf_eff;
            }
            adain_lane_scales.push(v);
        }
        self.adain_table.set_host_b_lanes(ls_2.len());
        self.adain_table.upload(
            &adain_lane_scales,
            &bw_2,
            self.envelope.weight_mask.as_ref(),
        )?;

        self.cur_eff_strength = lane_scales.first().copied().unwrap_or(1.0);
        self.bank_cursor = 0;
        self.attn_bank.clear();
        self.adain_bank.clear();
        self.write_phase = true;
        self.active_step = true;

        // Allocate temporary input/output on `scratch_vmm` and run 1 `Write` forward pass on `unet`.
        let align = |v: usize| (v + 255) & !255;
        let io_bytes = align(numel * 4);
        let s_base = self.ensure_scratch(2 * io_bytes)?;
        let x_dev = s_base as *mut c_void;
        let out_dev = s_base.add(io_bytes) as *mut c_void;
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            0,
            bytemuck::cast_slice(&x_ref_in),
            self.backend.compute_stream(),
        )?;

        let self_ptr: *mut dyn UnetAttentionHook = self;
        unet.set_unet_attention_hooks(vec![self_ptr]);
        let write_res = unet.forward_device(
            x_dev,
            DType::F32,
            timesteps_ref,
            pos_ctx_bf16_dev,
            b_ctx_pos,
            l_ctx,
            ctx_fp,
            pos_y_adm_bf16_dev,
            out_dev,
            DType::F32,
            b_ref,
            h_lat,
            w_lat,
        );
        self.write_phase = false;
        if let Err(e) = write_res {
            unet.clear_unet_attention_hooks();
            self.active_step = false;
            self.last_banked_sigma_bits = None;
            return Err(e);
        }
        self.last_banked_sigma_bits = Some(sigma.to_bits());
        Ok(true)
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.bank_vmm
            .as_ref()
            .map(|v| v.mapped_bytes())
            .unwrap_or(0)
            + self.adain_table.mapped_vmm_bytes()
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }
}

impl UnetAttentionHook for ReferenceOnlyEngine {
    unsafe fn run_custom_self_attn(
        &mut self,
        backend: &CudaBackend,
        blk_slot: usize,
        attn1_qkv_w_ptr: *const c_void,
        attn1_qkv_b_f32: *const f32,
        norm1_out_bf16: *const c_void,
        qkv_interleaved_bf16: *const c_void,
        attn_out_dst_bf16: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
        heads: usize,
        head_dim: usize,
        b_lanes: usize,
        _video_frames: usize,
    ) -> Result<bool> {
        if !self.active_step || !self.mode.use_attn() {
            return Ok(false);
        }
        let s = h * w;
        let dim = heads * head_dim;
        let stream = backend.compute_stream();

        if self.write_phase {
            let bytes = n * s * dim * 2;
            let off = self.alloc_bank_slice(bytes)?;
            let dst = (self.bank_vmm.as_ref().unwrap().as_ptr() as *mut u8).add(off) as *mut c_void;
            dinkster_hal::d2d_copy_async(dst, norm1_out_bf16, bytes, stream)?;
            self.attn_bank.insert(
                blk_slot,
                BankedSlice {
                    off,
                    b_ref: n,
                    s_or_hw: s,
                    c: dim,
                },
            );
            return Ok(false);
        }

        let Some(banked) = self.attn_bank.get(&blk_slot) else {
            return Ok(false);
        };
        if banked.s_or_hw != s || banked.c != dim {
            return Ok(false);
        }
        let b_ref = banked.b_ref;
        let bank_off = banked.off;
        let eff_attn = (self.cur_eff_strength * self.attn_strength).clamp(0.0, 10.0);
        if eff_attn.abs() < 1e-8 {
            return Ok(false);
        }

        let align = |v: usize| (v + 255) & !255;
        let rows_self = n * s;
        let mut cur = 0usize;
        let off_ref_in = cur;
        cur += align(rows_self * dim * 2);
        let off_ref_qkv = cur;
        cur += align(rows_self * 3 * dim * 2);
        let off_k_cat = cur; // `[n, 2 * s, dim]`
        cur += align(n * 2 * s * dim * 2);
        let off_v_cat = cur; // `[n, 2 * s, dim]`
        cur += align(n * 2 * s * dim * 2);
        let off_uc_self = cur;
        cur += align(rows_self * dim * 2);
        let s_base = self.ensure_scratch(cur)?;

        let bank_ptr = (self.bank_vmm.as_ref().unwrap().as_ptr() as *const u8).add(bank_off);
        let ref_in_ptr = s_base.add(off_ref_in);

        // 1. Broadcast `bank_norm1` (`[b_ref, s, dim]`) across `n` lanes, and when `eff_attn != 1.0`
        //    blend `ref_in = eff_attn * bank_norm1 + (1.0 - eff_attn) * norm1_cur` (`control_reference.py:1028`)
        let frames_per_lane = (n / b_lanes.max(1)).max(1);
        for ni in 0..n {
            let ri = (ni % frames_per_lane).min(b_ref - 1);
            let dst_ni = ref_in_ptr.add(ni * s * dim * 2) as *mut c_void;
            let src_ri = bank_ptr.add(ri * s * dim * 2) as *const c_void;
            dinkster_hal::d2d_copy_async(dst_ni, src_ri, s * dim * 2, stream)?;
        }
        if (eff_attn - 1.0).abs() > 1e-6 {
            dk_scale_bf16(
                ref_in_ptr as *mut c_void,
                eff_attn,
                (rows_self * dim) as i64,
                stream,
            );
            dk_scaled_add_bf16(
                ref_in_ptr as *mut c_void,
                norm1_out_bf16,
                1.0 - eff_attn,
                (rows_self * dim) as i64,
                stream,
            );
        }

        // 2. Project `ref_in` through `attn1_qkv` (`[3 * dim, dim]`) to obtain `K_ref` and `V_ref`.
        let ref_qkv_ptr = s_base.add(off_ref_qkv);
        backend.gemm_float_raw(
            ref_in_ptr as *const c_void,
            attn1_qkv_w_ptr,
            attn1_qkv_b_f32 as *const c_void,
            ref_qkv_ptr as *mut c_void,
            rows_self,
            3 * dim,
            dim,
            DType::BF16,
            1.0,
            0.0,
        )?;

        // 3. Pack `K_cat = [K_self; K_ref]` and `V_cat = [V_self; V_ref]` (`[n, 2 * s, dim]`)
        let qkv_u8 = qkv_interleaved_bf16 as *const u8;
        let k_cat_ptr = s_base.add(off_k_cat);
        let v_cat_ptr = s_base.add(off_v_cat);
        let s3d = (s * 3 * dim) as i64;
        let s2d = (2 * s * dim) as i64;

        dk_copy_2d_strided_bf16(
            qkv_u8.add(dim * 2) as *const c_void,
            s3d,
            (3 * dim) as i64,
            k_cat_ptr as *mut c_void,
            s2d,
            dim as i64,
            n as i32,
            s as i32,
            dim as i32,
            stream,
        );
        dk_copy_2d_strided_bf16(
            ref_qkv_ptr.add(dim * 2) as *const c_void,
            s3d,
            (3 * dim) as i64,
            k_cat_ptr.add(s * dim * 2) as *mut c_void,
            s2d,
            dim as i64,
            n as i32,
            s as i32,
            dim as i32,
            stream,
        );
        dk_copy_2d_strided_bf16(
            qkv_u8.add(2 * dim * 2) as *const c_void,
            s3d,
            (3 * dim) as i64,
            v_cat_ptr as *mut c_void,
            s2d,
            dim as i64,
            n as i32,
            s as i32,
            dim as i32,
            stream,
        );
        dk_copy_2d_strided_bf16(
            ref_qkv_ptr.add(2 * dim * 2) as *const c_void,
            s3d,
            (3 * dim) as i64,
            v_cat_ptr.add(s * dim * 2) as *mut c_void,
            s2d,
            dim as i64,
            n as i32,
            s as i32,
            dim as i32,
            stream,
        );

        // 4. `n_uc = FA2(Q_self, K_cat, V_cat)` -> `attn_out_dst_bf16`.
        flash_attn_bf16_checked(
            qkv_u8 as *const c_void,
            s * 3 * dim,
            3 * dim,
            k_cat_ptr as *const c_void,
            2 * s * dim,
            dim,
            v_cat_ptr as *const c_void,
            2 * s * dim,
            dim,
            attn_out_dst_bf16,
            n,
            s,
            2 * s,
            heads,
            heads,
            head_dim,
            false,
            stream,
        )?;

        // 5. On `uncond` lanes (`b_lanes >= 2` or single-lane `self.single_lane_is_uncond`), blend `style_fidelity * FA2(Q_uc, K_self_uc, V_self_uc) + (1 - style_fidelity) * n_uc`.
        let sf = self.effective_style_fidelity();
        let is_uc_single = b_lanes == 1 && self.single_lane_is_uncond;
        if (b_lanes >= 2 || is_uc_single) && sf > 1e-6 {
            let uc_start = if is_uc_single { 0 } else { frames_per_lane };
            let uc_n = n - uc_start;
            if uc_n > 0 {
                let uc_qkv = qkv_u8.add(uc_start * s * 3 * dim * 2);
                let uc_self_out = s_base.add(off_uc_self) as *mut c_void;
                flash_attn_bf16_checked(
                    uc_qkv as *const c_void,
                    s * 3 * dim,
                    3 * dim,
                    uc_qkv.add(dim * 2) as *const c_void,
                    s * 3 * dim,
                    3 * dim,
                    uc_qkv.add(2 * dim * 2) as *const c_void,
                    s * 3 * dim,
                    3 * dim,
                    uc_self_out,
                    uc_n,
                    s,
                    s,
                    heads,
                    heads,
                    head_dim,
                    false,
                    stream,
                )?;
                let dst_uc =
                    (attn_out_dst_bf16 as *mut u8).add(uc_start * s * dim * 2) as *mut c_void;
                dk_scale_bf16(dst_uc, 1.0 - sf, (uc_n * s * dim) as i64, stream);
                dk_scaled_add_bf16(dst_uc, uc_self_out, sf, (uc_n * s * dim) as i64, stream);
            }
        }
        Ok(true)
    }

    unsafe fn on_stage_adain(
        &mut self,
        backend: &CudaBackend,
        stage_slot: usize,
        feat_nhwc_bf16: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
        c: usize,
        b_lanes: usize,
        _video_frames: usize,
    ) -> Result<()> {
        if !self.active_step || !self.mode.use_adain() {
            return Ok(());
        }
        let hw = h * w;
        let stream = backend.compute_stream();

        if self.write_phase {
            let bytes = n * hw * c * 2;
            let off = self.alloc_bank_slice(bytes)?;
            let dst = (self.bank_vmm.as_ref().unwrap().as_ptr() as *mut u8).add(off) as *mut c_void;
            dinkster_hal::d2d_copy_async(dst, feat_nhwc_bf16, bytes, stream)?;
            self.adain_bank.insert(
                stage_slot,
                BankedSlice {
                    off,
                    b_ref: n,
                    s_or_hw: hw,
                    c,
                },
            );
            return Ok(());
        }

        let Some(banked) = self.adain_bank.get(&stage_slot) else {
            return Ok(());
        };
        if banked.c != c {
            return Ok(());
        }
        let ref_ptr = (self.bank_vmm.as_ref().unwrap().as_ptr() as *const u8).add(banked.off)
            as *const c_void;
        let (mask_ptr, _mf, mh, mw) = self.adain_table.d_mask_f32();

        // Single-kernel spatial AdaIN + `style_fidelity` cond/uncond blend!
        let frames_per_lane = (n / b_lanes.max(1)).max(1);
        let lane_ptr_base = if b_lanes == 1 && self.single_lane_is_uncond {
            self.adain_table.d_lane_frame_scales().add(1)
        } else {
            self.adain_table.d_lane_frame_scales()
        };
        for f_i in 0..frames_per_lane {
            if frames_per_lane == 1 {
                dk_adain_spatial_blend_bf16(
                    feat_nhwc_bf16,
                    (hw * c) as i64,
                    ref_ptr,
                    (banked.s_or_hw * c) as i64,
                    lane_ptr_base,
                    self.adain_table.d_block_weights(),
                    (stage_slot % 64) as i32,
                    1.0,
                    mask_ptr,
                    b_lanes as i32,
                    banked.b_ref as i32,
                    h as i32,
                    w as i32,
                    banked.s_or_hw as i32,
                    c as i32,
                    mh as i32,
                    mw as i32,
                    1e-6,
                    stream,
                );
            } else {
                // Multi-frame `AnimateDiff`: run per-lane at frame `f_i`
                for lane in 0..b_lanes {
                    let ni = lane * frames_per_lane + f_i;
                    let ri = f_i.min(banked.b_ref - 1);
                    dk_adain_spatial_blend_bf16(
                        (feat_nhwc_bf16 as *mut u8).add(ni * hw * c * 2) as *mut c_void,
                        (hw * c) as i64,
                        (ref_ptr as *const u8).add(ri * banked.s_or_hw * c * 2) as *const c_void,
                        (banked.s_or_hw * c) as i64,
                        lane_ptr_base.add(lane),
                        self.adain_table.d_block_weights(),
                        (stage_slot % 64) as i32,
                        1.0,
                        mask_ptr,
                        1,
                        1,
                        h as i32,
                        w as i32,
                        banked.s_or_hw as i32,
                        c as i32,
                        mh as i32,
                        mw as i32,
                        1e-6,
                        stream,
                    );
                }
            }
        }
        Ok(())
    }
}

impl ParkableStage for ReferenceOnlyEngine {
    fn stage_name(&self) -> &str {
        "reference_only"
    }
    fn is_parked(&self) -> bool {
        false
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let mut freed = 0usize;
        if let Some(v) = self.bank_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.bank_cap = 0;
        self.bank_cursor = 0;
        self.attn_bank.clear();
        self.adain_bank.clear();
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        Ok(self.mapped_vmm_bytes())
    }
}

/// Convenience helper returning `ControlMaskVolume` from optional `(shape, data)`.
pub fn mask_volume_from_opt(
    opt: &Option<(Vec<usize>, Vec<f32>)>,
) -> Result<Option<ControlMaskVolume>> {
    let Some((ref dims, ref data)) = opt else {
        return Ok(None);
    };
    let (f, h, w) = match dims.as_slice() {
        &[h, w] => (1, h, w),
        &[f, h, w] => (f, h, w),
        &[b, f, h, w] if b == 1 => (f, h, w),
        &[b, c, f, h, w] if b == 1 && c == 1 => (f, h, w),
        other => bail!("Unsupported ControlMaskVolume shape {:?}", other),
    };
    Ok(Some(ControlMaskVolume::new(data.clone(), f, h, w)?))
}
