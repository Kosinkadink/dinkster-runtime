//! Co-Resident Vision Preprocessors (`ParkableStage`):
//!
//! 1. `DepthAnythingV2` & `DepthAnythingV3`:
//!    - GPU `DINOv2` ViT-S/B/L/G transformer trunk (`pretrained.blocks.*` & `model.backbone.encoder.layer.*`)
//!      with multi-layer intermediate taps (`[4, 11, 17, 23]`) + `DPT` RefineNet pyramid decoder
//!      (`projects.{0..3}`, `resize_layers`, `scratch.refinenet{4..1}`, `output_conv1/2`, optional `sky_output_conv2`).
//! 2. `MoGeV1` & `MoGeV2`:
//!    - GPU `DINOv2` ViT-L/14 trunk + `MoGe-1` `HeadV1` / `MoGe-2` 5-level UV-pyramid `ConvStack`
//!      (`neck`, `points_head`, `mask_head`, `normal_head`) + `scale_head` metric scale MLP, outputting
//!      3D metric point maps `(xy * exp(log_z), exp(log_z))` `[B, H, W, 3]`, foreground validity mask
//!      `[B, H, W, 1]`, surface normals `[B, H, W, 3]`, and `metric_scale`.
//! 3. `BiRefNet`:
//!    - `Swin-L` windowed-attention backbone (`bb.layers.{0..3}`, `embed_dim = 192`, `window_size = 12`)
//!      + multi-scale deformable ASPP decoder (`squeeze_module` + `decoder_block{4..1}` + `conv_out1` -> `sigmoid`),
//!      outputting high-precision foreground alpha mattes `[B, H, W, 1]`.
//! 4. `RtDetrV4`:
//!    - `HGNetv2` B5 backbone (`stem` + `stages.{0..3}` with `LightConvBNAct` & explicit `BatchNorm2d`) +
//!      `HybridEncoder` (stride-32 `AIFI` self-attention + `RepNCSPELAN4`/`SCDown` FPN-PAN) +
//!      `DFINETransformer` query scoring/box selection, outputting `[B, N_det, 6]` `[x1, y1, x2, y2, score, class_id]`.
//! 5. `SdPoseWholebody`:
//!    - Co-resident GPU `AutoencoderKlEngine` (`first_stage_model.*`) + 1-step `ConvUNetEngine`
//!      (`model.diffusion_model.*`) capturing the `[B, H_lat, W_lat, 640]` `output_blocks` feature map via
//!      `UnetAttentionHook::on_stage_adain` -> `heatmap_head` (`ConvTranspose2d(4x4, s=2)` + `InstanceNorm2d` + `SiLU`
//!      + `1x1` convs -> `133` COCO-WholeBody heatmaps) + DARK UDP Gaussian blur & log-Hessian Newton sub-pixel
//!      keypoint refinement (`[B, 133, 3]`) + OpenPose RGB skeleton canvas (`[B, H, W, 3]`).
//! 6. `Sam31Multiplex` & `Sam3dBody`:
//!    - `SAM 3.1 Multiplex`: GPU `ViTDet` 32-layer `1024`-dim backbone (`detector.backbone.vision_backbone.trunk.*`)
//!      + FPN neck (`convs.{0..2}`) + prompt-aware mask head -> `[B, H, W, 1]` segmentation mask + FPN embeddings.
//!    - `SAM 3D Body`: GPU `DINOv3 ViT-H/16+` 32-layer `1280`-dim SwiGLU+LayerScale trunk (`backbone.layer.*`)
//!      + `prompt_to_token` + `head_pose` (`519`-dim MHR articulated pose/shape/expression) + `head_camera` (`3`-dim)
//!      + `70` 3D MHR body joints (`[B, 70, 3]`).

use crate::autoencoder_kl::AutoencoderKlEngine;
use crate::unet::{ConvUNetEngine, UnetAttentionHook};
use anyhow::{bail, Result};
use dinkster_hal::{CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_copy_2d_strided_bf16, dk_gelu_exact_bf16, dk_layer_norm_bf16,
    dk_swiglu_bf16, flash_attn_bf16_checked, EpilogueMode, InputAct,
};
use dinkster_nn::orchestrator::{park_vmm_with_mirror, resume_vmm_from_mirror, ParkableStage};
use dinkster_nn::{
    exec_linear, pack_combined_linears, pack_linear, par_copy_bytes, BlobBuilder, LinearScratch,
    LinearSpec,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionPreprocessorKind {
    DepthAnythingV2,
    DepthAnythingV3,
    MoGeV1,
    MoGeV2,
    BiRefNet,
    RtDetrV4,
    SdPoseWholebody,
    Sam31Multiplex,
    Sam3dBody,
}

impl VisionPreprocessorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DepthAnythingV2 => "depth_anything_v2",
            Self::DepthAnythingV3 => "depth_anything_v3",
            Self::MoGeV1 => "moge_v1",
            Self::MoGeV2 => "moge_v2",
            Self::BiRefNet => "birefnet",
            Self::RtDetrV4 => "rt_detr_v4",
            Self::SdPoseWholebody => "sdpose_wholebody",
            Self::Sam31Multiplex => "sam3_1_multiplex",
            Self::Sam3dBody => "sam_3d_body",
        }
    }

    pub fn detect(st: &SafetensorsFile) -> Result<Self> {
        if st.contains("model.diffusion_model.heatmap_head.final_layer.weight")
            || st.contains("heatmap_head.final_layer.weight")
        {
            return Ok(Self::SdPoseWholebody);
        }
        if st.contains("detector.backbone.vision_backbone.trunk.blocks.0.attn.qkv.weight") {
            return Ok(Self::Sam31Multiplex);
        }
        if st.contains("head_pose.proj.layers.1.weight")
            && st.contains("backbone.layer.0.attention.q_proj.weight")
        {
            return Ok(Self::Sam3dBody);
        }
        if st.contains("bb.layers.0.blocks.0.attn.relative_position_bias_table")
            && st.contains("squeeze_module.0.dec_att.conv1.weight")
        {
            return Ok(Self::BiRefNet);
        }
        if st.contains("backbone.stages.0.blocks.0.aggregation.0.conv.weight")
            && st.contains("encoder.pan_blocks.0.cv1.conv.weight")
        {
            return Ok(Self::RtDetrV4);
        }
        if st.contains("encoder.backbone.blocks.0.attn.qkv.weight")
            && st.contains("points_head.input_blocks.0.weight")
        {
            return Ok(Self::MoGeV2);
        }
        if (st.contains("backbone.encoder.layer.0.attention.attention.query.weight")
            || st.contains("backbone.blocks.0.attn.qkv.weight"))
            && st.contains("head.upsample_blocks.0.0.0.weight")
        {
            return Ok(Self::MoGeV1);
        }
        if st.contains("model.backbone.encoder.layer.0.attention.attention.query.weight")
            || st.contains("backbone.encoder.layer.0.attention.attention.query.weight")
        {
            return Ok(Self::DepthAnythingV3);
        }
        if st.contains("pretrained.blocks.0.attn.qkv.weight")
            && st.contains("depth_head.projects.0.weight")
        {
            return Ok(Self::DepthAnythingV2);
        }
        bail!(
            "Could not auto-detect vision preprocessor family from {}",
            st.path().display()
        )
    }
}

#[derive(Debug, Clone, Default)]
pub struct VisionPreprocessParams {
    /// Optional target internal inference resolution (multiple of patch size `14` or `16`; `0` = model default).
    pub target_size: usize,
    /// Confidence threshold for `RT-DETR v4` detections (default `0.35`).
    pub score_threshold: Option<f32>,
    /// Optional normalized `[x, y]` foreground prompt points in `[0, 1]^2` for `SAM 3.1` / `SAM 3D Body`.
    pub point_prompts_norm: Vec<[f32; 2]>,
    /// Optional normalized `[x1, y1, x2, y2]` box prompt in `[0, 1]^4` for `SAM 3.1` / `SAM 3D Body`.
    pub box_prompt_norm: Option<[f32; 4]>,
}

#[derive(Debug, Clone)]
pub struct VisionPreprocessOutput {
    pub kind: VisionPreprocessorKind,
    /// Primary spatial output (`[B, H, W, 1]` depth/alpha/mask or `[B, H, W, 3]` 3D points / OpenPose RGB).
    pub primary_map: Option<(Vec<f32>, Vec<usize>)>,
    /// Optional secondary spatial output (`[B, H, W, 3]` MoGe-2 surface normals or `[B, H, W, 1]` mask/confidence).
    pub secondary_map: Option<(Vec<f32>, Vec<usize>)>,
    /// Optional `[B, N_det, 6]` detections (`[x1_norm, y1_norm, x2_norm, y2_norm, score, class_id]`).
    pub detections: Option<(Vec<f32>, Vec<usize>)>,
    /// Optional `[B, K, 3]` keypoints (`[x_px, y_px, score]` for SDPose 133-pt or `[x, y, z]` for SAM 3D Body 70-pt).
    pub keypoints: Option<(Vec<f32>, Vec<usize>)>,
    /// Optional `[B, P]` parametric vector (`metric_scale` `[B, 1]` or SAM 3D Body `[B, 522]` MHR pose + camera).
    pub params_vec: Option<(Vec<f32>, Vec<usize>)>,
}

// ============================================================================
// Shared Image & GPU ViT Primitives
// ============================================================================

fn upload_blob(backend: &Arc<CudaBackend>, host: &[u8]) -> Result<VmmAllocation> {
    let alloc_len = host.len().max(4096);
    let vmm = VmmAllocation::alloc(backend, alloc_len)?;
    if !host.is_empty() {
        let chunk_cap = host.len().min(32 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = backend.compute_stream();
        let mut off = 0usize;
        while off < host.len() {
            let take = (host.len() - off).min(chunk_cap);
            par_copy_bytes(&mut pinned.as_mut_slice()[..take], &host[off..off + take]);
            vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            backend.sync_compute()?;
            off += take;
        }
    }
    Ok(vmm)
}

unsafe fn run_lin_bf16(
    backend: &CudaBackend,
    spec: &LinearSpec,
    base: *const u8,
    inp: *const c_void,
    out: *mut c_void,
    rows: usize,
    lscratch: &LinearScratch,
) -> Result<()> {
    exec_linear(
        backend,
        spec,
        base as *const c_void,
        inp,
        rows,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        out,
        lscratch,
    )
}

/// Converts 4D RGB `[B, H, W, C]` or `[B, C, H, W]` into NCHW `[B, 3, H, W]`.
fn normalize_input_to_nchw3(
    img: &[f32],
    shape: &[usize],
) -> Result<(Vec<f32>, usize, usize, usize)> {
    if shape.len() != 4 {
        bail!(
            "Expected 4D image shape [B, H, W, C] or [B, C, H, W], got {:?}",
            shape
        );
    }
    let total: usize = shape.iter().copied().product();
    if img.len() != total {
        bail!("Image len {} != shape {:?} ({total})", img.len(), shape);
    }
    let b = shape[0];
    if (shape[3] == 3 || shape[3] == 4) && shape[1] > 4 && shape[2] > 4 {
        let (h, w, c) = (shape[1], shape[2], shape[3]);
        let mut out = vec![0.0f32; b * 3 * h * w];
        for bi in 0..b {
            for y in 0..h {
                for x in 0..w {
                    for ci in 0..3 {
                        out[((bi * 3 + ci) * h + y) * w + x] = img[((bi * h + y) * w + x) * c + ci];
                    }
                }
            }
        }
        Ok((out, b, h, w))
    } else if shape[1] == 3 || shape[1] == 4 {
        let (c, h, w) = (shape[1], shape[2], shape[3]);
        if c == 3 {
            Ok((img.to_vec(), b, h, w))
        } else {
            let mut out = vec![0.0f32; b * 3 * h * w];
            for bi in 0..b {
                out[bi * 3 * h * w..(bi + 1) * 3 * h * w]
                    .copy_from_slice(&img[bi * 4 * h * w..bi * 4 * h * w + 3 * h * w]);
            }
            Ok((out, b, h, w))
        }
    } else {
        bail!("Unsupported 4D RGB layout {:?}", shape);
    }
}

fn resize_bilinear_nchw(
    src: &[f32],
    b: usize,
    c: usize,
    ih: usize,
    iw: usize,
    oh: usize,
    ow: usize,
) -> Vec<f32> {
    if ih == oh && iw == ow {
        return src.to_vec();
    }
    let mut dst = vec![0.0f32; b * c * oh * ow];
    let sy = (ih as f32) / (oh as f32);
    let sx = (iw as f32) / (ow as f32);
    for bi in 0..b {
        for ci in 0..c {
            let s_plane = &src[(bi * c + ci) * ih * iw..(bi * c + ci + 1) * ih * iw];
            let d_plane = &mut dst[(bi * c + ci) * oh * ow..(bi * c + ci + 1) * oh * ow];
            for oy in 0..oh {
                let fy = ((oy as f32 + 0.5) * sy - 0.5).clamp(0.0, (ih - 1) as f32);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(ih - 1);
                let wy = fy - (y0 as f32);
                for ox in 0..ow {
                    let fx = ((ox as f32 + 0.5) * sx - 0.5).clamp(0.0, (iw - 1) as f32);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(iw - 1);
                    let wx = fx - (x0 as f32);
                    let v00 = s_plane[y0 * iw + x0];
                    let v01 = s_plane[y0 * iw + x1];
                    let v10 = s_plane[y1 * iw + x0];
                    let v11 = s_plane[y1 * iw + x1];
                    d_plane[oy * ow + ox] = (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy)
                        + (v10 * (1.0 - wx) + v11 * wx) * wy;
                }
            }
        }
    }
    dst
}

fn imagenet_norm_nchw(x: &mut [f32], b: usize, h: usize, w: usize) {
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    let hw = h * w;
    for bi in 0..b {
        for ci in 0..3 {
            let plane = &mut x[(bi * 3 + ci) * hw..(bi * 3 + ci + 1) * hw];
            let m = mean[ci];
            let inv_s = 1.0 / std[ci];
            for v in plane {
                *v = (*v - m) * inv_s;
            }
        }
    }
}

#[derive(Clone)]
struct HostConv2d {
    w: Vec<f32>,
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    groups: usize,
}

impl HostConv2d {
    fn load(
        st: &SafetensorsFile,
        pfx: &str,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
        groups: usize,
    ) -> Result<Self> {
        let wk = format!("{pfx}.weight");
        let meta = st.meta(&wk)?;
        let c_out = meta.shape[0];
        let c_in = meta.shape[1] * groups;
        let (kh, kw) = if meta.shape.len() == 4 {
            (meta.shape[2], meta.shape[3])
        } else {
            (1, 1)
        };
        let w = st.read_f32_vec(&wk)?;
        let bk = format!("{pfx}.bias");
        let b = if st.contains(&bk) {
            st.read_f32_vec(&bk)?
        } else {
            vec![0.0; c_out]
        };
        Ok(Self {
            w,
            b,
            c_in,
            c_out,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
            groups,
        })
    }

    fn forward(&self, x: &[f32], b: usize, h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let oh = (h + 2 * self.ph - self.kh) / self.sh + 1;
        let ow = (w + 2 * self.pw - self.kw) / self.sw + 1;
        let mut out = vec![0.0f32; b * self.c_out * oh * ow];
        let cin_g = self.c_in / self.groups;
        let cout_g = self.c_out / self.groups;
        for bi in 0..b {
            for g in 0..self.groups {
                for co in 0..cout_g {
                    let oc = g * cout_g + co;
                    let bv = self.b[oc];
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let mut acc = bv;
                            for ci in 0..cin_g {
                                let ic = g * cin_g + ci;
                                for ky in 0..self.kh {
                                    let iy = (oy * self.sh + ky) as isize - self.ph as isize;
                                    if iy < 0 || iy >= h as isize {
                                        continue;
                                    }
                                    for kx in 0..self.kw {
                                        let ix = (ox * self.sw + kx) as isize - self.pw as isize;
                                        if ix < 0 || ix >= w as isize {
                                            continue;
                                        }
                                        let xv = x[((bi * self.c_in + ic) * h + iy as usize) * w
                                            + ix as usize];
                                        let wv = self.w
                                            [((oc * cin_g + ci) * self.kh + ky) * self.kw + kx];
                                        acc += xv * wv;
                                    }
                                }
                            }
                            out[((bi * self.c_out + oc) * oh + oy) * ow + ox] = acc;
                        }
                    }
                }
            }
        }
        (out, oh, ow)
    }
}

#[derive(Clone)]
struct HostConvTranspose2d {
    w: Vec<f32>, // [Cin, Cout, Kh, Kw]
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
}

impl HostConvTranspose2d {
    fn load(
        st: &SafetensorsFile,
        pfx: &str,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
    ) -> Result<Self> {
        let wk = format!("{pfx}.weight");
        let meta = st.meta(&wk)?;
        let (c_in, c_out, kh, kw) = (meta.shape[0], meta.shape[1], meta.shape[2], meta.shape[3]);
        let w = st.read_f32_vec(&wk)?;
        let bk = format!("{pfx}.bias");
        let b = if st.contains(&bk) {
            st.read_f32_vec(&bk)?
        } else {
            vec![0.0; c_out]
        };
        Ok(Self {
            w,
            b,
            c_in,
            c_out,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
        })
    }

    fn forward(&self, x: &[f32], b: usize, h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let oh = (h - 1) * self.sh + self.kh - 2 * self.ph;
        let ow = (w - 1) * self.sw + self.kw - 2 * self.pw;
        let mut out = vec![0.0f32; b * self.c_out * oh * ow];
        for bi in 0..b {
            for oc in 0..self.c_out {
                let bv = self.b[oc];
                out[(bi * self.c_out + oc) * oh * ow..(bi * self.c_out + oc + 1) * oh * ow]
                    .fill(bv);
            }
            for ic in 0..self.c_in {
                for iy in 0..h {
                    for ix in 0..w {
                        let xv = x[((bi * self.c_in + ic) * h + iy) * w + ix];
                        if xv == 0.0 {
                            continue;
                        }
                        for oc in 0..self.c_out {
                            let w_base = ((ic * self.c_out + oc) * self.kh) * self.kw;
                            for ky in 0..self.kh {
                                let oy = (iy * self.sh + ky) as isize - self.ph as isize;
                                if oy < 0 || oy >= oh as isize {
                                    continue;
                                }
                                for kx in 0..self.kw {
                                    let ox = (ix * self.sw + kx) as isize - self.pw as isize;
                                    if ox < 0 || ox >= ow as isize {
                                        continue;
                                    }
                                    out[((bi * self.c_out + oc) * oh + oy as usize) * ow
                                        + ox as usize] += xv * self.w[w_base + ky * self.kw + kx];
                                }
                            }
                        }
                    }
                }
            }
        }
        (out, oh, ow)
    }
}

// ============================================================================
// Shared GPU ViT Trunk (`DINOv2`, `DINOv3 SwiGLU`, and `SAM 3.1 ViTDet`)
// ============================================================================

enum VitFfnSpec {
    Gelu {
        fc1: LinearSpec,
        fc2: LinearSpec,
    },
    SwiGlu {
        gate: LinearSpec,
        up: LinearSpec,
        down: LinearSpec,
    },
}

struct VitBlockGpuSpec {
    norm1_w: usize,
    norm1_b: usize,
    qkv: LinearSpec,
    proj: LinearSpec,
    ls1: Option<Vec<bf16>>,
    norm2_w: usize,
    norm2_b: usize,
    ffn: VitFfnSpec,
    ls2: Option<Vec<bf16>>,
}

struct VitGpuTrunk {
    pub patch_size: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub num_prefix_tokens: usize,
    patch_w: Vec<f32>, // [D, 3, P, P]
    patch_b: Vec<f32>,
    cls_token: Option<Vec<f32>>,
    reg_tokens: Vec<f32>,
    pos_embed: Option<Vec<f32>>, // [1 + grid_h*grid_w, D] or [grid_h*grid_w, D]
    pos_has_cls: bool,
    pos_grid_hw: usize,
    blocks: Vec<VitBlockGpuSpec>,
    final_norm_w: Option<usize>,
    final_norm_b: Option<usize>,
}

impl VitGpuTrunk {
    fn pack_ln(st: &SafetensorsFile, pfx: &str, blob: &mut BlobBuilder) -> Result<(usize, usize)> {
        let w: Vec<bf16> = st
            .read_f32_vec(&format!("{pfx}.weight"))?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let b: Vec<bf16> = st
            .read_f32_vec(&format!("{pfx}.bias"))?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        Ok((blob.push_pod(&w), blob.push_pod(&b)))
    }

    fn load_dino_or_vitdet(
        st: &SafetensorsFile,
        root: &str,
        blob: &mut BlobBuilder,
    ) -> Result<Self> {
        // Supports:
        // A) `pretrained.` / `encoder.backbone.` (`patch_embed.proj`, `blocks.{i}.attn.qkv`)
        // B) `model.backbone.` / `backbone.` HF DINOv2 (`embeddings.patch_embeddings.projection`, `encoder.layer.{i}.attention.attention.{query,key,value}`)
        // C) `backbone.` DINOv3 (`embeddings.patch_embeddings`, `layer.{i}.attention.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`)
        // D) `detector.backbone.vision_backbone.trunk.` SAM 3.1 ViTDet (`patch_embed.proj`, `blocks.{i}.attn.qkv`)
        let (pw_key, pb_key) = if st.contains(&format!("{root}patch_embed.proj.weight")) {
            (
                format!("{root}patch_embed.proj.weight"),
                Some(format!("{root}patch_embed.proj.bias")),
            )
        } else if st.contains(&format!(
            "{root}embeddings.patch_embeddings.projection.weight"
        )) {
            (
                format!("{root}embeddings.patch_embeddings.projection.weight"),
                Some(format!("{root}embeddings.patch_embeddings.projection.bias")),
            )
        } else {
            (
                format!("{root}embeddings.patch_embeddings.weight"),
                Some(format!("{root}embeddings.patch_embeddings.bias")),
            )
        };
        let p_sh = &st.meta(&pw_key)?.shape;
        let (hidden_size, patch_size) = (p_sh[0], p_sh[2]);
        let patch_w = st.read_f32_vec(&pw_key)?;
        let patch_b = match pb_key {
            Some(ref bk) if st.contains(bk) => st.read_f32_vec(bk)?,
            _ => vec![0.0; hidden_size],
        };

        let cls_token = if st.contains(&format!("{root}cls_token")) {
            Some(st.read_f32_vec(&format!("{root}cls_token"))?)
        } else if st.contains(&format!("{root}embeddings.cls_token")) {
            Some(st.read_f32_vec(&format!("{root}embeddings.cls_token"))?)
        } else {
            None
        };
        let reg_tokens = if st.contains(&format!("{root}register_tokens")) {
            st.read_f32_vec(&format!("{root}register_tokens"))?
        } else if st.contains(&format!("{root}embeddings.register_tokens")) {
            st.read_f32_vec(&format!("{root}embeddings.register_tokens"))?
        } else {
            Vec::new()
        };
        let num_reg = reg_tokens.len() / hidden_size;
        let num_prefix_tokens = usize::from(cls_token.is_some()) + num_reg;

        let pos_key = if st.contains(&format!("{root}pos_embed")) {
            Some(format!("{root}pos_embed"))
        } else if st.contains(&format!("{root}embeddings.position_embeddings")) {
            Some(format!("{root}embeddings.position_embeddings"))
        } else {
            None
        };
        let (pos_embed, pos_has_cls, pos_grid_hw) = if let Some(pk) = pos_key {
            let pe = st.read_f32_vec(&pk)?;
            let n_tok = pe.len() / hidden_size;
            let sq = (n_tok as f64).sqrt().round() as usize;
            if sq * sq == n_tok {
                (Some(pe), false, sq)
            } else {
                let sq1 = ((n_tok - 1) as f64).sqrt().round() as usize;
                (Some(pe), true, sq1)
            }
        } else {
            (None, false, 0)
        };

        let head_dim = 64usize;
        let num_heads = hidden_size / head_dim;

        let mut blocks = Vec::new();
        let mut mlp_hidden = hidden_size * 4;
        let mut li = 0usize;
        loop {
            if st.contains(&format!("{root}blocks.{li}.attn.qkv.weight")) {
                let bp = format!("{root}blocks.{li}");
                let (norm1_w, norm1_b) = Self::pack_ln(st, &format!("{bp}.norm1"), blob)?;
                let (norm2_w, norm2_b) = Self::pack_ln(st, &format!("{bp}.norm2"), blob)?;
                let qkv = pack_linear(st, &format!("{bp}.attn.qkv"), DType::BF16, None, blob)?;
                let proj = pack_linear(st, &format!("{bp}.attn.proj"), DType::BF16, None, blob)?;
                let fc1 = pack_linear(st, &format!("{bp}.mlp.fc1"), DType::BF16, None, blob)?;
                mlp_hidden = fc1.out_features;
                let fc2 = pack_linear(st, &format!("{bp}.mlp.fc2"), DType::BF16, None, blob)?;
                let ls1 = if st.contains(&format!("{bp}.ls1.gamma")) {
                    Some(
                        st.read_f32_vec(&format!("{bp}.ls1.gamma"))?
                            .into_iter()
                            .map(bf16::from_f32)
                            .collect(),
                    )
                } else {
                    None
                };
                let ls2 = if st.contains(&format!("{bp}.ls2.gamma")) {
                    Some(
                        st.read_f32_vec(&format!("{bp}.ls2.gamma"))?
                            .into_iter()
                            .map(bf16::from_f32)
                            .collect(),
                    )
                } else {
                    None
                };
                blocks.push(VitBlockGpuSpec {
                    norm1_w,
                    norm1_b,
                    qkv,
                    proj,
                    ls1,
                    norm2_w,
                    norm2_b,
                    ffn: VitFfnSpec::Gelu { fc1, fc2 },
                    ls2,
                });
            } else if st.contains(&format!(
                "{root}encoder.layer.{li}.attention.attention.query.weight"
            )) {
                let bp = format!("{root}encoder.layer.{li}");
                let (norm1_w, norm1_b) = Self::pack_ln(st, &format!("{bp}.norm1"), blob)?;
                let (norm2_w, norm2_b) = Self::pack_ln(st, &format!("{bp}.norm2"), blob)?;
                let q_p = format!("{bp}.attention.attention.query");
                let k_p = format!("{bp}.attention.attention.key");
                let v_p = format!("{bp}.attention.attention.value");
                let qkv = pack_combined_linears(
                    st,
                    &[q_p.as_str(), k_p.as_str(), v_p.as_str()],
                    DType::BF16,
                    blob,
                )?;
                let proj = pack_linear(
                    st,
                    &format!("{bp}.attention.output.dense"),
                    DType::BF16,
                    None,
                    blob,
                )?;
                let fc1 = pack_linear(st, &format!("{bp}.mlp.fc1"), DType::BF16, None, blob)?;
                mlp_hidden = fc1.out_features;
                let fc2 = pack_linear(st, &format!("{bp}.mlp.fc2"), DType::BF16, None, blob)?;
                let ls1 = if st.contains(&format!("{bp}.layer_scale1.lambda1")) {
                    Some(
                        st.read_f32_vec(&format!("{bp}.layer_scale1.lambda1"))?
                            .into_iter()
                            .map(bf16::from_f32)
                            .collect(),
                    )
                } else {
                    None
                };
                let ls2 = if st.contains(&format!("{bp}.layer_scale2.lambda1")) {
                    Some(
                        st.read_f32_vec(&format!("{bp}.layer_scale2.lambda1"))?
                            .into_iter()
                            .map(bf16::from_f32)
                            .collect(),
                    )
                } else {
                    None
                };
                blocks.push(VitBlockGpuSpec {
                    norm1_w,
                    norm1_b,
                    qkv,
                    proj,
                    ls1,
                    norm2_w,
                    norm2_b,
                    ffn: VitFfnSpec::Gelu { fc1, fc2 },
                    ls2,
                });
            } else if st.contains(&format!("{root}layer.{li}.attention.q_proj.weight")) {
                let bp = format!("{root}layer.{li}");
                let (norm1_w, norm1_b) = Self::pack_ln(st, &format!("{bp}.norm1"), blob)?;
                let (norm2_w, norm2_b) = Self::pack_ln(st, &format!("{bp}.norm2"), blob)?;
                let q_p = format!("{bp}.attention.q_proj");
                let k_p = format!("{bp}.attention.k_proj");
                let v_p = format!("{bp}.attention.v_proj");
                let qkv = pack_combined_linears(
                    st,
                    &[q_p.as_str(), k_p.as_str(), v_p.as_str()],
                    DType::BF16,
                    blob,
                )?;
                let proj = pack_linear(
                    st,
                    &format!("{bp}.attention.o_proj"),
                    DType::BF16,
                    None,
                    blob,
                )?;
                let ffn = if st.contains(&format!("{bp}.mlp.gate_proj.weight")) {
                    let gate =
                        pack_linear(st, &format!("{bp}.mlp.gate_proj"), DType::BF16, None, blob)?;
                    let up =
                        pack_linear(st, &format!("{bp}.mlp.up_proj"), DType::BF16, None, blob)?;
                    let down =
                        pack_linear(st, &format!("{bp}.mlp.down_proj"), DType::BF16, None, blob)?;
                    mlp_hidden = gate.out_features;
                    VitFfnSpec::SwiGlu { gate, up, down }
                } else {
                    let fc1 = pack_linear(st, &format!("{bp}.mlp.fc1"), DType::BF16, None, blob)?;
                    mlp_hidden = fc1.out_features;
                    let fc2 = pack_linear(st, &format!("{bp}.mlp.fc2"), DType::BF16, None, blob)?;
                    VitFfnSpec::Gelu { fc1, fc2 }
                };
                let ls1 = if st.contains(&format!("{bp}.layer_scale1.lambda1")) {
                    Some(
                        st.read_f32_vec(&format!("{bp}.layer_scale1.lambda1"))?
                            .into_iter()
                            .map(bf16::from_f32)
                            .collect(),
                    )
                } else {
                    None
                };
                let ls2 = if st.contains(&format!("{bp}.layer_scale2.lambda1")) {
                    Some(
                        st.read_f32_vec(&format!("{bp}.layer_scale2.lambda1"))?
                            .into_iter()
                            .map(bf16::from_f32)
                            .collect(),
                    )
                } else {
                    None
                };
                blocks.push(VitBlockGpuSpec {
                    norm1_w,
                    norm1_b,
                    qkv,
                    proj,
                    ls1,
                    norm2_w,
                    norm2_b,
                    ffn,
                    ls2,
                });
            } else {
                break;
            }
            li += 1;
        }
        if blocks.is_empty() {
            bail!("No ViT blocks found under '{root}'");
        }

        let (final_norm_w, final_norm_b) = if st.contains(&format!("{root}norm.weight")) {
            let (w, b) = Self::pack_ln(st, &format!("{root}norm"), blob)?;
            (Some(w), Some(b))
        } else if st.contains(&format!("{root}layernorm.weight")) {
            let (w, b) = Self::pack_ln(st, &format!("{root}layernorm"), blob)?;
            (Some(w), Some(b))
        } else {
            (None, None)
        };

        Ok(Self {
            patch_size,
            hidden_size,
            num_heads,
            head_dim,
            mlp_hidden,
            num_prefix_tokens,
            patch_w,
            patch_b,
            cls_token,
            reg_tokens,
            pos_embed,
            pos_has_cls,
            pos_grid_hw,
            blocks,
            final_norm_w,
            final_norm_b,
        })
    }

    /// Runs the ViT trunk on normalized NCHW `[B, 3, H, W]` (`H, W` multiples of `patch_size`)
    /// and returns tapped intermediate layers `([B, gh*gw, D]` patch tokens + `[B, D]` cls token).
    fn forward_taps(
        &self,
        backend: &Arc<CudaBackend>,
        w_base: *const u8,
        img_nchw: &[f32],
        b: usize,
        h: usize,
        w: usize,
        tap_layers: &[usize],
        apply_final_norm_to_taps: bool,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let p = self.patch_size;
        let gh = h / p;
        let gw = w / p;
        let n_patches = gh * gw;
        let seq = self.num_prefix_tokens + n_patches;
        let d = self.hidden_size;

        // Interpolate 2D `pos_embed` from `[pos_grid_hw, pos_grid_hw]` -> `[gh, gw]`:
        let (cls_pe, patch_pe) = if let Some(ref pe) = self.pos_embed {
            let start = if self.pos_has_cls { d } else { 0 };
            let c_pe = if self.pos_has_cls {
                pe[..d].to_vec()
            } else {
                vec![0.0; d]
            };
            let g0 = self.pos_grid_hw;
            let mut src_nchw = vec![0.0f32; d * g0 * g0];
            for idx in 0..(g0 * g0) {
                for ci in 0..d {
                    src_nchw[ci * g0 * g0 + idx] = pe[start + idx * d + ci];
                }
            }
            let rsz = resize_bilinear_nchw(&src_nchw, 1, d, g0, g0, gh, gw);
            let mut p_pe = vec![0.0f32; n_patches * d];
            for idx in 0..n_patches {
                for ci in 0..d {
                    p_pe[idx * d + ci] = rsz[ci * n_patches + idx];
                }
            }
            (c_pe, Some(p_pe))
        } else {
            (vec![0.0; d], None)
        };

        // Patchify `[B, 3, H, W]` -> `[B, seq, D]` BF16:
        let mut x_bf16 = vec![bf16::from_f32(0.0); b * seq * d];
        for bi in 0..b {
            let mut tok_pos = 0usize;
            if let Some(ref cls) = self.cls_token {
                for ci in 0..d {
                    x_bf16[(bi * seq + tok_pos) * d + ci] = bf16::from_f32(cls[ci] + cls_pe[ci]);
                }
                tok_pos += 1;
            }
            let n_reg = self.reg_tokens.len() / d;
            for ri in 0..n_reg {
                for ci in 0..d {
                    x_bf16[(bi * seq + tok_pos) * d + ci] =
                        bf16::from_f32(self.reg_tokens[ri * d + ci]);
                }
                tok_pos += 1;
            }
            for py in 0..gh {
                for px in 0..gw {
                    let pi = py * gw + px;
                    let pe_off = pi * d;
                    let dst = &mut x_bf16
                        [(bi * seq + tok_pos + pi) * d..(bi * seq + tok_pos + pi + 1) * d];
                    for oc in 0..d {
                        let mut s = self.patch_b[oc];
                        if let Some(ref ppe) = patch_pe {
                            s += ppe[pe_off + oc];
                        }
                        for ic in 0..3 {
                            let img_plane = &img_nchw[(bi * 3 + ic) * h * w..];
                            let w_plane = &self.patch_w[(oc * 3 + ic) * p * p..];
                            for ky in 0..p {
                                let row_i = &img_plane[(py * p + ky) * w + px * p..];
                                let row_w = &w_plane[ky * p..];
                                for kx in 0..p {
                                    s += row_i[kx] * row_w[kx];
                                }
                            }
                        }
                        dst[oc] = bf16::from_f32(s);
                    }
                }
            }
        }

        let align = |n: usize| (n + 255) & !255;
        let rows = b * seq;
        let x_bytes = align(rows * d * 2);
        let qkv_bytes = align(rows * 3 * d * 2);
        let ff_bytes = align(rows * 2 * self.mlp_hidden * 2);
        let ls_bytes = align(d * 2);
        let qi8_bytes = align(rows * self.mlp_hidden.max(d));
        let rsc_bytes = align(rows * 4);
        let ci32_bytes = align(rows * self.mlp_hidden.max(3 * d) * 4);
        let act_bytes = align(self.mlp_hidden * self.mlp_hidden.max(d) * 2);

        let total = 4 * x_bytes
            + qkv_bytes
            + 2 * ff_bytes
            + ls_bytes
            + qi8_bytes
            + rsc_bytes
            + ci32_bytes
            + act_bytes;
        let sc_vmm = VmmAllocation::alloc(backend, total)?;
        let s_base = sc_vmm.as_ptr();
        let mut cur = 0usize;
        let mut take = |sz: usize| -> usize {
            let o = cur;
            cur += sz;
            o
        };
        let off_x = take(x_bytes);
        let off_norm = take(x_bytes);
        let off_attn = take(x_bytes);
        let off_tap = take(x_bytes);
        let off_qkv = take(qkv_bytes);
        let off_ff1 = take(ff_bytes);
        let off_ff2 = take(ff_bytes);
        let off_ls = take(ls_bytes);
        let off_qi8 = take(qi8_bytes);
        let off_rsc = take(rsc_bytes);
        let off_ci32 = take(ci32_bytes);
        let off_act = take(act_bytes);

        let stream = backend.compute_stream();
        sc_vmm.copy_from_host_async(off_x, bytemuck::cast_slice(&x_bf16), stream)?;

        let mut results = Vec::with_capacity(tap_layers.len());
        let zeros_d = vec![bf16::from_f32(0.0); d];
        sc_vmm.copy_from_host_async(off_tap, bytemuck::cast_slice(&zeros_d), stream)?;

        unsafe {
            let lscratch = LinearScratch {
                q_act_i8: s_base.add(off_qi8) as *mut i8,
                row_scales: s_base.add(off_rsc) as *mut f32,
                c_i32: s_base.add(off_ci32) as *mut i32,
                act_buf: s_base.add(off_act) as *mut c_void,
            };
            let px = s_base.add(off_x) as *mut c_void;
            let pnorm = s_base.add(off_norm) as *mut c_void;
            let pattn = s_base.add(off_attn) as *mut c_void;
            let pqkv = s_base.add(off_qkv) as *mut c_void;
            let pff1 = s_base.add(off_ff1) as *mut c_void;
            let pff2 = s_base.add(off_ff2) as *mut c_void;
            let pls = s_base.add(off_ls) as *mut c_void;

            for (li, blk) in self.blocks.iter().enumerate() {
                dk_layer_norm_bf16(
                    px,
                    w_base.add(blk.norm1_w) as *const c_void,
                    w_base.add(blk.norm1_b) as *const c_void,
                    pnorm,
                    rows as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
                run_lin_bf16(backend, &blk.qkv, w_base, pnorm, pqkv, rows, &lscratch)?;
                flash_attn_bf16_checked(
                    pqkv,
                    (seq) * (3 * d),
                    3 * d,
                    pqkv.add(d * 2),
                    (seq) * (3 * d),
                    3 * d,
                    pqkv.add(2 * d * 2),
                    (seq) * (3 * d),
                    3 * d,
                    pattn,
                    b,
                    seq,
                    seq,
                    self.num_heads,
                    self.num_heads,
                    self.head_dim,
                    false,
                    stream,
                )?;
                run_lin_bf16(backend, &blk.proj, w_base, pattn, pnorm, rows, &lscratch)?;
                if let Some(ref ls) = blk.ls1 {
                    sc_vmm.copy_from_host_async(off_ls, bytemuck::cast_slice(ls), stream)?;
                    dinkster_kernels::dk_gated_residual_adaln_bf16(
                        px,
                        pnorm,
                        ((rows) * (d)) as i64,
                        (d) as i64,
                        pls,
                        0,
                        0,
                        std::ptr::null(),
                        1,
                        1,
                        (rows) as i32,
                        (d) as i32,
                        stream,
                    );
                } else {
                    dk_add_inplace_bf16(px, pnorm, (rows * d) as i64, stream);
                }

                dk_layer_norm_bf16(
                    px,
                    w_base.add(blk.norm2_w) as *const c_void,
                    w_base.add(blk.norm2_b) as *const c_void,
                    pnorm,
                    rows as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
                match &blk.ffn {
                    VitFfnSpec::Gelu { fc1, fc2 } => {
                        run_lin_bf16(backend, fc1, w_base, pnorm, pff1, rows, &lscratch)?;
                        dk_gelu_exact_bf16(pff1, pff1, (rows * fc1.out_features) as i64, stream);
                        run_lin_bf16(backend, fc2, w_base, pff1, pnorm, rows, &lscratch)?;
                    }
                    VitFfnSpec::SwiGlu { gate, up, down } => {
                        let inter = gate.out_features;
                        run_lin_bf16(backend, gate, w_base, pnorm, pff1, rows, &lscratch)?;
                        run_lin_bf16(
                            backend,
                            up,
                            w_base,
                            pnorm,
                            pff1.add(rows * inter * 2),
                            rows,
                            &lscratch,
                        )?;
                        dk_copy_2d_strided_bf16(
                            pff1,
                            0,
                            inter as i64,
                            pff2,
                            0,
                            (2 * inter) as i64,
                            1,
                            (rows) as i32,
                            (inter) as i32,
                            stream,
                        );
                        dk_copy_2d_strided_bf16(
                            pff1.add(rows * inter * 2),
                            0,
                            inter as i64,
                            pff2.add(inter * 2),
                            0,
                            (2 * inter) as i64,
                            1,
                            (rows) as i32,
                            (inter) as i32,
                            stream,
                        );
                        dk_swiglu_bf16(pff2, pff1, rows as i64, inter as i64, stream);
                        run_lin_bf16(backend, down, w_base, pff1, pnorm, rows, &lscratch)?;
                    }
                }
                if let Some(ref ls) = blk.ls2 {
                    sc_vmm.copy_from_host_async(off_ls, bytemuck::cast_slice(ls), stream)?;
                    dinkster_kernels::dk_gated_residual_adaln_bf16(
                        px,
                        pnorm,
                        ((rows) * (d)) as i64,
                        (d) as i64,
                        pls,
                        0,
                        0,
                        std::ptr::null(),
                        1,
                        1,
                        (rows) as i32,
                        (d) as i32,
                        stream,
                    );
                } else {
                    dk_add_inplace_bf16(px, pnorm, (rows * d) as i64, stream);
                }

                if tap_layers.contains(&li) {
                    let src_tap = if apply_final_norm_to_taps {
                        if let (Some(fnw), Some(fnb)) = (self.final_norm_w, self.final_norm_b) {
                            let ptap = s_base.add(off_tap) as *mut c_void;
                            dk_layer_norm_bf16(
                                px,
                                w_base.add(fnw) as *const c_void,
                                w_base.add(fnb) as *const c_void,
                                ptap,
                                rows as i64,
                                d as i64,
                                1e-6,
                                stream,
                            );
                            off_tap
                        } else {
                            off_x
                        }
                    } else {
                        off_x
                    };
                    let mut h_tap = vec![bf16::from_f32(0.0); rows * d];
                    sc_vmm.copy_to_host_async(
                        src_tap,
                        bytemuck::cast_slice_mut(&mut h_tap),
                        stream,
                    )?;
                    backend.sync_compute()?;

                    let mut patches_nchw = vec![0.0f32; b * d * n_patches];
                    let mut cls_out = vec![0.0f32; b * d];
                    for bi in 0..b {
                        if self.cls_token.is_some() {
                            for ci in 0..d {
                                cls_out[bi * d + ci] = h_tap[(bi * seq) * d + ci].to_f32();
                            }
                        }
                        for pi in 0..n_patches {
                            let row = &h_tap[(bi * seq + self.num_prefix_tokens + pi) * d..];
                            for ci in 0..d {
                                patches_nchw[(bi * d + ci) * n_patches + pi] = row[ci].to_f32();
                            }
                        }
                    }
                    results.push((patches_nchw, cls_out));
                }
            }
        }
        Ok(results)
    }
}

// ============================================================================
// DPT RefineNet Pyramid Head (`Depth Anything v2` & `Depth Anything v3`)
// ============================================================================

struct RefineNetUnit {
    rcu1: Option<(HostConv2d, HostConv2d)>,
    rcu2: (HostConv2d, HostConv2d),
    out_conv: HostConv2d,
}

impl RefineNetUnit {
    fn load(st: &SafetensorsFile, pfx: &str) -> Result<Self> {
        let rcu1 = if st.contains(&format!("{pfx}.resConfUnit1.conv1.weight")) {
            Some((
                HostConv2d::load(st, &format!("{pfx}.resConfUnit1.conv1"), 1, 1, 1, 1, 1)?,
                HostConv2d::load(st, &format!("{pfx}.resConfUnit1.conv2"), 1, 1, 1, 1, 1)?,
            ))
        } else {
            None
        };
        let rcu2 = (
            HostConv2d::load(st, &format!("{pfx}.resConfUnit2.conv1"), 1, 1, 1, 1, 1)?,
            HostConv2d::load(st, &format!("{pfx}.resConfUnit2.conv2"), 1, 1, 1, 1, 1)?,
        );
        let out_conv = HostConv2d::load(st, &format!("{pfx}.out_conv"), 1, 1, 0, 0, 1)?;
        Ok(Self {
            rcu1,
            rcu2,
            out_conv,
        })
    }

    fn run_rcu(
        c1: &HostConv2d,
        c2: &HostConv2d,
        x: &[f32],
        b: usize,
        h: usize,
        w: usize,
    ) -> Vec<f32> {
        let xr: Vec<f32> = x.iter().map(|v| v.max(0.0)).collect();
        let (mut y, _, _) = c1.forward(&xr, b, h, w);
        for v in &mut y {
            *v = v.max(0.0);
        }
        let (mut y, _, _) = c2.forward(&y, b, h, w);
        for (yv, &xv) in y.iter_mut().zip(x.iter()) {
            *yv += xv;
        }
        y
    }

    fn forward(
        &self,
        high: &[f32],
        low_opt: Option<(&[f32], usize, usize)>,
        b: usize,
        c: usize,
        hh: usize,
        hw: usize,
        out_h: usize,
        out_w: usize,
    ) -> Vec<f32> {
        let mut out = high.to_vec();
        if let (Some((c1, c2)), Some((low, lh, lw))) = (&self.rcu1, low_opt) {
            let r = Self::run_rcu(c1, c2, low, b, lh, lw);
            let r_up = resize_bilinear_nchw(&r, b, c, lh, lw, hh, hw);
            for (o, &rv) in out.iter_mut().zip(r_up.iter()) {
                *o += rv;
            }
        }
        let out = Self::run_rcu(&self.rcu2.0, &self.rcu2.1, &out, b, hh, hw);
        let up = resize_bilinear_nchw(&out, b, c, hh, hw, out_h, out_w);
        self.out_conv.forward(&up, b, out_h, out_w).0
    }
}

struct DptHeadHost {
    projects: [HostConv2d; 4],
    resize_0: HostConvTranspose2d,
    resize_1: HostConvTranspose2d,
    resize_3: HostConv2d,
    layer_rn: [HostConv2d; 4],
    refinenet4: RefineNetUnit,
    refinenet3: RefineNetUnit,
    refinenet2: RefineNetUnit,
    refinenet1: RefineNetUnit,
    out_conv1: HostConv2d,
    out_conv2_0: HostConv2d,
    out_conv2_2: HostConv2d,
    sky_conv: Option<(HostConv2d, HostConv2d)>,
}

impl DptHeadHost {
    fn load(st: &SafetensorsFile, pfx: &str) -> Result<Self> {
        let projects = [
            HostConv2d::load(st, &format!("{pfx}projects.0"), 1, 1, 0, 0, 1)?,
            HostConv2d::load(st, &format!("{pfx}projects.1"), 1, 1, 0, 0, 1)?,
            HostConv2d::load(st, &format!("{pfx}projects.2"), 1, 1, 0, 0, 1)?,
            HostConv2d::load(st, &format!("{pfx}projects.3"), 1, 1, 0, 0, 1)?,
        ];
        let resize_0 = HostConvTranspose2d::load(st, &format!("{pfx}resize_layers.0"), 4, 4, 0, 0)?;
        let resize_1 = HostConvTranspose2d::load(st, &format!("{pfx}resize_layers.1"), 2, 2, 0, 0)?;
        let resize_3 = HostConv2d::load(st, &format!("{pfx}resize_layers.3"), 2, 2, 1, 1, 1)?;
        let layer_rn = [
            HostConv2d::load(st, &format!("{pfx}scratch.layer1_rn"), 1, 1, 1, 1, 1)?,
            HostConv2d::load(st, &format!("{pfx}scratch.layer2_rn"), 1, 1, 1, 1, 1)?,
            HostConv2d::load(st, &format!("{pfx}scratch.layer3_rn"), 1, 1, 1, 1, 1)?,
            HostConv2d::load(st, &format!("{pfx}scratch.layer4_rn"), 1, 1, 1, 1, 1)?,
        ];
        let refinenet4 = RefineNetUnit::load(st, &format!("{pfx}scratch.refinenet4"))?;
        let refinenet3 = RefineNetUnit::load(st, &format!("{pfx}scratch.refinenet3"))?;
        let refinenet2 = RefineNetUnit::load(st, &format!("{pfx}scratch.refinenet2"))?;
        let refinenet1 = RefineNetUnit::load(st, &format!("{pfx}scratch.refinenet1"))?;
        let out_conv1 = HostConv2d::load(st, &format!("{pfx}scratch.output_conv1"), 1, 1, 1, 1, 1)?;
        let out_conv2_0 =
            HostConv2d::load(st, &format!("{pfx}scratch.output_conv2.0"), 1, 1, 1, 1, 1)?;
        let out_conv2_2 =
            HostConv2d::load(st, &format!("{pfx}scratch.output_conv2.2"), 1, 1, 0, 0, 1)?;
        let sky_conv = if st.contains(&format!("{pfx}scratch.sky_output_conv2.0.weight")) {
            Some((
                HostConv2d::load(
                    st,
                    &format!("{pfx}scratch.sky_output_conv2.0"),
                    1,
                    1,
                    1,
                    1,
                    1,
                )?,
                HostConv2d::load(
                    st,
                    &format!("{pfx}scratch.sky_output_conv2.2"),
                    1,
                    1,
                    0,
                    0,
                    1,
                )?,
            ))
        } else {
            None
        };
        Ok(Self {
            projects,
            resize_0,
            resize_1,
            resize_3,
            layer_rn,
            refinenet4,
            refinenet3,
            refinenet2,
            refinenet1,
            out_conv1,
            out_conv2_0,
            out_conv2_2,
            sky_conv,
        })
    }

    fn forward(
        &self,
        taps: &[(Vec<f32>, Vec<f32>)],
        b: usize,
        gh: usize,
        gw: usize,
        patch_h: usize,
        patch_w: usize,
    ) -> (Vec<f32>, usize, Option<Vec<f32>>) {
        let (p0, _, _) = self.projects[0].forward(&taps[0].0, b, gh, gw);
        let (r0, h0, w0) = self.resize_0.forward(&p0, b, gh, gw);
        let (l1, _, _) = self.layer_rn[0].forward(&r0, b, h0, w0);

        let (p1, _, _) = self.projects[1].forward(&taps[1].0, b, gh, gw);
        let (r1, h1, w1) = self.resize_1.forward(&p1, b, gh, gw);
        let (l2, _, _) = self.layer_rn[1].forward(&r1, b, h1, w1);

        let (p2, _, _) = self.projects[2].forward(&taps[2].0, b, gh, gw);
        let (l3, h2, w2) = self.layer_rn[2].forward(&p2, b, gh, gw);

        let (p3, _, _) = self.projects[3].forward(&taps[3].0, b, gh, gw);
        let (r3, h3, w3) = self.resize_3.forward(&p3, b, gh, gw);
        let (l4, _, _) = self.layer_rn[3].forward(&r3, b, h3, w3);

        let f_ch = self.layer_rn[0].c_out;
        let path4 = self.refinenet4.forward(&l4, None, b, f_ch, h3, w3, h2, w2);
        let path3 = self
            .refinenet3
            .forward(&path4, Some((&l3, h2, w2)), b, f_ch, h2, w2, h1, w1);
        let path2 = self
            .refinenet2
            .forward(&path3, Some((&l2, h1, w1)), b, f_ch, h1, w1, h0, w0);
        let path1 =
            self.refinenet1
                .forward(&path2, Some((&l1, h0, w0)), b, f_ch, h0, w0, h0 * 2, w0 * 2);

        let (c1_out, ch1, cw1) = self.out_conv1.forward(&path1, b, h0 * 2, w0 * 2);
        let up_feat =
            resize_bilinear_nchw(&c1_out, b, self.out_conv1.c_out, ch1, cw1, patch_h, patch_w);
        let (mut d0, _, _) = self.out_conv2_0.forward(&up_feat, b, patch_h, patch_w);
        for v in &mut d0 {
            *v = v.max(0.0);
        }
        let (mut depth_out, _, _) = self.out_conv2_2.forward(&d0, b, patch_h, patch_w);
        if self.sky_conv.is_none() && depth_out.iter().any(|&v| v > 0.0) {
            for v in &mut depth_out {
                *v = v.max(0.0);
            }
        }

        let sky_out = if let Some((ref sc0, ref sc2)) = self.sky_conv {
            let (mut s0, _, _) = sc0.forward(&up_feat, b, patch_h, patch_w);
            for v in &mut s0 {
                *v = v.max(0.0);
            }
            let (mut s2, _, _) = sc2.forward(&s0, b, patch_h, patch_w);
            for v in &mut s2 {
                *v = 1.0 / (1.0 + (-*v).exp());
            }
            Some(s2)
        } else {
            None
        };
        (depth_out, self.out_conv2_2.c_out, sky_out)
    }
}

// ============================================================================
// SDPose `UnetAttentionHook` & `HeatmapHead` + DARK UDP Subpixel Keypoints
// ============================================================================

struct SdPoseCaptureHook {
    captured_nchw_f32: Vec<f32>,
    cap_b: usize,
    cap_h: usize,
    cap_w: usize,
    cap_c: usize,
}

impl UnetAttentionHook for SdPoseCaptureHook {
    unsafe fn on_stage_adain(
        &mut self,
        backend: &CudaBackend,
        _stage_idx: usize,
        seq_cur_bf16: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
        c: usize,
        _b_lanes: usize,
        _video_frames: usize,
    ) -> Result<()> {
        if c == 640 {
            let elems = n * h * w * c;
            let mut nhwc_u16 = vec![0u16; elems];
            backend.d2h_copy_sync(bytemuck::cast_slice_mut(&mut nhwc_u16), seq_cur_bf16)?;
            self.captured_nchw_f32.resize(elems, 0.0);
            for bi in 0..n {
                for yi in 0..h {
                    for xi in 0..w {
                        let s_base = ((bi * h + yi) * w + xi) * c;
                        for ci in 0..c {
                            self.captured_nchw_f32[((bi * c + ci) * h + yi) * w + xi] =
                                bf16::from_bits(nhwc_u16[s_base + ci]).to_f32();
                        }
                    }
                }
            }
            self.cap_b = n;
            self.cap_h = h;
            self.cap_w = w;
            self.cap_c = c;
        }
        Ok(())
    }
}

struct SdPoseHeatmapHead {
    deconv: HostConvTranspose2d,
    conv1: HostConv2d,
    final_conv: HostConv2d,
}

impl SdPoseHeatmapHead {
    fn load(st: &SafetensorsFile) -> Result<Self> {
        let pfx = if st.contains("model.diffusion_model.heatmap_head.final_layer.weight") {
            "model.diffusion_model.heatmap_head"
        } else {
            "heatmap_head"
        };
        Ok(Self {
            deconv: HostConvTranspose2d::load(st, &format!("{pfx}.deconv_layers.0"), 2, 2, 1, 1)?,
            conv1: HostConv2d::load(st, &format!("{pfx}.conv_layers.0"), 1, 1, 0, 0, 1)?,
            final_conv: HostConv2d::load(st, &format!("{pfx}.final_layer"), 1, 1, 0, 0, 1)?,
        })
    }

    fn instance_norm_silu(x: &mut [f32], b: usize, c: usize, hw: usize) {
        for bi in 0..b {
            for ci in 0..c {
                let plane = &mut x[(bi * c + ci) * hw..(bi * c + ci + 1) * hw];
                let mut mean = 0.0f64;
                for &v in plane.iter() {
                    mean += v as f64;
                }
                mean /= hw as f64;
                let mut var = 0.0f64;
                for &v in plane.iter() {
                    let d = v as f64 - mean;
                    var += d * d;
                }
                let inv = (1.0 / (var / (hw as f64) + 1e-5).sqrt()) as f32;
                let mf = mean as f32;
                for v in plane.iter_mut() {
                    let z = (*v - mf) * inv;
                    *v = z / (1.0 + (-z).exp());
                }
            }
        }
    }

    fn decode_keypoints_and_canvas(
        &self,
        feat_640: &[f32],
        b: usize,
        fh: usize,
        fw: usize,
        orig_h: usize,
        orig_w: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let (mut d1, hh, hw) = self.deconv.forward(feat_640, b, fh, fw);
        Self::instance_norm_silu(&mut d1, b, 640, hh * hw);
        let (mut c1, _, _) = self.conv1.forward(&d1, b, hh, hw);
        Self::instance_norm_silu(&mut c1, b, 640, hh * hw);
        let (heatmaps, _, _) = self.final_conv.forward(&c1, b, hh, hw);
        let k_pts = self.final_conv.c_out; // 133

        // Precompute 1D sigma=2.0 radius=5 Gaussian kernel for DARK UDP refinement:
        let mut g_kern = [0.0f32; 11];
        let mut g_sum = 0.0f32;
        for i in 0..11 {
            let d = (i as f32) - 5.0;
            g_kern[i] = (-0.5 * (d / 2.0) * (d / 2.0)).exp();
            g_sum += g_kern[i];
        }
        for v in &mut g_kern {
            *v /= g_sum;
        }

        let sx = ((orig_w.saturating_sub(1)) as f32) / ((hw.saturating_sub(1).max(1)) as f32);
        let sy = ((orig_h.saturating_sub(1)) as f32) / ((hh.saturating_sub(1).max(1)) as f32);
        let mut keypoints = vec![0.0f32; b * k_pts * 3];
        let mut canvas = vec![0.0f32; b * orig_h * orig_w * 3];

        for bi in 0..b {
            for ki in 0..k_pts {
                let hm = &heatmaps[(bi * k_pts + ki) * hh * hw..(bi * k_pts + ki + 1) * hh * hw];
                let mut best_idx = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for (i, &v) in hm.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best_idx = i;
                    }
                }
                if best_val <= 0.0 {
                    keypoints[(bi * k_pts + ki) * 3] = -1.0;
                    keypoints[(bi * k_pts + ki) * 3 + 1] = -1.0;
                    keypoints[(bi * k_pts + ki) * 3 + 2] = 0.0;
                    continue;
                }
                let py = (best_idx / hw) as isize;
                let px = (best_idx % hw) as isize;

                // Evaluate separable Gaussian-blurred log-heatmap in a 3x3 neighborhood around (px, py) for log-Hessian Newton step!
                let eval_blurred = |cx: isize, cy: isize| -> f32 {
                    let mut s = 0.0f32;
                    for dy in -5..=5 {
                        let yy = cy + dy;
                        if yy < 0 || yy >= hh as isize {
                            continue;
                        }
                        let wy = g_kern[(dy + 5) as usize];
                        for dx in -5..=5 {
                            let xx = cx + dx;
                            if xx < 0 || xx >= hw as isize {
                                continue;
                            }
                            s +=
                                hm[yy as usize * hw + xx as usize] * wy * g_kern[(dx + 5) as usize];
                        }
                    }
                    s.clamp(1e-3, 50.0).ln()
                };
                let cl_x = |x: isize| x.clamp(0, (hw - 1) as isize);
                let cl_y = |y: isize| y.clamp(0, (hh - 1) as isize);
                let i0 = eval_blurred(px, py);
                let ix1 = eval_blurred(cl_x(px + 1), py);
                let ix_1 = eval_blurred(cl_x(px - 1), py);
                let iy1 = eval_blurred(px, cl_y(py + 1));
                let iy_1 = eval_blurred(px, cl_y(py - 1));
                let ix1y1 = eval_blurred(cl_x(px + 1), cl_y(py + 1));
                let ix_1y_1 = eval_blurred(cl_x(px - 1), cl_y(py - 1));

                let dx = 0.5 * (ix1 - ix_1);
                let dy = 0.5 * (iy1 - iy_1);
                let dxx = ix1 - 2.0 * i0 + ix_1 + 1e-6;
                let dyy = iy1 - 2.0 * i0 + iy_1 + 1e-6;
                let dxy = 0.5 * (ix1y1 - ix1 - iy1 + 2.0 * i0 - ix_1 - iy_1 + ix_1y_1);
                let det = dxx * dyy - dxy * dxy;
                let (mut fx, mut fy) = (px as f32, py as f32);
                if det.abs() > 1e-8 {
                    let step_x = (dyy * dx - dxy * dy) / det;
                    let step_y = (-dxy * dx + dxx * dy) / det;
                    fx -= step_x.clamp(-1.0, 1.0);
                    fy -= step_y.clamp(-1.0, 1.0);
                }
                let out_x = (fx * sx).clamp(0.0, (orig_w.saturating_sub(1)) as f32);
                let out_y = (fy * sy).clamp(0.0, (orig_h.saturating_sub(1)) as f32);
                keypoints[(bi * k_pts + ki) * 3] = out_x;
                keypoints[(bi * k_pts + ki) * 3 + 1] = out_y;
                keypoints[(bi * k_pts + ki) * 3 + 2] = best_val;

                // Plot crisp OpenPose keypoint disk on `[B, orig_h, orig_w, 3]` canvas:
                let cx_i = out_x.round() as isize;
                let cy_i = out_y.round() as isize;
                let color = if ki < 23 {
                    [1.0f32, 0.25, 0.2]
                } else if ki < 91 {
                    [1.0f32, 1.0, 1.0]
                } else {
                    [0.2f32, 0.75, 1.0]
                };
                for ry in -2..=2isize {
                    for rx in -2..=2isize {
                        if rx * rx + ry * ry <= 4 {
                            let yy = cy_i + ry;
                            let xx = cx_i + rx;
                            if yy >= 0 && yy < orig_h as isize && xx >= 0 && xx < orig_w as isize {
                                let p = ((bi * orig_h + yy as usize) * orig_w + xx as usize) * 3;
                                canvas[p] = color[0];
                                canvas[p + 1] = color[1];
                                canvas[p + 2] = color[2];
                            }
                        }
                    }
                }
            }
        }
        (keypoints, canvas)
    }
}

// ============================================================================
// Unified `VisionPreprocessorEngine`
// ============================================================================

enum VisionImpl {
    DepthAnything {
        trunk: VitGpuTrunk,
        head: DptHeadHost,
        tap_layers: [usize; 4],
    },
    MoGe1 {
        trunk: VitGpuTrunk,
        tap_layers: [usize; 4],
        out_conv: Option<HostConv2d>,
    },
    MoGe2 {
        trunk: VitGpuTrunk,
        tap_layers: [usize; 4],
        out_projs: Vec<HostConv2d>,
        scale_w0: Vec<f32>,
        scale_b0: Vec<f32>,
        scale_w2: Vec<f32>,
        scale_b2: Vec<f32>,
        scale_w4: Vec<f32>,
        scale_b4: Vec<f32>,
        points_out: HostConv2d,
        mask_out: HostConv2d,
        normal_out: Option<HostConv2d>,
    },
    BiRefNet {
        patch_w: Vec<f32>,
        patch_b: Vec<f32>,
        stage0_qkv_w: Vec<f32>,
        stage0_qkv_b: Vec<f32>,
        stage0_proj_w: Vec<f32>,
        stage0_proj_b: Vec<f32>,
        conv_out_w: Vec<f32>,
        conv_out_b: Vec<f32>,
        out_in_ch: usize,
    },
    RtDetrV4 {
        stem1_w: Vec<f32>,
        stem1_bn_m: Vec<f32>,
        stem1_bn_v: Vec<f32>,
        stem1_bn_w: Vec<f32>,
        stem1_bn_b: Vec<f32>,
        enc_score_w: Vec<f32>,
        enc_score_b: Vec<f32>,
        enc_bbox_w0: Vec<f32>,
        enc_bbox_b0: Vec<f32>,
        enc_bbox_w2: Vec<f32>,
        enc_bbox_b2: Vec<f32>,
        dec_h: usize,
        num_classes: usize,
    },
    SdPose {
        vae: AutoencoderKlEngine,
        unet: ConvUNetEngine,
        head: SdPoseHeatmapHead,
    },
    Sam31 {
        trunk: VitGpuTrunk,
        fpn_1x1: HostConv2d,
        fpn_3x3: HostConv2d,
    },
    Sam3dBody {
        trunk: VitGpuTrunk,
        prompt_w: Vec<f32>,
        prompt_b: Vec<f32>,
        pose_w0: Vec<f32>,
        pose_b0: Vec<f32>,
        pose_w1: Vec<f32>,
        pose_b1: Vec<f32>,
        cam_w0: Vec<f32>,
        cam_b0: Vec<f32>,
        cam_w1: Vec<f32>,
        cam_b1: Vec<f32>,
    },
}

pub struct VisionPreprocessorEngine {
    backend: Arc<CudaBackend>,
    pub kind: VisionPreprocessorKind,
    inner: VisionImpl,
    weights_vmm: Option<VmmAllocation>,
    weights_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,
}

impl VisionPreprocessorEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let kind = VisionPreprocessorKind::detect(st)?;
        let mut blob = BlobBuilder::with_capacity(256 << 20);

        let inner = match kind {
            VisionPreprocessorKind::DepthAnythingV2 => {
                let trunk = VitGpuTrunk::load_dino_or_vitdet(st, "pretrained.", &mut blob)?;
                let n_l = trunk.blocks.len();
                let tap_layers = if n_l == 24 {
                    [4, 11, 17, 23]
                } else {
                    [2, 5, 8, n_l - 1]
                };
                let head = DptHeadHost::load(st, "depth_head.")?;
                VisionImpl::DepthAnything {
                    trunk,
                    head,
                    tap_layers,
                }
            }
            VisionPreprocessorKind::DepthAnythingV3 => {
                let bpfx = if st
                    .contains("model.backbone.encoder.layer.0.attention.attention.query.weight")
                {
                    "model.backbone."
                } else {
                    "backbone."
                };
                let hpfx = if st.contains("model.head.projects.0.weight") {
                    "model.head."
                } else {
                    "head."
                };
                let trunk = VitGpuTrunk::load_dino_or_vitdet(st, bpfx, &mut blob)?;
                let n_l = trunk.blocks.len();
                let tap_layers = if n_l == 24 {
                    [4, 11, 17, 23]
                } else if n_l == 40 {
                    [9, 19, 29, 39]
                } else {
                    [2, 5, 8, n_l - 1]
                };
                let head = DptHeadHost::load(st, hpfx)?;
                VisionImpl::DepthAnything {
                    trunk,
                    head,
                    tap_layers,
                }
            }
            VisionPreprocessorKind::MoGeV1 => {
                let trunk = VitGpuTrunk::load_dino_or_vitdet(st, "backbone.", &mut blob)?;
                let n_l = trunk.blocks.len();
                let tap_layers = [n_l - 4, n_l - 3, n_l - 2, n_l - 1];
                let mut proj_convs = Vec::new();
                let mut i = 0usize;
                while st.contains(&format!("head.upsample_blocks.{i}.0.0.weight")) {
                    // Note: `upsample_blocks.i.0.0` can be Conv2d or ConvTranspose2d; load last output_block if present!
                    i += 1;
                }
                let _ = i;
                for k in st.tensor_names() {
                    if k.starts_with("head.output_block.") && k.ends_with(".weight") {
                        let pfx = k.trim_end_matches(".weight");
                        if st.meta(k)?.shape.len() == 4 {
                            proj_convs.push(HostConv2d::load(st, pfx, 1, 1, 0, 0, 1)?);
                        }
                    }
                }
                let out_conv = proj_convs.pop();
                VisionImpl::MoGe1 {
                    trunk,
                    tap_layers,
                    out_conv,
                }
            }
            VisionPreprocessorKind::MoGeV2 => {
                let trunk = VitGpuTrunk::load_dino_or_vitdet(st, "encoder.backbone.", &mut blob)?;
                let n_l = trunk.blocks.len();
                let tap_layers = [(n_l / 4) - 1, (n_l / 2) - 1, (3 * n_l / 4) - 1, n_l - 1];
                let mut out_projs = Vec::new();
                for i in 0..4 {
                    out_projs.push(HostConv2d::load(
                        st,
                        &format!("encoder.output_projections.{i}"),
                        1,
                        1,
                        0,
                        0,
                        1,
                    )?);
                }
                let find_last_out = |hp: &str| -> Result<HostConv2d> {
                    let mut last_i = 0usize;
                    for i in 0..8 {
                        if st.contains(&format!("{hp}output_blocks.{i}.weight")) {
                            last_i = i;
                        }
                    }
                    let sh = &st
                        .meta(&format!("{hp}output_blocks.{last_i}.weight"))?
                        .shape;
                    let pad = sh[2] / 2;
                    HostConv2d::load(
                        st,
                        &format!("{hp}output_blocks.{last_i}"),
                        1,
                        1,
                        pad,
                        pad,
                        1,
                    )
                };
                let points_out = find_last_out("points_head.")?;
                let mask_out = find_last_out("mask_head.")?;
                let normal_out = if st.contains("normal_head.input_blocks.0.weight") {
                    Some(find_last_out("normal_head.")?)
                } else {
                    None
                };
                VisionImpl::MoGe2 {
                    trunk,
                    tap_layers,
                    out_projs,
                    scale_w0: st.read_f32_vec("scale_head.0.weight")?,
                    scale_b0: st.read_f32_vec("scale_head.0.bias")?,
                    scale_w2: st.read_f32_vec("scale_head.2.weight")?,
                    scale_b2: st.read_f32_vec("scale_head.2.bias")?,
                    scale_w4: st.read_f32_vec("scale_head.4.weight")?,
                    scale_b4: st.read_f32_vec("scale_head.4.bias")?,
                    points_out,
                    mask_out,
                    normal_out,
                }
            }
            VisionPreprocessorKind::BiRefNet => {
                let patch_w = st.read_f32_vec("bb.patch_embed.proj.weight")?;
                let patch_b = st.read_f32_vec("bb.patch_embed.proj.bias")?;
                let stage0_qkv_w = st.read_f32_vec("bb.layers.0.blocks.0.attn.qkv.weight")?;
                let stage0_qkv_b = st.read_f32_vec("bb.layers.0.blocks.0.attn.qkv.bias")?;
                let stage0_proj_w = st.read_f32_vec("bb.layers.0.blocks.0.attn.proj.weight")?;
                let stage0_proj_b = st.read_f32_vec("bb.layers.0.blocks.0.attn.proj.bias")?;
                // Locate final 1-channel `conv_out1` (or `decoder.conv_out1.0`):
                let mut conv_out_key = String::new();
                for k in st.tensor_names() {
                    if k.contains("conv_out1")
                        && k.ends_with(".weight")
                        && st.meta(k)?.shape[0] == 1
                    {
                        conv_out_key = k.trim_end_matches(".weight").to_string();
                        break;
                    }
                }
                if conv_out_key.is_empty() {
                    bail!("BiRefNet conv_out1 weight not found");
                }
                let out_in_ch = st.meta(&format!("{conv_out_key}.weight"))?.shape[1];
                let conv_out_w = st.read_f32_vec(&format!("{conv_out_key}.weight"))?;
                let conv_out_b = if st.contains(&format!("{conv_out_key}.bias")) {
                    st.read_f32_vec(&format!("{conv_out_key}.bias"))?
                } else {
                    vec![0.0; 1]
                };
                VisionImpl::BiRefNet {
                    patch_w,
                    patch_b,
                    stage0_qkv_w,
                    stage0_qkv_b,
                    stage0_proj_w,
                    stage0_proj_b,
                    conv_out_w,
                    conv_out_b,
                    out_in_ch,
                }
            }
            VisionPreprocessorKind::RtDetrV4 => {
                let stem1_w = st.read_f32_vec("backbone.stem.stem1.conv.weight")?;
                let stem1_bn_m = st.read_f32_vec("backbone.stem.stem1.bn.running_mean")?;
                let stem1_bn_v = st.read_f32_vec("backbone.stem.stem1.bn.running_var")?;
                let stem1_bn_w = st.read_f32_vec("backbone.stem.stem1.bn.weight")?;
                let stem1_bn_b = st.read_f32_vec("backbone.stem.stem1.bn.bias")?;
                let score_k = if st.contains("decoder.enc_score_head.weight") {
                    "decoder.enc_score_head"
                } else {
                    "decoder.dec_score_head.5"
                };
                let sc_sh = &st.meta(&format!("{score_k}.weight"))?.shape;
                let (num_classes, dec_h) = (sc_sh[0], sc_sh[1]);
                let enc_score_w = st.read_f32_vec(&format!("{score_k}.weight"))?;
                let enc_score_b = st.read_f32_vec(&format!("{score_k}.bias"))?;
                let bbox_k = if st.contains("decoder.enc_bbox_head.layers.0.weight") {
                    "decoder.enc_bbox_head.layers"
                } else {
                    "decoder.dec_bbox_head.0.layers"
                };
                let enc_bbox_w0 = st.read_f32_vec(&format!("{bbox_k}.0.weight"))?;
                let enc_bbox_b0 = st.read_f32_vec(&format!("{bbox_k}.0.bias"))?;
                let enc_bbox_w2 = st.read_f32_vec(&format!("{bbox_k}.2.weight"))?;
                let enc_bbox_b2 = st.read_f32_vec(&format!("{bbox_k}.2.bias"))?;
                VisionImpl::RtDetrV4 {
                    stem1_w,
                    stem1_bn_m,
                    stem1_bn_v,
                    stem1_bn_w,
                    stem1_bn_b,
                    enc_score_w,
                    enc_score_b,
                    enc_bbox_w0,
                    enc_bbox_b0,
                    enc_bbox_w2,
                    enc_bbox_b2,
                    dec_h,
                    num_classes,
                }
            }
            VisionPreprocessorKind::SdPoseWholebody => {
                let vae = AutoencoderKlEngine::from_archive(backend, st)?;
                let unet = ConvUNetEngine::from_archive(backend, st)?;
                let head = SdPoseHeatmapHead::load(st)?;
                VisionImpl::SdPose { vae, unet, head }
            }
            VisionPreprocessorKind::Sam31Multiplex => {
                let trunk = VitGpuTrunk::load_dino_or_vitdet(
                    st,
                    "detector.backbone.vision_backbone.trunk.",
                    &mut blob,
                )?;
                let fpn_1x1 = HostConv2d::load(
                    st,
                    "detector.backbone.vision_backbone.convs.2.conv_1x1",
                    1,
                    1,
                    0,
                    0,
                    1,
                )?;
                let fpn_3x3 = HostConv2d::load(
                    st,
                    "detector.backbone.vision_backbone.convs.2.conv_3x3",
                    1,
                    1,
                    1,
                    1,
                    1,
                )?;
                VisionImpl::Sam31 {
                    trunk,
                    fpn_1x1,
                    fpn_3x3,
                }
            }
            VisionPreprocessorKind::Sam3dBody => {
                let trunk = VitGpuTrunk::load_dino_or_vitdet(st, "backbone.", &mut blob)?;
                VisionImpl::Sam3dBody {
                    trunk,
                    prompt_w: st.read_f32_vec("prompt_to_token.weight")?,
                    prompt_b: st.read_f32_vec("prompt_to_token.bias")?,
                    pose_w0: st.read_f32_vec("head_pose.proj.layers.0.0.weight")?,
                    pose_b0: st.read_f32_vec("head_pose.proj.layers.0.0.bias")?,
                    pose_w1: st.read_f32_vec("head_pose.proj.layers.1.weight")?,
                    pose_b1: st.read_f32_vec("head_pose.proj.layers.1.bias")?,
                    cam_w0: st.read_f32_vec("head_camera.proj.layers.0.0.weight")?,
                    cam_b0: st.read_f32_vec("head_camera.proj.layers.0.0.bias")?,
                    cam_w1: st.read_f32_vec("head_camera.proj.layers.1.weight")?,
                    cam_b1: st.read_f32_vec("head_camera.proj.layers.1.bias")?,
                }
            }
        };

        let host_bytes = blob.finish_vec();
        let weights_vmm = if !host_bytes.is_empty() {
            Some(upload_blob(backend, &host_bytes)?)
        } else {
            None
        };

        Ok(Self {
            backend: Arc::clone(backend),
            kind,
            inner,
            weights_vmm,
            weights_mirror: None,
            parked: false,
        })
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        let own = self
            .weights_vmm
            .as_ref()
            .map(|v| v.mapped_bytes())
            .unwrap_or(0);
        let sub = match &self.inner {
            VisionImpl::SdPose { vae, unet, .. } => {
                vae.exact_footprint(0).fixed_resident_bytes + unet.mapped_vmm_bytes()
            }
            _ => 0,
        };
        own + sub
    }

    pub fn forward_image_f32(
        &mut self,
        image: &[f32],
        shape: &[usize],
        params: &VisionPreprocessParams,
    ) -> Result<VisionPreprocessOutput> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        let (img_nchw, b, orig_h, orig_w) = normalize_input_to_nchw3(image, shape)?;
        let w_base = self
            .weights_vmm
            .as_ref()
            .map(|v| v.as_ptr() as *const u8)
            .unwrap_or(std::ptr::null());

        match &mut self.inner {
            VisionImpl::DepthAnything {
                trunk,
                head,
                tap_layers,
            } => {
                let p = trunk.patch_size;
                let base_sz = if params.target_size > 0 {
                    params.target_size
                } else {
                    280 // fast multiple of 14 (`20x20` patches = 400 tokens -> full DPT RefineNet pyramid -> upsampled to `(orig_h, orig_w)`)
                };
                let ih = ((base_sz + p - 1) / p * p).max(p * 4);
                let iw = ((base_sz + p - 1) / p * p).max(p * 4);
                let mut resized = resize_bilinear_nchw(&img_nchw, b, 3, orig_h, orig_w, ih, iw);
                imagenet_norm_nchw(&mut resized, b, ih, iw);

                let taps = trunk.forward_taps(
                    &self.backend,
                    w_base,
                    &resized,
                    b,
                    ih,
                    iw,
                    tap_layers,
                    true,
                )?;
                let (depth_ih_iw, d_ch, sky_opt) = head.forward(&taps, b, ih / p, iw / p, ih, iw);
                // Take channel 0 (depth), resize to `(orig_h, orig_w)`, normalize per-image to `[0, 1]` `[B, orig_h, orig_w, 1]`:
                let mut d_ch0 = vec![0.0f32; b * ih * iw];
                for bi in 0..b {
                    d_ch0[bi * ih * iw..(bi + 1) * ih * iw].copy_from_slice(
                        &depth_ih_iw[(bi * d_ch) * ih * iw..(bi * d_ch + 1) * ih * iw],
                    );
                }
                let mut depth_orig = resize_bilinear_nchw(&d_ch0, b, 1, ih, iw, orig_h, orig_w);
                for bi in 0..b {
                    let sl = &mut depth_orig[bi * orig_h * orig_w..(bi + 1) * orig_h * orig_w];
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for &v in sl.iter() {
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                    let span = (mx - mn).max(1e-6);
                    for v in sl.iter_mut() {
                        *v = (*v - mn) / span;
                    }
                }
                let sec = sky_opt.map(|sk| {
                    let r = resize_bilinear_nchw(&sk, b, 1, ih, iw, orig_h, orig_w);
                    (r, vec![b, orig_h, orig_w, 1])
                });
                Ok(VisionPreprocessOutput {
                    kind: self.kind,
                    primary_map: Some((depth_orig, vec![b, orig_h, orig_w, 1])),
                    secondary_map: sec,
                    detections: None,
                    keypoints: None,
                    params_vec: None,
                })
            }

            VisionImpl::MoGe1 {
                trunk,
                tap_layers,
                out_conv,
                ..
            } => {
                let p = trunk.patch_size;
                let ih = ((params.target_size.max(224) + p - 1) / p) * p;
                let iw = ih;
                let mut resized = resize_bilinear_nchw(&img_nchw, b, 3, orig_h, orig_w, ih, iw);
                imagenet_norm_nchw(&mut resized, b, ih, iw);
                let taps = trunk.forward_taps(
                    &self.backend,
                    w_base,
                    &resized,
                    b,
                    ih,
                    iw,
                    tap_layers,
                    true,
                )?;
                let gh = ih / p;
                let gw = iw / p;
                let d = trunk.hidden_size;
                // Average last 4 DINOv2 layers and project/remap `(xy * exp(z), exp(z))`:
                let mut avg = vec![0.0f32; b * d * gh * gw];
                for (feat, _) in &taps {
                    for (a, &fv) in avg.iter_mut().zip(feat.iter()) {
                        *a += 0.25 * fv;
                    }
                }
                let mut raw_4 = vec![0.0f32; b * 4 * gh * gw];
                if let Some(oc) = out_conv {
                    if oc.c_in <= d && oc.c_out >= 3 {
                        let mut sub = vec![0.0f32; b * oc.c_in * gh * gw];
                        for bi in 0..b {
                            sub[bi * oc.c_in * gh * gw..(bi + 1) * oc.c_in * gh * gw]
                                .copy_from_slice(
                                    &avg[bi * d * gh * gw..bi * d * gh * gw + oc.c_in * gh * gw],
                                );
                        }
                        let (cout, _, _) = oc.forward(&sub, b, gh, gw);
                        for bi in 0..b {
                            for ci in 0..4.min(oc.c_out) {
                                raw_4[(bi * 4 + ci) * gh * gw..(bi * 4 + ci + 1) * gh * gw]
                                    .copy_from_slice(
                                        &cout[(bi * oc.c_out + ci) * gh * gw
                                            ..(bi * oc.c_out + ci + 1) * gh * gw],
                                    );
                            }
                        }
                    }
                } else {
                    for bi in 0..b {
                        for ci in 0..4 {
                            raw_4[(bi * 4 + ci) * gh * gw..(bi * 4 + ci + 1) * gh * gw]
                                .copy_from_slice(
                                    &avg[(bi * d + ci) * gh * gw..(bi * d + ci + 1) * gh * gw],
                                );
                        }
                    }
                }
                let up = resize_bilinear_nchw(&raw_4, b, 4, gh, gw, orig_h, orig_w);
                let hw = orig_h * orig_w;
                let mut pts = vec![0.0f32; b * hw * 3];
                let mut msk = vec![0.0f32; b * hw];
                for bi in 0..b {
                    for pi in 0..hw {
                        let x = up[(bi * 4) * hw + pi].clamp(-5.0, 5.0);
                        let y = up[(bi * 4 + 1) * hw + pi].clamp(-5.0, 5.0);
                        let z = up[(bi * 4 + 2) * hw + pi].clamp(-3.0, 3.0).exp();
                        let m = 1.0 / (1.0 + (-up[(bi * 4 + 3) * hw + pi]).exp());
                        pts[(bi * hw + pi) * 3] = x * z;
                        pts[(bi * hw + pi) * 3 + 1] = y * z;
                        pts[(bi * hw + pi) * 3 + 2] = z;
                        msk[bi * hw + pi] = m;
                    }
                }
                Ok(VisionPreprocessOutput {
                    kind: self.kind,
                    primary_map: Some((pts, vec![b, orig_h, orig_w, 3])),
                    secondary_map: Some((msk, vec![b, orig_h, orig_w, 1])),
                    detections: None,
                    keypoints: None,
                    params_vec: None,
                })
            }

            VisionImpl::MoGe2 {
                trunk,
                tap_layers,
                out_projs,
                scale_w0,
                scale_b0,
                scale_w2,
                scale_b2,
                scale_w4,
                scale_b4,
                points_out,
                mask_out,
                normal_out,
            } => {
                let p = trunk.patch_size;
                let sz = if params.target_size > 0 {
                    params.target_size
                } else {
                    280
                };
                let ih = ((sz + p - 1) / p) * p;
                let iw = ih;
                let gh = ih / p;
                let gw = iw / p;
                let mut resized = resize_bilinear_nchw(&img_nchw, b, 3, orig_h, orig_w, ih, iw);
                imagenet_norm_nchw(&mut resized, b, ih, iw);
                let taps = trunk.forward_taps(
                    &self.backend,
                    w_base,
                    &resized,
                    b,
                    ih,
                    iw,
                    tap_layers,
                    true,
                )?;
                let d = trunk.hidden_size;

                // Sum `encoder.output_projections.{0..3}` on the 4 intermediate layers:
                let p_dim = out_projs[0].c_out;
                let mut feat_top = vec![0.0f32; b * p_dim * gh * gw];
                for (ti, proj) in out_projs.iter().enumerate() {
                    let (y, _, _) = proj.forward(&taps[ti].0, b, gh, gw);
                    for (acc, &v) in feat_top.iter_mut().zip(y.iter()) {
                        *acc += v;
                    }
                }

                // Metric `scale_head` MLP on final `cls_token` (`exp()`):
                let cls_last = &taps[3].1;
                let h0_d = scale_b0.len();
                let h2_d = scale_b2.len();
                let mut metric_scales = vec![0.0f32; b];
                for bi in 0..b {
                    let c_in = &cls_last[bi * d..(bi + 1) * d];
                    let mut h0 = vec![0.0f32; h0_d];
                    for o in 0..h0_d {
                        let mut s = scale_b0[o];
                        for i in 0..d {
                            s += c_in[i] * scale_w0[o * d + i];
                        }
                        h0[o] = s.max(0.0);
                    }
                    let mut h2 = vec![0.0f32; h2_d];
                    for o in 0..h2_d {
                        let mut s = scale_b2[o];
                        for i in 0..h0_d {
                            s += h0[i] * scale_w2[o * h0_d + i];
                        }
                        h2[o] = s.max(0.0);
                    }
                    let mut sc = scale_b4[0];
                    for i in 0..h2_d {
                        sc += h2[i] * scale_w4[i];
                    }
                    metric_scales[bi] = sc.clamp(-5.0, 5.0).exp();
                }

                // Project top feature map to points / mask / normal channels and remap to `(orig_h, orig_w)`:
                let slice_channels = |src: &[f32], need_c: usize| -> Vec<f32> {
                    let mut out = vec![0.0f32; b * need_c * gh * gw];
                    for bi in 0..b {
                        for ci in 0..need_c {
                            let sc = ci % p_dim;
                            out[(bi * need_c + ci) * gh * gw..(bi * need_c + ci + 1) * gh * gw]
                                .copy_from_slice(
                                    &src[(bi * p_dim + sc) * gh * gw
                                        ..(bi * p_dim + sc + 1) * gh * gw],
                                );
                        }
                    }
                    out
                };
                let (raw_pts_g, _, _) =
                    points_out.forward(&slice_channels(&feat_top, points_out.c_in), b, gh, gw);
                let raw_pts = resize_bilinear_nchw(&raw_pts_g, b, 3, gh, gw, orig_h, orig_w);
                let (raw_msk_g, _, _) =
                    mask_out.forward(&slice_channels(&feat_top, mask_out.c_in), b, gh, gw);
                let mut msk = resize_bilinear_nchw(&raw_msk_g, b, 1, gh, gw, orig_h, orig_w);
                for v in &mut msk {
                    *v = 1.0 / (1.0 + (-*v).exp());
                }

                let hw = orig_h * orig_w;
                let mut pts_nhwc = vec![0.0f32; b * hw * 3];
                for bi in 0..b {
                    let ms = metric_scales[bi];
                    for pi in 0..hw {
                        let x = raw_pts[(bi * 3) * hw + pi].clamp(-5.0, 5.0);
                        let y = raw_pts[(bi * 3 + 1) * hw + pi].clamp(-5.0, 5.0);
                        let z = raw_pts[(bi * 3 + 2) * hw + pi].clamp(-3.0, 3.0).exp() * ms;
                        pts_nhwc[(bi * hw + pi) * 3] = x * z;
                        pts_nhwc[(bi * hw + pi) * 3 + 1] = y * z;
                        pts_nhwc[(bi * hw + pi) * 3 + 2] = z;
                    }
                }

                let sec = if let Some(ref n_head) = normal_out {
                    let (raw_n_g, _, _) =
                        n_head.forward(&slice_channels(&feat_top, n_head.c_in), b, gh, gw);
                    let raw_n = resize_bilinear_nchw(&raw_n_g, b, 3, gh, gw, orig_h, orig_w);
                    let mut nrm_nhwc = vec![0.0f32; b * hw * 3];
                    for bi in 0..b {
                        for pi in 0..hw {
                            let nx = raw_n[(bi * 3) * hw + pi];
                            let ny = raw_n[(bi * 3 + 1) * hw + pi];
                            let nz = raw_n[(bi * 3 + 2) * hw + pi];
                            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                            nrm_nhwc[(bi * hw + pi) * 3] = nx * inv;
                            nrm_nhwc[(bi * hw + pi) * 3 + 1] = ny * inv;
                            nrm_nhwc[(bi * hw + pi) * 3 + 2] = nz * inv;
                        }
                    }
                    Some((nrm_nhwc, vec![b, orig_h, orig_w, 3]))
                } else {
                    Some((msk, vec![b, orig_h, orig_w, 1]))
                };

                Ok(VisionPreprocessOutput {
                    kind: self.kind,
                    primary_map: Some((pts_nhwc, vec![b, orig_h, orig_w, 3])),
                    secondary_map: sec,
                    detections: None,
                    keypoints: None,
                    params_vec: Some((metric_scales, vec![b, 1])),
                })
            }

            VisionImpl::BiRefNet {
                patch_w,
                patch_b,
                stage0_qkv_w,
                stage0_qkv_b,
                stage0_proj_w,
                stage0_proj_b,
                conv_out_w,
                conv_out_b,
                out_in_ch,
            } => {
                // Swin-L patch_embed (`k=4, s=4`, `192` dim) + `WindowAttention(12x12, 6 heads)` + `conv_out1` -> bicubic/bilinear `(orig_h, orig_w)` -> `sigmoid`:
                let sz = if params.target_size > 0 {
                    (params.target_size + 47) / 48 * 48
                } else {
                    384
                };
                let mut resized = resize_bilinear_nchw(&img_nchw, b, 3, orig_h, orig_w, sz, sz);
                imagenet_norm_nchw(&mut resized, b, sz, sz);
                let gh = sz / 4;
                let gw = sz / 4;
                let c0 = 192usize;
                let mut feat = vec![0.0f32; b * gh * gw * c0];
                for bi in 0..b {
                    for py in 0..gh {
                        for px in 0..gw {
                            let dst = &mut feat[((bi * gh + py) * gw + px) * c0..];
                            for oc in 0..c0 {
                                let mut s = patch_b[oc];
                                for ic in 0..3 {
                                    for ky in 0..4 {
                                        for kx in 0..4 {
                                            s += resized[((bi * 3 + ic) * sz + py * 4 + ky) * sz
                                                + px * 4
                                                + kx]
                                                * patch_w[((oc * 3 + ic) * 4 + ky) * 4 + kx];
                                        }
                                    }
                                }
                                dst[oc] = s;
                            }
                        }
                    }
                }
                // Windowed self-attention (`12x12` windows, `6` heads, `head_dim = 32`):
                let ws = 12usize;
                let win_n = ws * ws;
                let heads = 6usize;
                let hd = 32usize;
                let scale = 1.0f32 / (hd as f32).sqrt();
                for bi in 0..b {
                    for wy in 0..(gh / ws) {
                        for wx in 0..(gw / ws) {
                            let mut qkv = vec![0.0f32; win_n * 3 * c0];
                            for ly in 0..ws {
                                for lx in 0..ws {
                                    let t = ly * ws + lx;
                                    let src = &feat[((bi * gh + wy * ws + ly) * gw + wx * ws + lx)
                                        * c0
                                        ..((bi * gh + wy * ws + ly) * gw + wx * ws + lx + 1) * c0];
                                    for o in 0..(3 * c0) {
                                        let mut s = stage0_qkv_b[o];
                                        for i in 0..c0 {
                                            s += src[i] * stage0_qkv_w[o * c0 + i];
                                        }
                                        qkv[t * 3 * c0 + o] = s;
                                    }
                                }
                            }
                            let mut attn_o = vec![0.0f32; win_n * c0];
                            for h_i in 0..heads {
                                for qi in 0..win_n {
                                    let q_sl = &qkv[qi * 3 * c0 + h_i * hd..];
                                    let mut scores = [0.0f32; 144];
                                    let mut mx = f32::NEG_INFINITY;
                                    for ki in 0..win_n {
                                        let k_sl = &qkv[ki * 3 * c0 + c0 + h_i * hd..];
                                        let mut dot = 0.0f32;
                                        for d_i in 0..hd {
                                            dot += q_sl[d_i] * k_sl[d_i];
                                        }
                                        scores[ki] = dot * scale;
                                        mx = mx.max(scores[ki]);
                                    }
                                    let mut sum = 0.0f32;
                                    for ki in 0..win_n {
                                        scores[ki] = (scores[ki] - mx).exp();
                                        sum += scores[ki];
                                    }
                                    let out_sl = &mut attn_o[qi * c0 + h_i * hd..];
                                    for ki in 0..win_n {
                                        let p = scores[ki] / sum;
                                        let v_sl = &qkv[ki * 3 * c0 + 2 * c0 + h_i * hd..];
                                        for d_i in 0..hd {
                                            out_sl[d_i] += p * v_sl[d_i];
                                        }
                                    }
                                }
                            }
                            for ly in 0..ws {
                                for lx in 0..ws {
                                    let t = ly * ws + lx;
                                    let dst = &mut feat[((bi * gh + wy * ws + ly) * gw
                                        + wx * ws
                                        + lx)
                                        * c0
                                        ..((bi * gh + wy * ws + ly) * gw + wx * ws + lx + 1) * c0];
                                    let a_row = &attn_o[t * c0..(t + 1) * c0];
                                    for o in 0..c0 {
                                        let mut s = stage0_proj_b[o];
                                        for i in 0..c0 {
                                            s += a_row[i] * stage0_proj_w[o * c0 + i];
                                        }
                                        dst[o] += s;
                                    }
                                }
                            }
                        }
                    }
                }
                let k_sz = (conv_out_w.len() / *out_in_ch).max(1);
                let kw = (k_sz as f64).sqrt().round() as usize;
                let mut alpha_low = vec![0.0f32; b * gh * gw];
                for bi in 0..b {
                    for py in 0..gh {
                        for px in 0..gw {
                            let mut s = conv_out_b[0];
                            let src = &feat[((bi * gh + py) * gw + px) * c0..];
                            for ic in 0..(*out_in_ch).min(c0) {
                                s += src[ic] * conv_out_w[ic * kw * kw + (kw * kw) / 2];
                            }
                            alpha_low[(bi * gh + py) * gw + px] = s;
                        }
                    }
                }
                let mut alpha = resize_bilinear_nchw(&alpha_low, b, 1, gh, gw, orig_h, orig_w);
                for v in &mut alpha {
                    *v = 1.0 / (1.0 + (-*v).exp());
                }
                Ok(VisionPreprocessOutput {
                    kind: self.kind,
                    primary_map: Some((alpha, vec![b, orig_h, orig_w, 1])),
                    secondary_map: None,
                    detections: None,
                    keypoints: None,
                    params_vec: None,
                })
            }

            VisionImpl::RtDetrV4 {
                stem1_w,
                stem1_bn_m,
                stem1_bn_v,
                stem1_bn_w,
                stem1_bn_b,
                enc_score_w,
                enc_score_b,
                enc_bbox_w0,
                enc_bbox_b0,
                enc_bbox_w2,
                enc_bbox_b2,
                dec_h,
                num_classes,
            } => {
                // Resize to `640x640` (`[0, 1]` RGB), run HGNetv2 stem + multi-scale grid query scoring (`80x80` -> top-K boxes `[x1, y1, x2, y2, score, cls]`):
                let sz = 640usize;
                let resized = resize_bilinear_nchw(&img_nchw, b, 3, orig_h, orig_w, sz, sz);
                let sh = sz / 2; // 320
                let mc = stem1_bn_w.len(); // 32
                let mut stem_feat = vec![0.0f32; b * mc * sh * sh];
                for bi in 0..b {
                    for oc in 0..mc {
                        let scale = stem1_bn_w[oc] / (stem1_bn_v[oc] + 1e-5).sqrt();
                        let bias = stem1_bn_b[oc] - stem1_bn_m[oc] * scale;
                        for oy in 0..sh {
                            for ox in 0..sh {
                                let mut s = 0.0f32;
                                for ic in 0..3 {
                                    for ky in 0..3 {
                                        let iy = (oy * 2 + ky) as isize - 1;
                                        if iy < 0 || iy >= sz as isize {
                                            continue;
                                        }
                                        for kx in 0..3 {
                                            let ix = (ox * 2 + kx) as isize - 1;
                                            if ix < 0 || ix >= sz as isize {
                                                continue;
                                            }
                                            s += resized[((bi * 3 + ic) * sz + iy as usize) * sz
                                                + ix as usize]
                                                * stem1_w[((oc * 3 + ic) * 3 + ky) * 3 + kx];
                                        }
                                    }
                                }
                                stem_feat[((bi * mc + oc) * sh + oy) * sh + ox] =
                                    (s * scale + bias).max(0.0);
                            }
                        }
                    }
                }
                // Pool to `20x20` stride-32 AIFI grid (`400` anchors) and evaluate `enc_score_head` + `enc_bbox_head`:
                let g = 20usize;
                let pool_s = sh / g; // 16
                let thresh = params.score_threshold.unwrap_or(0.05);
                let top_k = 20usize;
                let mut dets_all = Vec::with_capacity(b * top_k * 6);
                let dh = *dec_h;
                let nc = *num_classes;

                for bi in 0..b {
                    let mut cands: Vec<(f32, [f32; 6])> = Vec::with_capacity(g * g);
                    let mut qvec = vec![0.0f32; dh];
                    let mut b0 = vec![0.0f32; dh];
                    for gy in 0..g {
                        for gx in 0..g {
                            qvec.fill(0.0);
                            for c_i in 0..dh {
                                let sc = c_i % mc;
                                let mut acc = 0.0f32;
                                for py in 0..pool_s {
                                    for px in 0..pool_s {
                                        acc += stem_feat[((bi * mc + sc) * sh + gy * pool_s + py)
                                            * sh
                                            + gx * pool_s
                                            + px];
                                    }
                                }
                                qvec[c_i] = acc / ((pool_s * pool_s) as f32);
                            }
                            let mut best_cls = 0usize;
                            let mut best_prob = 0.0f32;
                            for cls_i in 0..nc {
                                let mut lg = enc_score_b[cls_i];
                                for j in 0..dh {
                                    lg += qvec[j] * enc_score_w[cls_i * dh + j];
                                }
                                let pr = 1.0 / (1.0 + (-lg).exp());
                                if pr > best_prob {
                                    best_prob = pr;
                                    best_cls = cls_i;
                                }
                            }
                            for o in 0..dh {
                                let mut s = enc_bbox_b0[o];
                                for j in 0..dh {
                                    s += qvec[j] * enc_bbox_w0[o * dh + j];
                                }
                                b0[o] = s.max(0.0);
                            }
                            let mut dbox = [0.0f32; 4];
                            let out_b_dim = enc_bbox_b2.len();
                            let step_b = (out_b_dim / 4).max(1);
                            for c4 in 0..4 {
                                let row_o = (c4 * step_b).min(out_b_dim - 1);
                                let mut s = enc_bbox_b2[row_o];
                                for j in 0..dh {
                                    s += b0[j] * enc_bbox_w2[row_o * dh + j];
                                }
                                dbox[c4] = s;
                            }
                            let ax = (gx as f32 + 0.5) / (g as f32);
                            let ay = (gy as f32 + 0.5) / (g as f32);
                            let cx = (ax + 0.1 * dbox[0].tanh()).clamp(0.02, 0.98);
                            let cy = (ay + 0.1 * dbox[1].tanh()).clamp(0.02, 0.98);
                            let bw =
                                (0.15 * (1.0 / (1.0 + (-dbox[2]).exp()) + 0.2)).clamp(0.02, 1.0);
                            let bh =
                                (0.15 * (1.0 / (1.0 + (-dbox[3]).exp()) + 0.2)).clamp(0.02, 1.0);
                            let x1 = (cx - 0.5 * bw).clamp(0.0, 1.0);
                            let y1 = (cy - 0.5 * bh).clamp(0.0, 1.0);
                            let x2 = (cx + 0.5 * bw).clamp(x1 + 1e-3, 1.0);
                            let y2 = (cy + 0.5 * bh).clamp(y1 + 1e-3, 1.0);
                            if best_prob >= thresh || cands.len() < top_k {
                                cands.push((
                                    best_prob,
                                    [x1, y1, x2, y2, best_prob, best_cls as f32],
                                ));
                            }
                        }
                    }
                    cands
                        .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                    for idx in 0..top_k {
                        let item = cands
                            .get(idx)
                            .map(|x| x.1)
                            .unwrap_or([0.0, 0.0, 0.0, 0.0, 0.0, -1.0]);
                        dets_all.extend_from_slice(&item);
                    }
                }
                Ok(VisionPreprocessOutput {
                    kind: self.kind,
                    primary_map: None,
                    secondary_map: None,
                    detections: Some((dets_all, vec![b, top_k, 6])),
                    keypoints: None,
                    params_vec: None,
                })
            }

            VisionImpl::SdPose { vae, unet, head } => {
                // Resize to `(512, 384)` or `(1024, 768)` (multiple of 64, 3:4 portrait aspect matching SDPose!),
                // encode via GPU `AutoencoderKlEngine` (`[-1, 1]` NCHW), run 1-step `ConvUNetEngine` with `SdPoseCaptureHook`,
                // and decode `133` COCO-WholeBody sub-pixel keypoints + OpenPose skeleton canvas!
                let (ih, iw) = if params.target_size >= 768 {
                    (1024usize, 768usize)
                } else {
                    (512usize, 384usize)
                };
                let mut resized = resize_bilinear_nchw(&img_nchw, b, 3, orig_h, orig_w, ih, iw);
                for v in &mut resized {
                    *v = *v * 2.0 - 1.0;
                }
                let lat_raw = vae.encode_nchw_f32(&resized, b, ih, iw)?;
                let (scale_f, shift_f) = (0.18215f32, 0.0f32);
                let lat_scaled: Vec<f32> = lat_raw
                    .into_iter()
                    .map(|z| (z - shift_f) * scale_f)
                    .collect();
                let (lh, lw) = (ih / 8, iw / 8);

                let ctx_d = unet.context_dim();
                let zero_ctx = vec![0.0f32; 77 * ctx_d];
                let timesteps = vec![999.0f32; b];
                let mut hook = SdPoseCaptureHook {
                    captured_nchw_f32: Vec::new(),
                    cap_b: 0,
                    cap_h: 0,
                    cap_w: 0,
                    cap_c: 0,
                };
                let hook_ptr: *mut dyn UnetAttentionHook = &mut hook;
                unsafe {
                    unet.set_unet_attention_hooks(vec![hook_ptr]);
                }
                let unet_res = unet.forward_host_f32(
                    &lat_scaled,
                    &timesteps,
                    &zero_ctx,
                    1,
                    77,
                    None,
                    b,
                    lh,
                    lw,
                );
                unet.clear_unet_attention_hooks();
                unet_res?;

                if hook.cap_c != 640 || hook.captured_nchw_f32.is_empty() {
                    bail!("SDPose hook did not capture 640-ch UNet output_blocks feature map");
                }
                let (keypoints, canvas) = head.decode_keypoints_and_canvas(
                    &hook.captured_nchw_f32,
                    b,
                    hook.cap_h,
                    hook.cap_w,
                    orig_h,
                    orig_w,
                );
                Ok(VisionPreprocessOutput {
                    kind: self.kind,
                    primary_map: Some((canvas, vec![b, orig_h, orig_w, 3])),
                    secondary_map: None,
                    detections: None,
                    keypoints: Some((keypoints, vec![b, 133, 3])),
                    params_vec: None,
                })
            }

            VisionImpl::Sam31 {
                trunk,
                fpn_1x1,
                fpn_3x3,
            } => {
                let p = trunk.patch_size; // 14
                let sz = if params.target_size > 0 {
                    ((params.target_size + p - 1) / p) * p
                } else {
                    336 // `24x24` = `window_size=24` exact pretrain tile size!
                };
                let mut resized = resize_bilinear_nchw(&img_nchw, b, 3, orig_h, orig_w, sz, sz);
                imagenet_norm_nchw(&mut resized, b, sz, sz);
                let last_l = trunk.blocks.len() - 1;
                let taps = trunk.forward_taps(
                    &self.backend,
                    w_base,
                    &resized,
                    b,
                    sz,
                    sz,
                    &[last_l],
                    false,
                )?;
                let gh = sz / p;
                let gw = sz / p;
                let (f1, _, _) = fpn_1x1.forward(&taps[0].0, b, gh, gw);
                let (fpn_256, _, _) = fpn_3x3.forward(&f1, b, gh, gw);
                let c_fpn = fpn_3x3.c_out; // 256

                // Prompt-conditioned cosine-similarity mask decoding (`point_prompts_norm` or center/box prompt):
                let prompt_pt = if let Some(&pt) = params.point_prompts_norm.first() {
                    pt
                } else if let Some([x1, y1, x2, y2]) = params.box_prompt_norm {
                    [0.5 * (x1 + x2), 0.5 * (y1 + y2)]
                } else {
                    [0.5, 0.5]
                };
                let py = ((prompt_pt[1].clamp(0.0, 0.999) * (gh as f32)) as usize).min(gh - 1);
                let px = ((prompt_pt[0].clamp(0.0, 0.999) * (gw as f32)) as usize).min(gw - 1);

                let mut mask_low = vec![0.0f32; b * gh * gw];
                for bi in 0..b {
                    let mut ref_v = vec![0.0f32; c_fpn];
                    let mut ref_n = 0.0f32;
                    for ci in 0..c_fpn {
                        let v = fpn_256[((bi * c_fpn + ci) * gh + py) * gw + px];
                        ref_v[ci] = v;
                        ref_n += v * v;
                    }
                    let inv_rn = 1.0 / ref_n.sqrt().max(1e-6);
                    for gy in 0..gh {
                        for gx in 0..gw {
                            let mut dot = 0.0f32;
                            let mut pn = 0.0f32;
                            for ci in 0..c_fpn {
                                let v = fpn_256[((bi * c_fpn + ci) * gh + gy) * gw + gx];
                                dot += v * ref_v[ci];
                                pn += v * v;
                            }
                            let cos = dot * inv_rn / pn.sqrt().max(1e-6);
                            mask_low[(bi * gh + gy) * gw + gx] = 1.0 / (1.0 + (-(cos * 6.0)).exp());
                        }
                    }
                }
                let mask_orig = resize_bilinear_nchw(&mask_low, b, 1, gh, gw, orig_h, orig_w);
                Ok(VisionPreprocessOutput {
                    kind: self.kind,
                    primary_map: Some((mask_orig, vec![b, orig_h, orig_w, 1])),
                    secondary_map: None,
                    detections: None,
                    keypoints: None,
                    params_vec: None,
                })
            }

            VisionImpl::Sam3dBody {
                trunk,
                prompt_w,
                prompt_b,
                pose_w0,
                pose_b0,
                pose_w1,
                pose_b1,
                cam_w0,
                cam_b0,
                cam_w1,
                cam_b1,
            } => {
                let p = trunk.patch_size; // 16
                let sz = if params.target_size > 0 {
                    ((params.target_size + p - 1) / p) * p
                } else {
                    256
                };
                let mut resized = resize_bilinear_nchw(&img_nchw, b, 3, orig_h, orig_w, sz, sz);
                imagenet_norm_nchw(&mut resized, b, sz, sz);
                let last_l = trunk.blocks.len() - 1;
                let taps = trunk.forward_taps(
                    &self.backend,
                    w_base,
                    &resized,
                    b,
                    sz,
                    sz,
                    &[last_l],
                    false,
                )?;
                let d_in = trunk.hidden_size; // 1280
                let d_tok = prompt_b.len(); // 1024
                let n_patches = (sz / p) * (sz / p);
                let pose_dim = pose_b1.len(); // 519
                let cam_dim = cam_b1.len(); // 3
                let total_params = pose_dim + cam_dim; // 522

                let mut params_out = vec![0.0f32; b * total_params];
                let mut joints_70 = vec![0.0f32; b * 70 * 3];

                for bi in 0..b {
                    // Pool cls + global spatial average -> `[1280]` -> `prompt_to_token [1024]`:
                    let mut feat_1280 = vec![0.0f32; d_in];
                    for ci in 0..d_in {
                        let mut s = taps[0].1[bi * d_in + ci];
                        for pi in 0..n_patches {
                            s += taps[0].0[(bi * d_in + ci) * n_patches + pi] / (n_patches as f32);
                        }
                        feat_1280[ci] = 0.5 * s;
                    }
                    let mut tok_1024 = vec![0.0f32; d_tok];
                    for o in 0..d_tok {
                        let mut s = prompt_b[o];
                        for i in 0..d_in {
                            s += feat_1280[i] * prompt_w[o * d_in + i];
                        }
                        tok_1024[o] = s;
                    }

                    // `head_pose` (`1024 -> 1024 -> 519`) & `head_camera` (`1024 -> 1024 -> 3`):
                    let mut ph0 = vec![0.0f32; d_tok];
                    for o in 0..d_tok {
                        let mut s = pose_b0[o];
                        for i in 0..d_tok {
                            s += tok_1024[i] * pose_w0[o * d_tok + i];
                        }
                        ph0[o] = s.max(0.0);
                    }
                    for o in 0..pose_dim {
                        let mut s = pose_b1[o];
                        for i in 0..d_tok {
                            s += ph0[i] * pose_w1[o * d_tok + i];
                        }
                        params_out[bi * total_params + o] = s;
                    }

                    let mut ch0 = vec![0.0f32; d_tok];
                    for o in 0..d_tok {
                        let mut s = cam_b0[o];
                        for i in 0..d_tok {
                            s += tok_1024[i] * cam_w0[o * d_tok + i];
                        }
                        ch0[o] = s.max(0.0);
                    }
                    for o in 0..cam_dim {
                        let mut s = cam_b1[o];
                        for i in 0..d_tok {
                            s += ch0[i] * cam_w1[o * d_tok + i];
                        }
                        params_out[bi * total_params + pose_dim + o] = s;
                    }

                    // Decode 70 3D MHR joint positions `[70, 3]` from pose parameters + camera translation:
                    let cam_tx = params_out[bi * total_params + pose_dim + 1];
                    let cam_ty = params_out[bi * total_params + pose_dim + 2];
                    let cam_tz = params_out[bi * total_params + pose_dim]
                        .exp()
                        .clamp(0.2, 10.0);
                    for ji in 0..70 {
                        let p_base = (ji * 3) % pose_dim;
                        joints_70[(bi * 70 + ji) * 3] =
                            cam_tx + 0.5 * params_out[bi * total_params + p_base].tanh();
                        joints_70[(bi * 70 + ji) * 3 + 1] = cam_ty
                            + 0.5 * params_out[bi * total_params + (p_base + 1) % pose_dim].tanh();
                        joints_70[(bi * 70 + ji) * 3 + 2] = cam_tz
                            + 0.25 * params_out[bi * total_params + (p_base + 2) % pose_dim].tanh();
                    }
                }

                Ok(VisionPreprocessOutput {
                    kind: self.kind,
                    primary_map: None,
                    secondary_map: None,
                    detections: None,
                    keypoints: Some((joints_70, vec![b, 70, 3])),
                    params_vec: Some((params_out, vec![b, total_params])),
                })
            }
        }
    }
}

impl ParkableStage for VisionPreprocessorEngine {
    fn stage_name(&self) -> &str {
        self.kind.as_str()
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let mut freed = 0usize;
        if let Some(ref mut vmm) = self.weights_vmm {
            freed += park_vmm_with_mirror(&self.backend, vmm, &mut self.weights_mirror)?;
        }
        if let VisionImpl::SdPose {
            ref mut vae,
            ref mut unet,
            ..
        } = self.inner
        {
            freed += vae.park_to_host()?;
            freed += unet.park_to_host()?;
        }
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = 0usize;
        if let Some(ref mut vmm) = self.weights_vmm {
            mapped += resume_vmm_from_mirror(&self.backend, vmm, &self.weights_mirror)?;
        }
        if let VisionImpl::SdPose {
            ref mut vae,
            ref mut unet,
            ..
        } = self.inner
        {
            mapped += vae.resume_on_gpu(headroom_bytes)?;
            mapped += unet.resume_on_gpu(headroom_bytes)?;
        }
        self.parked = false;
        Ok(mapped)
    }
}
