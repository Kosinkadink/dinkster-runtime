//! Unified `DiffusionModel` Trait, Auto-Detecting Checkpoint Loader (`load_any_diffusion_model`),
//! and Blanket Multi-GPU Workgroup (`UniversalMultiGpuEngine`).
//!
//! Closes Seam 2 so every diffusion family (`Flux.1`, `Flux.2`, `Chroma`, `NextDiT` (`Z-Image`,
//! `Lumina2`, `OmniGen2`), `Qwen-Image`, `Wan 2.1/2.2/VACE`, and `ConvUNet` (`SD1.5`, `SDXL`))
//! inherits:
//! 1. One auto-detecting loader over `.safetensors`, `.ckpt`/`.pt`/`.pth`, and `.gguf` archives.
//! 2. Zero-copy device pointer execution (`forward_raw_device` for `CUDA IPC` & GPU pipelines)
//!    with FNV-1a-cached BF16 conditioning VMM buffers (`0` per-step conditioning uploads).
//! 3. Exact `ModelSampling` (`CONST`, `DiscreteFlow(1000)`, `DiscreteEPS`) `sigma -> velocity`
//!    normalization so `CFGGuider` and `PersistentDiffusionWorkgroup` drive every family identically.
//! 4. Blanket Multi-GPU (`Auto`, `Guidance` split-CFG, and `Window` MultiDiffusion/context-window
//!    scatter-gather across `2..=8` GPUs) with zero per-family Multi-GPU wrapper structs.

use crate::{
    controlnet::{FluxControlNetEngine, QwenImageControlNetEngine, UnetControlNetEngine},
    dit_control::{
        MiniMaxH3FunControlEngine, NextDiTFunControlEngine, QwenImageDiffSynthBlockWiseEngine,
        QwenImageFunControlEngine, WanUni3CControlEngine,
    },
    flux::FluxEngine,
    ltx2::{Ltx2AvModel, LTX2_A_CH, LTX2_A_DIM, LTX2_A_FREQ, LTX2_NUM_LAYERS, LTX2_V_DIM, LTX2_V_IN_CH},
    minimax_h3::{H3Conditioning, MiniMaxH3ControlHook, MiniMaxH3Model},
    nextdit::{NextDiTControlHook, NextDiTEngine},
    qwen_image::{QwenBlockWiseControlHook, QwenImageEngine},
    structural_concat::{
        build_wan_start_end_subframe_mask_f32, build_wan_vace_context_f32,
        FluxStructuralConcatRunner, WanStructuralConcatRunner,
    },
    unet::{ConvUNetEngine, UnetAttentionHook},
    unet_control_ext::{
        ControlLLLiteUnetEngine, T2IAdapterEngine, T2IAdapterResidualSlots,
    },
    vision_encoders::{
        FluxReduxProjector, IpAdapterEngine, ReferenceOnlyEngine, ReferenceOnlyMode,
        UsoStyleProjector, VisionEncoderEngine,
    },
    wan::WanEngine,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, VmmAllocation};
use dinkster_nn::{
    adapter_hooks::AdapterHookSpec,
    control_slots::{
        wan_process_latent_in_inplace, ControlMaskVolume, ControlScheduleDeviceTable,
        ControlSlotEnvelope,
    },
    orchestrator::ParkableStage,
    runtime_ext::AttentionConfig,
    window_plan::{Canonical5DShape, CompositeWindowPlan, FamilyMediaDescriptor, JointWindow, WindowPlanLayer},
};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::{
    multigpu::{MultiGpuDiffusionMode, MultiGpuRankEvaluator, PersistentDiffusionWorkgroup},
    CFGGuider, DiffusionVelocityModel, GuiderSampleResult, LatentGeometry, SamplerKind,
    SecondaryStreamMapping,
};
use half::bf16;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffusionFamilyKind {
    Flux1,
    Flux2,
    Chroma,
    NextDiT,
    QwenImage,
    Wan,
    ConvUNet,
    MiniMaxH3,
    Ltx2,
}

impl DiffusionFamilyKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Flux1 => "flux1",
            Self::Flux2 => "flux2",
            Self::Chroma => "chroma",
            Self::NextDiT => "nextdit",
            Self::QwenImage => "qwen_image",
            Self::Wan => "wan",
            Self::ConvUNet => "conv_unet",
            Self::MiniMaxH3 => "minimax_h3",
            Self::Ltx2 => "ltx2",
        }
    }

    pub fn is_video_3d(self) -> bool {
        matches!(self, Self::Wan | Self::MiniMaxH3 | Self::Ltx2)
    }
}

/// Canonical `[B, C, F, H, W]` latent tensor shape (`F == 1` for 2D `[B, C, H, W]` image models).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiffusionTensorShape {
    pub b: usize,
    pub c: usize,
    pub f: usize,
    pub h: usize,
    pub w: usize,
}

impl DiffusionTensorShape {
    pub fn bchw(b: usize, c: usize, h: usize, w: usize) -> Self {
        Self { b, c, f: 1, h, w }
    }

    pub fn bcfhw(b: usize, c: usize, f: usize, h: usize, w: usize) -> Self {
        Self { b, c, f, h, w }
    }

    pub fn from_dims(dims: &[usize]) -> Result<Self> {
        match dims {
            &[b, c, h, w] => Ok(Self { b, c, f: 1, h, w }),
            &[b, c, f, h, w] => Ok(Self { b, c, f, h, w }),
            other => bail!(
                "Expected 4D [B, C, H, W] or 5D [B, C, F, H, W] latent shape, got {:?}",
                other
            ),
        }
    }

    pub fn to_vec_dims(self, prefer_4d_if_f1: bool) -> Vec<usize> {
        if prefer_4d_if_f1 && self.f == 1 {
            vec![self.b, self.c, self.h, self.w]
        } else {
            vec![self.b, self.c, self.f, self.h, self.w]
        }
    }

    pub fn numel(self) -> usize {
        self.b * self.c * self.f * self.h * self.w
    }

    pub fn to_canonical_5d(self, family: DiffusionFamilyKind) -> Canonical5DShape {
        match family {
            DiffusionFamilyKind::ConvUNet if self.f > 1 && self.b == 1 => {
                Canonical5DShape::fchw(self.f, self.c, self.h, self.w)
            }
            DiffusionFamilyKind::Wan
            | DiffusionFamilyKind::MiniMaxH3
            | DiffusionFamilyKind::Ltx2 => {
                Canonical5DShape::bcthw(self.b, self.c, self.f, self.h, self.w)
            }
            _ => Canonical5DShape::bchw(self.b * self.f, self.c, self.h, self.w),
        }
    }

    pub fn to_latent_geometry(self, out_channels: usize) -> LatentGeometry {
        LatentGeometry {
            primary_channels: self.b * out_channels,
            vid_f: self.f,
            vid_h: self.h,
            vid_w: self.w,
            secondary_channels: 0,
            secondary_spatial_per_t: 0,
            aud_t: 0,
        }
    }
    pub fn to_dual_latent_geometry(
        self,
        out_channels: usize,
        sec_channels: usize,
        sec_spatial_per_t: usize,
        aud_t: usize,
    ) -> LatentGeometry {
        LatentGeometry {
            primary_channels: self.b * out_channels,
            vid_f: self.f,
            vid_h: self.h,
            vid_w: self.w,
            secondary_channels: if aud_t > 0 { sec_channels } else { 0 },
            secondary_spatial_per_t: if aud_t > 0 { sec_spatial_per_t } else { 0 },
            aud_t,
        }
    }
}

/// Optional `MiniMax-H3` (`AV` + `H3-Image`) conditioning extension carried inside `DiffusionConditioning`.
#[derive(Clone, Debug, Default)]
pub struct H3UnifiedCondExt {
    /// Optional pre-refined `[s_txt, 5376]` BF16 bytes (`2 * 5376 * s_txt`). When `None`,
    /// `UnifiedMiniMaxH3Model` refines `cond.context_f32` (`[s_txt, 5120]`) once and caches it by FNV-1a hash.
    pub refined_text_bf16: Option<Arc<Vec<u8>>>,
    /// Optional `[s_txt]` token tags (`1` = text; defaults to `vec![1; s_txt]`).
    pub token_tags: Option<Arc<Vec<i64>>>,
    pub h3_cond: H3Conditioning,
    pub attn: AttentionConfig,
}

/// Optional `LTX-2.5` (`22B AV` + `Video`) conditioning extension carried inside `DiffusionConditioning`.
#[derive(Clone, Debug)]
pub struct Ltx2UnifiedCondExt {
    /// When `true`, `cond.context_f32` is already `[s_txt, 4096 + 2048]`; when `false` (default),
    /// `UnifiedLtx2Model` runs the 8-layer text connector once and caches `(v_ctx_bf16, a_ctx_bf16)`.
    pub ctx_is_already_processed: bool,
    pub frame_rate: f32,
    pub attn: AttentionConfig,
}

impl Default for Ltx2UnifiedCondExt {
    fn default() -> Self {
        Self {
            ctx_is_already_processed: false,
            frame_rate: 25.0,
            attn: AttentionConfig::default(),
        }
    }
}

/// Shareable (`O(1)` clone via `Arc`) conditioning bundle covering all diffusion families.
#[derive(Clone, Debug)]
pub struct DiffusionConditioning {
    pub context_f32: Arc<Vec<f32>>,
    pub b_ctx: usize,
    pub s_txt: usize,
    pub txt_dim: usize,
    pub pooled_f32: Option<Arc<Vec<f32>>>,
    pub clip_fea_f32: Option<Arc<Vec<f32>>>,
    pub s_clip: usize,
    pub guidance: Option<f32>,
    pub vace_context_f32: Option<Arc<Vec<f32>>>,
    pub vace_strength: f32,
    /// Marks a single-lane (`B == 1`) evaluation as the negative / unconditional CFG lane
    /// (set automatically by `CFGGuider` / `diffusion_sample` on `neg_cond` so `ConditioningScope::PositiveOnly`,
    /// `uncond_multiplier`, `IP-Adapter` uncond embeds, and `Reference-Only` `style_fidelity` work identically
    /// across batched `B=2`, sequential `B=1` `CFGGuider`, and Multi-GPU `Guidance`!).
    pub is_uncond_lane: bool,
    pub h3_ext: Option<Arc<H3UnifiedCondExt>>,
    pub ltx2_ext: Option<Arc<Ltx2UnifiedCondExt>>,
}

impl Default for DiffusionConditioning {
    fn default() -> Self {
        Self {
            context_f32: Arc::new(Vec::new()),
            b_ctx: 1,
            s_txt: 0,
            txt_dim: 0,
            pooled_f32: None,
            clip_fea_f32: None,
            s_clip: 0,
            guidance: None,
            vace_context_f32: None,
            vace_strength: 1.0,
            is_uncond_lane: false,
            h3_ext: None,
            ltx2_ext: None,
        }
    }
}

impl DiffusionConditioning {
    pub fn new(context_f32: Vec<f32>, b_ctx: usize, s_txt: usize, txt_dim: usize) -> Self {
        Self {
            context_f32: Arc::new(context_f32),
            b_ctx,
            s_txt,
            txt_dim,
            ..Default::default()
        }
    }

    pub fn with_pooled(mut self, pooled_f32: Vec<f32>) -> Self {
        self.pooled_f32 = Some(Arc::new(pooled_f32));
        self
    }

    pub fn with_guidance(mut self, guidance: f32) -> Self {
        self.guidance = Some(guidance);
        self
    }

    pub fn with_clip_fea(mut self, clip_fea_f32: Vec<f32>, s_clip: usize) -> Self {
        self.clip_fea_f32 = Some(Arc::new(clip_fea_f32));
        self.s_clip = s_clip;
        self
    }

    pub fn with_vace(mut self, vace_context_f32: Vec<f32>, vace_strength: f32) -> Self {
        self.vace_context_f32 = Some(Arc::new(vace_context_f32));
        self.vace_strength = vace_strength;
        self
    }

    pub fn as_uncond_lane(mut self, is_uncond: bool) -> Self {
        self.is_uncond_lane = is_uncond;
        self
    }

    pub fn with_h3_ext(mut self, ext: H3UnifiedCondExt) -> Self {
        self.h3_ext = Some(Arc::new(ext));
        self
    }

    pub fn with_ltx2_ext(mut self, ext: Ltx2UnifiedCondExt) -> Self {
        self.ltx2_ext = Some(Arc::new(ext));
        self
    }
}

/// Auto-detected control / conditioning checkpoint family (`v14` unified `control_slots`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlArchiveKind {
    UnetControlNet,
    T2IAdapter,
    ControlLLLiteUnet,
    ControlLLLiteAnima,
    IpAdapter,
    FluxControlNet,
    FluxRedux,
    UsoStyleProjector,
    QwenImageControlNet,
    QwenImageDiffSynthBlockWise,
    QwenImageFunControl,
    NextDiTFunControl,
    MiniMaxH3FunControl,
    WanUni3CControl,
}

impl ControlArchiveKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UnetControlNet => "unet_controlnet",
            Self::T2IAdapter => "t2i_adapter",
            Self::ControlLLLiteUnet => "control_lllite",
            Self::ControlLLLiteAnima => "control_lllite_anima",
            Self::IpAdapter => "ip_adapter",
            Self::FluxControlNet => "flux_controlnet",
            Self::FluxRedux => "flux_redux",
            Self::UsoStyleProjector => "uso_style",
            Self::QwenImageControlNet => "qwen_controlnet",
            Self::QwenImageDiffSynthBlockWise => "qwen_diffsynth",
            Self::QwenImageFunControl => "qwen_fun_control",
            Self::NextDiTFunControl => "nextdit_fun_control",
            Self::MiniMaxH3FunControl => "minimax_h3_fun_control",
            Self::WanUni3CControl => "wan_uni3c",
        }
    }
}

/// Inspects any control / adapter / `"MODEL_PATCH"` / projector archive and identifies its `ControlArchiveKind`.
pub fn detect_control_archive_kind(st: &SafetensorsFile) -> Result<ControlArchiveKind> {
    let has_any = |bare: &str| -> bool {
        st.contains(bare)
            || st.contains(&format!("model.diffusion_model.{bare}"))
            || st.contains(&format!("diffusion_model.{bare}"))
            || st.contains(&format!("control_model.{bare}"))
    };

    if st.tensor_names().any(|k| k.starts_with("lllite_unet_")) {
        return Ok(ControlArchiveKind::ControlLLLiteUnet);
    }
    if st
        .tensor_names()
        .any(|k| k.starts_with("lllite_dit_") || k.starts_with("lllite_conditioning1"))
    {
        return Ok(ControlArchiveKind::ControlLLLiteAnima);
    }
    if st.contains("redux_up.weight") && st.contains("redux_down.weight") {
        return Ok(ControlArchiveKind::FluxRedux);
    }
    if st.contains("feature_embedder.high_projection.weight")
        || st.contains("high_projection.weight")
    {
        return Ok(ControlArchiveKind::UsoStyleProjector);
    }
    if st.contains("ip_adapter.1.to_k_ip.weight")
        || st.contains("image_proj.proj.weight")
        || st.contains("image_proj.latents")
        || st.tensor_names().any(|k| k.ends_with(".to_k_ip.weight"))
    {
        return Ok(ControlArchiveKind::IpAdapter);
    }
    if st.contains("adapter.body.0.resnets.0.block1.weight")
        || st.contains("adapter.conv_in.weight")
        || st.contains("adapter.body.0.in_conv.weight")
        || st.contains("body.0.in_conv.weight")
        || (st.contains("conv_in.weight") && st.contains("body.0.block1.weight"))
    {
        return Ok(ControlArchiveKind::T2IAdapter);
    }
    if has_any("controlnet_blocks.0.y_rms.weight") {
        return Ok(ControlArchiveKind::QwenImageDiffSynthBlockWise);
    }
    if has_any("control_img_in.weight") && has_any("control_blocks.0.after_proj.weight") {
        return Ok(ControlArchiveKind::QwenImageFunControl);
    }
    if has_any("control_all_x_embedder.2-1.weight") {
        return Ok(ControlArchiveKind::NextDiTFunControl);
    }
    if st.contains("control_proj_in.weight") && st.contains("control_blocks.0.after_proj.weight") {
        return Ok(ControlArchiveKind::MiniMaxH3FunControl);
    }
    if has_any("controlnet_patch_embedding.weight") && has_any("proj_out.0.weight") {
        return Ok(ControlArchiveKind::WanUni3CControl);
    }
    if (st.contains("x_embedder.weight")
        && st.contains("controlnet_x_embedder.weight")
        && st.contains("context_embedder.weight"))
        || has_any("pos_embed_input.weight")
    {
        return Ok(ControlArchiveKind::FluxControlNet);
    }
    if has_any("controlnet_x_embedder.weight")
        && has_any("img_in.weight")
        && has_any("transformer_blocks.0.attn.to_q.weight")
    {
        return Ok(ControlArchiveKind::QwenImageControlNet);
    }
    if has_any("input_hint_block.0.weight")
        || has_any("controlnet_cond_embedding.conv_in.weight")
        || has_any("zero_convs.0.0.weight")
    {
        return Ok(ControlArchiveKind::UnetControlNet);
    }

    bail!(
        "Could not auto-detect control/adapter kind from tensor names in {}",
        st.path().display()
    )
}

/// Unified per-slot control & conditioning specification (`control_slots: Vec<ControlSlotSpec>`).
#[derive(Debug, Clone)]
pub struct ControlSlotSpec {
    pub ckpt_path: Option<PathBuf>,
    pub vision_ckpt_path: Option<PathBuf>,
    pub kind_override: Option<String>,
    pub envelope: ControlSlotEnvelope,
    pub hint_f32: Option<Arc<Vec<f32>>>,
    pub hint_shape: Vec<usize>,
    pub uncond_hint_f32: Option<Arc<Vec<f32>>>,
    pub uncond_hint_shape: Vec<usize>,
    pub inpaint_f32: Option<Arc<Vec<f32>>>,
    pub inpaint_shape: Vec<usize>,
    pub mask_f32: Option<Arc<Vec<f32>>>,
    pub mask_shape: Vec<usize>,
    pub union_control_type: Option<usize>,
    pub zero_noisy_x: bool,
    pub apply_process_in: bool,
    pub inpaint_mask_is_regen: bool,
    pub concat_mask_index: usize,
    pub start_pixel_frames: usize,
    pub end_pixel_frames: usize,
    pub i2v_whole_latent_frame_mask: bool,
    pub ref_mode: Option<String>,
    pub style_fidelity: f32,
    pub attn_strength: f32,
    pub adain_strength: f32,
    pub seed: u64,
}

impl Default for ControlSlotSpec {
    fn default() -> Self {
        Self {
            ckpt_path: None,
            vision_ckpt_path: None,
            kind_override: None,
            envelope: ControlSlotEnvelope::default(),
            hint_f32: None,
            hint_shape: Vec::new(),
            uncond_hint_f32: None,
            uncond_hint_shape: Vec::new(),
            inpaint_f32: None,
            inpaint_shape: Vec::new(),
            mask_f32: None,
            mask_shape: Vec::new(),
            union_control_type: None,
            zero_noisy_x: false,
            apply_process_in: false,
            inpaint_mask_is_regen: true,
            concat_mask_index: 0,
            start_pixel_frames: 0,
            end_pixel_frames: 0,
            i2v_whole_latent_frame_mask: false,
            ref_mode: None,
            style_fidelity: 0.5,
            attn_strength: 1.0,
            adain_strength: 1.0,
            seed: 0,
        }
    }
}

/// Converts a 4D pixel hint `[N, H, W, C]` (ComfyUI NHWC) or `[N, C, H, W]` (PyTorch NCHW) into NCHW `[N, C, H, W]`.
fn image_4d_to_nchw(data: &[f32], shape: &[usize]) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
    if shape.len() != 4 {
        bail!("Expected 4D image hint shape, got {:?}", shape);
    }
    let expected: usize = shape.iter().copied().product();
    if data.len() != expected {
        bail!(
            "Image hint buffer len {} != shape {:?} ({expected})",
            data.len(),
            shape
        );
    }
    let (n, d1, d2, d3) = (shape[0], shape[1], shape[2], shape[3]);
    if d3 <= 4 && d1 > 8 && d2 > 8 {
        // ComfyUI NHWC `[N, H, W, C]` -> `[N, C, H, W]`
        let (h, w, c) = (d1, d2, d3);
        let hw = h * w;
        let mut out = vec![0.0f32; expected];
        for bi in 0..n {
            for yi in 0..h {
                for xi in 0..w {
                    let p = yi * w + xi;
                    let s_off = (bi * hw + p) * c;
                    for ci in 0..c {
                        out[(bi * c + ci) * hw + p] = data[s_off + ci];
                    }
                }
            }
        }
        Ok((out, n, c, h, w))
    } else {
        Ok((data.to_vec(), n, d1, d2, d3))
    }
}

/// Converts a 4D RGB image (`[B, H, W, C]` or `[B, C, H, W]`) into NHWC `[B, H, W, C]` for `VisionEncoderEngine`.
fn image_4d_to_nhwc(data: &[f32], shape: &[usize]) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
    if shape.len() != 4 {
        bail!("Expected 4D RGB image shape, got {:?}", shape);
    }
    let expected: usize = shape.iter().copied().product();
    if data.len() != expected {
        bail!(
            "RGB image buffer len {} != shape {:?} ({expected})",
            data.len(),
            shape
        );
    }
    let (n, d1, d2, d3) = (shape[0], shape[1], shape[2], shape[3]);
    if d1 <= 4 && d3 > 8 && d2 > 8 {
        // NCHW `[N, C, H, W]` -> `[N, H, W, C]`
        let (c, h, w) = (d1, d2, d3);
        let hw = h * w;
        let mut out = vec![0.0f32; expected];
        for bi in 0..n {
            for yi in 0..h {
                for xi in 0..w {
                    let p = yi * w + xi;
                    let d_off = (bi * hw + p) * c;
                    for ci in 0..c {
                        out[d_off + ci] = data[(bi * c + ci) * hw + p];
                    }
                }
            }
        }
        Ok((out, n, h, w, c))
    } else {
        Ok((data.to_vec(), n, d1, d2, d3))
    }
}

/// Maps `(family, curr_sigma, max_sigma)` to ComfyUI normalized denoising progress `percent in [0.0, 1.0]`
/// (`0.0` = noisy start, `1.0` = clean end).
pub fn family_sigma_to_percent(family: DiffusionFamilyKind, curr_sigma: f32, max_sigma: f32) -> f32 {
    match family {
        DiffusionFamilyKind::ConvUNet => {
            (1.0 - discrete_eps_sigma_to_timestep(curr_sigma) / 999.0).clamp(0.0, 1.0)
        }
        DiffusionFamilyKind::Wan => {
            if curr_sigma > 1.0001 {
                (1.0 - curr_sigma / 1000.0).clamp(0.0, 1.0)
            } else {
                (1.0 - curr_sigma / max_sigma.max(1.0)).clamp(0.0, 1.0)
            }
        }
        _ => (1.0 - curr_sigma / max_sigma.max(1.0)).clamp(0.0, 1.0),
    }
}

#[derive(Debug, Clone, Default)]
struct ActiveStepState {
    sigma: f32,
    max_sigma: f32,
    percent: f32,
    percent_explicit: bool,
    total_frames: Option<usize>,
    active_t_indices: Option<Vec<usize>>,
    y_norm: (f32, f32),
    x_norm: (f32, f32),
}

impl ActiveStepState {
    fn new() -> Self {
        Self {
            sigma: 1.0,
            max_sigma: 1.0,
            percent: 0.0,
            percent_explicit: false,
            total_frames: None,
            active_t_indices: None,
            y_norm: (0.0, 1.0),
            x_norm: (0.0, 1.0),
        }
    }

    fn effective_percent(&self, family: DiffusionFamilyKind, timesteps: &[f32]) -> f32 {
        if self.percent_explicit {
            return self.percent;
        }
        if let Some(&t0) = timesteps.first() {
            match family {
                DiffusionFamilyKind::ConvUNet => (1.0 - t0 / 999.0).clamp(0.0, 1.0),
                DiffusionFamilyKind::Wan => {
                    if t0 > 1.0001 {
                        (1.0 - t0 / 1000.0).clamp(0.0, 1.0)
                    } else {
                        (1.0 - t0).clamp(0.0, 1.0)
                    }
                }
                _ => (1.0 - t0 / self.max_sigma.max(1.0)).clamp(0.0, 1.0),
            }
        } else {
            self.percent
        }
    }
}

/// Evaluates `envelope` for the current step (including single-lane `is_uncond_lane` remapping and
/// `CompositeWindowPlan` sub-window mask slicing) and uploads to `table`. Returns `is_active`.
#[allow(clippy::too_many_arguments)]
fn upload_slot_schedule_for_step(
    envelope: &ControlSlotEnvelope,
    table: &mut ControlScheduleDeviceTable,
    percent: f32,
    b_lanes: usize,
    is_uncond_lane: bool,
    sub_f: usize,
    step_state: &ActiveStepState,
    num_blocks: usize,
    split_idx: Option<usize>,
) -> Result<bool> {
    let tot_f = step_state.total_frames.unwrap_or(sub_f).max(sub_f).max(1);
    let default_t: Vec<usize>;
    let t_slice: &[usize] = match step_state.active_t_indices.as_deref() {
        Some(ts) if ts.len() == sub_f => ts,
        _ => {
            default_t = (0..sub_f.max(1)).collect();
            &default_t
        }
    };

    let (lane_frame, block_weights, active) = if b_lanes == 1 && is_uncond_lane {
        let (lf2, bw, _) =
            envelope.evaluate_step_grid(percent, 2, tot_f, t_slice, num_blocks, split_idx);
        let sf = t_slice.len().max(1);
        let uc_slice = lf2[sf..2 * sf].to_vec();
        let any_nz = uc_slice.iter().any(|&v| v.abs() > 1e-8)
            && bw.iter().any(|&v| v.abs() > 1e-8);
        (uc_slice, bw, any_nz)
    } else {
        envelope.evaluate_step_grid(percent, b_lanes.max(1), tot_f, t_slice, num_blocks, split_idx)
    };

    if !active {
        return Ok(false);
    }

    let is_subwindow = step_state.active_t_indices.is_some()
        || step_state.y_norm.0.abs() > 1e-6
        || (step_state.y_norm.1 - 1.0).abs() > 1e-6
        || step_state.x_norm.0.abs() > 1e-6
        || (step_state.x_norm.1 - 1.0).abs() > 1e-6;
    let sliced_mask: Option<ControlMaskVolume>;
    let mask_ref: Option<&ControlMaskVolume> = match envelope.weight_mask.as_ref() {
        Some(m) if is_subwindow => {
            sliced_mask = Some(m.slice_for_window(
                step_state.active_t_indices.as_deref(),
                step_state.y_norm,
                step_state.x_norm,
            ));
            sliced_mask.as_ref()
        }
        other => other,
    };

    table.set_host_b_lanes(b_lanes.max(1));
    table.upload(&lane_frame, &block_weights, mask_ref)?;
    Ok(true)
}

unsafe fn download_device_tensor_to_f32(
    backend: &CudaBackend,
    ptr: *const c_void,
    dtype: DType,
    numel: usize,
) -> Result<Vec<f32>> {
    backend.sync_compute()?;
    match dtype {
        DType::F32 => {
            let mut out = vec![0.0f32; numel];
            backend.d2h_copy_sync(bytemuck::cast_slice_mut(&mut out), ptr)?;
            Ok(out)
        }
        DType::BF16 => {
            let mut tmp = vec![bf16::ZERO; numel];
            backend.d2h_copy_sync(bytemuck::cast_slice_mut(&mut tmp), ptr)?;
            Ok(tmp.into_iter().map(|v| v.to_f32()).collect())
        }
        other => bail!("download_device_tensor_to_f32: unsupported dtype {:?}", other),
    }
}

fn hash_f32_slice_fast(vals: &[f32]) -> u64 {
    let mut fp = 0xcbf29ce484222325u64 ^ (vals.len() as u64);
    let step = (vals.len() / 64).max(1);
    for &v in vals.iter().step_by(step) {
        fp ^= v.to_bits() as u64;
        fp = fp.wrapping_mul(0x100000001b3);
    }
    if let Some(&last) = vals.last() {
        fp ^= last.to_bits() as u64;
        fp = fp.wrapping_mul(0x100000001b3);
    }
    fp
}

struct CondDeviceCache {
    ctx_fp: u64,
    ctx_len: usize,
    ctx_vmm: Option<VmmAllocation>,
    pooled_fp: u64,
    pooled_len: usize,
    pooled_vmm: Option<VmmAllocation>,
    clip_fp: u64,
    clip_len: usize,
    clip_vmm: Option<VmmAllocation>,
    vace_fp: u64,
    vace_len: usize,
    vace_vmm: Option<VmmAllocation>,
}

impl Default for CondDeviceCache {
    fn default() -> Self {
        Self {
            ctx_fp: 0,
            ctx_len: 0,
            ctx_vmm: None,
            pooled_fp: 0,
            pooled_len: 0,
            pooled_vmm: None,
            clip_fp: 0,
            clip_len: 0,
            clip_vmm: None,
            vace_fp: 0,
            vace_len: 0,
            vace_vmm: None,
        }
    }
}

impl CondDeviceCache {
    fn clear(&mut self) {
        *self = Self::default();
    }

    fn ensure_bf16_slot(
        backend: &Arc<CudaBackend>,
        slot_fp: &mut u64,
        slot_len: &mut usize,
        slot_vmm: &mut Option<VmmAllocation>,
        vals: &[f32],
    ) -> Result<(*const c_void, u64)> {
        let fp = hash_f32_slice_fast(vals);
        if *slot_fp == fp && *slot_len == vals.len() {
            if let Some(ref vmm) = slot_vmm {
                return Ok((vmm.as_ptr(), fp));
            }
        }
        let bf: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
        let need = (bf.len() * 2).max(256);
        let realloc = slot_vmm.as_ref().map(|v| v.mapped_bytes() < need).unwrap_or(true);
        if realloc {
            *slot_vmm = None;
            *slot_vmm = Some(VmmAllocation::alloc(backend, need)?);
        }
        let vmm = slot_vmm.as_ref().unwrap();
        if !bf.is_empty() {
            vmm.copy_from_host_async(0, bytemuck::cast_slice(&bf), backend.compute_stream())?;
        }
        *slot_fp = fp;
        *slot_len = vals.len();
        Ok((vmm.as_ptr(), fp))
    }

    fn ensure_cond(
        &mut self,
        backend: &Arc<CudaBackend>,
        cond: &DiffusionConditioning,
    ) -> Result<(*const c_void, u64, *const c_void, *const c_void, *const c_void)> {
        let (ctx_ptr, ctx_fp) = Self::ensure_bf16_slot(
            backend,
            &mut self.ctx_fp,
            &mut self.ctx_len,
            &mut self.ctx_vmm,
            &cond.context_f32,
        )?;
        let pooled_ptr = if let Some(ref p) = cond.pooled_f32 {
            Self::ensure_bf16_slot(
                backend,
                &mut self.pooled_fp,
                &mut self.pooled_len,
                &mut self.pooled_vmm,
                p,
            )?
            .0
        } else {
            std::ptr::null()
        };
        let clip_ptr = if let Some(ref c) = cond.clip_fea_f32 {
            Self::ensure_bf16_slot(
                backend,
                &mut self.clip_fp,
                &mut self.clip_len,
                &mut self.clip_vmm,
                c,
            )?
            .0
        } else {
            std::ptr::null()
        };
        let vace_ptr = if let Some(ref vc) = cond.vace_context_f32 {
            let fp = hash_f32_slice_fast(vc);
            if self.vace_fp != fp || self.vace_len != vc.len() || self.vace_vmm.is_none() {
                let need = (vc.len() * 4).max(256);
                let realloc = self
                    .vace_vmm
                    .as_ref()
                    .map(|v| v.mapped_bytes() < need)
                    .unwrap_or(true);
                if realloc {
                    self.vace_vmm = None;
                    self.vace_vmm = Some(VmmAllocation::alloc(backend, need)?);
                }
                let vmm = self.vace_vmm.as_ref().unwrap();
                if !vc.is_empty() {
                    vmm.copy_from_host_async(0, bytemuck::cast_slice(vc), backend.compute_stream())?;
                }
                self.vace_fp = fp;
                self.vace_len = vc.len();
            }
            self.vace_vmm.as_ref().unwrap().as_ptr()
        } else {
            std::ptr::null()
        };
        Ok((ctx_ptr, ctx_fp, pooled_ptr, clip_ptr, vace_ptr))
    }
}

/// ComfyUI `ModelSamplingDiscrete` (`linear` beta `0.00085 .. 0.0120`, 1000 steps) `sigma -> discrete timestep [0, 999]`.
pub fn discrete_eps_sigma_to_timestep(sigma: f32) -> f32 {
    use std::sync::OnceLock;
    static LOG_SIGMAS: OnceLock<Vec<f32>> = OnceLock::new();
    let table = LOG_SIGMAS.get_or_init(|| {
        let start = (0.00085f64).sqrt();
        let end = (0.0120f64).sqrt();
        let mut alpha_cumprod = 1.0f64;
        let mut out = Vec::with_capacity(1000);
        for i in 0..1000 {
            let sb = start + (end - start) * (i as f64 / 999.0);
            let beta = sb * sb;
            alpha_cumprod *= 1.0 - beta;
            let sig = ((1.0 - alpha_cumprod) / alpha_cumprod).sqrt();
            out.push((sig as f32).ln());
        }
        out
    });
    let log_s = sigma.max(1e-6).ln();
    if log_s <= table[0] {
        return 0.0;
    }
    if log_s >= table[999] {
        return 999.0;
    }
    let idx = match table.binary_search_by(|v| v.partial_cmp(&log_s).unwrap()) {
        Ok(i) => return i as f32,
        Err(i) => i,
    };
    let lo = idx - 1;
    let hi = idx;
    let w = (log_s - table[lo]) / (table[hi] - table[lo]).max(1e-8);
    (lo as f32) + w
}

/// Unified single-step & sampling contract implemented across every diffusion model family.
pub trait DiffusionModel: ParkableStage + Send + 'static {
    fn family_kind(&self) -> DiffusionFamilyKind;
    fn family_name(&self) -> &'static str {
        self.family_kind().as_str()
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor;
    fn backend(&self) -> &Arc<CudaBackend>;
    fn in_channels(&self) -> usize;
    fn out_channels(&self) -> usize;
    fn context_dim(&self) -> usize;
    fn patch_size(&self) -> usize;
    fn num_resident_blocks(&self) -> usize;
    fn total_blocks(&self) -> usize;
    fn mapped_vmm_bytes(&self) -> usize;

    fn secondary_channels(&self) -> usize {
        0
    }
    fn secondary_spatial_per_t(&self) -> usize {
        0
    }
    fn secondary_stream_mapping(&self, _aud_t: usize) -> SecondaryStreamMapping {
        SecondaryStreamMapping::Identity
    }
    fn default_cache_shift_hint(&self) -> f64 {
        1.0
    }
    fn set_active_sample_sigmas(&mut self, _sigmas: &[f32]) {}

    fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize>;
    fn clear_adapter_hooks(&mut self);
    fn update_hook_step_scales(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64>;
    fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>);
    fn clear_window_plan(&mut self);

    fn attach_control_slots(&mut self, _slots: Vec<ControlSlotSpec>) -> Result<usize> {
        Ok(0)
    }
    fn clear_control_slots(&mut self) {}
    #[allow(clippy::too_many_arguments)]
    fn update_control_step(
        &mut self,
        _curr_sigma: f32,
        _max_sigma: f32,
        _step_percent_override: Option<f32>,
        _total_frames: Option<usize>,
        _active_t_indices: Option<&[usize]>,
        _y_norm: (f32, f32),
        _x_norm: (f32, f32),
    ) -> Result<()> {
        Ok(())
    }

    /// Zero-copy GPU-pointer forward pass at explicit `timesteps` (compatible with `VmmAllocation`
    /// AND `CudaIpcOpenedMemory` pointers from `CUDA IPC`!).
    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_raw_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()>;

    /// Host `Vec<f32>` raw forward pass at explicit `timesteps`.
    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>>;

    /// Normalized `sigma -> velocity` evaluator (`denoised = x - sigma * velocity`) for `CFGGuider`
    /// and `PersistentDiffusionWorkgroup`.
    fn eval_velocity_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        sigma: f32,
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        match self.family_kind() {
            DiffusionFamilyKind::ConvUNet => {
                let c_in = 1.0f32 / (sigma * sigma + 1.0).sqrt();
                let x_scaled: Vec<f32> = x_f32.iter().map(|&v| v * c_in).collect();
                let t = discrete_eps_sigma_to_timestep(sigma);
                let n_lanes = (shape.b * shape.f).max(1);
                let ts = vec![t; n_lanes];
                self.forward_raw_host_f32(
                    &x_scaled,
                    shape,
                    &ts,
                    cond,
                    tile_yx_patch_offset,
                    full_spatial_hw,
                )
            }
            DiffusionFamilyKind::Wan => {
                let t = if sigma <= 1.0001 { sigma * 1000.0 } else { sigma };
                let ts = vec![t; shape.b.max(1)];
                self.forward_raw_host_f32(
                    x_f32,
                    shape,
                    &ts,
                    cond,
                    tile_yx_patch_offset,
                    full_spatial_hw,
                )
            }
            _ => {
                let ts = vec![sigma; shape.b.max(1)];
                self.forward_raw_host_f32(
                    x_f32,
                    shape,
                    &ts,
                    cond,
                    tile_yx_patch_offset,
                    full_spatial_hw,
                )
            }
        }
    }

    /// Dual-stream (`primary_video`, `secondary_audio`) normalized velocity evaluator for `CFGGuider`
    /// and Multi-GPU workgroups. Defaults to single-stream `eval_velocity_host_f32` + empty secondary.
    #[allow(clippy::too_many_arguments)]
    fn eval_dual_velocity_host_f32(
        &mut self,
        x_primary_f32: &[f32],
        _x_secondary_f32: &[f32],
        shape: DiffusionTensorShape,
        _aud_t: usize,
        sigma: f32,
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let vp = self.eval_velocity_host_f32(
            x_primary_f32,
            shape,
            sigma,
            cond,
            tile_yx_patch_offset,
            full_spatial_hw,
        )?;
        Ok((vp, Vec::new()))
    }
}

struct ReusableHostIo {
    in_vmm: Option<VmmAllocation>,
    out_vmm: Option<VmmAllocation>,
}

impl Default for ReusableHostIo {
    fn default() -> Self {
        Self {
            in_vmm: None,
            out_vmm: None,
        }
    }
}

impl ReusableHostIo {
    fn clear(&mut self) {
        self.in_vmm = None;
        self.out_vmm = None;
    }

    fn prepare(
        &mut self,
        backend: &Arc<CudaBackend>,
        x_f32: &[f32],
        out_elems: usize,
    ) -> Result<(*const c_void, *mut c_void)> {
        let in_bytes = (x_f32.len() * 4).max(256);
        let out_bytes = (out_elems * 4).max(256);
        if self
            .in_vmm
            .as_ref()
            .map(|v| v.mapped_bytes() < in_bytes)
            .unwrap_or(true)
        {
            self.in_vmm = None;
            self.in_vmm = Some(VmmAllocation::alloc(backend, in_bytes)?);
        }
        if self
            .out_vmm
            .as_ref()
            .map(|v| v.mapped_bytes() < out_bytes)
            .unwrap_or(true)
        {
            self.out_vmm = None;
            self.out_vmm = Some(VmmAllocation::alloc(backend, out_bytes)?);
        }
        let iv = self.in_vmm.as_ref().unwrap();
        let ov = self.out_vmm.as_ref().unwrap();
        iv.copy_from_host_async(0, bytemuck::cast_slice(x_f32), backend.compute_stream())?;
        Ok((iv.as_ptr(), ov.ptr_offset(0)))
    }

    fn finish(&self, backend: &Arc<CudaBackend>, out_elems: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; out_elems];
        self.out_vmm.as_ref().unwrap().copy_to_host_async(
            0,
            bytemuck::cast_slice_mut(&mut out),
            backend.compute_stream(),
        )?;
        backend.sync_compute()?;
        Ok(out)
    }
}

enum FluxLoadedSlot {
    FluxControlNet {
        engine: FluxControlNetEngine,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
        hint_vmm: VmmAllocation,
        union_mode: Option<usize>,
    },
    FluxRedux {
        redux_tokens_f32: Vec<f32>,
        b_redux: usize,
        s_redux: usize,
        txt_dim: usize,
        envelope: ControlSlotEnvelope,
    },
    UsoStyle {
        projector: UsoStyleProjector,
        uso_layers: [Vec<f32>; 3],
        b_img: usize,
        envelope: ControlSlotEnvelope,
    },
    StructuralConcat {
        runner: FluxStructuralConcatRunner,
        concat_vmm: Option<VmmAllocation>,
    },
}

pub struct UnifiedFluxModel {
    backend: Arc<CudaBackend>,
    kind: DiffusionFamilyKind,
    pub engine: FluxEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
    control_slots: Vec<FluxLoadedSlot>,
    step_state: ActiveStepState,
}

impl UnifiedFluxModel {
    pub fn new(backend: Arc<CudaBackend>, engine: FluxEngine) -> Self {
        let kind = if engine.is_chroma() {
            DiffusionFamilyKind::Chroma
        } else if engine.vec_in_dim().is_none() {
            DiffusionFamilyKind::Flux2
        } else {
            DiffusionFamilyKind::Flux1
        };
        Self {
            backend,
            kind,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
            control_slots: Vec::new(),
            step_state: ActiveStepState::new(),
        }
    }
}

impl ParkableStage for UnifiedFluxModel {
    fn stage_name(&self) -> &str {
        self.engine.stage_name()
    }
    fn is_parked(&self) -> bool {
        self.engine.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.cond_cache.clear();
        self.host_io.clear();
        let mut freed = self.engine.park_to_host()?;
        for slot in &mut self.control_slots {
            match slot {
                FluxLoadedSlot::FluxControlNet { engine, .. } => {
                    freed += engine.park_to_host()?;
                }
                FluxLoadedSlot::StructuralConcat { concat_vmm, .. } => {
                    if let Some(v) = concat_vmm.take() {
                        freed += v.mapped_bytes();
                    }
                }
                _ => {}
            }
        }
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        let mut mapped = self.engine.resume_on_gpu(headroom_bytes)?;
        for slot in &mut self.control_slots {
            if let FluxLoadedSlot::FluxControlNet { engine, .. } = slot {
                mapped += engine.resume_on_gpu(headroom_bytes)?;
            }
        }
        Ok(mapped)
    }
}

impl DiffusionModel for UnifiedFluxModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        self.kind
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        FamilyMediaDescriptor::flux_mmdit()
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        self.engine.in_channels()
    }
    fn out_channels(&self) -> usize {
        self.engine.out_channels()
    }
    fn context_dim(&self) -> usize {
        self.engine.context_in_dim()
    }
    fn patch_size(&self) -> usize {
        self.engine.patch_size()
    }
    fn num_resident_blocks(&self) -> usize {
        self.engine.num_resident_blocks()
    }
    fn total_blocks(&self) -> usize {
        self.engine.total_blocks()
    }
    fn mapped_vmm_bytes(&self) -> usize {
        let mut tot = self.engine.mapped_vmm_bytes();
        for slot in &self.control_slots {
            if let FluxLoadedSlot::FluxControlNet { engine, table, hint_vmm, .. } = slot {
                tot += engine.mapped_vmm_bytes() + table.mapped_vmm_bytes() + hint_vmm.mapped_bytes();
            }
        }
        tot
    }
    fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.engine.attach_adapter_hooks(hooks)
    }
    fn clear_adapter_hooks(&mut self) {
        self.engine.clear_adapter_hooks();
    }
    fn update_hook_step_scales(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        self.engine
            .update_hook_step_scales(curr_sigma, max_sigma, b_lanes, lane_mult_overrides)
    }
    fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.engine.set_window_plan_layers(layers);
    }
    fn clear_window_plan(&mut self) {
        self.engine.clear_window_plan();
    }
    fn attach_control_slots(&mut self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        self.clear_control_slots();
        for spec in slots {
            let kind_str = if let Some(ref k) = spec.kind_override {
                k.to_ascii_lowercase()
            } else if let Some(ref p) = spec.ckpt_path {
                let st = SafetensorsFile::open(p)?;
                detect_control_archive_kind(&st)?.as_str().to_string()
            } else {
                "structural_concat".to_string()
            };

            match kind_str.as_str() {
                "flux_controlnet" | "controlnet" => {
                    let ckpt = spec
                        .ckpt_path
                        .as_ref()
                        .context("FluxControlNet slot requires 'ckpt_path'")?;
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("FluxControlNet slot requires 'hint' tensor")?;
                    let eng = FluxControlNetEngine::load(&self.backend, ckpt)?;
                    let hint_nchw = if spec.hint_shape.len() == 4
                        && spec.hint_shape[3] <= 4
                        && spec.hint_shape[1] > 8
                    {
                        image_4d_to_nchw(hint, &spec.hint_shape)?.0
                    } else {
                        hint.as_ref().clone()
                    };
                    let hint_vmm = VmmAllocation::alloc(&self.backend, (hint_nchw.len() * 4).max(256))?;
                    hint_vmm.copy_from_host_async(
                        0,
                        bytemuck::cast_slice(&hint_nchw),
                        self.backend.compute_stream(),
                    )?;
                    self.backend.sync_compute()?;
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(FluxLoadedSlot::FluxControlNet {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                        hint_vmm,
                        union_mode: spec.union_control_type,
                    });
                }
                "flux_redux" | "redux" => {
                    let ckpt = spec
                        .ckpt_path
                        .as_ref()
                        .context("FluxRedux slot requires 'ckpt_path'")?;
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("FluxRedux slot requires 'hint' image or SigLIP features")?;
                    let mut proj = FluxReduxProjector::load(&self.backend, ckpt)?;
                    let (siglip_f32, b_redux, s_redux) = if let Some(ref vp) = spec.vision_ckpt_path {
                        let mut ve = VisionEncoderEngine::load(&self.backend, vp)?;
                        let (nhwc, b_i, h_i, w_i, c_i) = image_4d_to_nhwc(hint, &spec.hint_shape)?;
                        let vout = ve.encode_rgb_nhwc_f32(&nhwc, b_i, h_i, w_i, c_i, true)?;
                        (vout.last_hidden_state, vout.batch_size, vout.seq_len)
                    } else {
                        let (b_r, s_r) = match spec.hint_shape.as_slice() {
                            &[b, s, _] => (b, s),
                            &[s, _] => (1, s),
                            other => bail!("FluxRedux pre-encoded hint expected [B, S, D], got {:?}", other),
                        };
                        (hint.as_ref().clone(), b_r, s_r)
                    };
                    let redux_tokens_f32 =
                        proj.project_siglip_f32(&siglip_f32, b_redux, s_redux, 1.0)?;
                    let txt_dim = proj.out_dim();
                    self.control_slots.push(FluxLoadedSlot::FluxRedux {
                        redux_tokens_f32,
                        b_redux,
                        s_redux,
                        txt_dim,
                        envelope: spec.envelope,
                    });
                }
                "uso_style" | "uso" => {
                    let ckpt = spec
                        .ckpt_path
                        .as_ref()
                        .context("UsoStyle slot requires 'ckpt_path'")?;
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("UsoStyle slot requires 'hint' image or USO SigLIP layers")?;
                    let projector = UsoStyleProjector::load(&self.backend, ckpt)?;
                    let (uso_layers, b_img) = if let Some(ref vp) = spec.vision_ckpt_path {
                        let mut ve = VisionEncoderEngine::load(&self.backend, vp)?;
                        let (nhwc, b_i, h_i, w_i, c_i) = image_4d_to_nhwc(hint, &spec.hint_shape)?;
                        let vout = ve.encode_rgb_nhwc_f32(&nhwc, b_i, h_i, w_i, c_i, true)?;
                        let layers = vout
                            .uso_hidden_states
                            .context("VisionEncoderEngine did not produce SigLIP USO hidden states")?;
                        (layers, vout.batch_size)
                    } else if spec.hint_shape.len() == 4 && spec.hint_shape[0] == 3 {
                        let b_i = spec.hint_shape[1];
                        let chunk = b_i * spec.hint_shape[2] * spec.hint_shape[3];
                        (
                            [
                                hint[0..chunk].to_vec(),
                                hint[chunk..2 * chunk].to_vec(),
                                hint[2 * chunk..3 * chunk].to_vec(),
                            ],
                            b_i,
                        )
                    } else {
                        bail!(
                            "UsoStyle without 'vision_ckpt_path' expects [3, B, 729, 1152] hint, got {:?}",
                            spec.hint_shape
                        );
                    };
                    self.control_slots.push(FluxLoadedSlot::UsoStyle {
                        projector,
                        uso_layers,
                        b_img,
                        envelope: spec.envelope,
                    });
                }
                "structural_concat" | "flux_fill" | "flux_structural_concat" => {
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("Flux structural_concat slot requires 'hint' latent tensor")?;
                    if spec.hint_shape.len() != 4 {
                        bail!(
                            "Flux structural_concat hint expected 4D [B, C, H, W], got {:?}",
                            spec.hint_shape
                        );
                    }
                    let (b_c, c_c, h_lat, w_lat) = (
                        spec.hint_shape[0],
                        spec.hint_shape[1],
                        spec.hint_shape[2],
                        spec.hint_shape[3],
                    );
                    let extra_ch = self
                        .engine
                        .in_channels()
                        .saturating_sub(self.engine.out_channels());
                    if extra_ch == 0 {
                        bail!("Flux model in_channels == out_channels (no structural_concat channels)");
                    }
                    let runner = FluxStructuralConcatRunner::new(
                        extra_ch,
                        hint,
                        spec.apply_process_in,
                        b_c,
                        c_c,
                        h_lat,
                        w_lat,
                        spec.mask_f32.as_deref().map(|v| v.as_slice()),
                        spec.envelope,
                    )?;
                    self.control_slots.push(FluxLoadedSlot::StructuralConcat {
                        runner,
                        concat_vmm: None,
                    });
                }
                other => bail!("Unsupported control_slot kind '{other}' for Flux family"),
            }
        }
        Ok(self.control_slots.len())
    }
    fn clear_control_slots(&mut self) {
        self.control_slots.clear();
        self.engine.clear_control_residual_slots();
        self.engine.clear_uso_post_txt_prefix();
    }
    fn update_control_step(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        step_percent_override: Option<f32>,
        total_frames: Option<usize>,
        active_t_indices: Option<&[usize]>,
        y_norm: (f32, f32),
        x_norm: (f32, f32),
    ) -> Result<()> {
        self.step_state.sigma = curr_sigma;
        self.step_state.max_sigma = max_sigma;
        if let Some(p) = step_percent_override {
            self.step_state.percent = p.clamp(0.0, 1.0);
            self.step_state.percent_explicit = true;
        } else {
            self.step_state.percent = family_sigma_to_percent(self.kind, curr_sigma, max_sigma);
            self.step_state.percent_explicit = false;
        }
        self.step_state.total_frames = total_frames;
        self.step_state.active_t_indices = active_t_indices.map(|s| s.to_vec());
        self.step_state.y_norm = y_norm;
        self.step_state.x_norm = x_norm;
        Ok(())
    }
    unsafe fn forward_raw_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if self.engine.is_parked() {
            self.engine.resume_on_gpu(512 << 20)?;
        }
        let b_lanes = (shape.b * shape.f).max(1);
        let percent = self.step_state.effective_percent(self.kind, timesteps);
        let mut step_ss = self.step_state.clone();
        if let Some((fh, fw)) = full_spatial_hw {
            let p = self.engine.patch_size();
            let y0 = (tile_yx_patch_offset.0 * (p as f32)) / (fh.max(1) as f32);
            let x0 = (tile_yx_patch_offset.1 * (p as f32)) / (fw.max(1) as f32);
            step_ss.y_norm = (y0.clamp(0.0, 1.0), (y0 + (shape.h as f32) / (fh.max(1) as f32)).clamp(0.0, 1.0));
            step_ss.x_norm = (x0.clamp(0.0, 1.0), (x0 + (shape.w as f32) / (fw.max(1) as f32)).clamp(0.0, 1.0));
        }

        // 1. Optional Flux.1-Redux T5 context token extension & StructuralConcat channel expansion
        let mut eff_cond: Option<DiffusionConditioning> = None;
        let mut eff_x_dev = x_dev;
        let mut eff_x_dtype = x_dtype;

        for slot in &mut self.control_slots {
            match slot {
                FluxLoadedSlot::FluxRedux {
                    redux_tokens_f32,
                    b_redux,
                    s_redux,
                    txt_dim,
                    envelope,
                } => {
                    let (lf, bw, active) = if b_lanes == 1 && cond.is_uncond_lane {
                        let (lf2, bw, _) = envelope.evaluate_step_grid(percent, 2, 1, &[0], 1, None);
                        let sc = lf2[1] * bw[0];
                        (vec![sc], vec![1.0], sc.abs() > 1e-8)
                    } else {
                        envelope.evaluate_step_grid(percent, b_lanes, 1, &[0], 1, None)
                    };
                    if active {
                        let base_c = eff_cond.as_ref().unwrap_or(cond);
                        let b_txt = base_c.b_ctx.max(b_lanes);
                        let bw0 = bw[0];
                        let mut expanded_ctx = if base_c.b_ctx == b_txt {
                            base_c.context_f32.as_ref().clone()
                        } else {
                            let mut v = Vec::with_capacity(b_txt * base_c.s_txt * base_c.txt_dim);
                            for li in 0..b_txt {
                                let si = li % base_c.b_ctx.max(1);
                                let chunk = base_c.s_txt * base_c.txt_dim;
                                v.extend_from_slice(&base_c.context_f32[si * chunk..(si + 1) * chunk]);
                            }
                            v
                        };
                        let mut scaled_redux = Vec::with_capacity(b_txt * (*s_redux) * (*txt_dim));
                        for li in 0..b_txt {
                            let ri = li % (*b_redux).max(1);
                            let sc = lf[li.min(lf.len() - 1)] * bw0;
                            let r_slice =
                                &redux_tokens_f32[ri * (*s_redux) * (*txt_dim)..(ri + 1) * (*s_redux) * (*txt_dim)];
                            for &rv in r_slice {
                                scaled_redux.push(rv * sc);
                            }
                        }
                        let (cat_ctx, new_s) = FluxReduxProjector::append_to_t5_context_f32(
                            &mut expanded_ctx,
                            b_txt,
                            base_c.s_txt,
                            &scaled_redux,
                            b_txt,
                            *s_redux,
                            *txt_dim,
                        )?;
                        let mut next_c = base_c.clone();
                        next_c.context_f32 = Arc::new(cat_ctx);
                        next_c.b_ctx = b_txt;
                        next_c.s_txt = new_s;
                        eff_cond = Some(next_c);
                    }
                }
                FluxLoadedSlot::StructuralConcat { runner, concat_vmm } => {
                    if shape.c < self.engine.in_channels() {
                        let x_host = download_device_tensor_to_f32(
                            &self.backend,
                            eff_x_dev,
                            eff_x_dtype,
                            b_lanes * shape.c * shape.h * shape.w,
                        )?;
                        let mut eval_env = runner.envelope.clone();
                        if b_lanes == 1 && cond.is_uncond_lane {
                            let (lf2, bw, _) =
                                eval_env.evaluate_step_grid(percent, 2, 1, &[0], 1, None);
                            eval_env.strength = lf2[1] * bw[0];
                            eval_env.start_percent = 0.0;
                            eval_env.end_percent = 1.0;
                            eval_env.timestep_keyframes = None;
                        }
                        let cat_f32 = if b_lanes == 1 && cond.is_uncond_lane {
                            let mut tmp_r = runner.clone();
                            tmp_r.envelope = eval_env;
                            tmp_r.concat_with_noisy_x(
                                &x_host,
                                b_lanes,
                                shape.c,
                                shape.h,
                                shape.w,
                                percent,
                                step_ss.y_norm,
                                step_ss.x_norm,
                            )?
                        } else {
                            runner.concat_with_noisy_x(
                                &x_host,
                                b_lanes,
                                shape.c,
                                shape.h,
                                shape.w,
                                percent,
                                step_ss.y_norm,
                                step_ss.x_norm,
                            )?
                        };
                        let need = (cat_f32.len() * 4).max(256);
                        if concat_vmm.as_ref().map(|v| v.mapped_bytes() < need).unwrap_or(true) {
                            *concat_vmm = Some(VmmAllocation::alloc(&self.backend, need)?);
                        }
                        let cv = concat_vmm.as_ref().unwrap();
                        cv.copy_from_host_async(
                            0,
                            bytemuck::cast_slice(&cat_f32),
                            self.backend.compute_stream(),
                        )?;
                        eff_x_dev = cv.as_ptr();
                        eff_x_dtype = DType::F32;
                    }
                }
                _ => {}
            }
        }

        let active_cond = eff_cond.as_ref().unwrap_or(cond);
        let (ctx_ptr, _, y_ptr, _, _) = self.cond_cache.ensure_cond(&self.backend, active_cond)?;
        let g_arr = active_cond.guidance.map(|g| [g]);

        // 2. Attach FluxControlNet residual ops & USO Style post-`txt_in` prefix
        self.engine.clear_control_residual_slots();
        self.engine.clear_uso_post_txt_prefix();
        let n_double = self.engine.depth_double();
        let n_single = self.engine.depth_single();
        let tot_flux_blocks = (n_double + n_single).max(1);

        for slot in &mut self.control_slots {
            match slot {
                FluxLoadedSlot::FluxControlNet {
                    engine: cn,
                    table,
                    envelope,
                    hint_vmm,
                    union_mode,
                } => {
                    if upload_slot_schedule_for_step(
                        envelope,
                        table,
                        percent,
                        b_lanes,
                        active_cond.is_uncond_lane,
                        1,
                        &step_ss,
                        tot_flux_blocks,
                        Some(n_double),
                    )? {
                        let _ = cn.forward_device(
                            eff_x_dev,
                            eff_x_dtype,
                            hint_vmm.as_ptr(),
                            DType::F32,
                            timesteps,
                            g_arr.as_ref().map(|a| a.as_slice()),
                            ctx_ptr,
                            active_cond.s_txt,
                            y_ptr,
                            *union_mode,
                            b_lanes,
                            shape.h,
                            shape.w,
                            n_double,
                            n_single,
                            1.0,
                        )?;
                        let (d_ops, s_ops) =
                            cn.modulated_ops(n_double, n_single, table as *const ControlScheduleDeviceTable);
                        self.engine.add_modulated_control_ops(&d_ops, &s_ops);
                    }
                }
                FluxLoadedSlot::UsoStyle {
                    projector,
                    uso_layers,
                    b_img,
                    envelope,
                } => {
                    let (lf, bw, active) = if b_lanes == 1 && active_cond.is_uncond_lane {
                        let (lf2, bw, _) = envelope.evaluate_step_grid(percent, 2, 1, &[0], 1, None);
                        let sc = lf2[1] * bw[0];
                        (vec![sc], vec![1.0], sc.abs() > 1e-8)
                    } else {
                        envelope.evaluate_step_grid(percent, b_lanes, 1, &[0], 1, None)
                    };
                    if active {
                        let bw0 = bw[0];
                        let lane_scales: Vec<f32> = lf.into_iter().map(|v| v * bw0).collect();
                        let (u_ptr, b_u, s_u) =
                            projector.project_to_device_bf16(uso_layers, *b_img, &lane_scales)?;
                        self.engine.set_uso_post_txt_prefix(u_ptr, b_u, s_u);
                    }
                }
                _ => {}
            }
        }

        let res = if tile_yx_patch_offset.0.abs() > 1e-6 || tile_yx_patch_offset.1.abs() > 1e-6 {
            self.engine.forward_single_tile_device(
                eff_x_dev,
                eff_x_dtype,
                timesteps,
                ctx_ptr,
                active_cond.s_txt,
                y_ptr,
                g_arr.as_ref().map(|a| a.as_slice()),
                out_dev,
                out_dtype,
                b_lanes,
                shape.h,
                shape.w,
                tile_yx_patch_offset.0,
                tile_yx_patch_offset.1,
            )
        } else {
            self.engine.forward_device(
                eff_x_dev,
                eff_x_dtype,
                timesteps,
                ctx_ptr,
                active_cond.s_txt,
                y_ptr,
                g_arr.as_ref().map(|a| a.as_slice()),
                out_dev,
                out_dtype,
                b_lanes,
                shape.h,
                shape.w,
            )
        };
        self.engine.clear_control_residual_slots();
        self.engine.clear_uso_post_txt_prefix();
        res
    }
    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let out_elems = shape.b * shape.f * self.engine.out_channels() * shape.h * shape.w;
        let (x_ptr, out_ptr) = self.host_io.prepare(&self.backend, x_f32, out_elems)?;
        unsafe {
            self.forward_raw_device(
                x_ptr,
                DType::F32,
                shape,
                timesteps,
                cond,
                tile_yx_patch_offset,
                full_spatial_hw,
                out_ptr,
                DType::F32,
            )?;
        }
        self.host_io.finish(&self.backend, out_elems)
    }
}


struct NextDiTLoadedSlot {
    engine: NextDiTFunControlEngine,
    table: ControlScheduleDeviceTable,
    envelope: ControlSlotEnvelope,
}

pub struct UnifiedNextDiTModel {
    backend: Arc<CudaBackend>,
    pub engine: NextDiTEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
    control_slots: Vec<NextDiTLoadedSlot>,
    step_state: ActiveStepState,
}

impl UnifiedNextDiTModel {
    pub fn new(backend: Arc<CudaBackend>, engine: NextDiTEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
            control_slots: Vec::new(),
            step_state: ActiveStepState::new(),
        }
    }
}

impl ParkableStage for UnifiedNextDiTModel {
    fn stage_name(&self) -> &str {
        self.engine.stage_name()
    }
    fn is_parked(&self) -> bool {
        self.engine.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.cond_cache.clear();
        self.host_io.clear();
        let mut freed = self.engine.park_to_host()?;
        for slot in &mut self.control_slots {
            freed += slot.engine.park_to_host()?;
        }
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        let mut mapped = self.engine.resume_on_gpu(headroom_bytes)?;
        for slot in &mut self.control_slots {
            mapped += slot.engine.resume_on_gpu(headroom_bytes)?;
        }
        Ok(mapped)
    }
}

impl DiffusionModel for UnifiedNextDiTModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::NextDiT
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        FamilyMediaDescriptor {
            family_name: "nextdit",
            has_temporal: false,
            temporal_wrappable: false,
            spatial_wrappable: true,
            temporal_chunk_rule: None,
            secondary_temporal_profile: None,
        }
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        self.engine.in_channels()
    }
    fn out_channels(&self) -> usize {
        self.engine.out_channels()
    }
    fn context_dim(&self) -> usize {
        self.engine.cap_feat_dim()
    }
    fn patch_size(&self) -> usize {
        self.engine.patch_size()
    }
    fn num_resident_blocks(&self) -> usize {
        self.engine.num_resident_blocks()
    }
    fn total_blocks(&self) -> usize {
        self.engine.total_blocks()
    }
    fn mapped_vmm_bytes(&self) -> usize {
        let mut tot = self.engine.mapped_vmm_bytes();
        for s in &self.control_slots {
            tot += s.engine.mapped_vmm_bytes() + s.table.mapped_vmm_bytes();
        }
        tot
    }
    fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.engine.attach_adapter_hooks(hooks)
    }
    fn clear_adapter_hooks(&mut self) {
        self.engine.clear_adapter_hooks();
    }
    fn update_hook_step_scales(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        self.engine
            .update_hook_step_scales(curr_sigma, max_sigma, b_lanes, lane_mult_overrides)
    }
    fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.engine.set_window_plan_layers(layers);
    }
    fn clear_window_plan(&mut self) {
        self.engine.clear_window_plan();
    }
    fn attach_control_slots(&mut self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        self.clear_control_slots();
        for spec in slots {
            let ckpt = spec
                .ckpt_path
                .as_ref()
                .context("NextDiT control_slot requires 'ckpt_path'")?;
            let mut eng = NextDiTFunControlEngine::load(&self.backend, ckpt)?;
            let (b_c, c_c, h_lat, w_lat) = if !spec.hint_shape.is_empty() {
                if spec.hint_shape.len() != 4 {
                    bail!("NextDiT Fun control 'hint' expected 4D [B, C, H, W], got {:?}", spec.hint_shape);
                }
                (spec.hint_shape[0], spec.hint_shape[1], spec.hint_shape[2], spec.hint_shape[3])
            } else if !spec.inpaint_shape.is_empty() {
                if spec.inpaint_shape.len() != 4 {
                    bail!("NextDiT Fun control 'inpaint' expected 4D [B, C, H, W], got {:?}", spec.inpaint_shape);
                }
                (spec.inpaint_shape[0], 0, spec.inpaint_shape[2], spec.inpaint_shape[3])
            } else {
                bail!("NextDiT Fun control slot requires 'hint' or 'inpaint' latent tensor");
            };
            eng.prepare_latent_cond_host_f32(
                spec.hint_f32.as_deref().map(|v| v.as_slice()),
                spec.mask_f32.as_deref().map(|v| v.as_slice()),
                spec.inpaint_f32.as_deref().map(|v| v.as_slice()),
                spec.inpaint_mask_is_regen,
                spec.apply_process_in,
                b_c,
                c_c,
                h_lat,
                w_lat,
            )?;
            let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
            self.control_slots.push(NextDiTLoadedSlot {
                engine: eng,
                table,
                envelope: spec.envelope,
            });
        }
        Ok(self.control_slots.len())
    }
    fn clear_control_slots(&mut self) {
        self.engine.clear_control_hooks();
        self.control_slots.clear();
    }
    fn update_control_step(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        step_percent_override: Option<f32>,
        total_frames: Option<usize>,
        active_t_indices: Option<&[usize]>,
        y_norm: (f32, f32),
        x_norm: (f32, f32),
    ) -> Result<()> {
        self.step_state.sigma = curr_sigma;
        self.step_state.max_sigma = max_sigma;
        if let Some(p) = step_percent_override {
            self.step_state.percent = p.clamp(0.0, 1.0);
            self.step_state.percent_explicit = true;
        } else {
            self.step_state.percent =
                family_sigma_to_percent(DiffusionFamilyKind::NextDiT, curr_sigma, max_sigma);
            self.step_state.percent_explicit = false;
        }
        self.step_state.total_frames = total_frames;
        self.step_state.active_t_indices = active_t_indices.map(|s| s.to_vec());
        self.step_state.y_norm = y_norm;
        self.step_state.x_norm = x_norm;
        Ok(())
    }
    unsafe fn forward_raw_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if self.engine.is_parked() {
            self.engine.resume_on_gpu(512 << 20)?;
        }
        let (ctx_ptr, _, _, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let b = shape.b * shape.f;
        let b_ctx = cond.b_ctx.max(1);
        let percent = self
            .step_state
            .effective_percent(DiffusionFamilyKind::NextDiT, timesteps);
        let mut step_ss = self.step_state.clone();
        if let Some((fh, fw)) = full_spatial_hw {
            let p = self.engine.patch_size();
            let y0 = (tile_yx_patch_offset.0 * (p as f32)) / (fh.max(1) as f32);
            let x0 = (tile_yx_patch_offset.1 * (p as f32)) / (fw.max(1) as f32);
            step_ss.y_norm = (
                y0.clamp(0.0, 1.0),
                (y0 + (shape.h as f32) / (fh.max(1) as f32)).clamp(0.0, 1.0),
            );
            step_ss.x_norm = (
                x0.clamp(0.0, 1.0),
                (x0 + (shape.w as f32) / (fw.max(1) as f32)).clamp(0.0, 1.0),
            );
        }

        self.engine.clear_control_hooks();
        let mut hooks: Vec<*mut dyn NextDiTControlHook> = Vec::new();
        for slot in &mut self.control_slots {
            if slot.engine.is_parked() {
                slot.engine.resume_on_gpu(512 << 20)?;
            }
            let nb = slot.engine.n_control_layers().max(1);
            if upload_slot_schedule_for_step(
                &slot.envelope,
                &mut slot.table,
                percent,
                b.max(1),
                cond.is_uncond_lane,
                1,
                &step_ss,
                nb,
                None,
            )? {
                slot.engine
                    .set_schedule_table(&slot.table as *const ControlScheduleDeviceTable);
                hooks.push(&mut slot.engine as *mut dyn NextDiTControlHook);
            }
        }
        if !hooks.is_empty() {
            self.engine.set_control_hooks(hooks);
        }

        let res = if tile_yx_patch_offset.0.abs() > 1e-6 || tile_yx_patch_offset.1.abs() > 1e-6 {
            self.engine.forward_tile_device(
                x_dev,
                b,
                shape.c,
                shape.h,
                shape.w,
                x_dtype,
                timesteps,
                ctx_ptr,
                b_ctx,
                cond.s_txt,
                tile_yx_patch_offset.0,
                tile_yx_patch_offset.1,
                out_dev,
                out_dtype,
            )
        } else {
            self.engine.forward_device(
                x_dev,
                b,
                shape.c,
                shape.h,
                shape.w,
                x_dtype,
                timesteps,
                ctx_ptr,
                b_ctx,
                cond.s_txt,
                out_dev,
                out_dtype,
            )
        };
        self.engine.clear_control_hooks();
        res
    }
    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let out_elems = shape.b * shape.f * self.engine.out_channels() * shape.h * shape.w;
        let (x_ptr, out_ptr) = self.host_io.prepare(&self.backend, x_f32, out_elems)?;
        unsafe {
            self.forward_raw_device(
                x_ptr,
                DType::F32,
                shape,
                timesteps,
                cond,
                tile_yx_patch_offset,
                full_spatial_hw,
                out_ptr,
                DType::F32,
            )?;
        }
        self.host_io.finish(&self.backend, out_elems)
    }
}


enum QwenLoadedSlot {
    InstantXControlNet {
        engine: QwenImageControlNetEngine,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
        hint_vmm: VmmAllocation,
    },
    DiffSynthBlockWise {
        engine: QwenImageDiffSynthBlockWiseEngine,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
    },
    FunControl {
        engine: QwenImageFunControlEngine,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
        hint_vmm: VmmAllocation,
        hint_c: usize,
    },
}

pub struct UnifiedQwenImageModel {
    backend: Arc<CudaBackend>,
    pub engine: QwenImageEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
    control_slots: Vec<QwenLoadedSlot>,
    step_state: ActiveStepState,
}

impl UnifiedQwenImageModel {
    pub fn new(backend: Arc<CudaBackend>, engine: QwenImageEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
            control_slots: Vec::new(),
            step_state: ActiveStepState::new(),
        }
    }
}

impl ParkableStage for UnifiedQwenImageModel {
    fn stage_name(&self) -> &str {
        self.engine.stage_name()
    }
    fn is_parked(&self) -> bool {
        self.engine.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.cond_cache.clear();
        self.host_io.clear();
        let mut freed = self.engine.park_to_host()?;
        for slot in &mut self.control_slots {
            match slot {
                QwenLoadedSlot::InstantXControlNet { engine, .. } => {
                    freed += engine.park_to_host()?;
                }
                QwenLoadedSlot::DiffSynthBlockWise { engine, .. } => {
                    freed += engine.park_to_host()?;
                }
                QwenLoadedSlot::FunControl { engine, .. } => {
                    freed += engine.park_to_host()?;
                }
            }
        }
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        let mut mapped = self.engine.resume_on_gpu(headroom_bytes)?;
        for slot in &mut self.control_slots {
            match slot {
                QwenLoadedSlot::InstantXControlNet { engine, .. } => {
                    mapped += engine.resume_on_gpu(headroom_bytes)?;
                }
                QwenLoadedSlot::DiffSynthBlockWise { engine, .. } => {
                    mapped += engine.resume_on_gpu(headroom_bytes)?;
                }
                QwenLoadedSlot::FunControl { engine, .. } => {
                    mapped += engine.resume_on_gpu(headroom_bytes)?;
                }
            }
        }
        Ok(mapped)
    }
}

impl DiffusionModel for UnifiedQwenImageModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::QwenImage
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        FamilyMediaDescriptor {
            family_name: "qwen_image",
            has_temporal: false,
            temporal_wrappable: false,
            spatial_wrappable: true,
            temporal_chunk_rule: None,
            secondary_temporal_profile: None,
        }
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        self.engine.in_channels()
    }
    fn out_channels(&self) -> usize {
        self.engine.out_channels()
    }
    fn context_dim(&self) -> usize {
        self.engine.joint_attention_dim()
    }
    fn patch_size(&self) -> usize {
        self.engine.patch_size()
    }
    fn num_resident_blocks(&self) -> usize {
        self.engine.num_resident_blocks()
    }
    fn total_blocks(&self) -> usize {
        self.engine.num_layers()
    }
    fn mapped_vmm_bytes(&self) -> usize {
        let mut tot = self.engine.mapped_vmm_bytes();
        for slot in &self.control_slots {
            match slot {
                QwenLoadedSlot::InstantXControlNet { engine, table, hint_vmm, .. } => {
                    tot += engine.mapped_vmm_bytes() + table.mapped_vmm_bytes() + hint_vmm.mapped_bytes();
                }
                QwenLoadedSlot::DiffSynthBlockWise { engine, table, .. } => {
                    tot += engine.mapped_vmm_bytes() + table.mapped_vmm_bytes();
                }
                QwenLoadedSlot::FunControl { engine, table, hint_vmm, .. } => {
                    tot += engine.mapped_vmm_bytes() + table.mapped_vmm_bytes() + hint_vmm.mapped_bytes();
                }
            }
        }
        tot
    }
    fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.engine.attach_adapter_hooks(hooks)
    }
    fn clear_adapter_hooks(&mut self) {
        self.engine.clear_adapter_hooks();
    }
    fn update_hook_step_scales(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        self.engine
            .update_hook_step_scales(curr_sigma, max_sigma, b_lanes, lane_mult_overrides)
    }
    fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.engine.set_window_plan_layers(layers);
    }
    fn clear_window_plan(&mut self) {
        self.engine.clear_window_plan();
    }
    fn attach_control_slots(&mut self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        self.clear_control_slots();
        for spec in slots {
            let ckpt = spec
                .ckpt_path
                .as_ref()
                .context("QwenImage control_slot requires 'ckpt_path'")?;
            let st = SafetensorsFile::open(ckpt)?;
            let kind_str = if let Some(ref k) = spec.kind_override {
                k.to_ascii_lowercase()
            } else {
                detect_control_archive_kind(&st)?.as_str().to_string()
            };

            match kind_str.as_str() {
                "qwen_controlnet" | "controlnet" => {
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("QwenImageControlNet slot requires 'hint' tensor")?;
                    let eng = QwenImageControlNetEngine::from_archive(&self.backend, &st)?;
                    let hint_vmm = VmmAllocation::alloc(&self.backend, (hint.len() * 4).max(256))?;
                    hint_vmm.copy_from_host_async(
                        0,
                        bytemuck::cast_slice(hint),
                        self.backend.compute_stream(),
                    )?;
                    self.backend.sync_compute()?;
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(QwenLoadedSlot::InstantXControlNet {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                        hint_vmm,
                    });
                }
                "qwen_diffsynth" | "diffsynth" => {
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("QwenImageDiffSynth slot requires 'hint' latent tensor")?;
                    let (b_h, c_h, h_lat, w_lat) = match spec.hint_shape.as_slice() {
                        &[b, c, h, w] => (b, c, h, w),
                        &[b, c, 1, h, w] => (b, c, h, w),
                        other => bail!(
                            "QwenImageDiffSynth hint expected [B, C, H, W] or [B, C, 1, H, W], got {:?}",
                            other
                        ),
                    };
                    let mut eng = QwenImageDiffSynthBlockWiseEngine::from_archive(&self.backend, &st)?;
                    eng.prepare_latent_hint_host_f32(
                        hint,
                        spec.mask_f32.as_deref().map(|v| v.as_slice()),
                        spec.inpaint_mask_is_regen,
                        spec.apply_process_in,
                        b_h,
                        c_h,
                        h_lat,
                        w_lat,
                    )?;
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(QwenLoadedSlot::DiffSynthBlockWise {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                    });
                }
                "qwen_fun_control" | "fun_control" => {
                    let eng = QwenImageFunControlEngine::from_archive(&self.backend, &st)?;
                    let norm_4d = |sh: &[usize]| -> Option<(usize, usize, usize, usize)> {
                        match sh {
                            &[b, c, h, w] => Some((b, c, h, w)),
                            &[b, c, 1, h, w] => Some((b, c, h, w)),
                            _ => None,
                        }
                    };
                    let (b_h, hint_c_raw, h_lat, w_lat) = if let Some(d4) = norm_4d(&spec.hint_shape) {
                        d4
                    } else if let Some((b, _c, h, w)) = norm_4d(&spec.inpaint_shape) {
                        (b, 0, h, w)
                    } else {
                        bail!("QwenImageFunControl slot requires 4D or 5D(T=1) 'hint' or 'inpaint' latent tensor");
                    };
                    let hw = h_lat * w_lat;
                    let (packed_hint, hint_c) = if spec.inpaint_f32.is_some()
                        || spec.mask_f32.is_some()
                        || hint_c_raw == 33
                    {
                        if hint_c_raw == 33
                            && spec.inpaint_f32.is_none()
                            && spec.mask_f32.is_none()
                        {
                            let mut h33 = spec.hint_f32.as_ref().unwrap().as_ref().clone();
                            if spec.apply_process_in {
                                for bi in 0..b_h {
                                    let mut c16 = h33[bi * 33 * hw..bi * 33 * hw + 16 * hw].to_vec();
                                    wan_process_latent_in_inplace(&mut c16, 1, 16, hw)?;
                                    h33[bi * 33 * hw..bi * 33 * hw + 16 * hw].copy_from_slice(&c16);
                                    let mut i16 =
                                        h33[bi * 33 * hw + 17 * hw..(bi + 1) * 33 * hw].to_vec();
                                    wan_process_latent_in_inplace(&mut i16, 1, 16, hw)?;
                                    h33[bi * 33 * hw + 17 * hw..(bi + 1) * 33 * hw]
                                        .copy_from_slice(&i16);
                                }
                            }
                            (h33, 33usize)
                        } else {
                            let mut full33 = vec![0.0f32; b_h * 33 * hw];
                            if let Some(ref ch) = spec.hint_f32 {
                                let mut c_norm = ch[..b_h * 16 * hw].to_vec();
                                if spec.apply_process_in {
                                    wan_process_latent_in_inplace(&mut c_norm, b_h, 16, hw)?;
                                }
                                for bi in 0..b_h {
                                    full33[bi * 33 * hw..bi * 33 * hw + 16 * hw]
                                        .copy_from_slice(&c_norm[bi * 16 * hw..(bi + 1) * 16 * hw]);
                                }
                            }
                            for bi in 0..b_h {
                                let m_dst = &mut full33[bi * 33 * hw + 16 * hw..bi * 33 * hw + 17 * hw];
                                if let Some(ref mf) = spec.mask_f32 {
                                    let m_bi = (bi * hw).min(mf.len().saturating_sub(hw));
                                    for p in 0..hw {
                                        let mv = mf[m_bi + p];
                                        m_dst[p] = if spec.inpaint_mask_is_regen { 1.0 - mv } else { mv };
                                    }
                                } else if spec.inpaint_f32.is_some() {
                                    m_dst.fill(1.0);
                                } else {
                                    m_dst.fill(0.0);
                                }
                            }
                            if let Some(ref inp) = spec.inpaint_f32 {
                                let mut i_norm = inp[..b_h * 16 * hw].to_vec();
                                if spec.apply_process_in {
                                    wan_process_latent_in_inplace(&mut i_norm, b_h, 16, hw)?;
                                }
                                for bi in 0..b_h {
                                    for c in 0..16 {
                                        for p in 0..hw {
                                            let keep = full33[bi * 33 * hw + 16 * hw + p];
                                            let iv = i_norm[(bi * 16 + c) * hw + p];
                                            full33[(bi * 33 + 17 + c) * hw + p] =
                                                if keep > 0.5 { iv } else { 0.0 };
                                        }
                                    }
                                }
                            }
                            (full33, 33usize)
                        }
                    } else {
                        let mut c16 = spec
                            .hint_f32
                            .as_ref()
                            .context("QwenImageFunControl requires 'hint'")?[..b_h * 16 * hw]
                            .to_vec();
                        if spec.apply_process_in {
                            wan_process_latent_in_inplace(&mut c16, b_h, 16, hw)?;
                        }
                        (c16, 16usize)
                    };
                    let hint_vmm =
                        VmmAllocation::alloc(&self.backend, (packed_hint.len() * 4).max(256))?;
                    hint_vmm.copy_from_host_async(
                        0,
                        bytemuck::cast_slice(&packed_hint),
                        self.backend.compute_stream(),
                    )?;
                    self.backend.sync_compute()?;
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(QwenLoadedSlot::FunControl {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                        hint_vmm,
                        hint_c,
                    });
                }
                other => bail!("Unsupported control_slot kind '{other}' for QwenImage family"),
            }
        }
        Ok(self.control_slots.len())
    }
    fn clear_control_slots(&mut self) {
        self.engine.clear_control_residual_slots();
        self.control_slots.clear();
    }
    fn update_control_step(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        step_percent_override: Option<f32>,
        total_frames: Option<usize>,
        active_t_indices: Option<&[usize]>,
        y_norm: (f32, f32),
        x_norm: (f32, f32),
    ) -> Result<()> {
        self.step_state.sigma = curr_sigma;
        self.step_state.max_sigma = max_sigma;
        if let Some(p) = step_percent_override {
            self.step_state.percent = p.clamp(0.0, 1.0);
            self.step_state.percent_explicit = true;
        } else {
            self.step_state.percent =
                family_sigma_to_percent(DiffusionFamilyKind::QwenImage, curr_sigma, max_sigma);
            self.step_state.percent_explicit = false;
        }
        self.step_state.total_frames = total_frames;
        self.step_state.active_t_indices = active_t_indices.map(|s| s.to_vec());
        self.step_state.y_norm = y_norm;
        self.step_state.x_norm = x_norm;
        Ok(())
    }
    unsafe fn forward_raw_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if self.engine.is_parked() {
            self.engine.resume_on_gpu(512 << 20)?;
        }
        let (ctx_ptr, _, _, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let b = (shape.b * shape.f).max(1);
        let percent = self
            .step_state
            .effective_percent(DiffusionFamilyKind::QwenImage, timesteps);
        let mut step_ss = self.step_state.clone();
        if let Some((fh, fw)) = full_spatial_hw {
            let p = self.engine.patch_size();
            let y0 = (tile_yx_patch_offset.0 * (p as f32)) / (fh.max(1) as f32);
            let x0 = (tile_yx_patch_offset.1 * (p as f32)) / (fw.max(1) as f32);
            step_ss.y_norm = (
                y0.clamp(0.0, 1.0),
                (y0 + (shape.h as f32) / (fh.max(1) as f32)).clamp(0.0, 1.0),
            );
            step_ss.x_norm = (
                x0.clamp(0.0, 1.0),
                (x0 + (shape.w as f32) / (fw.max(1) as f32)).clamp(0.0, 1.0),
            );
        }

        self.engine.clear_control_residual_slots();
        let main_layers = self.engine.num_layers();
        let mut bw_hooks: Vec<*mut dyn QwenBlockWiseControlHook> = Vec::new();
        let mut mod_ops_accum = Vec::new();

        for slot in &mut self.control_slots {
            match slot {
                QwenLoadedSlot::InstantXControlNet {
                    engine: cn,
                    table,
                    envelope,
                    hint_vmm,
                } => {
                    if upload_slot_schedule_for_step(
                        envelope,
                        table,
                        percent,
                        b,
                        cond.is_uncond_lane,
                        1,
                        &step_ss,
                        main_layers.max(1),
                        None,
                    )? {
                        let _ = cn.forward_device(
                            x_dev,
                            x_dtype,
                            hint_vmm.as_ptr(),
                            DType::F32,
                            timesteps,
                            ctx_ptr,
                            cond.s_txt,
                            b,
                            shape.h,
                            shape.w,
                            main_layers,
                            1.0,
                        )?;
                        mod_ops_accum.extend(
                            cn.modulated_ops(main_layers, table as *const ControlScheduleDeviceTable),
                        );
                    }
                }
                QwenLoadedSlot::DiffSynthBlockWise {
                    engine: ds,
                    table,
                    envelope,
                } => {
                    if ds.is_parked() {
                        ds.resume_on_gpu(512 << 20)?;
                    }
                    let nb = ds.num_layers().max(1);
                    if upload_slot_schedule_for_step(
                        envelope,
                        table,
                        percent,
                        b,
                        cond.is_uncond_lane,
                        1,
                        &step_ss,
                        nb,
                        None,
                    )? {
                        ds.set_schedule_table(table as *const ControlScheduleDeviceTable);
                        bw_hooks.push(ds as *mut dyn QwenBlockWiseControlHook);
                    }
                }
                QwenLoadedSlot::FunControl {
                    engine: fc,
                    table,
                    envelope,
                    hint_vmm,
                    hint_c,
                } => {
                    if fc.is_parked() {
                        fc.resume_on_gpu(512 << 20)?;
                    }
                    let nb = fc.num_blocks().max(1);
                    if upload_slot_schedule_for_step(
                        envelope,
                        table,
                        percent,
                        b,
                        cond.is_uncond_lane,
                        1,
                        &step_ss,
                        nb,
                        None,
                    )? {
                        let _ = fc.forward_device(
                            &self.engine,
                            x_dev,
                            x_dtype,
                            hint_vmm.as_ptr(),
                            DType::F32,
                            *hint_c,
                            timesteps,
                            ctx_ptr,
                            cond.s_txt,
                            b,
                            shape.h,
                            shape.w,
                            1.0,
                        )?;
                        mod_ops_accum.extend(
                            fc.modulated_ops(main_layers, table as *const ControlScheduleDeviceTable),
                        );
                    }
                }
            }
        }
        if !mod_ops_accum.is_empty() {
            self.engine.add_modulated_control_ops(&mod_ops_accum);
        }
        if !bw_hooks.is_empty() {
            self.engine.set_blockwise_hooks(bw_hooks);
        }

        let res = if tile_yx_patch_offset.0.abs() > 1e-6
            || tile_yx_patch_offset.1.abs() > 1e-6
            || full_spatial_hw.is_some()
        {
            let p = self.engine.patch_size();
            let (fh, fw) = full_spatial_hw.unwrap_or((shape.h, shape.w));
            let full_h_len = (fh + (p / 2)) / p;
            let full_w_len = (fw + (p / 2)) / p;
            self.engine.forward_single_tile_device(
                x_dev,
                x_dtype,
                timesteps,
                ctx_ptr,
                cond.s_txt,
                out_dev,
                out_dtype,
                b,
                shape.h,
                shape.w,
                full_h_len,
                full_w_len,
                tile_yx_patch_offset.0,
                tile_yx_patch_offset.1,
            )
        } else {
            self.engine.forward_device(
                x_dev,
                x_dtype,
                timesteps,
                ctx_ptr,
                cond.s_txt,
                out_dev,
                out_dtype,
                b,
                shape.h,
                shape.w,
            )
        };
        self.engine.clear_control_residual_slots();
        res
    }
    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let out_elems = shape.b * shape.f * self.engine.out_channels() * shape.h * shape.w;
        let (x_ptr, out_ptr) = self.host_io.prepare(&self.backend, x_f32, out_elems)?;
        unsafe {
            self.forward_raw_device(
                x_ptr,
                DType::F32,
                shape,
                timesteps,
                cond,
                tile_yx_patch_offset,
                full_spatial_hw,
                out_ptr,
                DType::F32,
            )?;
        }
        self.host_io.finish(&self.backend, out_elems)
    }
}


enum WanLoadedSlot {
    StructuralConcat {
        runner: WanStructuralConcatRunner,
        concat_vmm: Option<VmmAllocation>,
    },
    WanVace {
        vace_context_f32: Arc<Vec<f32>>,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
    },
    WanUni3C {
        engine: WanUni3CControlEngine,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
        render_latent_f32: Vec<f32>,
        b_ctrl: usize,
        c_render: usize,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        ctrl_in_vmm: Option<VmmAllocation>,
    },
}

pub struct UnifiedWanModel {
    backend: Arc<CudaBackend>,
    pub engine: WanEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
    control_slots: Vec<WanLoadedSlot>,
    step_state: ActiveStepState,
}

impl UnifiedWanModel {
    pub fn new(backend: Arc<CudaBackend>, engine: WanEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
            control_slots: Vec::new(),
            step_state: ActiveStepState::new(),
        }
    }
}

impl ParkableStage for UnifiedWanModel {
    fn stage_name(&self) -> &str {
        self.engine.stage_name()
    }
    fn is_parked(&self) -> bool {
        self.engine.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.cond_cache.clear();
        self.host_io.clear();
        let mut freed = self.engine.park_to_host()?;
        for slot in &mut self.control_slots {
            match slot {
                WanLoadedSlot::StructuralConcat { concat_vmm, .. } => {
                    if let Some(v) = concat_vmm.take() {
                        freed += v.mapped_bytes();
                    }
                }
                WanLoadedSlot::WanUni3C {
                    engine,
                    ctrl_in_vmm,
                    ..
                } => {
                    if let Some(v) = ctrl_in_vmm.take() {
                        freed += v.mapped_bytes();
                    }
                    freed += engine.park_to_host()?;
                }
                _ => {}
            }
        }
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        let mut mapped = self.engine.resume_on_gpu(headroom_bytes)?;
        for slot in &mut self.control_slots {
            if let WanLoadedSlot::WanUni3C { engine, .. } = slot {
                mapped += engine.resume_on_gpu(headroom_bytes)?;
            }
        }
        Ok(mapped)
    }
}

impl DiffusionModel for UnifiedWanModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::Wan
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        let mut md = FamilyMediaDescriptor::wan_video_dit();
        md.spatial_wrappable = true;
        md
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        self.engine.in_dim()
    }
    fn out_channels(&self) -> usize {
        self.engine.out_dim()
    }
    fn context_dim(&self) -> usize {
        self.engine.text_dim()
    }
    fn patch_size(&self) -> usize {
        2
    }
    fn num_resident_blocks(&self) -> usize {
        self.engine.num_resident_blocks()
    }
    fn total_blocks(&self) -> usize {
        self.engine.num_layers()
    }
    fn mapped_vmm_bytes(&self) -> usize {
        let mut tot = self.engine.mapped_vmm_bytes();
        for slot in &self.control_slots {
            match slot {
                WanLoadedSlot::WanVace { table, .. } => tot += table.mapped_vmm_bytes(),
                WanLoadedSlot::WanUni3C { engine, table, .. } => {
                    tot += engine.mapped_vmm_bytes() + table.mapped_vmm_bytes()
                }
                _ => {}
            }
        }
        tot
    }
    fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.engine.attach_adapter_hooks(hooks)
    }
    fn clear_adapter_hooks(&mut self) {
        self.engine.clear_adapter_hooks();
    }
    fn update_hook_step_scales(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        self.engine
            .update_hook_step_scales(curr_sigma, max_sigma, b_lanes, lane_mult_overrides)
    }
    fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.engine.set_window_plan_layers(layers);
    }
    fn clear_window_plan(&mut self) {
        self.engine.clear_window_plan();
    }
    fn attach_control_slots(&mut self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        self.clear_control_slots();
        let lat_dim = self.engine.out_dim();
        let extra_ch = self.engine.in_dim().saturating_sub(lat_dim);
        for spec in slots {
            let kind_str = if let Some(ref k) = spec.kind_override {
                k.to_ascii_lowercase()
            } else if let Some(ref p) = spec.ckpt_path {
                let st = SafetensorsFile::open(p)?;
                detect_control_archive_kind(&st)?.as_str().to_string()
            } else if self.engine.has_vace() && extra_ch == 0 {
                "wan_vace".to_string()
            } else {
                "structural_concat".to_string()
            };

            match kind_str.as_str() {
                "wan_uni3c" | "uni3c" => {
                    let ckpt = spec
                        .ckpt_path
                        .as_ref()
                        .context("WanUni3C slot requires 'ckpt_path'")?;
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("WanUni3C slot requires 'hint' render latent tensor")?;
                    if spec.hint_shape.len() != 5 {
                        bail!("WanUni3C hint expected 5D [B, C, F, H, W], got {:?}", spec.hint_shape);
                    }
                    let (b_c, c_r, f_l, h_l, w_l) = (
                        spec.hint_shape[0],
                        spec.hint_shape[1],
                        spec.hint_shape[2],
                        spec.hint_shape[3],
                        spec.hint_shape[4],
                    );
                    let mut render_lat = hint.as_ref().clone();
                    if spec.apply_process_in && c_r == 16 {
                        wan_process_latent_in_inplace(&mut render_lat, b_c, 16, f_l * h_l * w_l)?;
                    }
                    let eng = WanUni3CControlEngine::load(&self.backend, ckpt)?;
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(WanLoadedSlot::WanUni3C {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                        render_latent_f32: render_lat,
                        b_ctrl: b_c,
                        c_render: c_r,
                        f_lat: f_l,
                        h_lat: h_l,
                        w_lat: w_l,
                        ctrl_in_vmm: None,
                    });
                }
                "wan_vace" | "vace" => {
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("WanVace slot requires 'hint' (96-ch VACE context or 16-ch inactive latent)")?;
                    if spec.hint_shape.len() != 5 {
                        bail!("WanVace hint expected 5D [B, C, T, H, W], got {:?}", spec.hint_shape);
                    }
                    let (b_v, c_v, t_l, h_l, w_l) = (
                        spec.hint_shape[0],
                        spec.hint_shape[1],
                        spec.hint_shape[2],
                        spec.hint_shape[3],
                        spec.hint_shape[4],
                    );
                    let vace_ctx = if c_v == 96 && spec.inpaint_f32.is_none() {
                        Arc::clone(hint)
                    } else {
                        let react = spec
                            .inpaint_f32
                            .as_ref()
                            .context("WanVace with 16-ch inactive 'hint' requires 16-ch reactive 'inpaint' latent")?;
                        let mask_frames = match spec.mask_shape.as_slice() {
                            &[f, _, _] => f,
                            &[_, f, _, _] => f,
                            &[_, _, f, _, _] => f,
                            _ => 0,
                        };
                        let built = build_wan_vace_context_f32(
                            hint,
                            react,
                            spec.apply_process_in,
                            spec.mask_f32.as_deref().map(|v| v.as_slice()),
                            mask_frames,
                            b_v,
                            t_l,
                            h_l,
                            w_l,
                        )?;
                        Arc::new(built)
                    };
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(WanLoadedSlot::WanVace {
                        vace_context_f32: vace_ctx,
                        table,
                        envelope: spec.envelope,
                    });
                }
                "wan_fun_control" => {
                    if extra_ch == 0 {
                        bail!("Wan model in_dim == out_dim (no Fun Control extra channels)");
                    }
                    let (b_c, t_l, h_l, w_l) = if spec.hint_shape.len() == 5 {
                        (spec.hint_shape[0], spec.hint_shape[2], spec.hint_shape[3], spec.hint_shape[4])
                    } else if spec.inpaint_shape.len() == 5 {
                        (spec.inpaint_shape[0], spec.inpaint_shape[2], spec.inpaint_shape[3], spec.inpaint_shape[4])
                    } else {
                        bail!("wan_fun_control slot requires 5D 'hint' (control_video_latent) or 'inpaint' (start_latent)");
                    };
                    let ctrl_opt = spec
                        .hint_f32
                        .as_deref()
                        .map(|v| (v.as_slice(), spec.apply_process_in));
                    let start_opt = spec.inpaint_f32.as_deref().map(|v| {
                        let st_t = if spec.inpaint_shape.len() == 5 {
                            spec.inpaint_shape[2]
                        } else {
                            1
                        };
                        let spf = if spec.start_pixel_frames > 0 {
                            spec.start_pixel_frames
                        } else {
                            1 + 4 * st_t.saturating_sub(1)
                        };
                        (v.as_slice(), st_t, spf, spec.apply_process_in)
                    });
                    let runner = WanStructuralConcatRunner::from_fun_control_latents(
                        lat_dim,
                        extra_ch,
                        ctrl_opt,
                        start_opt,
                        b_c,
                        t_l,
                        h_l,
                        w_l,
                        spec.envelope,
                    )?;
                    self.control_slots.push(WanLoadedSlot::StructuralConcat {
                        runner,
                        concat_vmm: None,
                    });
                }
                "structural_concat" | "wan_structural_concat" | "wan_i2v" | "wan_flf2v"
                | "wan_inpaint" => {
                    if extra_ch == 0 {
                        bail!("Wan model in_dim == out_dim (no structural_concat extra channels)");
                    }
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("Wan structural_concat slot requires 5D 'hint' latent tensor")?;
                    if spec.hint_shape.len() != 5 {
                        bail!(
                            "Wan structural_concat hint expected 5D [B, C, T, H, W], got {:?}",
                            spec.hint_shape
                        );
                    }
                    let (b_c, c_img, t_l, h_l, w_l) = (
                        spec.hint_shape[0],
                        spec.hint_shape[1],
                        spec.hint_shape[2],
                        spec.hint_shape[3],
                        spec.hint_shape[4],
                    );
                    // Auto-route single `lat_dim` control latent on Fun Control checkpoints (`extra_ch == 2*lat_dim` or `2*lat_dim + 4`)!
                    let runner = if c_img == lat_dim
                        && (extra_ch == 2 * lat_dim || extra_ch == 2 * lat_dim + 4)
                    {
                        let start_opt = spec.inpaint_f32.as_deref().map(|v| {
                            let st_t = if spec.inpaint_shape.len() == 5 {
                                spec.inpaint_shape[2]
                            } else {
                                1
                            };
                            let spf = if spec.start_pixel_frames > 0 {
                                spec.start_pixel_frames
                            } else {
                                1 + 4 * st_t.saturating_sub(1)
                            };
                            (v.as_slice(), st_t, spf, spec.apply_process_in)
                        });
                        WanStructuralConcatRunner::from_fun_control_latents(
                            lat_dim,
                            extra_ch,
                            Some((hint.as_slice(), spec.apply_process_in)),
                            start_opt,
                            b_c,
                            t_l,
                            h_l,
                            w_l,
                            spec.envelope,
                        )?
                    } else {
                        let synth_mask: Option<Vec<f32>> = if spec.mask_f32.is_none()
                            && (spec.start_pixel_frames > 0 || spec.end_pixel_frames > 0)
                        {
                            Some(build_wan_start_end_subframe_mask_f32(
                                t_l,
                                h_l,
                                w_l,
                                spec.start_pixel_frames,
                                spec.end_pixel_frames,
                                spec.i2v_whole_latent_frame_mask,
                            ))
                        } else {
                            None
                        };
                        let mask_pair: Option<(&[f32], usize)> =
                            if let Some(ref mf) = spec.mask_f32 {
                                let hw = (h_l * w_l).max(1);
                                let f_m = mf.len() / hw;
                                Some((mf.as_slice(), f_m))
                            } else if let Some(ref sm) = synth_mask {
                                Some((sm.as_slice(), t_l * 4))
                            } else {
                                None
                            };
                        let mask_idx = if spec.concat_mask_index > 0 {
                            spec.concat_mask_index
                        } else if c_img == 2 * lat_dim && extra_ch == 2 * lat_dim + 4 {
                            lat_dim
                        } else {
                            0
                        };
                        WanStructuralConcatRunner::new(
                            lat_dim,
                            extra_ch,
                            hint,
                            spec.apply_process_in,
                            b_c,
                            c_img,
                            t_l,
                            h_l,
                            w_l,
                            mask_pair,
                            mask_idx,
                            spec.envelope,
                        )?
                    };
                    self.control_slots.push(WanLoadedSlot::StructuralConcat {
                        runner,
                        concat_vmm: None,
                    });
                }
                other => bail!("Unsupported control_slot kind '{other}' for Wan family"),
            }
        }
        Ok(self.control_slots.len())
    }
    fn clear_control_slots(&mut self) {
        self.engine.clear_control_residual_slots();
        unsafe {
            self.engine.set_vace_schedule_tables(Vec::new());
        }
        self.control_slots.clear();
    }
    fn update_control_step(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        step_percent_override: Option<f32>,
        total_frames: Option<usize>,
        active_t_indices: Option<&[usize]>,
        y_norm: (f32, f32),
        x_norm: (f32, f32),
    ) -> Result<()> {
        self.step_state.sigma = curr_sigma;
        self.step_state.max_sigma = max_sigma;
        if let Some(p) = step_percent_override {
            self.step_state.percent = p.clamp(0.0, 1.0);
            self.step_state.percent_explicit = true;
        } else {
            self.step_state.percent =
                family_sigma_to_percent(DiffusionFamilyKind::Wan, curr_sigma, max_sigma);
            self.step_state.percent_explicit = false;
        }
        self.step_state.total_frames = total_frames;
        self.step_state.active_t_indices = active_t_indices.map(|s| s.to_vec());
        self.step_state.y_norm = y_norm;
        self.step_state.x_norm = x_norm;
        Ok(())
    }
    unsafe fn forward_raw_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if self.engine.is_parked() {
            self.engine.resume_on_gpu(512 << 20)?;
        }
        let b_lanes = shape.b.max(1);
        let percent = self
            .step_state
            .effective_percent(DiffusionFamilyKind::Wan, timesteps);
        let mut step_ss = self.step_state.clone();
        if let Some((fh, fw)) = full_spatial_hw {
            let p = 2usize;
            let y0 = (tile_yx_patch_offset.0 * (p as f32)) / (fh.max(1) as f32);
            let x0 = (tile_yx_patch_offset.1 * (p as f32)) / (fw.max(1) as f32);
            step_ss.y_norm = (
                y0.clamp(0.0, 1.0),
                (y0 + (shape.h as f32) / (fh.max(1) as f32)).clamp(0.0, 1.0),
            );
            step_ss.x_norm = (
                x0.clamp(0.0, 1.0),
                (x0 + (shape.w as f32) / (fw.max(1) as f32)).clamp(0.0, 1.0),
            );
        }

        let mut eff_x_dev = x_dev;
        let mut eff_x_dtype = x_dtype;
        let mut eff_c = shape.c;
        let mut eff_cond: Option<DiffusionConditioning> = None;
        let mut vace_tables: Vec<*const ControlScheduleDeviceTable> = Vec::new();
        self.engine.clear_control_residual_slots();
        self.engine.set_vace_schedule_tables(Vec::new());

        let vace_nb = self.engine.vace_layers().max(1);
        for slot in &mut self.control_slots {
            match slot {
                WanLoadedSlot::StructuralConcat { runner, concat_vmm } => {
                    if eff_c < self.engine.in_dim() {
                        let x_host = download_device_tensor_to_f32(
                            &self.backend,
                            eff_x_dev,
                            eff_x_dtype,
                            b_lanes * eff_c * shape.f * shape.h * shape.w,
                        )?;
                        let cat_f32 = if b_lanes == 1 && cond.is_uncond_lane {
                            let default_t: Vec<usize>;
                            let ts: &[usize] = match step_ss.active_t_indices.as_deref() {
                                Some(s) if s.len() == shape.f => s,
                                _ => {
                                    default_t = (0..shape.f).collect();
                                    &default_t
                                }
                            };
                            let (lf2, bw, _) = runner.envelope.evaluate_step_grid(
                                percent,
                                2,
                                runner.latent_dims().0,
                                ts,
                                1,
                                None,
                            );
                            let mut tmp_r = runner.clone();
                            // Map uncond lane 1 frame multipliers onto lane 0 for single-lane uncond evaluation
                            let mut lkf = std::collections::BTreeMap::new();
                            for (fi, &g_t) in ts.iter().enumerate() {
                                lkf.insert(g_t as i32, lf2[shape.f + fi] * bw[0]);
                            }
                            tmp_r.envelope.strength = 1.0;
                            tmp_r.envelope.start_percent = 0.0;
                            tmp_r.envelope.end_percent = 1.0;
                            tmp_r.envelope.timestep_keyframes = None;
                            tmp_r.envelope.latent_keyframes = Some(
                                dinkster_nn::control_slots::ControlLatentKeyframeGroup {
                                    index_strengths: lkf,
                                    default_strength: 0.0,
                                },
                            );
                            tmp_r.concat_with_noisy_x(
                                &x_host,
                                b_lanes,
                                eff_c,
                                shape.f,
                                shape.h,
                                shape.w,
                                percent,
                                step_ss.active_t_indices.as_deref(),
                                step_ss.y_norm,
                                step_ss.x_norm,
                            )?
                        } else {
                            runner.concat_with_noisy_x(
                                &x_host,
                                b_lanes,
                                eff_c,
                                shape.f,
                                shape.h,
                                shape.w,
                                percent,
                                step_ss.active_t_indices.as_deref(),
                                step_ss.y_norm,
                                step_ss.x_norm,
                            )?
                        };
                        let need = (cat_f32.len() * 4).max(256);
                        if concat_vmm.as_ref().map(|v| v.mapped_bytes() < need).unwrap_or(true) {
                            *concat_vmm = Some(VmmAllocation::alloc(&self.backend, need)?);
                        }
                        let cv = concat_vmm.as_ref().unwrap();
                        cv.copy_from_host_async(
                            0,
                            bytemuck::cast_slice(&cat_f32),
                            self.backend.compute_stream(),
                        )?;
                        eff_x_dev = cv.as_ptr();
                        eff_x_dtype = DType::F32;
                        eff_c += runner.extra_channels();
                    }
                }
                WanLoadedSlot::WanVace {
                    vace_context_f32,
                    table,
                    envelope,
                } => {
                    if upload_slot_schedule_for_step(
                        envelope,
                        table,
                        percent,
                        b_lanes,
                        cond.is_uncond_lane,
                        shape.f.max(1),
                        &step_ss,
                        vace_nb,
                        None,
                    )? {
                        let mut nc = eff_cond.take().unwrap_or_else(|| cond.clone());
                        nc.vace_context_f32 = Some(Arc::clone(vace_context_f32));
                        nc.vace_strength = 1.0;
                        eff_cond = Some(nc);
                        vace_tables.push(table as *const ControlScheduleDeviceTable);
                    }
                }
                WanLoadedSlot::WanUni3C {
                    engine: uni,
                    table,
                    envelope,
                    render_latent_f32,
                    b_ctrl,
                    c_render,
                    f_lat,
                    h_lat,
                    w_lat,
                    ctrl_in_vmm,
                } => {
                    if uni.is_parked() {
                        uni.resume_on_gpu(512 << 20)?;
                    }
                    let nb = uni.num_layers().max(1);
                    if upload_slot_schedule_for_step(
                        envelope,
                        table,
                        percent,
                        b_lanes,
                        cond.is_uncond_lane,
                        shape.f.max(1),
                        &step_ss,
                        nb,
                        None,
                    )? {
                        let fhw = shape.f * shape.h * shape.w;
                        let c_need = uni.in_channels(); // typically 36 = 20 (or 16+4) + 16 render
                        let x_host = download_device_tensor_to_f32(
                            &self.backend,
                            eff_x_dev,
                            eff_x_dtype,
                            b_lanes * eff_c * fhw,
                        )?;
                        let x_take = c_need.saturating_sub(*c_render).min(eff_c);
                        let mut packed = vec![0.0f32; b_lanes * c_need * fhw];
                        for li in 0..b_lanes {
                            let d_l = li * c_need * fhw;
                            let s_l = li * eff_c * fhw;
                            packed[d_l..d_l + x_take * fhw]
                                .copy_from_slice(&x_host[s_l..s_l + x_take * fhw]);
                            if *f_lat == shape.f && *h_lat == shape.h && *w_lat == shape.w {
                                let ri = li % (*b_ctrl).max(1);
                                let r_take = (*c_render).min(c_need - x_take);
                                let r_off = ri * (*c_render) * fhw;
                                let d_r = d_l + (c_need - r_take) * fhw;
                                packed[d_r..d_r + r_take * fhw]
                                    .copy_from_slice(&render_latent_f32[r_off..r_off + r_take * fhw]);
                            }
                        }
                        let need = (packed.len() * 4).max(256);
                        if ctrl_in_vmm.as_ref().map(|v| v.mapped_bytes() < need).unwrap_or(true) {
                            *ctrl_in_vmm = Some(VmmAllocation::alloc(&self.backend, need)?);
                        }
                        let cv = ctrl_in_vmm.as_ref().unwrap();
                        cv.copy_from_host_async(
                            0,
                            bytemuck::cast_slice(&packed),
                            self.backend.compute_stream(),
                        )?;
                        uni.forward_device(
                            &self.engine,
                            cv.as_ptr(),
                            DType::F32,
                            timesteps,
                            b_lanes,
                            shape.f,
                            shape.h,
                            shape.w,
                        )?;
                        let ops = uni.modulated_ops(table as *const ControlScheduleDeviceTable);
                        self.engine.add_modulated_control_ops(&ops);
                    }
                }
            }
        }
        if !vace_tables.is_empty() {
            self.engine.set_vace_schedule_tables(vace_tables);
        }

        let active_cond = eff_cond.as_ref().unwrap_or(cond);
        let (ctx_ptr, ctx_fp, _, clip_ptr, vace_ptr) =
            self.cond_cache.ensure_cond(&self.backend, active_cond)?;
        let b_ctx = active_cond.b_ctx.max(1);
        let res = if !vace_ptr.is_null() && self.engine.has_vace() {
            let vace_s = [active_cond.vace_strength];
            self.engine.forward_vace_device(
                eff_x_dev,
                eff_x_dtype,
                timesteps,
                ctx_ptr,
                b_ctx,
                active_cond.s_txt,
                ctx_fp,
                clip_ptr,
                active_cond.s_clip,
                vace_ptr,
                DType::F32,
                &vace_s,
                out_dev,
                out_dtype,
                shape.b,
                shape.f,
                shape.h,
                shape.w,
            )
        } else if tile_yx_patch_offset.0.abs() > 1e-6 || tile_yx_patch_offset.1.abs() > 1e-6 {
            self.engine.forward_single_window_device(
                eff_x_dev,
                eff_x_dtype,
                timesteps,
                ctx_ptr,
                b_ctx,
                active_cond.s_txt,
                ctx_fp,
                clip_ptr,
                active_cond.s_clip,
                out_dev,
                out_dtype,
                shape.b,
                shape.f,
                shape.h,
                shape.w,
                tile_yx_patch_offset.0,
                tile_yx_patch_offset.1,
            )
        } else {
            self.engine.forward_device(
                eff_x_dev,
                eff_x_dtype,
                timesteps,
                ctx_ptr,
                b_ctx,
                active_cond.s_txt,
                ctx_fp,
                clip_ptr,
                active_cond.s_clip,
                out_dev,
                out_dtype,
                shape.b,
                shape.f,
                shape.h,
                shape.w,
            )
        };
        self.engine.clear_control_residual_slots();
        self.engine.set_vace_schedule_tables(Vec::new());
        res
    }
    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let out_elems = shape.b * self.engine.out_dim() * shape.f * shape.h * shape.w;
        let (x_ptr, out_ptr) = self.host_io.prepare(&self.backend, x_f32, out_elems)?;
        unsafe {
            self.forward_raw_device(
                x_ptr,
                DType::F32,
                shape,
                timesteps,
                cond,
                tile_yx_patch_offset,
                full_spatial_hw,
                out_ptr,
                DType::F32,
            )?;
        }
        self.host_io.finish(&self.backend, out_elems)
    }
}


enum ConvUnetLoadedSlot {
    UnetControlNet {
        engine: UnetControlNetEngine,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
        hint_vmm: VmmAllocation,
        n_hint: usize,
        h_hint: usize,
        w_hint: usize,
    },
    T2IAdapter {
        engine: T2IAdapterEngine,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
        hint_nchw_f32: Vec<f32>,
        n_hint: usize,
        c_hint: usize,
        h_hint: usize,
        w_hint: usize,
        cached_hw: (usize, usize),
        cached_slots: Option<T2IAdapterResidualSlots>,
    },
    ControlLLLite {
        engine: ControlLLLiteUnetEngine,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
        hint_nchw_f32: Vec<f32>,
        n_hint: usize,
        c_hint: usize,
        h_hint: usize,
        w_hint: usize,
        prepared_hw: (usize, usize),
    },
    IpAdapter {
        engine: IpAdapterEngine,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
    },
    ReferenceOnly {
        engine: ReferenceOnlyEngine,
        ref_latent_f32: Vec<f32>,
        b_ref: usize,
        h_ref: usize,
        w_ref: usize,
        apply_process_in: bool,
        explicit_noise_f32: Option<Vec<f32>>,
        seed: u64,
    },
}

pub struct UnifiedConvUNetModel {
    backend: Arc<CudaBackend>,
    pub engine: ConvUNetEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
    control_slots: Vec<ConvUnetLoadedSlot>,
    step_state: ActiveStepState,
}

impl UnifiedConvUNetModel {
    pub fn new(backend: Arc<CudaBackend>, engine: ConvUNetEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
            control_slots: Vec::new(),
            step_state: ActiveStepState::new(),
        }
    }
}

impl ParkableStage for UnifiedConvUNetModel {
    fn stage_name(&self) -> &str {
        self.engine.stage_name()
    }
    fn is_parked(&self) -> bool {
        self.engine.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.cond_cache.clear();
        self.host_io.clear();
        let mut freed = self.engine.park_to_host()?;
        for slot in &mut self.control_slots {
            match slot {
                ConvUnetLoadedSlot::UnetControlNet { engine, .. } => {
                    freed += engine.park_to_host()?;
                }
                ConvUnetLoadedSlot::T2IAdapter {
                    engine,
                    cached_hw,
                    cached_slots,
                    ..
                } => {
                    *cached_hw = (0, 0);
                    *cached_slots = None;
                    freed += engine.park_to_host()?;
                }
                ConvUnetLoadedSlot::ControlLLLite {
                    engine,
                    prepared_hw,
                    ..
                } => {
                    *prepared_hw = (0, 0);
                    freed += engine.park_to_host()?;
                }
                ConvUnetLoadedSlot::ReferenceOnly { engine, .. } => {
                    freed += engine.park_to_host()?;
                }
                _ => {}
            }
        }
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        let mut mapped = self.engine.resume_on_gpu(headroom_bytes)?;
        for slot in &mut self.control_slots {
            match slot {
                ConvUnetLoadedSlot::UnetControlNet { engine, .. } => {
                    mapped += engine.resume_on_gpu(headroom_bytes)?;
                }
                ConvUnetLoadedSlot::T2IAdapter { engine, .. } => {
                    mapped += engine.resume_on_gpu(headroom_bytes)?;
                }
                ConvUnetLoadedSlot::ControlLLLite { engine, .. } => {
                    mapped += engine.resume_on_gpu(headroom_bytes)?;
                }
                ConvUnetLoadedSlot::IpAdapter { engine, .. } => {
                    mapped += engine.resume_on_gpu(headroom_bytes)?;
                }
                ConvUnetLoadedSlot::ReferenceOnly { engine, .. } => {
                    mapped += engine.resume_on_gpu(headroom_bytes)?;
                }
            }
        }
        Ok(mapped)
    }
}

impl DiffusionModel for UnifiedConvUNetModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::ConvUNet
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        FamilyMediaDescriptor::conv_unet_animatediff()
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        self.engine.in_channels()
    }
    fn out_channels(&self) -> usize {
        self.engine.out_channels()
    }
    fn context_dim(&self) -> usize {
        self.engine.context_dim()
    }
    fn patch_size(&self) -> usize {
        1
    }
    fn num_resident_blocks(&self) -> usize {
        1
    }
    fn total_blocks(&self) -> usize {
        1
    }
    fn mapped_vmm_bytes(&self) -> usize {
        let mut tot = self.engine.mapped_vmm_bytes();
        for slot in &self.control_slots {
            match slot {
                ConvUnetLoadedSlot::UnetControlNet { engine, table, hint_vmm, .. } => {
                    tot += engine.mapped_vmm_bytes() + table.mapped_vmm_bytes() + hint_vmm.mapped_bytes();
                }
                ConvUnetLoadedSlot::T2IAdapter { engine, table, .. } => {
                    tot += engine.mapped_vmm_bytes() + table.mapped_vmm_bytes();
                }
                ConvUnetLoadedSlot::ControlLLLite { engine, table, .. } => {
                    tot += engine.mapped_vmm_bytes() + table.mapped_vmm_bytes();
                }
                ConvUnetLoadedSlot::IpAdapter { engine, table, .. } => {
                    tot += engine.mapped_vmm_bytes() + table.mapped_vmm_bytes();
                }
                ConvUnetLoadedSlot::ReferenceOnly { engine, .. } => {
                    tot += engine.mapped_vmm_bytes();
                }
            }
        }
        tot
    }
    fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.engine.attach_adapter_hooks(hooks)
    }
    fn clear_adapter_hooks(&mut self) {
        self.engine.clear_adapter_hooks();
    }
    fn update_hook_step_scales(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        self.engine
            .update_hook_step_scales(curr_sigma, max_sigma, b_lanes, lane_mult_overrides)
    }
    fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.engine.set_window_plan_layers(layers);
    }
    fn clear_window_plan(&mut self) {
        self.engine.clear_window_plan();
    }
    fn attach_control_slots(&mut self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        if self.engine.is_parked() {
            self.engine.resume_on_gpu(512 << 20)?;
        }
        self.clear_control_slots();
        for spec in slots {
            let kind_str = if let Some(ref k) = spec.kind_override {
                k.to_ascii_lowercase()
            } else if let Some(ref p) = spec.ckpt_path {
                let st = SafetensorsFile::open(p)?;
                detect_control_archive_kind(&st)?.as_str().to_string()
            } else if spec.ref_mode.is_some() {
                "reference_only".to_string()
            } else {
                bail!("ConvUNet control_slot requires 'ckpt_path' or 'kind': 'reference_only'");
            };

            match kind_str.as_str() {
                "unet_controlnet" | "controlnet" => {
                    let ckpt = spec
                        .ckpt_path
                        .as_ref()
                        .context("UnetControlNet slot requires 'ckpt_path'")?;
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("UnetControlNet slot requires 'hint' image tensor")?;
                    let (hint_nchw, n_h, _c_h, h_h, w_h) = image_4d_to_nchw(hint, &spec.hint_shape)?;
                    let mut eng = UnetControlNetEngine::load(&self.backend, ckpt)?;
                    eng.set_union_control_type(spec.union_control_type);
                    eng.set_zero_noisy_x(spec.zero_noisy_x);
                    let hint_vmm =
                        VmmAllocation::alloc(&self.backend, (hint_nchw.len() * 4).max(256))?;
                    hint_vmm.copy_from_host_async(
                        0,
                        bytemuck::cast_slice(&hint_nchw),
                        self.backend.compute_stream(),
                    )?;
                    self.backend.sync_compute()?;
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(ConvUnetLoadedSlot::UnetControlNet {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                        hint_vmm,
                        n_hint: n_h,
                        h_hint: h_h,
                        w_hint: w_h,
                    });
                }
                "t2i_adapter" | "t2iadapter" => {
                    let ckpt = spec
                        .ckpt_path
                        .as_ref()
                        .context("T2IAdapter slot requires 'ckpt_path'")?;
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("T2IAdapter slot requires 'hint' image tensor")?;
                    let (hint_nchw, n_h, c_h, h_h, w_h) = image_4d_to_nchw(hint, &spec.hint_shape)?;
                    let eng = T2IAdapterEngine::load(&self.backend, ckpt)?;
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(ConvUnetLoadedSlot::T2IAdapter {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                        hint_nchw_f32: hint_nchw,
                        n_hint: n_h,
                        c_hint: c_h,
                        h_hint: h_h,
                        w_hint: w_h,
                        cached_hw: (0, 0),
                        cached_slots: None,
                    });
                }
                "control_lllite" | "lllite" => {
                    let ckpt = spec
                        .ckpt_path
                        .as_ref()
                        .context("ControlLLLite slot requires 'ckpt_path'")?;
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("ControlLLLite slot requires 'hint' image tensor")?;
                    let (hint_nchw, n_h, c_h, h_h, w_h) = image_4d_to_nchw(hint, &spec.hint_shape)?;
                    let mut eng = ControlLLLiteUnetEngine::load(&self.backend, ckpt)?;
                    eng.bind_to_unet(&self.engine);
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(ConvUnetLoadedSlot::ControlLLLite {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                        hint_nchw_f32: hint_nchw,
                        n_hint: n_h,
                        c_hint: c_h,
                        h_hint: h_h,
                        w_hint: w_h,
                        prepared_hw: (0, 0),
                    });
                }
                "ip_adapter" | "ipadapter" => {
                    let ckpt = spec
                        .ckpt_path
                        .as_ref()
                        .context("IpAdapter slot requires 'ckpt_path'")?;
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("IpAdapter slot requires 'hint' RGB image or CLIP features")?;
                    let mut eng = IpAdapterEngine::load(&self.backend, ckpt)?;
                    let (cond_clip, uncond_clip_opt, b_prompt, s_in) =
                        if let Some(ref vp) = spec.vision_ckpt_path {
                            let mut ve = VisionEncoderEngine::load(&self.backend, vp)?;
                            let (nhwc, b_i, h_i, w_i, c_i) =
                                image_4d_to_nhwc(hint, &spec.hint_shape)?;
                            let vout = ve.encode_rgb_nhwc_f32(&nhwc, b_i, h_i, w_i, c_i, true)?;
                            if eng.is_plus() {
                                let uc = if let Some(ref uh) = spec.uncond_hint_f32 {
                                    if spec.uncond_hint_shape.len() == 4 {
                                        let (u_nhwc, ub, uh_i, uw_i, uc_i) =
                                            image_4d_to_nhwc(uh, &spec.uncond_hint_shape)?;
                                        ve.encode_rgb_nhwc_f32(&u_nhwc, ub, uh_i, uw_i, uc_i, true)?
                                            .penultimate_hidden_states
                                    } else {
                                        uh.as_ref().clone()
                                    }
                                } else {
                                    // `IP-Adapter-Plus` uncond = black `[1, img_sz, img_sz, 3]` zero image through `CLIPVision`!
                                    let sz = ve.image_size();
                                    let black = vec![0.0f32; sz * sz * 3];
                                    ve.encode_rgb_nhwc_f32(&black, 1, sz, sz, 3, true)?
                                        .penultimate_hidden_states
                                };
                                (
                                    vout.penultimate_hidden_states,
                                    Some(uc),
                                    vout.batch_size,
                                    vout.seq_len,
                                )
                            } else {
                                let uc = spec.uncond_hint_f32.as_ref().map(|u| u.as_ref().clone());
                                (vout.image_embeds, uc, vout.batch_size, 1usize)
                            }
                        } else {
                            let (bp, sin) = match spec.hint_shape.as_slice() {
                                &[b, s, _] => (b, s),
                                &[b, _] => (b, 1),
                                other => bail!(
                                    "IpAdapter pre-encoded 'hint' expected [B, D] or [B, S, D], got {:?}",
                                    other
                                ),
                            };
                            let uc = spec.uncond_hint_f32.as_ref().map(|u| u.as_ref().clone());
                            (hint.as_ref().clone(), uc, bp, sin)
                        };
                    eng.prepare_for_unet(
                        &self.engine,
                        &cond_clip,
                        uncond_clip_opt.as_deref(),
                        b_prompt,
                        s_in,
                        true,
                    )?;
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(ConvUnetLoadedSlot::IpAdapter {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                    });
                }
                "reference_only" | "reference" => {
                    let hint = spec
                        .hint_f32
                        .as_ref()
                        .context("ReferenceOnly slot requires 'hint' reference latent [B, 4, H, W]")?;
                    if spec.hint_shape.len() != 4 {
                        bail!(
                            "ReferenceOnly 'hint' expected 4D [B, 4, H, W] latent, got {:?}",
                            spec.hint_shape
                        );
                    }
                    let mode = ReferenceOnlyMode::from_str_opt(spec.ref_mode.as_deref());
                    let eng = ReferenceOnlyEngine::new(
                        &self.backend,
                        mode,
                        spec.style_fidelity,
                        spec.attn_strength,
                        spec.adain_strength,
                        spec.envelope,
                    )?;
                    self.control_slots.push(ConvUnetLoadedSlot::ReferenceOnly {
                        engine: eng,
                        ref_latent_f32: hint.as_ref().clone(),
                        b_ref: spec.hint_shape[0],
                        h_ref: spec.hint_shape[2],
                        w_ref: spec.hint_shape[3],
                        apply_process_in: spec.apply_process_in,
                        explicit_noise_f32: spec.inpaint_f32.as_ref().map(|v| v.as_ref().clone()),
                        seed: spec.seed,
                    });
                }
                other => bail!("Unsupported control_slot kind '{other}' for ConvUNet family"),
            }
        }
        Ok(self.control_slots.len())
    }
    fn clear_control_slots(&mut self) {
        self.engine.clear_control_residual_slots();
        self.engine.clear_unet_attention_hooks();
        self.control_slots.clear();
    }
    fn update_control_step(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        step_percent_override: Option<f32>,
        total_frames: Option<usize>,
        active_t_indices: Option<&[usize]>,
        y_norm: (f32, f32),
        x_norm: (f32, f32),
    ) -> Result<()> {
        self.step_state.sigma = curr_sigma;
        self.step_state.max_sigma = max_sigma;
        if let Some(p) = step_percent_override {
            self.step_state.percent = p.clamp(0.0, 1.0);
            self.step_state.percent_explicit = true;
        } else {
            self.step_state.percent =
                family_sigma_to_percent(DiffusionFamilyKind::ConvUNet, curr_sigma, max_sigma);
            self.step_state.percent_explicit = false;
        }
        self.step_state.total_frames = total_frames;
        self.step_state.active_t_indices = active_t_indices.map(|s| s.to_vec());
        self.step_state.y_norm = y_norm;
        self.step_state.x_norm = x_norm;
        Ok(())
    }
    unsafe fn forward_raw_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if self.engine.is_parked() {
            self.engine.resume_on_gpu(512 << 20)?;
        }
        let (ctx_ptr, ctx_fp, y_ptr, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let n_batch = shape.b * shape.f;
        let b_lanes = shape.b.max(1);
        let sub_f = shape.f.max(1);
        let percent = self
            .step_state
            .effective_percent(DiffusionFamilyKind::ConvUNet, timesteps);
        let mut step_ss = self.step_state.clone();
        if let Some((fh, fw)) = full_spatial_hw {
            let y0 = tile_yx_patch_offset.0 / (fh.max(1) as f32);
            let x0 = tile_yx_patch_offset.1 / (fw.max(1) as f32);
            step_ss.y_norm = (
                y0.clamp(0.0, 1.0),
                (y0 + (shape.h as f32) / (fh.max(1) as f32)).clamp(0.0, 1.0),
            );
            step_ss.x_norm = (
                x0.clamp(0.0, 1.0),
                (x0 + (shape.w as f32) / (fw.max(1) as f32)).clamp(0.0, 1.0),
            );
        }

        // First run any `ReferenceOnly` Write passes BEFORE attaching residual ops / other attention hooks!
        for slot in &mut self.control_slots {
            if let ConvUnetLoadedSlot::ReferenceOnly {
                engine: ref_eng,
                ref_latent_f32,
                b_ref,
                h_ref,
                w_ref,
                apply_process_in,
                explicit_noise_f32,
                seed,
            } = slot
            {
                ref_eng.set_single_lane_is_uncond(cond.is_uncond_lane);
                let cur_sig = if self.step_state.sigma > 0.0 {
                    self.step_state.sigma
                } else {
                    1.0
                };
                let reuse_pos_bank = shape.b == 1
                    && cond.is_uncond_lane
                    && ref_eng.banked_sigma_bits() == Some(cur_sig.to_bits());
                if !reuse_pos_bank {
                    let t0 = timesteps.first().copied().unwrap_or(0.0);
                    let ts_ref = vec![t0; (*b_ref).max(1)];
                    let b_ctx_pos = 1usize.min(cond.b_ctx.max(1));
                    let _ = ref_eng.prepare_step_bank(
                        &mut self.engine,
                        ref_latent_f32,
                        *apply_process_in,
                        explicit_noise_f32.as_deref(),
                        *seed,
                        cur_sig,
                        percent,
                        &ts_ref,
                        ctx_ptr,
                        b_ctx_pos,
                        cond.s_txt,
                        ctx_fp ^ 0x5245_465F_5752_4954,
                        y_ptr,
                        *b_ref,
                        *h_ref,
                        *w_ref,
                        b_lanes,
                    )?;
                }
            }
        }

        self.engine.clear_control_residual_slots();
        self.engine.clear_unet_attention_hooks();
        let mut attn_hooks: Vec<*mut dyn UnetAttentionHook> = Vec::new();

        for slot in &mut self.control_slots {
            match slot {
                ConvUnetLoadedSlot::UnetControlNet {
                    engine: cn,
                    table,
                    envelope,
                    hint_vmm,
                    n_hint,
                    h_hint,
                    w_hint,
                } => {
                    let num_out = cn.num_output_residuals();
                    let nb = (num_out + 1).max(1);
                    if upload_slot_schedule_for_step(
                        envelope,
                        table,
                        percent,
                        b_lanes,
                        cond.is_uncond_lane,
                        sub_f,
                        &step_ss,
                        nb,
                        Some(num_out),
                    )? {
                        let res_slots = cn.forward_device(
                            x_dev,
                            x_dtype,
                            hint_vmm.as_ptr(),
                            DType::F32,
                            *n_hint,
                            *h_hint,
                            *w_hint,
                            timesteps,
                            ctx_ptr,
                            cond.b_ctx.max(1),
                            cond.s_txt,
                            ctx_fp,
                            y_ptr,
                            n_batch,
                            shape.h,
                            shape.w,
                        )?;
                        res_slots.attach_modulated_to_unet(&mut self.engine, table);
                    }
                }
                ConvUnetLoadedSlot::T2IAdapter {
                    engine: t2i,
                    table,
                    envelope,
                    hint_nchw_f32,
                    n_hint,
                    c_hint,
                    h_hint,
                    w_hint,
                    cached_hw,
                    cached_slots,
                } => {
                    let nb = t2i.num_modulation_blocks().max(1);
                    if upload_slot_schedule_for_step(
                        envelope,
                        table,
                        percent,
                        b_lanes,
                        cond.is_uncond_lane,
                        sub_f,
                        &step_ss,
                        nb,
                        None,
                    )? {
                        if *cached_hw != (shape.h, shape.w) || cached_slots.is_none() {
                            let s = t2i.forward_host_hint_f32(
                                hint_nchw_f32,
                                *n_hint,
                                *c_hint,
                                *h_hint,
                                *w_hint,
                                shape.h,
                                shape.w,
                            )?;
                            *cached_hw = (shape.h, shape.w);
                            *cached_slots = Some(s);
                        }
                        cached_slots
                            .as_ref()
                            .unwrap()
                            .attach_modulated_to_unet(&mut self.engine, table);
                    }
                }
                ConvUnetLoadedSlot::ControlLLLite {
                    engine: lll,
                    table,
                    envelope,
                    hint_nchw_f32,
                    n_hint,
                    c_hint,
                    h_hint,
                    w_hint,
                    prepared_hw,
                } => {
                    let nb = lll.num_modulation_blocks().max(1);
                    if upload_slot_schedule_for_step(
                        envelope,
                        table,
                        percent,
                        b_lanes,
                        cond.is_uncond_lane,
                        sub_f,
                        &step_ss,
                        nb,
                        None,
                    )? {
                        if *prepared_hw != (shape.h, shape.w) {
                            lll.prepare_conditioning_f32(
                                &self.engine,
                                hint_nchw_f32,
                                *n_hint,
                                *c_hint,
                                *h_hint,
                                *w_hint,
                                shape.h,
                                shape.w,
                            )?;
                            *prepared_hw = (shape.h, shape.w);
                        }
                        lll.set_schedule_table(table);
                        attn_hooks.push(lll as *mut dyn UnetAttentionHook);
                    }
                }
                ConvUnetLoadedSlot::IpAdapter {
                    engine: ipa,
                    table,
                    envelope,
                } => {
                    if ipa.is_parked() {
                        ipa.resume_on_gpu(512 << 20)?;
                    }
                    let nb = ipa.num_kv_layers().max(1);
                    if upload_slot_schedule_for_step(
                        envelope,
                        table,
                        percent,
                        b_lanes,
                        cond.is_uncond_lane,
                        sub_f,
                        &step_ss,
                        nb,
                        None,
                    )? {
                        ipa.set_single_lane_is_uncond(cond.is_uncond_lane);
                        ipa.set_schedule_table(table as *const ControlScheduleDeviceTable);
                        attn_hooks.push(ipa as *mut dyn UnetAttentionHook);
                    }
                }
                ConvUnetLoadedSlot::ReferenceOnly {
                    engine: ref_eng, ..
                } => {
                    ref_eng.set_single_lane_is_uncond(cond.is_uncond_lane);
                    attn_hooks.push(ref_eng as *mut dyn UnetAttentionHook);
                }
            }
        }
        if !attn_hooks.is_empty() {
            self.engine.set_unet_attention_hooks(attn_hooks);
        }

        let res = self.engine.forward_device(
            x_dev,
            x_dtype,
            timesteps,
            ctx_ptr,
            cond.b_ctx.max(1),
            cond.s_txt,
            ctx_fp,
            y_ptr,
            out_dev,
            out_dtype,
            n_batch,
            shape.h,
            shape.w,
        );
        self.engine.clear_control_residual_slots();
        self.engine.clear_unet_attention_hooks();
        res
    }
    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let out_elems = shape.b * shape.f * self.engine.out_channels() * shape.h * shape.w;
        let (x_ptr, out_ptr) = self.host_io.prepare(&self.backend, x_f32, out_elems)?;
        unsafe {
            self.forward_raw_device(
                x_ptr,
                DType::F32,
                shape,
                timesteps,
                cond,
                tile_yx_patch_offset,
                full_spatial_hw,
                out_ptr,
                DType::F32,
            )?;
        }
        self.host_io.finish(&self.backend, out_elems)
    }
}

// ============================================================================
// Unified `MiniMax-H3` (`AV` + `H3-Image`) & `LTX-2.5` (`22B AV` + `Video`)
// ============================================================================

struct H3FunLoadedSlot {
    engine: MiniMaxH3FunControlEngine,
    table: ControlScheduleDeviceTable,
    envelope: ControlSlotEnvelope,
    hint_f32: Arc<Vec<f32>>,
    c_in: usize,
    prepared_dims: (usize, usize, usize),
    step_active: bool,
}

pub struct UnifiedMiniMaxH3Model {
    backend: Arc<CudaBackend>,
    engine: MiniMaxH3Model,
    step_state: ActiveStepState,
    window_layers: Vec<WindowPlanLayer>,
    fun_slots: Vec<Box<H3FunLoadedSlot>>,
    refined_cache: Vec<(u64, usize, Arc<Vec<u8>>)>,
    host_io: ReusableHostIo,
}

unsafe impl Send for UnifiedMiniMaxH3Model {}

impl UnifiedMiniMaxH3Model {
    pub fn new(backend: Arc<CudaBackend>, engine: MiniMaxH3Model) -> Self {
        Self {
            backend,
            engine,
            step_state: ActiveStepState::new(),
            window_layers: Vec::new(),
            fun_slots: Vec::new(),
            refined_cache: Vec::new(),
            host_io: ReusableHostIo::default(),
        }
    }

    pub fn inner_mut(&mut self) -> &mut MiniMaxH3Model {
        &mut self.engine
    }

    pub fn inner(&self) -> &MiniMaxH3Model {
        &self.engine
    }

    fn resolve_refined_text_and_tags(
        &mut self,
        cond: &DiffusionConditioning,
    ) -> Result<(Arc<Vec<u8>>, Arc<Vec<i64>>, H3Conditioning, AttentionConfig)> {
        let (ext_refined, ext_tags, h3_cond, attn) = if let Some(ref ext) = cond.h3_ext {
            (
                ext.refined_text_bf16.clone(),
                ext.token_tags.clone(),
                ext.h3_cond.clone(),
                ext.attn.clone(),
            )
        } else {
            (
                None,
                None,
                H3Conditioning::default(),
                AttentionConfig::default(),
            )
        };

        let refined = if let Some(r) = ext_refined {
            r
        } else if cond.txt_dim == 5376 && !cond.context_f32.is_empty() {
            // Pre-refined `[s_txt, 5376]` passed as F32 -> convert to BF16 bytes once & cache:
            let fp = hash_f32_slice_fast(&cond.context_f32);
            if let Some((_, _, cached)) = self
                .refined_cache
                .iter()
                .find(|&&(h, st, _)| h == fp && st == cond.s_txt)
            {
                Arc::clone(cached)
            } else {
                let mut bf = Vec::with_capacity(cond.context_f32.len());
                for &v in cond.context_f32.iter() {
                    bf.push(bf16::from_f32(v));
                }
                let bytes = Arc::new(bytemuck::cast_slice(&bf).to_vec());
                if self.refined_cache.len() >= 16 {
                    self.refined_cache.remove(0);
                }
                self.refined_cache
                    .push((fp, cond.s_txt, Arc::clone(&bytes)));
                bytes
            }
        } else {
            if cond.s_txt == 0 || cond.context_f32.is_empty() {
                bail!("MiniMax-H3 requires non-empty Qwen3-VL text context ([s_txt, 5120]) or h3_ext.refined_text_bf16");
            }
            let fp = hash_f32_slice_fast(&cond.context_f32);
            if let Some((_, _, cached)) = self
                .refined_cache
                .iter()
                .find(|&&(h, st, _)| h == fp && st == cond.s_txt)
            {
                Arc::clone(cached)
            } else {
                let bytes = Arc::new(
                    self.engine
                        .refine_text_embeds_park_aware(&cond.context_f32, cond.s_txt)?,
                );
                if self.refined_cache.len() >= 16 {
                    self.refined_cache.remove(0);
                }
                self.refined_cache
                    .push((fp, cond.s_txt, Arc::clone(&bytes)));
                bytes
            }
        };

        let s_tok = (refined.len() / (5376 * 2)).max(cond.s_txt);
        let tags = match ext_tags {
            Some(t) if t.len() == s_tok => t,
            _ => Arc::new(vec![1i64; s_tok]), // `1` = `H3SegKind::Text`!
        };
        Ok((refined, tags, h3_cond, attn))
    }

    fn sync_fun_hooks_for_lane_and_shape(
        &mut self,
        is_uncond_lane: bool,
        vid_t: usize,
        lat_h: usize,
        lat_w: usize,
    ) -> Result<()> {
        if self.fun_slots.is_empty() {
            return Ok(());
        }
        let pct = self.step_state.percent;
        let mut active_ptrs: Vec<*mut dyn MiniMaxH3ControlHook> = Vec::new();
        for slot in self.fun_slots.iter_mut() {
            let act = upload_slot_schedule_for_step(
                &slot.envelope,
                &mut slot.table,
                pct,
                1,
                is_uncond_lane,
                vid_t.max(1),
                &self.step_state,
                slot.engine.num_blocks().max(1),
                None,
            )?;
            slot.step_active = act;
            if act {
                if slot.prepared_dims != (vid_t, lat_h, lat_w) {
                    slot.engine.prepare_control_latent_host_f32(
                        &slot.hint_f32,
                        slot.c_in,
                        vid_t,
                        lat_h,
                        lat_w,
                    )?;
                    slot.prepared_dims = (vid_t, lat_h, lat_w);
                }
                slot.engine.set_active_lane_idx(0);
                unsafe {
                    slot.engine
                        .set_schedule_table(&slot.table as *const ControlScheduleDeviceTable);
                }
                active_ptrs.push(&mut slot.engine as *mut dyn MiniMaxH3ControlHook);
            }
        }
        if active_ptrs.is_empty() {
            self.engine.clear_control_hooks();
        } else {
            unsafe {
                self.engine.set_control_hooks(active_ptrs);
            }
        }
        Ok(())
    }
}

impl ParkableStage for UnifiedMiniMaxH3Model {
    fn stage_name(&self) -> &str {
        "unified_minimax_h3"
    }

    fn is_parked(&self) -> bool {
        self.engine.is_parked()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.host_io.clear();
        let mut freed = 0usize;
        for s in self.fun_slots.iter_mut() {
            freed += s.engine.park_to_host()?;
        }
        freed += self.engine.park_to_host()?;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        let mut mapped = 0usize;
        for s in self.fun_slots.iter_mut() {
            mapped += s.engine.resume_on_gpu(0)?;
        }
        mapped += self.engine.resume_on_gpu(headroom_bytes)?;
        Ok(mapped)
    }
}

impl DiffusionModel for UnifiedMiniMaxH3Model {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::MiniMaxH3
    }

    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        if self.engine.is_image_model() {
            FamilyMediaDescriptor::flux_mmdit()
        } else {
            FamilyMediaDescriptor::minimax_h3_av()
        }
    }

    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }

    fn in_channels(&self) -> usize {
        24
    }

    fn out_channels(&self) -> usize {
        24
    }

    fn context_dim(&self) -> usize {
        5120
    }

    fn patch_size(&self) -> usize {
        2
    }

    fn num_resident_blocks(&self) -> usize {
        self.engine.num_resident_blocks()
    }

    fn total_blocks(&self) -> usize {
        50
    }

    fn mapped_vmm_bytes(&self) -> usize {
        let ctrl_vmm: usize = self
            .fun_slots
            .iter()
            .map(|s| s.engine.mapped_vmm_bytes() + s.table.mapped_vmm_bytes())
            .sum();
        self.engine.mapped_vmm_bytes() + ctrl_vmm
    }

    fn secondary_channels(&self) -> usize {
        if self.engine.is_image_model() {
            0
        } else {
            32
        }
    }

    fn secondary_spatial_per_t(&self) -> usize {
        if self.engine.is_image_model() {
            0
        } else {
            2
        }
    }

    fn secondary_stream_mapping(&self, aud_t: usize) -> SecondaryStreamMapping {
        if aud_t == 0 || self.engine.is_image_model() {
            SecondaryStreamMapping::Identity
        } else {
            SecondaryStreamMapping::ShiftedCarry {
                primary_shift: crate::minimax_h3::SHIFT_VIDEO,
                secondary_shift: crate::minimax_h3::SHIFT_AUDIO,
                latent_scale: crate::minimax_h3::AUDIO_SCALE,
            }
        }
    }

    fn default_cache_shift_hint(&self) -> f64 {
        crate::minimax_h3::SHIFT_VIDEO as f64
    }

    fn set_active_sample_sigmas(&mut self, sigmas: &[f32]) {
        self.engine.set_sample_sigmas(sigmas);
    }

    fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        let avail = self
            .backend
            .vram_budget_bytes()
            .saturating_sub(self.backend.allocated_vram_bytes());
        let temp_park = !self.engine.is_parked() && avail < (1024 << 20);
        if temp_park {
            self.engine.park_to_host()?;
        }
        let res = self.engine.attach_adapter_hooks(hooks);
        if temp_park {
            self.engine.resume_on_gpu(512 << 20)?;
        }
        res
    }

    fn clear_adapter_hooks(&mut self) {
        self.engine.clear_adapter_hooks();
    }

    fn update_hook_step_scales(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        self.engine
            .update_hook_step_scales(curr_sigma, max_sigma, b_lanes, lane_mult_overrides)
    }

    fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.window_layers = layers;
    }

    fn clear_window_plan(&mut self) {
        self.window_layers.clear();
    }

    fn attach_control_slots(&mut self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        self.clear_control_slots();
        if slots.is_empty() {
            return Ok(0);
        }
        let needed_vmm = slots.len() * (2560 << 20);
        let avail = self
            .backend
            .vram_budget_bytes()
            .saturating_sub(self.backend.allocated_vram_bytes());
        let temp_park = !self.engine.is_parked() && avail < needed_vmm;
        if temp_park {
            self.engine.park_to_host()?;
        }
        let load_res = (|| -> Result<()> {
            for spec in slots {
                let ckpt = spec
                    .ckpt_path
                    .as_ref()
                    .context("MiniMax-H3 Fun ControlNet slot requires 'ckpt_path'")?;
                let hint = spec
                    .hint_f32
                    .clone()
                    .context("MiniMax-H3 Fun ControlNet slot requires 'hint' latent tensor")?;
                let c_in = match spec.hint_shape.as_slice() {
                    &[c, _, _, _] => c,
                    &[1, c, _, _, _] => c,
                    other => bail!(
                        "MiniMax-H3 Fun ControlNet 'hint' expected [C, T, H, W] or [1, C, T, H, W], got {:?}",
                        other
                    ),
                };
                let fc_eng = MiniMaxH3FunControlEngine::load(&self.backend, ckpt)?;
                let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                self.fun_slots.push(Box::new(H3FunLoadedSlot {
                    engine: fc_eng,
                    table,
                    envelope: spec.envelope,
                    hint_f32: hint,
                    c_in,
                    prepared_dims: (0, 0, 0),
                    step_active: false,
                }));
            }
            Ok(())
        })();
        if temp_park {
            self.engine.resume_on_gpu(768 << 20)?;
        }
        load_res?;
        Ok(self.fun_slots.len())
    }

    fn clear_control_slots(&mut self) {
        self.engine.clear_control_hooks();
        self.fun_slots.clear();
    }

    fn update_control_step(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        step_percent_override: Option<f32>,
        total_frames: Option<usize>,
        active_t_indices: Option<&[usize]>,
        y_norm: (f32, f32),
        x_norm: (f32, f32),
    ) -> Result<()> {
        self.step_state.sigma = curr_sigma;
        self.step_state.max_sigma = max_sigma.max(1e-6);
        if let Some(p) = step_percent_override {
            self.step_state.percent = p.clamp(0.0, 1.0);
            self.step_state.percent_explicit = true;
        } else {
            self.step_state.percent =
                family_sigma_to_percent(DiffusionFamilyKind::MiniMaxH3, curr_sigma, max_sigma);
            self.step_state.percent_explicit = false;
        }
        self.step_state.total_frames = total_frames;
        self.step_state.active_t_indices = active_t_indices.map(|s| s.to_vec());
        self.step_state.y_norm = y_norm;
        self.step_state.x_norm = x_norm;
        Ok(())
    }

    unsafe fn forward_raw_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if shape.b != 1 || shape.c != 24 {
            bail!(
                "UnifiedMiniMaxH3Model expected [1, 24, T, H, W], got [B={}, C={}, F={}, H={}, W={}]",
                shape.b,
                shape.c,
                shape.f,
                shape.h,
                shape.w
            );
        }
        let sigma = timesteps.first().copied().unwrap_or(1.0);
        if !self.step_state.percent_explicit {
            self.step_state.percent =
                self.step_state
                    .effective_percent(DiffusionFamilyKind::MiniMaxH3, timesteps);
        }
        let (refined, tags, h3_cond, attn) = self.resolve_refined_text_and_tags(cond)?;
        self.sync_fun_hooks_for_lane_and_shape(cond.is_uncond_lane, shape.f, shape.h, shape.w)?;
        self.engine.forward_raw_velocity_device(
            &refined,
            &tags,
            x_dev,
            std::ptr::null(),
            x_dtype,
            out_dev,
            std::ptr::null_mut(),
            out_dtype,
            shape.f,
            shape.h,
            shape.w,
            0,
            sigma,
            &h3_cond,
            &attn,
            self.backend.compute_stream(),
        )
    }

    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let sigma = timesteps.first().copied().unwrap_or(1.0);
        let (vp, _) = self.eval_dual_velocity_host_f32(
            x_f32,
            &[],
            shape,
            0,
            sigma,
            cond,
            tile_yx_patch_offset,
            full_spatial_hw,
        )?;
        Ok(vp)
    }

    fn eval_dual_velocity_host_f32(
        &mut self,
        x_primary_f32: &[f32],
        x_secondary_f32: &[f32],
        shape: DiffusionTensorShape,
        aud_t: usize,
        sigma: f32,
        cond: &DiffusionConditioning,
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if shape.b != 1 || shape.c != 24 {
            bail!(
                "UnifiedMiniMaxH3Model expected [1, 24, T, H, W], got [B={}, C={}, F={}, H={}, W={}]",
                shape.b,
                shape.c,
                shape.f,
                shape.h,
                shape.w
            );
        }
        let eff_aud_t = if self.engine.is_image_model() || x_secondary_f32.is_empty() {
            0
        } else if aud_t > 0 {
            aud_t
        } else {
            x_secondary_f32.len() / 64
        };
        let (refined, tags, mut h3_cond, attn) = self.resolve_refined_text_and_tags(cond)?;
        // Apply optional `Geiru` scheduled `context_noise_aug_range` from active temporal window layer:
        for wl in &self.window_layers {
            if let WindowPlanLayer::Temporal { warmup, .. } = wl {
                h3_cond.visual_cond_noise_aug = warmup
                    .eval_context_noise_aug(self.step_state.percent, h3_cond.visual_cond_noise_aug);
                h3_cond.audio_cond_noise_aug = warmup
                    .eval_context_noise_aug(self.step_state.percent, h3_cond.audio_cond_noise_aug);
            }
        }
        self.sync_fun_hooks_for_lane_and_shape(cond.is_uncond_lane, shape.f, shape.h, shape.w)?;
        self.engine.forward_raw_velocity(
            &refined,
            &tags,
            x_primary_f32,
            if eff_aud_t > 0 { x_secondary_f32 } else { &[] },
            shape.f,
            shape.h,
            shape.w,
            eff_aud_t,
            sigma,
            &h3_cond,
            &attn,
        )
    }
}

pub struct UnifiedLtx2Model {
    backend: Arc<CudaBackend>,
    engine: Ltx2AvModel,
    window_layers: Vec<WindowPlanLayer>,
    ctx_cache: Vec<(u64, usize, bool, Arc<Vec<u8>>, Arc<Vec<u8>>, usize)>,
}

unsafe impl Send for UnifiedLtx2Model {}

impl UnifiedLtx2Model {
    pub fn new(backend: Arc<CudaBackend>, engine: Ltx2AvModel) -> Self {
        Self {
            backend,
            engine,
            window_layers: Vec::new(),
            ctx_cache: Vec::new(),
        }
    }

    pub fn inner_mut(&mut self) -> &mut Ltx2AvModel {
        &mut self.engine
    }

    fn resolve_ltx2_ctx(
        &mut self,
        cond: &DiffusionConditioning,
    ) -> Result<(Arc<Vec<u8>>, Arc<Vec<u8>>, usize, f32, AttentionConfig)> {
        let (already_proc, fps, attn) = if let Some(ref ext) = cond.ltx2_ext {
            (
                ext.ctx_is_already_processed,
                ext.frame_rate,
                ext.attn.clone(),
            )
        } else {
            (false, 25.0, AttentionConfig::default())
        };
        if cond.s_txt == 0 || cond.context_f32.is_empty() {
            bail!("LTX-2.5 requires non-empty text context embeddings");
        }
        let fp = hash_f32_slice_fast(&cond.context_f32);
        if let Some((_, _, _, vc, ac, ct)) = self
            .ctx_cache
            .iter()
            .find(|&&(h, st, ap, _, _, _)| h == fp && st == cond.s_txt && ap == already_proc)
        {
            return Ok((Arc::clone(vc), Arc::clone(ac), *ct, fps, attn));
        }

        let (v_bytes, a_bytes, ctx_tok) = if already_proc {
            let stride = LTX2_V_DIM + LTX2_A_DIM;
            if cond.context_f32.len() < cond.s_txt * stride {
                bail!(
                    "LTX-2.5 pre-processed context len {} < s_txt ({}) * {}",
                    cond.context_f32.len(),
                    cond.s_txt,
                    stride
                );
            }
            let mut vb = Vec::with_capacity(cond.s_txt * LTX2_V_DIM);
            let mut ab = Vec::with_capacity(cond.s_txt * LTX2_A_DIM);
            for t in 0..cond.s_txt {
                let row = &cond.context_f32[t * stride..(t + 1) * stride];
                for &x in &row[0..LTX2_V_DIM] {
                    vb.push(bf16::from_f32(x));
                }
                for &x in &row[LTX2_V_DIM..stride] {
                    ab.push(bf16::from_f32(x));
                }
            }
            (
                bytemuck::cast_slice(&vb).to_vec(),
                bytemuck::cast_slice(&ab).to_vec(),
                cond.s_txt,
            )
        } else {
            self.engine
                .preprocess_text_park_aware(&cond.context_f32, cond.s_txt)?
        };
        let vc = Arc::new(v_bytes);
        let ac = Arc::new(a_bytes);
        if self.ctx_cache.len() >= 16 {
            self.ctx_cache.remove(0);
        }
        self.ctx_cache.push((
            fp,
            cond.s_txt,
            already_proc,
            Arc::clone(&vc),
            Arc::clone(&ac),
            ctx_tok,
        ));
        Ok((vc, ac, ctx_tok, fps, attn))
    }
}

impl ParkableStage for UnifiedLtx2Model {
    fn stage_name(&self) -> &str {
        "unified_ltx2"
    }

    fn is_parked(&self) -> bool {
        self.engine.is_parked()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.engine.park_to_host()
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.engine.resume_on_gpu(headroom_bytes)
    }
}

impl DiffusionModel for UnifiedLtx2Model {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::Ltx2
    }

    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        FamilyMediaDescriptor::ltx2_av()
    }

    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }

    fn in_channels(&self) -> usize {
        LTX2_V_IN_CH
    }

    fn out_channels(&self) -> usize {
        LTX2_V_IN_CH
    }

    fn context_dim(&self) -> usize {
        LTX2_V_DIM + LTX2_A_DIM
    }

    fn patch_size(&self) -> usize {
        1
    }

    fn num_resident_blocks(&self) -> usize {
        self.engine.num_resident_blocks()
    }

    fn total_blocks(&self) -> usize {
        LTX2_NUM_LAYERS
    }

    fn mapped_vmm_bytes(&self) -> usize {
        self.engine.mapped_vmm_bytes()
    }

    fn secondary_channels(&self) -> usize {
        LTX2_A_CH
    }

    fn secondary_spatial_per_t(&self) -> usize {
        LTX2_A_FREQ
    }

    fn default_cache_shift_hint(&self) -> f64 {
        2.05
    }

    fn set_active_sample_sigmas(&mut self, sigmas: &[f32]) {
        self.engine.prehoist_sigmas(sigmas);
    }

    fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        if !hooks.is_empty() {
            bail!("Dynamic bypass LoRA hooks on LTX-2.5 are not yet attached via AdapterHookRuntime");
        }
        Ok(0)
    }

    fn clear_adapter_hooks(&mut self) {}

    fn update_hook_step_scales(
        &mut self,
        _curr_sigma: f32,
        _max_sigma: f32,
        _b_lanes: usize,
        _lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        Ok(0)
    }

    fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.window_layers = layers;
    }

    fn clear_window_plan(&mut self) {
        self.window_layers.clear();
    }

    unsafe fn forward_raw_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if shape.b != 1 || shape.c != LTX2_V_IN_CH {
            bail!(
                "UnifiedLtx2Model expected [1, {}, F, H, W], got [B={}, C={}, F={}, H={}, W={}]",
                LTX2_V_IN_CH,
                shape.b,
                shape.c,
                shape.f,
                shape.h,
                shape.w
            );
        }
        let sigma = timesteps.first().copied().unwrap_or(1.0);
        let (v_ctx, a_ctx, ctx_tok, fps, attn) = self.resolve_ltx2_ctx(cond)?;
        self.engine.forward_velocity_device(
            &v_ctx,
            &a_ctx,
            ctx_tok,
            x_dev,
            std::ptr::null(),
            x_dtype,
            out_dev,
            std::ptr::null_mut(),
            out_dtype,
            shape.f,
            shape.h,
            shape.w,
            0,
            sigma,
            sigma,
            fps,
            &attn,
            self.backend.compute_stream(),
        )
    }

    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let sigma = timesteps.first().copied().unwrap_or(1.0);
        let (vp, _) = self.eval_dual_velocity_host_f32(
            x_f32,
            &[],
            shape,
            0,
            sigma,
            cond,
            tile_yx_patch_offset,
            full_spatial_hw,
        )?;
        Ok(vp)
    }

    fn eval_dual_velocity_host_f32(
        &mut self,
        x_primary_f32: &[f32],
        x_secondary_f32: &[f32],
        shape: DiffusionTensorShape,
        aud_t: usize,
        sigma: f32,
        cond: &DiffusionConditioning,
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if shape.b != 1 || shape.c != LTX2_V_IN_CH {
            bail!(
                "UnifiedLtx2Model expected [1, {}, F, H, W], got [B={}, C={}, F={}, H={}, W={}]",
                LTX2_V_IN_CH,
                shape.b,
                shape.c,
                shape.f,
                shape.h,
                shape.w
            );
        }
        let eff_aud_t = if x_secondary_f32.is_empty() {
            0
        } else if aud_t > 0 {
            aud_t
        } else {
            x_secondary_f32.len() / (LTX2_A_CH * LTX2_A_FREQ)
        };
        let (v_ctx, a_ctx, ctx_tok, fps, attn) = self.resolve_ltx2_ctx(cond)?;
        self.engine.forward_velocity(
            &v_ctx,
            &a_ctx,
            ctx_tok,
            x_primary_f32,
            if eff_aud_t > 0 { x_secondary_f32 } else { &[] },
            shape.f,
            shape.h,
            shape.w,
            eff_aud_t,
            sigma,
            sigma,
            fps,
            &attn,
        )
    }
}

/// Inspects a `SafetensorsFile` (`.safetensors`, `.ckpt`, `.pt`, `.pth`, or `.gguf`!) and returns
/// its `DiffusionFamilyKind`.
pub fn detect_diffusion_family(st: &SafetensorsFile) -> Result<DiffusionFamilyKind> {
    let has_any = |bare: &str| -> bool {
        st.contains(bare)
            || st.contains(&format!("model.diffusion_model.{bare}"))
            || st.contains(&format!("diffusion_model.{bare}"))
            || st.contains(&format!("transformer.{bare}"))
            || st.contains(&format!("model.{bare}"))
    };

    if has_any("double_blocks.0.img_attn.qkv.weight") {
        if has_any("distilled_guidance_layer.in_proj.weight") {
            return Ok(DiffusionFamilyKind::Chroma);
        }
        if !has_any("double_blocks.0.img_mod.lin.weight") {
            return Ok(DiffusionFamilyKind::Flux2);
        }
        return Ok(DiffusionFamilyKind::Flux1);
    }

    if has_any("time_text_embed.timestep_embedder.linear_1.weight")
        && has_any("transformer_blocks.0.img_mod.1.weight")
    {
        return Ok(DiffusionFamilyKind::QwenImage);
    }

    if has_any("cap_embedder.1.weight")
        || has_any("time_caption_embed.timestep_embedder.linear_1.weight")
    {
        return Ok(DiffusionFamilyKind::NextDiT);
    }

    if has_any("patch_embedding.weight")
        && (has_any("blocks.0.self_attn.q.weight") || has_any("blocks.0.cross_attn.q.weight"))
    {
        return Ok(DiffusionFamilyKind::Wan);
    }

    if st.contains("video_patch_proj.weight") && st.contains("final_layer.video_out.weight") {
        return Ok(DiffusionFamilyKind::MiniMaxH3);
    }

    if has_any("patchify_proj.weight")
        && (has_any("audio_patchify_proj.weight")
            || has_any("adaln_single.emb.timestep_embedder.linear_1.weight"))
    {
        return Ok(DiffusionFamilyKind::Ltx2);
    }

    if has_any("input_blocks.0.0.weight") || has_any("down_blocks.0.resnets.0.conv1.weight") {
        return Ok(DiffusionFamilyKind::ConvUNet);
    }

    bail!(
        "Could not auto-detect diffusion model family from tensor names in {}",
        st.path().display()
    )
}

/// Auto-detects and loads any supported diffusion model archive (`.safetensors`, `.ckpt`, `.pt`,
/// `.pth`, or `.gguf`) into a `Box<dyn DiffusionModel>`.
pub fn load_any_diffusion_model_from_archive(
    backend: &Arc<CudaBackend>,
    st: &SafetensorsFile,
) -> Result<Box<dyn DiffusionModel>> {
    match detect_diffusion_family(st)? {
        DiffusionFamilyKind::Flux1 | DiffusionFamilyKind::Flux2 | DiffusionFamilyKind::Chroma => {
            let eng = FluxEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedFluxModel::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::NextDiT => {
            let eng = NextDiTEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedNextDiTModel::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::QwenImage => {
            let eng = QwenImageEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedQwenImageModel::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::Wan => {
            let eng = WanEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedWanModel::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::ConvUNet => {
            let eng = ConvUNetEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedConvUNetModel::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::MiniMaxH3 => {
            let h3_headroom = (2560 << 20).min(backend.vram_budget_bytes() / 5);
            let eng = MiniMaxH3Model::load_from_st(
                backend,
                st,
                st.path().to_path_buf(),
                None,
                None,
                1.0,
                4096,
                4096,
                4,
                &AttentionConfig::default(),
                None,
                h3_headroom,
                Instant::now(),
            )?;
            Ok(Box::new(UnifiedMiniMaxH3Model::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::Ltx2 => {
            let eng = Ltx2AvModel::load_from_st(
                backend,
                st,
                st.path().to_path_buf(),
                1024,
                128,
                1024,
                &AttentionConfig::default(),
                Instant::now(),
            )?;
            Ok(Box::new(UnifiedLtx2Model::new(Arc::clone(backend), eng)))
        }
    }
}

pub fn load_any_diffusion_model(
    backend: &Arc<CudaBackend>,
    ckpt_path: impl AsRef<Path>,
) -> Result<Box<dyn DiffusionModel>> {
    let path = ckpt_path.as_ref();
    let st = SafetensorsFile::open(path)
        .with_context(|| format!("Failed to open weight archive {}", path.display()))?;
    load_any_diffusion_model_from_archive(backend, &st)
}

struct SingleGpuVelocityAdapter<'m> {
    model: &'m mut dyn DiffusionModel,
    shape: DiffusionTensorShape,
    aud_t: usize,
    max_sigma: f32,
}

impl<'m> DiffusionVelocityModel for SingleGpuVelocityAdapter<'m> {
    type Cond<'a> = DiffusionConditioning;

    fn num_resident_blocks(&self) -> usize {
        self.model.num_resident_blocks()
    }

    fn load_seconds(&self) -> f64 {
        0.0
    }

    fn forward_step_velocity(
        &mut self,
        x_primary: &[f32],
        x_secondary: &[f32],
        sigma: f32,
        _step_idx: usize,
        cond: &Self::Cond<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let lane_ovr = if self.shape.b == 1 && cond.is_uncond_lane {
            Some([0.0f32, 1.0f32])
        } else {
            None
        };
        if let Some(ref ovr) = lane_ovr {
            let _ = self
                .model
                .update_hook_step_scales(sigma, self.max_sigma, 2, Some(ovr))?;
        } else {
            let _ = self.model.update_hook_step_scales(
                sigma,
                self.max_sigma,
                self.shape.b.max(1),
                None,
            )?;
        }
        self.model.update_control_step(
            sigma,
            self.max_sigma,
            None,
            Some(self.shape.f.max(1)),
            None,
            (0.0, 1.0),
            (0.0, 1.0),
        )?;
        self.model.eval_dual_velocity_host_f32(
            x_primary,
            x_secondary,
            self.shape,
            self.aud_t,
            sigma,
            cond,
            (0.0, 0.0),
            None,
        )
    }
}

/// Model-agnostic 1-GPU multi-step sampling across any single- or dual-stream `DiffusionModel` via `CFGGuider`.
#[allow(clippy::too_many_arguments)]
pub fn sample_diffusion_model_dual_f32(
    model: &mut dyn DiffusionModel,
    guider_template: &CFGGuider<'_>,
    init_latent_f32: Vec<f32>,
    init_secondary_f32: Vec<f32>,
    shape: DiffusionTensorShape,
    aud_t: usize,
    sigmas: &[f32],
    pos_cond: &DiffusionConditioning,
    neg_cond: Option<&DiffusionConditioning>,
    window_layers: &[WindowPlanLayer],
) -> Result<GuiderSampleResult> {
    if sigmas.len() < 2 {
        bail!("sigmas schedule requires at least 2 entries");
    }
    model.set_active_sample_sigmas(sigmas);
    let max_sigma = sigmas[0];
    let eff_aud_t = if init_secondary_f32.is_empty() { 0 } else { aud_t };
    let geo = shape.to_dual_latent_geometry(
        model.out_channels(),
        model.secondary_channels(),
        model.secondary_spatial_per_t(),
        eff_aud_t,
    );
    let mut guider = guider_template.clone_with_cfg_scale(guider_template.cfg_scale);
    guider.secondary_mapping = model.secondary_stream_mapping(eff_aud_t);
    if (guider.cache_shift_hint - 1.0).abs() < 1e-6 {
        guider.cache_shift_hint = model.default_cache_shift_hint();
    }

    let tagged_neg = neg_cond.map(|nc| {
        let mut c = nc.clone();
        c.is_uncond_lane = true;
        c
    });

    // If `window_layers` requests `CORE-761` / `Geiru` sequential warmup OR windows on `MiniMaxH3`/`Ltx2`,
    // drive via `CFGGuider::sample_windowed` across `CompositeWindowPlan`!
    if !window_layers.is_empty() {
        let out_shape_5d = DiffusionTensorShape {
            c: model.out_channels(),
            ..shape
        }
        .to_canonical_5d(model.family_kind());
        let plan = CompositeWindowPlan::compile(
            model.media_descriptor(),
            out_shape_5d,
            eff_aud_t,
            window_layers.to_vec(),
        )?;
        let use_outer_windowed = plan.is_active()
            && (plan.warmup_config().sequential_steps > 0
                || matches!(
                    model.family_kind(),
                    DiffusionFamilyKind::MiniMaxH3 | DiffusionFamilyKind::Ltx2
                ));
        if use_outer_windowed {
            struct OuterWindowAdapter<'m, 'c> {
                model: &'m mut dyn DiffusionModel,
                batch_size: usize,
                full_frames: usize,
                full_hw: (usize, usize),
                max_sigma: f32,
                pos_cond: &'c DiffusionConditioning,
                neg_cond: Option<&'c DiffusionConditioning>,
            }
            impl<'m, 'c> dinkster_samplers::WindowedVelocityEvaluator for OuterWindowAdapter<'m, 'c> {
                fn num_resident_blocks(&self) -> usize {
                    self.model.num_resident_blocks()
                }
                fn load_seconds(&self) -> f64 {
                    0.0
                }
                fn has_negative_cond(&self) -> bool {
                    self.neg_cond.is_some()
                }
                fn forward_window_velocity(
                    &mut self,
                    x_win_primary: &[f32],
                    x_win_secondary: &[f32],
                    sigma: f32,
                    _step_idx: usize,
                    is_negative: bool,
                    window: &JointWindow,
                    _warmup_carry: Option<&dinkster_samplers::SequentialWindowCarry<'_>>,
                ) -> Result<(Vec<f32>, Vec<f32>)> {
                    let cond = if is_negative {
                        self.neg_cond.unwrap_or(self.pos_cond)
                    } else {
                        self.pos_cond
                    };
                    let sub_f = window.eval_t_indices.len().max(1);
                    let sub_h = window.h_indices.len().max(1);
                    let sub_w = window.w_indices.len().max(1);
                    let sub_aud_t = window.secondary_t_indices.len();
                    let p = self.model.patch_size().max(1);
                    let y0 = window.h_indices.first().copied().unwrap_or(0);
                    let x0 = window.w_indices.first().copied().unwrap_or(0);
                    let fh = self.full_hw.0.max(1) as f32;
                    let fw = self.full_hw.1.max(1) as f32;
                    let yn = (
                        (y0 as f32 / fh).clamp(0.0, 1.0),
                        ((y0 + sub_h) as f32 / fh).clamp(0.0, 1.0),
                    );
                    let xn = (
                        (x0 as f32 / fw).clamp(0.0, 1.0),
                        ((x0 + sub_w) as f32 / fw).clamp(0.0, 1.0),
                    );
                    let lane_ovr = if self.batch_size == 1 && is_negative {
                        Some([0.0f32, 1.0f32])
                    } else {
                        None
                    };
                    if let Some(ref ovr) = lane_ovr {
                        let _ = self.model.update_hook_step_scales(
                            sigma,
                            self.max_sigma,
                            2,
                            Some(ovr),
                        )?;
                    } else {
                        let _ = self.model.update_hook_step_scales(
                            sigma,
                            self.max_sigma,
                            self.batch_size.max(1),
                            None,
                        )?;
                    }
                    self.model.update_control_step(
                        sigma,
                        self.max_sigma,
                        None,
                        Some(self.full_frames),
                        Some(window.eval_t_indices.as_slice()),
                        yn,
                        xn,
                    )?;
                    // Crop MiniMax-H3 window keyframes/masks when evaluating temporal sub-window:
                    let cropped_cond_holder: Option<DiffusionConditioning> =
                        if let Some(ref ext) = cond.h3_ext {
                            if sub_f < self.full_frames {
                                let mut c_ext = (**ext).clone();
                                if let Some(ref dm) = c_ext.h3_cond.denoise_mask {
                                    let hw_m = c_ext.h3_cond.denoise_mask_h
                                        * c_ext.h3_cond.denoise_mask_w;
                                    if hw_m > 0 && dm.len() == self.full_frames * hw_m {
                                        let mut sub_dm = Vec::with_capacity(sub_f * hw_m);
                                        for &ti in &window.eval_t_indices {
                                            let t_cl = ti.min(self.full_frames - 1);
                                            sub_dm.extend_from_slice(
                                                &dm[t_cl * hw_m..(t_cl + 1) * hw_m],
                                            );
                                        }
                                        c_ext.h3_cond.denoise_mask = Some(sub_dm);
                                    }
                                }
                                let mut cc = cond.clone();
                                cc.h3_ext = Some(Arc::new(c_ext));
                                Some(cc)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                    let eff_cond = cropped_cond_holder.as_ref().unwrap_or(cond);
                    let sub_shape = DiffusionTensorShape {
                        b: self.batch_size,
                        c: self.model.out_channels(),
                        f: sub_f,
                        h: sub_h,
                        w: sub_w,
                    };
                    self.model.eval_dual_velocity_host_f32(
                        x_win_primary,
                        x_win_secondary,
                        sub_shape,
                        sub_aud_t,
                        sigma,
                        eff_cond,
                        ((y0 / p) as f32, (x0 / p) as f32),
                        Some(self.full_hw),
                    )
                }
            }

            let inv_s0 = 1.0 / sigmas[0].max(1e-6);
            let noise_p: Vec<f32> = init_latent_f32.iter().map(|&v| v * inv_s0).collect();
            let noise_s: Vec<f32> = init_secondary_f32.iter().map(|&v| v * inv_s0).collect();
            model.set_window_plan_layers(window_layers.to_vec());
            let mut win_eval = OuterWindowAdapter {
                model,
                batch_size: shape.b,
                full_frames: shape.f.max(1),
                full_hw: (shape.h, shape.w),
                max_sigma,
                pos_cond,
                neg_cond: tagged_neg.as_ref(),
            };
            let res = guider.sample_windowed(&mut win_eval, &plan, &noise_p, &noise_s, sigmas, &geo);
            model.clear_window_plan();
            return res;
        }
        model.set_window_plan_layers(window_layers.to_vec());
    }

    let mut adapter = SingleGpuVelocityAdapter {
        model,
        shape,
        aud_t: eff_aud_t,
        max_sigma,
    };
    let res = guider.sample_from_state(
        &mut adapter,
        pos_cond,
        tagged_neg.as_ref(),
        init_latent_f32,
        init_secondary_f32,
        sigmas,
        &geo,
        0,
        true,
    );
    if !window_layers.is_empty() {
        model.clear_window_plan();
    }
    res
}

/// Model-agnostic 1-GPU multi-step sampling across any `DiffusionModel` via `CFGGuider`.
#[allow(clippy::too_many_arguments)]
pub fn sample_diffusion_model_f32(
    model: &mut dyn DiffusionModel,
    sampler: SamplerKind,
    init_latent_f32: Vec<f32>,
    shape: DiffusionTensorShape,
    sigmas: &[f32],
    pos_cond: &DiffusionConditioning,
    neg_cond: Option<&DiffusionConditioning>,
    cfg_scale: f32,
    window_layers: &[WindowPlanLayer],
) -> Result<GuiderSampleResult> {
    let guider = CFGGuider {
        cfg_scale,
        sampler,
        ..Default::default()
    };
    sample_diffusion_model_dual_f32(
        model,
        &guider,
        init_latent_f32,
        Vec::new(),
        shape,
        0,
        sigmas,
        pos_cond,
        neg_cond,
        window_layers,
    )
}

// ============================================================================
// Blanket Multi-GPU Engine (`UniversalMultiGpuEngine`) across ALL Families!
// ============================================================================

#[derive(Clone, Debug)]
pub struct UniversalRankTaskCond {
    pub cond: DiffusionConditioning,
    pub batch_size: usize,
    pub full_frames: usize,
    pub full_spatial_hw: (usize, usize),
    pub max_sigma: f32,
}

pub struct UniversalDiffusionRank {
    model: Box<dyn DiffusionModel>,
    load_s: f64,
}

impl UniversalDiffusionRank {
    pub fn new(model: Box<dyn DiffusionModel>, load_s: f64) -> Self {
        Self { model, load_s }
    }
}

impl MultiGpuRankEvaluator for UniversalDiffusionRank {
    type Cond = UniversalRankTaskCond;

    fn num_resident_blocks(&self) -> usize {
        self.model.num_resident_blocks()
    }

    fn load_seconds(&self) -> f64 {
        self.load_s
    }

    fn eval_rank_velocity(
        &mut self,
        primary_x: &[f32],
        _secondary_x: &[f32],
        sigma: f32,
        _step_idx: usize,
        cond: &Self::Cond,
        geo: LatentGeometry,
        window: Option<&JointWindow>,
        out_primary: &mut [f32],
        out_secondary: &mut [f32],
    ) -> Result<()> {
        let b = cond.batch_size.max(1);
        let f_sub = geo.vid_f.max(1);
        let fhw = (f_sub * geo.vid_h * geo.vid_w).max(1);
        let c_actual = (primary_x.len() / (b * fhw)).max(self.model.out_channels());
        let shape = DiffusionTensorShape {
            b,
            c: c_actual,
            f: f_sub,
            h: geo.vid_h,
            w: geo.vid_w,
        };
        let p = self.model.patch_size().max(1);
        let (tile_off, y_norm, x_norm, t_indices_opt) = if let Some(jw) = window {
            let y0 = jw.h_indices.first().copied().unwrap_or(0);
            let x0 = jw.w_indices.first().copied().unwrap_or(0);
            let fh = cond.full_spatial_hw.0.max(1) as f32;
            let fw = cond.full_spatial_hw.1.max(1) as f32;
            let yn = (
                (y0 as f32 / fh).clamp(0.0, 1.0),
                ((y0 + geo.vid_h) as f32 / fh).clamp(0.0, 1.0),
            );
            let xn = (
                (x0 as f32 / fw).clamp(0.0, 1.0),
                ((x0 + geo.vid_w) as f32 / fw).clamp(0.0, 1.0),
            );
            (
                ((y0 / p) as f32, (x0 / p) as f32),
                yn,
                xn,
                Some(jw.eval_t_indices.as_slice()),
            )
        } else {
            ((0.0, 0.0), (0.0, 1.0), (0.0, 1.0), None)
        };
        let full_hw = if window.is_some() {
            Some(cond.full_spatial_hw)
        } else {
            None
        };
        let _ = self
            .model
            .update_hook_step_scales(sigma, cond.max_sigma, b, None)?;
        self.model.update_control_step(
            sigma,
            cond.max_sigma,
            None,
            Some(cond.full_frames.max(f_sub)),
            t_indices_opt,
            y_norm,
            x_norm,
        )?;
        let (vel_p, vel_s) = self.model.eval_dual_velocity_host_f32(
            primary_x,
            _secondary_x,
            shape,
            geo.aud_t,
            sigma,
            &cond.cond,
            tile_off,
            full_hw,
        )?;
        if vel_p.len() != out_primary.len() {
            bail!(
                "UniversalDiffusionRank output length mismatch: got {}, expected {}",
                vel_p.len(),
                out_primary.len()
            );
        }
        out_primary.copy_from_slice(&vel_p);
        if vel_s.len() == out_secondary.len() {
            out_secondary.copy_from_slice(&vel_s);
        } else {
            out_secondary.fill(0.0);
        }
        Ok(())
    }
}

/// Blanket persistent Multi-GPU engine supporting `Auto`, `Guidance` (split-CFG), and `Window`
/// (MultiDiffusion / temporal context-window scatter-gather) for **every** `DiffusionModel` family!
pub struct UniversalMultiGpuEngine {
    workgroup: PersistentDiffusionWorkgroup<UniversalDiffusionRank>,
    family_kind: DiffusionFamilyKind,
    media_desc: FamilyMediaDescriptor,
    in_channels: usize,
    out_channels: usize,
    context_dim: usize,
    patch_size: usize,
}

impl UniversalMultiGpuEngine {
    pub fn spawn(
        num_gpus: usize,
        per_gpu_budget_bytes: usize,
        ckpt_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let ordinals: Vec<usize> = (0..num_gpus).collect();
        Self::spawn_on_devices(&ordinals, per_gpu_budget_bytes, ckpt_path)
    }

    pub fn spawn_on_devices(
        device_ordinals: &[usize],
        per_gpu_budget_bytes: usize,
        ckpt_path: impl AsRef<Path>,
    ) -> Result<Self> {
        if device_ordinals.is_empty() {
            bail!("UniversalMultiGpuEngine::spawn_on_devices requires >= 1 GPU ordinal");
        }
        let path: PathBuf = ckpt_path.as_ref().to_path_buf();
        let st_meta = SafetensorsFile::open(&path)
            .with_context(|| format!("Failed to inspect {}", path.display()))?;
        let family_kind = detect_diffusion_family(&st_meta)?;
        drop(st_meta);

        let (meta_tx, meta_rx) = std::sync::mpsc::channel::<(
            FamilyMediaDescriptor,
            usize,
            usize,
            usize,
            usize,
        )>();
        let ords = device_ordinals.to_vec();
        let workgroup = PersistentDiffusionWorkgroup::spawn(ords.len(), move |rank| {
            let t0 = Instant::now();
            let ord = ords[rank];
            let be = CudaBackend::new_on_device(ord, per_gpu_budget_bytes)?;
            be.bind_thread();
            let model = load_any_diffusion_model(&be, &path)?;
            if rank == 0 {
                let _ = meta_tx.send((
                    model.media_descriptor(),
                    model.in_channels(),
                    model.out_channels(),
                    model.context_dim(),
                    model.patch_size(),
                ));
            }
            Ok(UniversalDiffusionRank::new(
                model,
                t0.elapsed().as_secs_f64(),
            ))
        })?;
        let (media_desc, in_channels, out_channels, context_dim, patch_size) = meta_rx
            .recv()
            .context("Failed to receive Rank 0 model metadata")?;

        Ok(Self {
            workgroup,
            family_kind,
            media_desc,
            in_channels,
            out_channels,
            context_dim,
            patch_size,
        })
    }

    pub fn world_size(&self) -> usize {
        self.workgroup.world_size()
    }

    pub fn family_kind(&self) -> DiffusionFamilyKind {
        self.family_kind
    }

    pub fn media_descriptor(&self) -> &FamilyMediaDescriptor {
        &self.media_desc
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    pub fn context_dim(&self) -> usize {
        self.context_dim
    }

    pub fn patch_size(&self) -> usize {
        self.patch_size
    }

    pub fn num_resident_blocks_min(&self) -> usize {
        self.workgroup.num_resident_blocks_min()
    }

    pub fn max_load_seconds(&self) -> f64 {
        self.workgroup.max_load_seconds()
    }

    pub fn attach_adapter_hooks(&self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        let n = hooks.len();
        self.workgroup.broadcast_mut(move |_rank, eng| {
            eng.model.backend().bind_thread();
            if hooks.is_empty() {
                eng.model.clear_adapter_hooks();
            } else {
                eng.model.attach_adapter_hooks(hooks.clone())?;
            }
            Ok(())
        })?;
        Ok(n)
    }

    pub fn clear_adapter_hooks(&self) -> Result<()> {
        self.workgroup.broadcast_mut(|_rank, eng| {
            eng.model.backend().bind_thread();
            eng.model.clear_adapter_hooks();
            Ok(())
        })
    }

    pub fn attach_control_slots(&self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        let n = slots.len();
        self.workgroup.broadcast_mut(move |_rank, eng| {
            eng.model.backend().bind_thread();
            if slots.is_empty() {
                eng.model.clear_control_slots();
            } else {
                eng.model.attach_control_slots(slots.clone())?;
            }
            Ok(())
        })?;
        Ok(n)
    }

    pub fn clear_control_slots(&self) -> Result<()> {
        self.workgroup.broadcast_mut(|_rank, eng| {
            eng.model.backend().bind_thread();
            eng.model.clear_control_slots();
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_step_velocity_f32(
        &self,
        mode: MultiGpuDiffusionMode,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        sigma: f32,
        max_sigma: f32,
        step_idx: usize,
        pos_cond: &DiffusionConditioning,
        neg_cond: Option<&DiffusionConditioning>,
        cfg_scale: f32,
        window_layers: &[WindowPlanLayer],
    ) -> Result<Vec<f32>> {
        let p_ranks = self.world_size();
        let out_shape_5d = DiffusionTensorShape {
            c: self.out_channels,
            ..shape
        }
        .to_canonical_5d(self.family_kind);
        let plan_opt = if !window_layers.is_empty() {
            let pl = CompositeWindowPlan::compile(
                self.media_desc.clone(),
                out_shape_5d,
                0,
                window_layers.to_vec(),
            )?;
            if pl.is_active() {
                Some(Arc::new(pl))
            } else {
                None
            }
        } else {
            None
        };

        let pos_rc = UniversalRankTaskCond {
            cond: pos_cond.clone(),
            batch_size: shape.b,
            full_frames: shape.f.max(1),
            full_spatial_hw: (shape.h, shape.w),
            max_sigma,
        };
        let neg_rc = neg_cond.map(|nc| {
            let mut c = nc.clone();
            c.is_uncond_lane = true;
            UniversalRankTaskCond {
                cond: c,
                batch_size: shape.b,
                full_frames: shape.f.max(1),
                full_spatial_hw: (shape.h, shape.w),
                max_sigma,
            }
        });
        let geo = shape.to_latent_geometry(self.out_channels);

        let effective_mode = match mode {
            MultiGpuDiffusionMode::Auto => {
                if plan_opt.is_some() {
                    MultiGpuDiffusionMode::Window
                } else if p_ranks >= 2 && neg_rc.is_some() && (cfg_scale - 1.0).abs() > 1e-6 {
                    MultiGpuDiffusionMode::Guidance
                } else {
                    MultiGpuDiffusionMode::Window
                }
            }
            other => other,
        };

        match effective_mode {
            MultiGpuDiffusionMode::Window if plan_opt.is_some() => {
                let (vp, _) = self.workgroup.eval_step_window_parallel(
                    plan_opt.as_ref().unwrap(),
                    cfg_scale,
                    &pos_rc,
                    neg_rc.as_ref(),
                    x_f32,
                    &[],
                    sigma,
                    step_idx,
                    geo,
                )?;
                Ok(vp)
            }
            MultiGpuDiffusionMode::Guidance
                if p_ranks >= 2 && neg_rc.is_some() && (cfg_scale - 1.0).abs() > 1e-6 =>
            {
                let (vp, _) = self.workgroup.eval_step_guidance(
                    cfg_scale,
                    &pos_rc,
                    neg_rc.as_ref().unwrap(),
                    x_f32,
                    &[],
                    sigma,
                    step_idx,
                    geo,
                )?;
                Ok(vp)
            }
            _ => {
                // Single-window / 1-rank fallback via identity 1-window plan on rank 0
                let id_plan = Arc::new(CompositeWindowPlan::compile(
                    self.media_desc.clone(),
                    out_shape_5d,
                    0,
                    Vec::new(),
                )?);
                let (vp, _) = self.workgroup.eval_step_window_parallel(
                    &id_plan,
                    cfg_scale,
                    &pos_rc,
                    neg_rc.as_ref(),
                    x_f32,
                    &[],
                    sigma,
                    step_idx,
                    geo,
                )?;
                Ok(vp)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_f32(
        &self,
        mode: MultiGpuDiffusionMode,
        sampler: SamplerKind,
        init_latent_f32: Vec<f32>,
        shape: DiffusionTensorShape,
        sigmas: &[f32],
        pos_cond: &DiffusionConditioning,
        neg_cond: Option<&DiffusionConditioning>,
        cfg_scale: f32,
        window_layers: &[WindowPlanLayer],
    ) -> Result<GuiderSampleResult> {
        if sigmas.len() < 2 {
            bail!("sigmas schedule requires at least 2 entries");
        }
        let max_sigma = sigmas[0];
        let pos_rc = UniversalRankTaskCond {
            cond: pos_cond.clone(),
            batch_size: shape.b,
            full_frames: shape.f.max(1),
            full_spatial_hw: (shape.h, shape.w),
            max_sigma,
        };
        let neg_rc = neg_cond.map(|nc| {
            let mut c = nc.clone();
            c.is_uncond_lane = true;
            UniversalRankTaskCond {
                cond: c,
                batch_size: shape.b,
                full_frames: shape.f.max(1),
                full_spatial_hw: (shape.h, shape.w),
                max_sigma,
            }
        });
        let geo = shape.to_latent_geometry(self.out_channels);
        let guider = CFGGuider {
            cfg_scale,
            sampler,
            ..Default::default()
        };
        let out_shape_5d = DiffusionTensorShape {
            c: self.out_channels,
            ..shape
        }
        .to_canonical_5d(self.family_kind);

        let effective_mode = match mode {
            MultiGpuDiffusionMode::Auto => {
                if !window_layers.is_empty() {
                    MultiGpuDiffusionMode::Window
                } else if self.world_size() >= 2
                    && neg_rc.is_some()
                    && (cfg_scale - 1.0).abs() > 1e-6
                {
                    MultiGpuDiffusionMode::Guidance
                } else {
                    MultiGpuDiffusionMode::Window
                }
            }
            other => other,
        };

        match effective_mode {
            MultiGpuDiffusionMode::Guidance
                if self.world_size() >= 2
                    && neg_rc.is_some()
                    && (cfg_scale - 1.0).abs() > 1e-6
                    && window_layers.is_empty() =>
            {
                self.workgroup.sample_guidance(
                    &guider,
                    &pos_rc,
                    neg_rc.as_ref().unwrap(),
                    init_latent_f32,
                    Vec::new(),
                    sigmas,
                    geo,
                )
            }
            _ => {
                let plan = CompositeWindowPlan::compile(
                    self.media_desc.clone(),
                    out_shape_5d,
                    0,
                    window_layers.to_vec(),
                )?;
                self.workgroup.sample_window_parallel(
                    &guider,
                    &plan,
                    &pos_rc,
                    neg_rc.as_ref(),
                    init_latent_f32,
                    Vec::new(),
                    sigmas,
                    geo,
                )
            }
        }
    }
}

/// Zero-duplication Multi-GPU Gang Sampling directly across `P` borrowed per-device `DiffusionModel`
/// instances leased from `DaemonCluster`'s `DeviceSlot` caches!
///
/// Enables Scenario 3 (mixed simultaneous Solo 1-GPU + Multi-GPU Gang workflows on the same machine,
/// followed by instant `0 ms` solo reuse of the hot weights on each GPU with `0` duplicate VRAM!).
#[allow(clippy::too_many_arguments)]
pub fn sample_diffusion_gang_borrowed_f32(
    ranks: &mut [&mut dyn DiffusionModel],
    mode: MultiGpuDiffusionMode,
    guider_template: &CFGGuider<'_>,
    init_latent_f32: Vec<f32>,
    init_secondary_f32: Vec<f32>,
    shape: DiffusionTensorShape,
    aud_t: usize,
    sigmas: &[f32],
    pos_cond: &DiffusionConditioning,
    neg_cond: Option<&DiffusionConditioning>,
    window_layers: &[WindowPlanLayer],
) -> Result<GuiderSampleResult> {
    if ranks.is_empty() {
        bail!("sample_diffusion_gang_borrowed_f32 requires >= 1 leased GPU model");
    }
    if ranks.len() == 1 {
        return sample_diffusion_model_dual_f32(
            ranks[0],
            guider_template,
            init_latent_f32,
            init_secondary_f32,
            shape,
            aud_t,
            sigmas,
            pos_cond,
            neg_cond,
            window_layers,
        );
    }
    if sigmas.len() < 2 {
        bail!("sigmas schedule requires at least 2 entries");
    }

    for r in ranks.iter_mut() {
        r.set_active_sample_sigmas(sigmas);
    }

    let eff_aud_t = if init_secondary_f32.is_empty() { 0 } else { aud_t };
    let out_channels = ranks[0].out_channels();
    let sec_channels = ranks[0].secondary_channels();
    let sec_spatial = ranks[0].secondary_spatial_per_t();
    let sec_outer = sec_channels * sec_spatial;
    let family_kind = ranks[0].family_kind();
    let media_desc = ranks[0].media_descriptor();
    let patch_size = ranks[0].patch_size().max(1);
    let num_res_min = ranks
        .iter()
        .map(|r| r.num_resident_blocks())
        .min()
        .unwrap_or(0);

    let geo = shape.to_dual_latent_geometry(out_channels, sec_channels, sec_spatial, eff_aud_t);
    let out_shape_5d = DiffusionTensorShape {
        c: out_channels,
        ..shape
    }
    .to_canonical_5d(family_kind);
    let plan = CompositeWindowPlan::compile(
        media_desc,
        out_shape_5d,
        eff_aud_t,
        window_layers.to_vec(),
    )?;
    let plan_active = plan.is_active();
    let max_sigma = sigmas[0];
    let cfg_scale = guider_template.cfg_scale;

    let tagged_neg = neg_cond.map(|nc| {
        let mut c = nc.clone();
        c.is_uncond_lane = true;
        c
    });

    let use_guidance = match mode {
        MultiGpuDiffusionMode::Guidance => {
            ranks.len() >= 2 && tagged_neg.is_some() && (cfg_scale - 1.0).abs() > 1e-6
        }
        MultiGpuDiffusionMode::Auto => {
            !plan_active
                && ranks.len() >= 2
                && tagged_neg.is_some()
                && (cfg_scale - 1.0).abs() > 1e-6
        }
        _ => false,
    };

    struct BorrowedGangModel<'r, 'm, 'c> {
        ranks: &'r mut [&'m mut dyn DiffusionModel],
        plan: CompositeWindowPlan,
        use_guidance: bool,
        shape: DiffusionTensorShape,
        aud_t: usize,
        sec_outer: usize,
        patch_size: usize,
        max_sigma: f32,
        cfg_scale: f32,
        pos_cond: &'c DiffusionConditioning,
        neg_cond: Option<&'c DiffusionConditioning>,
        num_res_min: usize,
    }

    impl<'r, 'm, 'c> DiffusionVelocityModel for BorrowedGangModel<'r, 'm, 'c> {
        type Cond<'a> = ();

        fn num_resident_blocks(&self) -> usize {
            self.num_res_min
        }

        fn load_seconds(&self) -> f64 {
            0.0
        }

        fn forward_step_velocity(
            &mut self,
            x_primary: &[f32],
            x_secondary: &[f32],
            sigma: f32,
            step_idx: usize,
            _cond: &Self::Cond<'_>,
        ) -> Result<(Vec<f32>, Vec<f32>)> {
            let shape = self.shape;
            let aud_t = self.aud_t;
            let max_sigma = self.max_sigma;
            let pos_c = self.pos_cond;
            let neg_c = self.neg_cond;
            let cfg_w = self.cfg_scale;

            if self.use_guidance {
                let (first, rest) = self.ranks.split_at_mut(1);
                let r_pos: &mut dyn DiffusionModel = first[0];
                let r_neg: &mut dyn DiffusionModel = rest[0];
                let neg_ref = neg_c.unwrap();

                let (res_pos, res_neg) = std::thread::scope(|s| {
                    let h_pos = s.spawn(move || -> Result<(Vec<f32>, Vec<f32>)> {
                        r_pos.backend().bind_thread();
                        let _ = r_pos.update_hook_step_scales(
                            sigma,
                            max_sigma,
                            shape.b.max(1),
                            None,
                        )?;
                        r_pos.update_control_step(
                            sigma,
                            max_sigma,
                            None,
                            Some(shape.f.max(1)),
                            None,
                            (0.0, 1.0),
                            (0.0, 1.0),
                        )?;
                        r_pos.eval_dual_velocity_host_f32(
                            x_primary,
                            x_secondary,
                            shape,
                            aud_t,
                            sigma,
                            pos_c,
                            (0.0, 0.0),
                            None,
                        )
                    });
                    let h_neg = s.spawn(move || -> Result<(Vec<f32>, Vec<f32>)> {
                        r_neg.backend().bind_thread();
                        let ovr = if shape.b == 1 {
                            Some([0.0f32, 1.0f32])
                        } else {
                            None
                        };
                        if let Some(ref o) = ovr {
                            let _ =
                                r_neg.update_hook_step_scales(sigma, max_sigma, 2, Some(o))?;
                        } else {
                            let _ = r_neg.update_hook_step_scales(
                                sigma,
                                max_sigma,
                                shape.b.max(1),
                                None,
                            )?;
                        }
                        r_neg.update_control_step(
                            sigma,
                            max_sigma,
                            None,
                            Some(shape.f.max(1)),
                            None,
                            (0.0, 1.0),
                            (0.0, 1.0),
                        )?;
                        r_neg.eval_dual_velocity_host_f32(
                            x_primary,
                            x_secondary,
                            shape,
                            aud_t,
                            sigma,
                            neg_ref,
                            (0.0, 0.0),
                            None,
                        )
                    });
                    let p = h_pos
                        .join()
                        .map_err(|_| anyhow::anyhow!("Guidance rank 0 thread panicked"))?;
                    let n = h_neg
                        .join()
                        .map_err(|_| anyhow::anyhow!("Guidance rank 1 thread panicked"))?;
                    Ok::<_, anyhow::Error>((p?, n?))
                })?;

                let ((mut vp, mut vs), (un_p, un_s)) = (res_pos, res_neg);
                for (c, &u) in vp.iter_mut().zip(un_p.iter()) {
                    *c = u + cfg_w * (*c - u);
                }
                for (c, &u) in vs.iter_mut().zip(un_s.iter()) {
                    *c = u + cfg_w * (*c - u);
                }
                return Ok((vp, vs));
            }

            // Multi-GPU Joint-Window Scatter + Canonical 0..W Gather across borrowed `self.ranks`:
            let windows = self.plan.windows_for_step(step_idx)?;
            let num_wins = windows.len();
            let p_ranks = self.ranks.len();
            let plan_ref = &self.plan;
            let sec_outer = self.sec_outer;
            let p_sz = self.patch_size;

            let rank_batches: Vec<Vec<(usize, Vec<f32>, Vec<f32>)>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(p_ranks);
                for (r_idx, r_mod_slot) in self.ranks.iter_mut().enumerate() {
                    let r_mod: &mut dyn DiffusionModel = *r_mod_slot;
                    let win_ref = &windows;
                    handles.push(s.spawn(move || -> Result<Vec<(usize, Vec<f32>, Vec<f32>)>> {
                        r_mod.backend().bind_thread();
                        let mut outs = Vec::new();
                        for (wi, jw) in win_ref.iter().enumerate() {
                            if wi % p_ranks != r_idx {
                                continue;
                            }
                            let sub_p = plan_ref.gather_cpu_f32(x_primary, jw)?;
                            let sub_s = if plan_ref.secondary_t_extent > 0 && !x_secondary.is_empty()
                            {
                                plan_ref.gather_secondary_cpu_f32(x_secondary, sec_outer, jw)?
                            } else {
                                Vec::new()
                            };
                            let sub_f = jw.eval_t_indices.len().max(1);
                            let sub_h = jw.h_indices.len().max(1);
                            let sub_w = jw.w_indices.len().max(1);
                            let sub_aud_t = jw.secondary_t_indices.len();
                            let fhw = (sub_f * sub_h * sub_w).max(1);
                            let c_act =
                                (sub_p.len() / (shape.b.max(1) * fhw)).max(r_mod.out_channels());
                            let sub_shape = DiffusionTensorShape {
                                b: shape.b,
                                c: c_act,
                                f: sub_f,
                                h: sub_h,
                                w: sub_w,
                            };
                            let y0 = jw.h_indices.first().copied().unwrap_or(0);
                            let x0 = jw.w_indices.first().copied().unwrap_or(0);
                            let fh = shape.h.max(1) as f32;
                            let fw = shape.w.max(1) as f32;
                            let yn = (
                                (y0 as f32 / fh).clamp(0.0, 1.0),
                                ((y0 + sub_h) as f32 / fh).clamp(0.0, 1.0),
                            );
                            let xn = (
                                (x0 as f32 / fw).clamp(0.0, 1.0),
                                ((x0 + sub_w) as f32 / fw).clamp(0.0, 1.0),
                            );
                            let tile_off = ((y0 / p_sz) as f32, (x0 / p_sz) as f32);
                            let full_hw = if num_wins > 1 {
                                Some((shape.h, shape.w))
                            } else {
                                None
                            };

                            let _ = r_mod.update_hook_step_scales(
                                sigma,
                                max_sigma,
                                shape.b.max(1),
                                None,
                            )?;
                            r_mod.update_control_step(
                                sigma,
                                max_sigma,
                                None,
                                Some(shape.f.max(1)),
                                if num_wins > 1 {
                                    Some(jw.eval_t_indices.as_slice())
                                } else {
                                    None
                                },
                                yn,
                                xn,
                            )?;
                            let (mut vp, mut vs) = r_mod.eval_dual_velocity_host_f32(
                                &sub_p,
                                &sub_s,
                                sub_shape,
                                sub_aud_t,
                                sigma,
                                pos_c,
                                tile_off,
                                full_hw,
                            )?;
                            if let Some(nc) = neg_c {
                                if (cfg_w - 1.0).abs() > 1e-6 {
                                    if shape.b == 1 {
                                        let _ = r_mod.update_hook_step_scales(
                                            sigma,
                                            max_sigma,
                                            2,
                                            Some(&[0.0f32, 1.0f32]),
                                        )?;
                                    }
                                    let (un_p, un_s) = r_mod.eval_dual_velocity_host_f32(
                                        &sub_p,
                                        &sub_s,
                                        sub_shape,
                                        sub_aud_t,
                                        sigma,
                                        nc,
                                        tile_off,
                                        full_hw,
                                    )?;
                                    for (c, &u) in vp.iter_mut().zip(un_p.iter()) {
                                        *c = u + cfg_w * (*c - u);
                                    }
                                    for (c, &u) in vs.iter_mut().zip(un_s.iter()) {
                                        *c = u + cfg_w * (*c - u);
                                    }
                                }
                            }
                            outs.push((wi, vp, vs));
                        }
                        Ok(outs)
                    }));
                }
                let mut gathered = Vec::with_capacity(handles.len());
                for (ri, h) in handles.into_iter().enumerate() {
                    let batch = h
                        .join()
                        .map_err(|_| anyhow::anyhow!("Window rank {ri} thread panicked"))??;
                    gathered.push(batch);
                }
                Ok::<_, anyhow::Error>(gathered)
            })?;

            let mut p_slots: Vec<Vec<f32>> = vec![Vec::new(); num_wins];
            let mut s_slots: Vec<Vec<f32>> = vec![Vec::new(); num_wins];
            for batch in rank_batches {
                for (wi, vp, vs) in batch {
                    p_slots[wi] = vp;
                    s_slots[wi] = vs;
                }
            }
            let p_refs: Vec<&[f32]> = p_slots.iter().map(|v| v.as_slice()).collect();
            let fused_p = self.plan.fuse_cpu_f32(&windows, &p_refs)?;
            let fused_s = if self.plan.secondary_t_extent > 0 && !x_secondary.is_empty() {
                let s_refs: Vec<&[f32]> = s_slots.iter().map(|v| v.as_slice()).collect();
                self.plan
                    .fuse_secondary_cpu_f32(self.sec_outer, &windows, &s_refs)?
            } else {
                Vec::new()
            };
            Ok((fused_p, fused_s))
        }
    }

    let mut precombined = guider_template.clone_with_cfg_scale(1.0);
    precombined.secondary_mapping = ranks[0].secondary_stream_mapping(eff_aud_t);
    if (precombined.cache_shift_hint - 1.0).abs() < 1e-6 {
        precombined.cache_shift_hint = ranks[0].default_cache_shift_hint();
    }
    let mut gang_model = BorrowedGangModel {
        ranks,
        plan,
        use_guidance,
        shape,
        aud_t: eff_aud_t,
        sec_outer,
        patch_size,
        max_sigma,
        cfg_scale,
        pos_cond,
        neg_cond: tagged_neg.as_ref(),
        num_res_min,
    };
    precombined.sample_from_state(
        &mut gang_model,
        &(),
        None,
        init_latent_f32,
        init_secondary_f32,
        sigmas,
        &geo,
        0,
        true,
    )
}
