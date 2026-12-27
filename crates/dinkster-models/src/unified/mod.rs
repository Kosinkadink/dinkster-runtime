//! Unified `DiffusionModel` Trait, Auto-Detecting Checkpoint Loader (`load_any_diffusion_model`),
//! and Blanket Multi-GPU Workgroup (`UniversalMultiGpuEngine`).
//.
//! Provides a single execution contract across all diffusion families (`Flux.1`, `Flux.2`, `Chroma`,
//! `NextDiT` (`Z-Image`, `Lumina2`, `OmniGen2`), `Qwen-Image`, `Wan 2.1/2.2/VACE`, `ConvUNet` (`SD1.5`, `SDXL`),
//! `MiniMax-H3` (`AV` & `H3-Image`), and `LTX-2.5 22B` (`AV` & `Video`)):
//! 1. One auto-detecting loader over `.safetensors`, `.ckpt`/`.pt`/`.pth`, and `.gguf` archives.
//! 2. Zero-copy device pointer execution (`forward_raw_device` for `CUDA IPC` & GPU pipelines)
//!    with cached BF16 conditioning buffers.
//! 3. Exact `ModelSampling` (`CONST`, `DiscreteFlow(1000)`, `DiscreteEPS`) `sigma -> velocity`
//!    normalization so `CFGGuider` and `PersistentDiffusionWorkgroup` drive every family identically.
//! 4. Blanket Multi-GPU (`Auto`, `Guidance` split-CFG, and `Window` MultiDiffusion/context-window
//!    scatter-gather across `2..=8` GPUs) with zero per-family Multi-GPU wrapper structs.

use crate::{
    audio_music::{AceStepV15Engine, AceStepV1Engine, StableAudioOpenEngine},
    controlnet::{FluxControlNetEngine, QwenImageControlNetEngine, UnetControlNetEngine},
    dit_control::{
        MiniMaxH3FunControlEngine, NextDiTFunControlEngine, QwenImageDiffSynthBlockWiseEngine,
        QwenImageFunControlEngine, WanUni3CControlEngine,
    },
    flux::{FluxEngine, KontextRefDeviceSlot, KontextRefMethod},
    image_backbones_ext::{
        AuraFlowEngine, GligenBoxPrompt, GligenFuserEngine, SanaImageEngine, StableCascadeEngine,
    },
    ltx2::{
        Ltx2AvModel, LTX2_A_CH, LTX2_A_DIM, LTX2_A_FREQ, LTX2_NUM_LAYERS, LTX2_V_DIM, LTX2_V_IN_CH,
    },
    minimax_h3::{H3CondView, H3Conditioning, MiniMaxH3ControlHook, MiniMaxH3Model},
    nextdit::{NextDiTControlHook, NextDiTEngine},
    qwen_image::{QwenBlockWiseControlHook, QwenImageEngine},
    sd3_hidream::{HiDreamEngine, Sd3MmditEngine},
    structural_concat::{
        build_wan_start_end_subframe_mask_f32, build_wan_vace_context_f32,
        FluxStructuralConcatRunner, WanStructuralConcatRunner,
    },
    three_d::{Hunyuan3DEngine, Trellis2Engine, TripoSplatEngine},
    unet::{ConvUNetEngine, UnetAttentionHook},
    unet_control_ext::{ControlLLLiteUnetEngine, T2IAdapterEngine, T2IAdapterResidualSlots},
    video_backbones_ext::{
        CogVideoX15Engine, CosmosEngine, HunyuanFramePackInput, HunyuanVideoEngine, Mochi1Engine,
    },
    vision_encoders::{
        FluxReduxProjector, IpAdapterEngine, ReferenceOnlyEngine, ReferenceOnlyMode,
        UsoStyleProjector, VisionEncoderEngine,
    },
    wan::WanEngine,
    wan_ext::warp_wan_move_latent_tracks_f32,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, ManagedWorkspace, VmmAllocation};
use dinkster_nn::{
    adapter_hooks::AdapterHookSpec,
    control_slots::{
        wan_process_latent_in_inplace, ControlMaskVolume, ControlScheduleDeviceTable,
        ControlSlotEnvelope,
    },
    orchestrator::ParkableStage,
    runtime_ext::AttentionConfig,
    window_plan::{
        Canonical5DShape, CompositeWindowPlan, FamilyMediaDescriptor, JointWindow, WindowPlanLayer,
    },
};
use crate::managed::{Declaration, Declared, ManagedResources};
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
    Sd3,
    HiDream,
    AuraFlow,
    Sana,
    StableCascade,
    NextDiT,
    QwenImage,
    Wan,
    HunyuanVideo,
    Cosmos,
    Mochi,
    CogVideoX,
    ConvUNet,
    MiniMaxH3,
    Ltx2,
    StableAudio,
    AceStepV1,
    AceStepV15,
    Trellis2,
    Hunyuan3D,
    TripoSplat,
}

impl DiffusionFamilyKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Flux1 => "flux1",
            Self::Flux2 => "flux2",
            Self::Chroma => "chroma",
            Self::Sd3 => "sd3",
            Self::HiDream => "hidream",
            Self::AuraFlow => "auraflow",
            Self::Sana => "sana",
            Self::StableCascade => "stable_cascade",
            Self::NextDiT => "nextdit",
            Self::QwenImage => "qwen_image",
            Self::Wan => "wan",
            Self::HunyuanVideo => "hunyuan_video",
            Self::Cosmos => "cosmos",
            Self::Mochi => "mochi",
            Self::CogVideoX => "cogvideox",
            Self::ConvUNet => "conv_unet",
            Self::MiniMaxH3 => "minimax_h3",
            Self::Ltx2 => "ltx2",
            Self::StableAudio => "stable_audio",
            Self::AceStepV1 => "ace_step_v1",
            Self::AceStepV15 => "ace_step_v15",
            Self::Trellis2 => "trellis2",
            Self::Hunyuan3D => "hunyuan_3d",
            Self::TripoSplat => "triposplat",
        }
    }

    pub fn is_video_3d(self) -> bool {
        matches!(
            self,
            Self::Wan
                | Self::HunyuanVideo
                | Self::Cosmos
                | Self::Mochi
                | Self::CogVideoX
                | Self::MiniMaxH3
                | Self::Ltx2
        )
    }

    /// Whether the family has a forward over a span of blocks, which a weights split
    /// runs on each device.
    pub fn splits_blocks(self) -> bool {
        matches!(self, Self::MiniMaxH3 | Self::Flux1 | Self::Wan | Self::QwenImage)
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
            &[b, c, w] => Ok(Self { b, c, f: 1, h: 1, w }),
            &[b, c, h, w] => Ok(Self { b, c, f: 1, h, w }),
            &[b, c, f, h, w] => Ok(Self { b, c, f, h, w }),
            other => bail!(
                "Expected 3D [B, C, N], 4D [B, C, H, W], or 5D [B, C, F, H, W] latent shape, got {:?}",
                other
            ),
        }
    }

    pub fn to_vec_dims_ranked(self, rank_hint: usize) -> Vec<usize> {
        if rank_hint == 3 && self.f == 1 && self.h == 1 {
            vec![self.b, self.c, self.w]
        } else if rank_hint != 5 && self.f == 1 {
            vec![self.b, self.c, self.h, self.w]
        } else {
            vec![self.b, self.c, self.f, self.h, self.w]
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
            | DiffusionFamilyKind::HunyuanVideo
            | DiffusionFamilyKind::Cosmos
            | DiffusionFamilyKind::Mochi
            | DiffusionFamilyKind::CogVideoX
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
    /// `UnifiedMiniMaxH3Model` refines and caches `cond.context_f32` (`[s_txt, 5120]`).
    pub refined_text_bf16: Option<Arc<Vec<u8>>>,
    /// Optional `[s_txt]` token tags (`1` = text; defaults to `vec![1; s_txt]`).
    pub token_tags: Option<Arc<Vec<i64>>>,
    pub h3_cond: H3Conditioning,
    pub attn: AttentionConfig,
    /// The host pool's count of the vectors the extension owned when its conditioning
    /// was imported. Clones share it, so a deep copy of the vectors is not counted again.
    pub counted: Option<Arc<OwnedHostCopies>>,
}

impl H3UnifiedCondExt {
    /// Host bytes of the vectors the extension owns for what a caller gave it: its tags
    /// and refined text, and the latents and kept indices of its references and frame
    /// guides. The denoise masks a sampling call derives for a clean prefix, one value
    /// for each latent frame, are not part of it.
    pub fn owned_host_bytes(&self) -> usize {
        self.refined_text_bf16.as_ref().map_or(0, |text| text.capacity())
            + self.token_tags.as_ref().map_or(0, |tags| tags.capacity() * size_of::<i64>())
            + self.h3_cond.latent_host_bytes()
    }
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

/// A host copy of a call's conditioning that the host pool counts for as long as it
/// lives.
pub trait HostCopy: Send + Sync {
    /// Bytes the pool counts for the copy.
    fn counted_bytes(&self) -> usize;
}

/// Host bytes a conditioning holds in vectors of its own, outside any
/// `ConditioningBuffer`: counted in the host pool from the moment this is made until it
/// is dropped.
#[derive(Debug)]
pub struct OwnedHostCopies {
    bytes: usize,
}

impl OwnedHostCopies {
    pub fn counted(bytes: usize) -> Arc<Self> {
        let pool = dinkster_hal::HostRamPool::global();
        if bytes != 0 {
            pool.ensure_host_ram_budget(bytes, usize::MAX);
            pool.note_alloc(bytes);
        }
        Arc::new(Self { bytes })
    }
}

impl HostCopy for OwnedHostCopies {
    fn counted_bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for OwnedHostCopies {
    fn drop(&mut self) {
        dinkster_hal::HostRamPool::global().note_free(self.bytes);
    }
}

/// One immutable input allocation shared across denoising steps and device workers.
#[derive(Debug)]
pub struct ConditioningBuffer {
    values: Vec<f32>,
    fingerprint: std::sync::OnceLock<u64>,
    /// What models computed from the values and read again on every pass.
    derived: std::sync::Mutex<Vec<Derived>>,
    /// Who is told of each copy a model makes of the buffer from now on.
    listeners: std::sync::Mutex<Vec<std::sync::Weak<dyn HostCopyListener>>>,
}

/// What one model computed from a buffer's values in one state of the model. The buffer
/// keeps it until it is dropped or the model computes it again in another state.
#[derive(Debug)]
struct Derived {
    model: u64,
    state: [u64; 3],
    bytes: Arc<DerivedBytes>,
}

/// Bytes a model computed from a prompt, such as its refined text. The host pool counts
/// them for exactly as long as anything holds them: the count is part of what is held,
/// so a pass that still reads them after their prompt let them go keeps them counted.
#[derive(Debug)]
pub(crate) struct DerivedBytes {
    bytes: Vec<u8>,
    counted: Arc<OwnedHostCopies>,
}

impl std::ops::Deref for DerivedBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl HostCopy for DerivedBytes {
    fn counted_bytes(&self) -> usize {
        self.counted.counted_bytes()
    }
}

/// Told of each host copy a model makes of a call's conditioning after the call imported
/// it, such as the text a model refines on its first pass.
pub trait HostCopyListener: Send + Sync {
    fn copied(&self, copy: &Arc<dyn HostCopy>);
}

/// A number no other call returned, for a model to name itself or a state of itself in
/// `ConditioningBuffer::derived`.
pub(crate) fn next_derivation_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl ConditioningBuffer {
    /// Host bytes of a buffer of `elements` values. Each is held as an `f32`, whatever
    /// type the caller stores it in.
    pub fn host_bytes(elements: usize) -> usize {
        elements * size_of::<f32>()
    }

    pub fn shared(values: Vec<f32>) -> Arc<Self> {
        let pool = dinkster_hal::HostRamPool::global();
        let bytes = Self::host_bytes(values.capacity());
        if bytes != 0 {
            pool.ensure_host_ram_budget(bytes, usize::MAX);
            pool.note_alloc(bytes);
        }
        Arc::new(Self {
            values,
            fingerprint: std::sync::OnceLock::new(),
            derived: Default::default(),
            listeners: Default::default(),
        })
    }

    /// The bytes `model` computes from the buffer in `state`: the ones the buffer keeps
    /// for that state, or else what `make` returns, which the buffer then keeps in place
    /// of anything the model computed in another state. They are counted in the host
    /// pool from then until they are let go, and are let go with the buffer at the
    /// latest, so nothing computed from a prompt outlives the prompt.
    pub(crate) fn derived(
        &self,
        model: u64,
        state: [u64; 3],
        make: impl FnOnce() -> Result<Vec<u8>>,
    ) -> Result<Arc<DerivedBytes>> {
        let derived = || self.derived.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(kept) = derived().iter().find(|kept| (kept.model, kept.state) == (model, state)) {
            return Ok(kept.bytes.clone());
        }
        // Models on other devices compute from the same buffer meanwhile.
        let bytes = make()?;
        let counted = OwnedHostCopies::counted(bytes.capacity());
        let bytes = Arc::new(DerivedBytes { bytes, counted });
        {
            let mut derived = derived();
            derived.retain(|kept| kept.model != model);
            derived.push(Derived { model, state, bytes: bytes.clone() });
        }
        let made: Arc<dyn HostCopy> = bytes.clone();
        for listener in self.listeners() {
            listener.copied(&made);
        }
        Ok(bytes)
    }

    /// Those told of copies made of the buffer who are still listening.
    fn listeners(&self) -> Vec<Arc<dyn HostCopyListener>> {
        let mut listeners = self.listeners.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        listeners.retain(|listener| listener.strong_count() > 0);
        listeners.iter().filter_map(std::sync::Weak::upgrade).collect()
    }

    fn fingerprint(&self) -> u64 {
        *self
            .fingerprint
            .get_or_init(|| crate::conditioning_key(&self.values))
    }
}

impl HostCopy for ConditioningBuffer {
    fn counted_bytes(&self) -> usize {
        Self::host_bytes(self.values.capacity())
    }
}

impl std::ops::Deref for ConditioningBuffer {
    type Target = Vec<f32>;

    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl Drop for ConditioningBuffer {
    fn drop(&mut self) {
        dinkster_hal::HostRamPool::global().note_free(Self::host_bytes(self.values.capacity()));
    }
}

/// Shareable (`O(1)` clone via `Arc`) conditioning bundle covering all diffusion families.
#[derive(Clone, Debug)]
pub struct DiffusionConditioning {
    pub context_f32: Arc<ConditioningBuffer>,
    pub b_ctx: usize,
    pub s_txt: usize,
    pub txt_dim: usize,
    pub pooled_f32: Option<Arc<ConditioningBuffer>>,
    pub clip_fea_f32: Option<Arc<ConditioningBuffer>>,
    pub s_clip: usize,
    pub guidance: Option<f32>,
    pub vace_context_f32: Option<Arc<ConditioningBuffer>>,
    pub vace_strength: f32,
    /// Marks a single-lane (`B == 1`) evaluation as the negative / unconditional CFG lane
    /// (set automatically by `CFGGuider` / `diffusion_sample` on `neg_cond` so `ConditioningScope::PositiveOnly`,
    /// `uncond_multiplier`, `IP-Adapter` uncond embeds, and `Reference-Only` `style_fidelity` work identically
    /// across batched `B=2`, sequential `B=1` `CFGGuider`, and Multi-GPU `Guidance`).
    pub is_uncond_lane: bool,
    pub h3_ext: Option<Arc<H3UnifiedCondExt>>,
    pub ltx2_ext: Option<Arc<Ltx2UnifiedCondExt>>,
}

impl Default for DiffusionConditioning {
    fn default() -> Self {
        Self::new(Vec::new(), 1, 0, 0)
    }
}

impl DiffusionConditioning {
    pub fn new(context_f32: Vec<f32>, b_ctx: usize, s_txt: usize, txt_dim: usize) -> Self {
        Self {
            context_f32: ConditioningBuffer::shared(context_f32),
            b_ctx,
            s_txt,
            txt_dim,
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

    /// The copies of the conditioning that the host pool counts: its buffers, and the
    /// vectors of its extension once `count_owned_copies` has counted them.
    pub fn host_copies(&self) -> Vec<Arc<dyn HostCopy>> {
        let buffers = [
            Some(&self.context_f32),
            self.pooled_f32.as_ref(),
            self.clip_fea_f32.as_ref(),
            self.vace_context_f32.as_ref(),
        ];
        let owned = self.h3_ext.as_ref().and_then(|ext| ext.counted.clone());
        let derived = self.context_f32.derived.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        buffers
            .into_iter()
            .flatten()
            .map(|buffer| Arc::clone(buffer) as Arc<dyn HostCopy>)
            .chain(owned.map(|owned| owned as Arc<dyn HostCopy>))
            .chain(derived.iter().map(|kept| kept.bytes.clone() as Arc<dyn HostCopy>))
            .collect()
    }

    /// Has `listener` told of each copy a model makes of the conditioning from now on,
    /// for as long as the listener lives. The copies there are already are those of
    /// `host_copies`.
    pub fn report_host_copies_to(&self, listener: std::sync::Weak<dyn HostCopyListener>) {
        let listeners = &self.context_f32.listeners;
        let mut listeners = listeners.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // A prompt sampled many times is not left a listener for each sample.
        listeners.retain(|listener| listener.strong_count() > 0);
        listeners.push(listener);
    }

    /// Counts in the host pool the vectors the conditioning's extension owns, such as
    /// the tags, reference latents and frame guides an import copied. For an import to
    /// call once it has copied everything; the count is let go with the extension.
    pub fn count_owned_copies(&mut self) {
        let Some(ext) = self.h3_ext.as_mut().map(Arc::make_mut) else {
            return;
        };
        let bytes = ext.owned_host_bytes();
        ext.counted = (bytes != 0).then(|| OwnedHostCopies::counted(bytes));
    }

    pub fn with_pooled(mut self, pooled_f32: Vec<f32>) -> Self {
        self.pooled_f32 = Some(ConditioningBuffer::shared(pooled_f32));
        self
    }

    pub fn with_guidance(mut self, guidance: f32) -> Self {
        self.guidance = Some(guidance);
        self
    }

    pub fn with_clip_fea(mut self, clip_fea_f32: Vec<f32>, s_clip: usize) -> Self {
        self.clip_fea_f32 = Some(ConditioningBuffer::shared(clip_fea_f32));
        self.s_clip = s_clip;
        self
    }

    pub fn with_vace(mut self, vace_context_f32: Vec<f32>, vace_strength: f32) -> Self {
        self.vace_context_f32 = Some(ConditioningBuffer::shared(vace_context_f32));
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

/// Auto-detected control / conditioning checkpoint family for unified `control_slots`.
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
    Gligen,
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
            Self::Gligen => "gligen",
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

    if has_any("position_net.null_positive_feature") {
        return Ok(ControlArchiveKind::Gligen);
    }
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
    pub hint_f32: Option<Arc<ConditioningBuffer>>,
    pub hint_shape: Vec<usize>,
    pub uncond_hint_f32: Option<Arc<ConditioningBuffer>>,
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
    pub gligen_boxes: Vec<GligenBoxPrompt>,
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
            gligen_boxes: Vec::new(),
        }
    }
}

/// Converts a 4D pixel hint `[N, H, W, C]` (ComfyUI NHWC) or `[N, C, H, W]` (PyTorch NCHW) into NCHW `[N, C, H, W]`.
fn image_4d_to_nchw(
    data: &[f32],
    shape: &[usize],
) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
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
fn image_4d_to_nhwc(
    data: &[f32],
    shape: &[usize],
) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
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
pub fn family_sigma_to_percent(
    family: DiffusionFamilyKind,
    curr_sigma: f32,
    max_sigma: f32,
) -> f32 {
    match family {
        DiffusionFamilyKind::MiniMaxH3 => {
            use crate::minimax_h3::{time_shift_sigma, SHIFT_VIDEO};
            1.0 - time_shift_sigma(curr_sigma.clamp(0.0, 1.0), SHIFT_VIDEO, 1.0)
        }
        DiffusionFamilyKind::ConvUNet | DiffusionFamilyKind::CogVideoX => {
            (1.0 - discrete_eps_sigma_to_timestep(curr_sigma) / 999.0).clamp(0.0, 1.0)
        }
        DiffusionFamilyKind::Wan | DiffusionFamilyKind::HunyuanVideo => {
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
                DiffusionFamilyKind::MiniMaxH3 => family_sigma_to_percent(family, t0, self.max_sigma),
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
        let any_nz = uc_slice.iter().any(|&v| v.abs() > 1e-8) && bw.iter().any(|&v| v.abs() > 1e-8);
        (uc_slice, bw, any_nz)
    } else {
        envelope.evaluate_step_grid(
            percent,
            b_lanes.max(1),
            tot_f,
            t_slice,
            num_blocks,
            split_idx,
        )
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
        other => bail!(
            "download_device_tensor_to_f32: unsupported dtype {:?}",
            other
        ),
    }
}

struct CondDeviceCache {
    ctx_fp: u64,
    ctx_len: usize,
    ctx_vmm: Option<ManagedWorkspace>,
    pooled_fp: u64,
    pooled_len: usize,
    pooled_vmm: Option<ManagedWorkspace>,
    clip_fp: u64,
    clip_len: usize,
    clip_vmm: Option<ManagedWorkspace>,
    vace_fp: u64,
    vace_len: usize,
    vace_vmm: Option<ManagedWorkspace>,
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

    /// Lets the pool take the cached inputs back between passes. A slot that gave way is
    /// uploaded again at its next use.
    fn leave_idle(&mut self) {
        for slot in [
            &mut self.ctx_vmm,
            &mut self.pooled_vmm,
            &mut self.clip_vmm,
            &mut self.vace_vmm,
        ] {
            if let Some(ws) = slot {
                ws.leave_idle();
            }
        }
    }

    fn ensure_bf16_slot(
        backend: &Arc<CudaBackend>,
        slot_fp: &mut u64,
        slot_len: &mut usize,
        slot_vmm: &mut Option<ManagedWorkspace>,
        vals: &ConditioningBuffer,
    ) -> Result<(*const c_void, u64)> {
        let fp = vals.fingerprint();
        Self::ensure_bf16_values(backend, slot_fp, slot_len, slot_vmm, vals, fp)
    }

    /// `vals` on the device as BF16, uploaded when the slot does not hold the values
    /// `fp` names.
    fn ensure_bf16_values(
        backend: &Arc<CudaBackend>,
        slot_fp: &mut u64,
        slot_len: &mut usize,
        slot_vmm: &mut Option<ManagedWorkspace>,
        vals: &[f32],
        fp: u64,
    ) -> Result<(*const c_void, u64)> {
        let ws = slot_vmm.get_or_insert_with(|| ManagedWorkspace::new(backend));
        // A new address means the slot gave way or was replaced, and its contents are gone.
        let moved = ws.fit((vals.len() * 2).max(256))?;
        if moved || *slot_fp != fp || *slot_len != vals.len() {
            let bf: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
            if !bf.is_empty() {
                ws.copy_from_host_async(0, bytemuck::cast_slice(&bf), backend.compute_stream())?;
            }
            *slot_fp = fp;
            *slot_len = vals.len();
        }
        Ok((ws.as_ptr(), fp))
    }

    /// Tokens `tokens` of the text of `cond` on the device, and its pooled vector: what
    /// one rank of a sequence split holds of a prompt. The slice is read from the
    /// prompt's own buffer, so the host keeps no second copy of it.
    fn ensure_text_tokens(
        &mut self,
        backend: &Arc<CudaBackend>,
        cond: &DiffusionConditioning,
        tokens: std::ops::Range<usize>,
    ) -> Result<(*const c_void, *const c_void)> {
        let width = cond.context_f32.len() / (cond.b_ctx.max(1) * cond.s_txt.max(1));
        let slice = &cond.context_f32[tokens.start * width..tokens.end * width];
        let whole = cond.context_f32.fingerprint();
        let fp = crate::conditioning_key(&[whole, tokens.start as u64, tokens.end as u64]);
        let (text, _) = Self::ensure_bf16_values(
            backend,
            &mut self.ctx_fp,
            &mut self.ctx_len,
            &mut self.ctx_vmm,
            slice,
            fp,
        )?;
        let pooled = match &cond.pooled_f32 {
            Some(pooled) => {
                Self::ensure_bf16_slot(
                    backend,
                    &mut self.pooled_fp,
                    &mut self.pooled_len,
                    &mut self.pooled_vmm,
                    pooled,
                )?
                .0
            }
            None => std::ptr::null(),
        };
        Ok((text, pooled))
    }

    fn ensure_cond(
        &mut self,
        backend: &Arc<CudaBackend>,
        cond: &DiffusionConditioning,
    ) -> Result<(
        *const c_void,
        u64,
        *const c_void,
        *const c_void,
        *const c_void,
    )> {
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
        // Wan caches the projections of both text and image under one key.
        let (clip_ptr, ctx_fp) = if let Some(ref c) = cond.clip_fea_f32 {
            let (ptr, clip_fp) = Self::ensure_bf16_slot(
                backend,
                &mut self.clip_fp,
                &mut self.clip_len,
                &mut self.clip_vmm,
                c,
            )?;
            (ptr, crate::conditioning_key(&[ctx_fp, clip_fp]))
        } else {
            (std::ptr::null(), ctx_fp)
        };
        let vace_ptr = if let Some(ref vc) = cond.vace_context_f32 {
            let fp = vc.fingerprint();
            let ws = self
                .vace_vmm
                .get_or_insert_with(|| ManagedWorkspace::new(backend));
            let moved = ws.fit((vc.len() * 4).max(256))?;
            if moved || self.vace_fp != fp || self.vace_len != vc.len() {
                if !vc.is_empty() {
                    ws.copy_from_host_async(0, bytemuck::cast_slice(vc), backend.compute_stream())?;
                }
                self.vace_fp = fp;
                self.vace_len = vc.len();
            }
            ws.as_ptr()
        } else {
            std::ptr::null()
        };
        Ok((ctx_ptr, ctx_fp, pooled_ptr, clip_ptr, vace_ptr))
    }
}

#[test]
fn conditioning_is_charged_once_and_edits_refresh_device_inputs() -> Result<()> {
    let _guard = dinkster_hal::device_test_guard();
    let backend = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, 0)?;
    let pool = dinkster_hal::HostRamPool::global();
    let before = pool.stats().held_host_bytes;
    let mut text = Vec::with_capacity(64);
    text.extend([1.0, 2.0]);
    let bytes = (text.capacity() + 3) * size_of::<f32>();
    let cond = DiffusionConditioning::new(text, 1, 1, 2)
        .with_clip_fea(vec![3.0], 1)
        .with_vace(vec![4.0, 5.0], 1.0);
    let mut worker = cond.clone();
    assert_eq!(pool.stats().held_host_bytes, before + bytes);
    drop(cond);
    assert_eq!(pool.stats().held_host_bytes, before + bytes);
    let mut cache = CondDeviceCache::default();
    let first = cache.ensure_cond(&backend, &worker)?;
    assert_eq!(first, cache.ensure_cond(&backend, &worker)?);
    worker.context_f32 = ConditioningBuffer::shared(vec![1.0, 2.0]);
    assert_eq!(first, cache.ensure_cond(&backend, &worker)?);
    worker.context_f32 = ConditioningBuffer::shared(vec![1.0, 7.0]);
    let edited = cache.ensure_cond(&backend, &worker)?;
    assert_ne!(first.1, edited.1);
    assert_eq!(
        cache.ctx_vmm.as_ref().unwrap().download_vec::<bf16>(0, 2)?[1].to_f32(),
        7.0
    );
    worker = worker
        .with_clip_fea(vec![8.0], 1)
        .with_vace(vec![9.0, 5.0], 1.0);
    assert_ne!(edited.1, cache.ensure_cond(&backend, &worker)?.1);
    assert_eq!(
        cache
            .clip_vmm
            .as_ref()
            .unwrap()
            .download_vec::<bf16>(0, 1)?[0]
            .to_f32(),
        8.0
    );
    assert_eq!(
        cache.vace_vmm.as_ref().unwrap().download_vec::<f32>(0, 2)?,
        [9.0, 5.0]
    );
    drop(worker);
    drop(cache);
    assert_eq!(pool.stats().held_host_bytes, before);
    Ok(())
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
pub trait DiffusionModel: ParkableStage + Send + std::any::Any {
    /// Return the checkpoint only if a fresh replica would match this rank's state.
    fn replica_source(&self) -> Option<&crate::DiskSourceStamp> {
        None
    }

    fn load_static_loras(&mut self, _hooks: Vec<AdapterHookSpec>) -> Result<()> {
        bail!("This model does not support static LoRAs")
    }

    /// The resources this family declares for managed execution. A family that has not
    /// been ported returns `None`: it runs through the ungranted API and is refused under
    /// a grant.
    fn managed(&self) -> Option<&dyn ManagedResources> {
        None
    }

    /// `managed` for the calls that change the model. A port returns itself from both.
    fn managed_mut(&mut self) -> Option<&mut dyn ManagedResources> {
        None
    }

    /// The adapter factors this rank declares. A port states them in `ManagedResources`.
    fn factor_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        match self.managed().map(ManagedResources::adapter_factors) {
            Some(Declared::Present(owners)) => owners,
            _ => Vec::new(),
        }
    }

    /// The host weight owners this model declares. A port states them in
    /// `ManagedResources`.
    fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        match self.managed().map(ManagedResources::host_weights) {
            Some(Declared::Present(owners)) => owners,
            Some(Declared::Absent(_)) | None => Vec::new(),
        }
    }

    /// Attention heads `sequence_velocity` divides among ranks, or `None` for a model
    /// that has no sequence split to select.
    fn sequence_heads(&self) -> Option<usize> {
        None
    }

    /// Whether the model's sequence split runs with `control` attached. A split divides
    /// the tokens among ranks, so it takes a control that changes nothing they divide,
    /// and by default none.
    fn sequence_split_takes(&self, _control: &ControlSlotSpec) -> bool {
        false
    }

    fn sequence_velocity<'a>(
        &'a mut self,
        _peers: &'a mut [&mut dyn DiffusionModel],
        _config: dinkster_nn::Usp2dConfig,
        _shape: DiffusionTensorShape,
        _aud_t: usize,
        _conditions: &[&DiffusionConditioning],
    ) -> Result<Box<SequenceVelocity<'a>>> {
        bail!("{} does not support sequence splitting", self.family_name())
    }

    /// This model as one stage of a weights split, when its family has a forward over
    /// a span of blocks.
    fn block_stage(&mut self) -> Option<&mut dyn BlockStage> {
        None
    }

    /// This model and `peers` as the stages of a weights split, in that order.
    fn block_ranks<'a>(
        &'a mut self,
        _peers: &'a mut [&mut dyn DiffusionModel],
        _shape: DiffusionTensorShape,
        _aud_t: usize,
    ) -> Result<Box<dyn BlockRanks + 'a>> {
        bail!("{} does not split its weights over GPUs", self.family_name())
    }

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
    fn set_active_sample_sigmas(&mut self, _sigmas: &[f32], _substeps: &[f32]) {}
    /// Scratch can give way to other nodes once all sampling ranks have joined. A port
    /// states how in `ManagedResources`.
    fn leave_workspace_idle(&mut self) {
        if let Some(resources) = self.managed_mut() {
            resources.leave_workspace_idle();
        }
    }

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
    fn set_active_window_temporal_offset(&mut self, _t_off: usize, _aud_off: usize) {}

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
    /// AND `CudaIpcOpenedMemory` pointers from `CUDA IPC`).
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
            DiffusionFamilyKind::StableCascade => {
                let c_in = 1.0f32 / (sigma * sigma + 1.0).sqrt();
                let x_scaled: Vec<f32> = x_f32.iter().map(|&v| v * c_in).collect();
                let r = sigma.atan() * std::f32::consts::FRAC_2_PI;
                let ts = vec![r; shape.b.max(1)];
                self.forward_raw_host_f32(
                    &x_scaled,
                    shape,
                    &ts,
                    cond,
                    tile_yx_patch_offset,
                    full_spatial_hw,
                )
            }
            DiffusionFamilyKind::Wan | DiffusionFamilyKind::HunyuanVideo => {
                let ts = vec![thousandfold_timestep(sigma); shape.b.max(1)];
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

    #[allow(clippy::too_many_arguments)]
    fn eval_joint_windows_host_f32(
        &mut self,
        _x_primary_f32: &[f32],
        _x_secondary_f32: &[f32],
        _full_shape: DiffusionTensorShape,
        _aud_t: usize,
        _sigma: f32,
        _step_idx: usize,
        _cond: &DiffusionConditioning,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        Ok(None)
    }
}

/// The timestep Wan and HunyuanVideo read for `sigma`: a thousandfold, unless the caller
/// has scaled it already.
fn thousandfold_timestep(sigma: f32) -> f32 {
    if sigma <= 1.0001 {
        sigma * 1000.0
    } else {
        sigma
    }
}

struct ReusableHostIo {
    in_vmm: Option<ManagedWorkspace>,
    out_vmm: Option<ManagedWorkspace>,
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

    /// Lets the pool take both buffers back between passes.
    fn leave_idle(&mut self) {
        for ws in [&mut self.in_vmm, &mut self.out_vmm].into_iter().flatten() {
            ws.leave_idle();
        }
    }

    fn prepare(
        &mut self,
        backend: &Arc<CudaBackend>,
        x_f32: &[f32],
        out_elems: usize,
    ) -> Result<(*const c_void, *mut c_void)> {
        Ok((self.input(backend, x_f32)?, self.output(backend, out_elems)?))
    }

    /// Room on the device for `out_elems` values that `finish` reads back.
    fn output(&mut self, backend: &Arc<CudaBackend>, out_elems: usize) -> Result<*mut c_void> {
        let ov = self
            .out_vmm
            .get_or_insert_with(|| ManagedWorkspace::new(backend));
        ov.fit((out_elems * 4).max(256))?;
        Ok(ov.ptr_offset(0))
    }

    /// Uploads `x_f32` for a pass that writes its output elsewhere.
    fn input(&mut self, backend: &Arc<CudaBackend>, x_f32: &[f32]) -> Result<*const c_void> {
        let iv = self
            .in_vmm
            .get_or_insert_with(|| ManagedWorkspace::new(backend));
        iv.fit((x_f32.len() * 4).max(256))?;
        iv.copy_from_host_async(0, bytemuck::cast_slice(x_f32), backend.compute_stream())?;
        Ok(iv.as_ptr())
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

/// Inspects a `SafetensorsFile` (`.safetensors`, `.ckpt`, `.pt`, `.pth`, or `.gguf`) and returns
/// its `DiffusionFamilyKind`.
pub fn detect_diffusion_family(st: &SafetensorsFile) -> Result<DiffusionFamilyKind> {
    let has_any = |bare: &str| -> bool {
        st.contains(bare)
            || st.contains(&format!("model.diffusion_model.{bare}"))
            || st.contains(&format!("diffusion_model.{bare}"))
            || st.contains(&format!("transformer.{bare}"))
            || st.contains(&format!("model.model.{bare}"))
            || st.contains(&format!("model.{bare}"))
            || st.contains(&format!("net.{bare}"))
            || st.contains(&format!("model.diffusion_model.net.{bare}"))
    };

    if Trellis2Engine::is_trellis2_archive(st) {
        return Ok(DiffusionFamilyKind::Trellis2);
    }

    if TripoSplatEngine::is_triposplat_archive(st) {
        return Ok(DiffusionFamilyKind::TripoSplat);
    }

    if Hunyuan3DEngine::is_hunyuan3d_archive(st) {
        return Ok(DiffusionFamilyKind::Hunyuan3D);
    }

    if StableAudioOpenEngine::is_stable_audio_archive(st) {
        return Ok(DiffusionFamilyKind::StableAudio);
    }

    if AceStepV1Engine::is_ace_v1_archive(st) {
        return Ok(DiffusionFamilyKind::AceStepV1);
    }

    if AceStepV15Engine::is_ace_v15_archive(st) {
        return Ok(DiffusionFamilyKind::AceStepV15);
    }

    if has_any("img_in.proj.weight")
        && has_any("txt_in.input_embedder.weight")
        && (has_any("double_blocks.0.img_attn.qkv.weight")
            || has_any("double_blocks.0.img_attn_qkv.weight")
            || has_any("double_blocks.0.img_attn.qkv.qweight")
            || has_any("double_blocks.0.img_attn_qkv.qweight"))
    {
        return Ok(DiffusionFamilyKind::HunyuanVideo);
    }

    if has_any("x_embedder.proj.1.weight")
        && (has_any("affline_norm.weight")
            || has_any("affline_norm.scale")
            || has_any("t_embedding_norm.weight"))
    {
        return Ok(DiffusionFamilyKind::Cosmos);
    }

    if has_any("t5_yproj.weight") && has_any("pos_frequencies") {
        return Ok(DiffusionFamilyKind::Mochi);
    }

    if has_any("patch_embed.text_proj.weight")
        && has_any("transformer_blocks.0.norm1.linear.weight")
    {
        return Ok(DiffusionFamilyKind::CogVideoX);
    }

    if has_any("joint_blocks.0.x_block.attn.qkv.weight")
        && has_any("joint_blocks.0.context_block.attn.qkv.weight")
    {
        return Ok(DiffusionFamilyKind::Sd3);
    }

    if has_any("double_stream_blocks.0.block.attn1.to_q.weight")
        && has_any("caption_projection.0.linear.weight")
    {
        return Ok(DiffusionFamilyKind::HiDream);
    }

    if has_any("init_x_linear.weight") && has_any("double_layers.0.attn.w2q.weight") {
        return Ok(DiffusionFamilyKind::AuraFlow);
    }

    if (has_any("transformer_blocks.0.ff.inverted_conv.conv.weight")
        || has_any("transformer_blocks.0.ff.inverted_conv.weight"))
        && has_any("transformer_blocks.0.scale_shift_table")
        && !has_any("lyric_embs.weight")
    {
        return Ok(DiffusionFamilyKind::Sana);
    }

    if has_any("embedding.1.weight")
        && has_any("clf.1.weight")
        && has_any("down_blocks.0.0.depthwise.weight")
    {
        return Ok(DiffusionFamilyKind::StableCascade);
    }

    if has_any("double_blocks.0.img_attn.qkv.weight")
        && !has_any("txt_in.individual_token_refiner.blocks.0.self_attn.qkv.weight")
    {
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

    if has_any("video_patch_proj.weight") && has_any("final_layer.video_out.weight") {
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
    let res: Result<Box<dyn DiffusionModel>> = match detect_diffusion_family(st)? {
        DiffusionFamilyKind::Flux1 | DiffusionFamilyKind::Flux2 | DiffusionFamilyKind::Chroma => {
            let eng = FluxEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedFluxModel::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::Sd3 => {
            let eng = Sd3MmditEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedSd3Model::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::HiDream => {
            let eng = HiDreamEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedHiDreamModel::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::AuraFlow => {
            let eng = AuraFlowEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedAuraFlowModel::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::Sana => {
            let eng = SanaImageEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedSanaModel::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::StableCascade => {
            let eng = StableCascadeEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedStableCascadeModel::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::NextDiT => {
            let eng = NextDiTEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedNextDiTModel::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::QwenImage => {
            let eng = QwenImageEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedQwenImageModel::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::Wan => {
            let eng = WanEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedWanModel::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::HunyuanVideo => {
            let eng = HunyuanVideoEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedHunyuanVideoModel::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::Cosmos => {
            let eng = CosmosEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedCosmosModel::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::Mochi => {
            let eng = Mochi1Engine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedMochi1Model::new(Arc::clone(backend), eng)))
        }
        DiffusionFamilyKind::CogVideoX => {
            let eng = CogVideoX15Engine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedCogVideoXModel::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::ConvUNet => {
            let eng = ConvUNetEngine::from_archive(backend, st)?;
            Ok(Box::new(UnifiedConvUNetModel::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::MiniMaxH3 => {
            let eng = MiniMaxH3Model::load_from_st(
                backend,
                st,
                st.path().to_path_buf(),
                None,
                1.0,
                4096,
                4096,
                4,
                &AttentionConfig::default(),
                None,
                0,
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
        DiffusionFamilyKind::StableAudio => {
            let eng = StableAudioOpenEngine::load_from_archive(Arc::clone(backend), st)?;
            Ok(Box::new(UnifiedStableAudioModel::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::AceStepV1 => {
            let eng = AceStepV1Engine::load_from_archive(Arc::clone(backend), st)?;
            Ok(Box::new(UnifiedAceStepV1Model::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::AceStepV15 => {
            let eng = AceStepV15Engine::load_from_archive(Arc::clone(backend), st)?;
            Ok(Box::new(UnifiedAceStepV15Model::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::Trellis2 => {
            let eng = Trellis2Engine::load_from_archive(Arc::clone(backend), st)?;
            Ok(Box::new(UnifiedTrellis2Model::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::Hunyuan3D => {
            let eng = Hunyuan3DEngine::load_from_archive(Arc::clone(backend), st)?;
            Ok(Box::new(UnifiedHunyuan3DModel::new(
                Arc::clone(backend),
                eng,
            )))
        }
        DiffusionFamilyKind::TripoSplat => {
            let eng = TripoSplatEngine::load_from_archive(Arc::clone(backend), st)?;
            Ok(Box::new(UnifiedTripoSplatModel::new(
                Arc::clone(backend),
                eng,
            )))
        }
    };
    let model = res?;
    if backend.memory_telemetry().is_integrated {
        st.evict_os_page_cache();
    }
    Ok(model)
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

pub type SequenceVelocity<'a> =
    dyn FnMut(&[f32], &[f32], f32, &DiffusionConditioning) -> Result<(Vec<f32>, Vec<f32>)> + 'a;

struct VelocityAdapter<'m> {
    forward: Box<SequenceVelocity<'m>>,
    resident: usize,
}

impl DiffusionVelocityModel for VelocityAdapter<'_> {
    type Cond<'a> = DiffusionConditioning;

    fn num_resident_blocks(&self) -> usize {
        self.resident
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
        (self.forward)(x_primary, x_secondary, sigma, cond)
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
    sample_diffusion_gang_borrowed_f32(
        &mut [model],
        MultiGpuDiffusionMode::Auto,
        guider_template,
        init_latent_f32,
        init_secondary_f32,
        shape,
        aud_t,
        sigmas,
        pos_cond,
        neg_cond,
        window_layers,
    )
}

#[allow(clippy::too_many_arguments)]
/// How `ranks` ranks divide a sequence for the split `mode` names: Ring divides the
/// tokens, and the other sequence split divides the heads.
pub fn sequence_config(mode: MultiGpuDiffusionMode, ranks: usize) -> Result<dinkster_nn::Usp2dConfig> {
    match mode {
        MultiGpuDiffusionMode::Ring { fp8, through_host } => {
            let config = dinkster_nn::Usp2dConfig::new(1, ranks, fp8)?;
            if through_host { config.through_host_memory() } else { Ok(config) }
        }
        _ => dinkster_nn::Usp2dConfig::new(ranks, 1, false),
    }
}

fn sample_with_ranks(
    model: &mut dyn DiffusionModel,
    peers: &mut [&mut dyn DiffusionModel],
    mode: MultiGpuDiffusionMode,
    blocks: Option<BlockRun<'_>>,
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
    model.backend().bind_thread();
    let substeps = guider_template.substep_sigmas(sigmas);
    model.set_active_sample_sigmas(sigmas, &substeps);
    let max_sigma = sigmas[0];
    let eff_aud_t = if init_secondary_f32.is_empty() {
        0
    } else {
        aud_t
    };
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

    // When `window_layers` specifies spatial/temporal windows or sequential warmup,
    // drive via `CFGGuider::sample_windowed` across `CompositeWindowPlan`.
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
            && (!peers.is_empty()
                || plan.warmup_config().sequential_steps > 0
                || matches!(
                    model.family_kind(),
                    DiffusionFamilyKind::MiniMaxH3 | DiffusionFamilyKind::Ltx2
                ));
        if use_outer_windowed {
            struct OuterWindowAdapter<'m, 'c> {
                model: &'m mut dyn DiffusionModel,
                batch_size: usize,
                full_frames: usize,
                full_aud_t: usize,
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
                fn forward_joint_windows_override(
                    &mut self,
                    x_primary: &[f32],
                    x_secondary: &[f32],
                    sigma: f32,
                    step_idx: usize,
                    is_negative: bool,
                ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
                    let cond = if is_negative {
                        self.neg_cond.unwrap_or(self.pos_cond)
                    } else {
                        self.pos_cond
                    };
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
                    let full_shape = DiffusionTensorShape {
                        b: self.batch_size,
                        c: self.model.out_channels(),
                        f: self.full_frames,
                        h: self.full_hw.0,
                        w: self.full_hw.1,
                    };
                    self.model.eval_joint_windows_host_f32(
                        x_primary,
                        x_secondary,
                        full_shape,
                        self.full_aud_t,
                        sigma,
                        step_idx,
                        cond,
                    )
                }
                fn forward_window_velocity(
                    &mut self,
                    x_win_primary: &[f32],
                    x_win_secondary: &[f32],
                    sigma: f32,
                    _step_idx: usize,
                    is_negative: bool,
                    window: &JointWindow,
                    warmup_carry: Option<&dinkster_samplers::SequentialWindowCarry<'_>>,
                ) -> Result<(Vec<f32>, Vec<f32>)> {
                    self.model.backend().bind_thread();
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
                    let t0 = window.eval_t_indices.first().copied().unwrap_or(0);
                    let a0 = window.secondary_t_indices.first().copied().unwrap_or(0);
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
                    let mut eff_v_holder: Option<Vec<f32>> = None;
                    let mut eff_a_holder: Option<Vec<f32>> = None;
                    // Plain text has no H3 extension until a window carries earlier frames.
                    let carry_ext = (cond.h3_ext.is_none()
                        && warmup_carry.is_some_and(|c| {
                            c.primary_mask_1d.is_some() || c.secondary_mask_1d.is_some()
                        })
                        && self.model.family_kind() == DiffusionFamilyKind::MiniMaxH3)
                        .then(H3UnifiedCondExt::default);
                    let cropped_cond_holder = if let Some(ext) = cond.h3_ext.as_deref().or(carry_ext.as_ref()) {
                        if sub_f < self.full_frames || warmup_carry.is_some() {
                            // A model is handed a conditioning that owns its vectors, so
                            // a window's is a copy: the slices the window cuts out and
                            // every reference it leaves whole, or all of the prompt's when
                            // a window of the whole clip changes only the masks.
                            let h3_cond = if sub_f < self.full_frames {
                                let pw = dinkster_nn::runtime_ext::PreparedMultimodalWindow {
                                    video_indices: window.t_indices.clone(),
                                    causal_anchor: if window.t_skip_front > 0 {
                                        Some(window.eval_t_indices[0])
                                    } else {
                                        None
                                    },
                                    eval_video_indices: window.eval_t_indices.clone(),
                                    audio_indices: window.secondary_t_indices.clone(),
                                    audio_overlap: 0,
                                };
                                crate::minimax_h3::crop_conditioning_for_window(
                                    &ext.h3_cond,
                                    &pw,
                                    self.full_frames,
                                    self.full_aud_t,
                                )
                            } else {
                                ext.h3_cond.clone()
                            };
                            let mut c_ext = H3UnifiedCondExt {
                                refined_text_bf16: ext.refined_text_bf16.clone(),
                                token_tags: ext.token_tags.clone(),
                                h3_cond,
                                attn: ext.attn.clone(),
                                counted: None,
                            };
                            if let Some(carry) = warmup_carry {
                                let mut ev = x_win_primary.to_vec();
                                let mut ea = x_win_secondary.to_vec();
                                let hw = sub_h * sub_w;
                                if let Some(pm) = carry.primary_mask_1d {
                                    for (ti, &m) in pm.iter().enumerate() {
                                        if m < 0.5 && ti < sub_f {
                                            for c in 0..self.model.out_channels() {
                                                let base = (c * sub_f + ti) * hw;
                                                for px in 0..hw {
                                                    ev[base + px] = crate::minimax_h3::VISUAL_COND_TIMESTEP
                                                            * carry.clean_primary[base + px]
                                                            + (1.0 - crate::minimax_h3::VISUAL_COND_TIMESTEP)
                                                                * carry.noise_primary[base + px];
                                                }
                                            }
                                        }
                                    }
                                    if let Some(ref mut dm) = c_ext.h3_cond.denoise_mask {
                                        let mhw = c_ext.h3_cond.denoise_mask_h
                                            * c_ext.h3_cond.denoise_mask_w;
                                        for (ti, &m) in pm.iter().enumerate() {
                                            if ti < sub_f {
                                                for px in 0..mhw {
                                                    dm[ti * mhw + px] *= m;
                                                }
                                            }
                                        }
                                    } else {
                                        c_ext.h3_cond.denoise_mask = Some(pm.to_vec());
                                        c_ext.h3_cond.denoise_mask_h = 1;
                                        c_ext.h3_cond.denoise_mask_w = 1;
                                    }
                                }
                                if let Some(sm) = carry.secondary_mask_1d {
                                    for (ti, &m) in sm.iter().enumerate() {
                                        if m < 0.5 && ti < sub_aud_t {
                                            for ch in 0..self.model.secondary_channels() * self.model.secondary_spatial_per_t() {
                                                let idx = ch * sub_aud_t + ti;
                                                if idx < ea.len()
                                                    && idx < carry.clean_secondary.len()
                                                {
                                                    ea[idx] = carry.clean_secondary[idx]
                                                        / crate::minimax_h3::AUDIO_SCALE;
                                                }
                                            }
                                        }
                                    }
                                    if let Some(ref mut adm) = c_ext.h3_cond.audio_denoise_mask {
                                        if adm.len() == 2 * sub_aud_t {
                                            for (ti, &m) in sm.iter().enumerate() {
                                                adm[ti] *= m;
                                                adm[sub_aud_t + ti] *= m;
                                            }
                                        } else if adm.len() == sub_aud_t {
                                            for (ti, &m) in sm.iter().enumerate() {
                                                adm[ti] *= m;
                                            }
                                        }
                                    } else {
                                        c_ext.h3_cond.audio_denoise_mask = Some(sm.to_vec());
                                    }
                                }
                                eff_v_holder = Some(ev);
                                eff_a_holder = Some(ea);
                            }
                            // The copy is counted for as long as the window holds it. The
                            // text and tags are the prompt's own and are counted with it.
                            c_ext.counted =
                                Some(OwnedHostCopies::counted(c_ext.h3_cond.owned_host_bytes()));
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
                    let eff_vp = eff_v_holder.as_deref().unwrap_or(x_win_primary);
                    let eff_vs = eff_a_holder.as_deref().unwrap_or(x_win_secondary);
                    let sub_shape = DiffusionTensorShape {
                        b: self.batch_size,
                        c: self.model.out_channels(),
                        f: sub_f,
                        h: sub_h,
                        w: sub_w,
                    };
                    self.model.set_active_window_temporal_offset(t0, a0);
                    let res = self.model.eval_dual_velocity_host_f32(
                        eff_vp,
                        eff_vs,
                        sub_shape,
                        sub_aud_t,
                        sigma,
                        eff_cond,
                        ((y0 / p) as f32, (x0 / p) as f32),
                        Some(self.full_hw),
                    );
                    self.model.set_active_window_temporal_offset(0, 0);
                    res
                }
            }

            let inv_s0 = 1.0 / sigmas[0].max(1e-6);
            let noise_p: Vec<f32> = init_latent_f32.iter().map(|&v| v * inv_s0).collect();
            let noise_s: Vec<f32> = init_secondary_f32.iter().map(|&v| v * inv_s0).collect();
            let make_eval = |model| OuterWindowAdapter {
                model,
                batch_size: shape.b,
                full_frames: shape.f.max(1),
                full_aud_t: eff_aud_t,
                full_hw: (shape.h, shape.w),
                max_sigma,
                pos_cond,
                neg_cond: tagged_neg.as_ref(),
            };
            if !peers.is_empty() {
                // H3 also reads the temporal noise schedule during individual window calls.
                let needs_schedule = model.family_kind() == DiffusionFamilyKind::MiniMaxH3;
                if needs_schedule {
                    model.set_window_plan_layers(window_layers.to_vec());
                }
                let mut workers = vec![make_eval(model)];
                for peer in peers {
                    peer.set_active_sample_sigmas(sigmas, &substeps);
                    if needs_schedule {
                        peer.set_window_plan_layers(window_layers.to_vec());
                    }
                    workers.push(make_eval(&mut **peer));
                }
                let mut parallel = multigpu::WindowRanks {
                    workers,
                    plan: &plan,
                    sec_outer: geo.secondary_channels * geo.secondary_spatial_per_t,
                    cancel: guider.cancel_flag,
                };
                let result =
                    guider.sample_windowed(&mut parallel, &plan, &noise_p, &noise_s, sigmas, &geo);
                if needs_schedule {
                    for worker in parallel.workers {
                        worker.model.clear_window_plan();
                    }
                }
                return result;
            }
            model.set_window_plan_layers(window_layers.to_vec());
            let mut win_eval = make_eval(model);
            let res =
                guider.sample_windowed(&mut win_eval, &plan, &noise_p, &noise_s, sigmas, &geo);
            model.clear_window_plan();
            return res;
        }
        model.set_window_plan_layers(window_layers.to_vec());
    }

    let mut resident = model.num_resident_blocks();
    let forward: Box<SequenceVelocity<'_>> = if mode.is_sequence() {
        if peers.is_empty() {
            bail!("Sequence splitting requires at least two ranks");
        }
        if guider.slg.is_some() || guider.pag_or_stg.is_some() || guider.modality_guidance.is_some()
        {
            bail!("Sequence splitting does not support guidance perturbations");
        }
        for peer in peers.iter_mut() {
            peer.backend().bind_thread();
            peer.set_active_sample_sigmas(sigmas, &substeps);
            resident = resident.min(peer.num_resident_blocks());
        }
        model.backend().bind_thread();
        let conditions: Vec<_> = std::iter::once(pos_cond)
            .chain(tagged_neg.as_ref())
            .collect();
        let config = sequence_config(mode, peers.len() + 1)?;
        model.sequence_velocity(peers, config, shape, eff_aud_t, &conditions)?
    } else if mode == MultiGpuDiffusionMode::Blocks {
        let run = blocks.context("A weights split samples through UniversalMultiGpuEngine::sample_f32")?;
        block_velocity(model, peers, run, &guider, shape, eff_aud_t, sigmas, &substeps)?
    } else {
        Box::new(|primary, secondary, sigma, cond| {
            predict_on_one_rank(model, primary, secondary, sigma, max_sigma, shape, eff_aud_t, cond)
        })
    };
    let mut adapter = VelocityAdapter { forward, resident };
    let res = guider.sample_from_state(
        &mut adapter,
        pos_cond,
        tagged_neg.as_ref(),
        init_latent_f32,
        init_secondary_f32,
        sigmas,
        &geo,
        0,
        None,
    );
    drop(adapter);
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

mod audio_3d;
mod block_split;
mod image_dit;
mod multigpu;
mod video_unet_av;

pub use audio_3d::*;
pub use block_split::{BlockRanks, BlockSplitRefused, BlockStage};
use block_split::{block_velocity, predict_on_one_rank, BlockCut, BlockRun};
pub use image_dit::*;
pub use multigpu::*;
pub use video_unet_av::*;

#[cfg(test)]
mod tests {
    use super::*;

    fn unasked() -> Result<Vec<u8>> {
        panic!("bytes a prompt keeps were computed again")
    }

    /// The pool's counts of what `prompt` keeps.
    fn counted(prompt: &ConditioningBuffer) -> Vec<usize> {
        let derived = prompt.derived.lock().unwrap();
        derived.iter().map(|kept| kept.bytes.counted_bytes()).collect()
    }

    /// What a model computes from a prompt is computed once for that prompt and that
    /// state of the model, and counted. Another prompt and another model each have their
    /// own beside it, and the model's next state replaces its last.
    #[test]
    fn a_prompt_keeps_what_each_model_computed_from_it_in_its_present_state() {
        // Counts in the process's host pool, which other tests measure.
        let _device = dinkster_hal::device_test_guard();
        let positive = ConditioningBuffer::shared(vec![1.0; 64]);
        let negative = ConditioningBuffer::shared(vec![2.0; 64]);
        let (model, other) = (next_derivation_id(), next_derivation_id());
        let state = [next_derivation_id(), 4, 16];
        let made = |fill: u8, len: usize| move || Ok(vec![fill; len]);

        let first = positive.derived(model, state, made(1, 100)).unwrap();
        assert!(Arc::ptr_eq(&first, &positive.derived(model, state, unasked).unwrap()));
        let below = negative.derived(model, state, made(2, 50)).unwrap();
        assert_eq!((first[0], below[0]), (1, 2));
        assert_eq!((counted(&positive), counted(&negative)), (vec![100], vec![50]));

        let beside = positive.derived(other, state, made(3, 30)).unwrap();
        assert_eq!(beside[0], 3);
        assert!(Arc::ptr_eq(&first, &positive.derived(model, state, unasked).unwrap()));
        assert_eq!(counted(&positive), [100, 30]);

        // The model's adapters changed, or it reads the prompt at another shape.
        for (fill, changed) in [(4, [next_derivation_id(), 4, 16]), (5, [state[0], 2, 32])] {
            let after = positive.derived(model, changed, made(fill, 70)).unwrap();
            assert_eq!(after[0], fill);
            assert!(Arc::ptr_eq(&after, &positive.derived(model, changed, unasked).unwrap()));
            assert_eq!(counted(&positive), [30, 70]);
        }
        assert!(Arc::ptr_eq(&beside, &positive.derived(other, state, unasked).unwrap()));
        assert_eq!(positive.derived(model, state, made(6, 100)).unwrap()[0], 6);
    }

    /// What was computed from a prompt is let go with the prompt, and a computation that
    /// fails leaves nothing behind.
    #[test]
    fn what_a_prompt_keeps_is_let_go_with_the_prompt() {
        // Counts in the process's host pool, which other tests measure.
        let _device = dinkster_hal::device_test_guard();
        let prompt = ConditioningBuffer::shared(vec![1.0; 64]);
        let (model, state) = (next_derivation_id(), [next_derivation_id(), 4, 16]);
        assert!(prompt.derived(model, state, || anyhow::bail!("no device")).is_err());
        assert!(counted(&prompt).is_empty());

        let (bytes, count) = {
            let kept = prompt.derived(model, state, || Ok(vec![7; 100])).unwrap();
            let count = Arc::downgrade(&kept.counted);
            (Arc::downgrade(&kept), count)
        };
        assert!(bytes.upgrade().is_some() && count.upgrade().is_some());
        drop(prompt);
        assert!(bytes.upgrade().is_none() && count.upgrade().is_none());
    }

    /// A pass that still reads bytes the prompt has let go, because the model's state
    /// changed under it, keeps them counted until it lets them go itself.
    #[test]
    fn bytes_a_pass_still_holds_stay_counted_after_the_prompt_let_them_go() {
        // Counts in the process's host pool, which other tests measure.
        let _device = dinkster_hal::device_test_guard();
        let prompt = ConditioningBuffer::shared(vec![1.0; 64]);
        let model = next_derivation_id();
        let read = prompt.derived(model, [next_derivation_id(), 4, 16], || Ok(vec![1; 100])).unwrap();
        let count = Arc::downgrade(&read.counted);

        prompt.derived(model, [next_derivation_id(), 4, 16], || Ok(vec![2; 70])).unwrap();
        assert_eq!(counted(&prompt), [70]);
        assert_eq!((read[0], read.counted_bytes()), (1, 100));
        assert!(count.upgrade().is_some());
        drop(prompt);
        assert!(count.upgrade().is_some());
        drop(read);
        assert!(count.upgrade().is_none());
    }

    /// Whoever asked is told of each copy a model makes of a conditioning from then on,
    /// while it listens; the copies made before are among the conditioning's own.
    #[test]
    fn a_listener_is_told_of_each_copy_made_of_a_conditioning_after_it_asked() {
        // Counts in the process's host pool, which other tests measure.
        let _device = dinkster_hal::device_test_guard();
        #[derive(Default)]
        struct Heard(std::sync::Mutex<Vec<usize>>);
        impl HostCopyListener for Heard {
            fn copied(&self, copy: &Arc<dyn HostCopy>) {
                self.0.lock().unwrap().push(copy.counted_bytes());
            }
        }
        let prompt = DiffusionConditioning::new(vec![1.0; 64], 1, 4, 16);
        let text = &prompt.context_f32;
        let (model, other) = (next_derivation_id(), next_derivation_id());
        let state = [next_derivation_id(), 4, 16];
        let sizes = |copies: Vec<Arc<dyn HostCopy>>| -> Vec<usize> {
            copies.iter().map(|copy| copy.counted_bytes()).collect()
        };
        assert_eq!(sizes(prompt.host_copies()), [256]);

        text.derived(model, state, || Ok(vec![1; 100])).unwrap();
        assert_eq!(sizes(prompt.host_copies()), [256, 100]);
        let heard = Arc::new(Heard::default());
        let listener: Arc<dyn HostCopyListener> = heard.clone();
        prompt.report_host_copies_to(Arc::downgrade(&listener));
        text.derived(model, state, unasked).unwrap();
        text.derived(other, state, || Ok(vec![2; 30])).unwrap();
        // A window's conditioning shares the prompt's text.
        prompt.clone().context_f32.derived(model, [state[0], 2, 32], || Ok(vec![3; 70])).unwrap();
        assert_eq!(*heard.0.lock().unwrap(), [30, 70]);

        drop(listener);
        drop(heard);
        text.derived(other, [state[0], 2, 32], || Ok(vec![4; 50])).unwrap();
        assert!(text.listeners().is_empty());
    }
}
