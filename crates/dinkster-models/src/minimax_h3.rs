//! MiniMax H3 Joint Audio-Video DiT (`MiniMaxH3Model` & `sample_minimax_h3_with_options`)
//! + Compiler Passes (`ScheduleHoister`, `SequenceTiler`, `WindowedBlockFusion`).
//.
//! Full MiniMax H3 Mode & Feature Coverage:
//! - Modes: `T2VA` (text-to-video+audio), `I2VA` / `FL2VA` (first frame, last frame, arbitrary `AddGuide`
//!   video/audio keyframes + `denoise_mask` / `audio_denoise_mask`), and `Ref2VA` (`<Picture i>`, `<Video k>`,
//!   `<Audio j>` reference blocks on `minimax_h3_ref2va_pruned_int8_convrot.safetensors` or `fl2va`).
//! - Checkpoints: Curve-pruned INT8 ConvRot (~20 GB), Unpruned INT8 ConvRot (~32 GB -> `18.6 GB` active after
//!   `ScheduleHoister`), Pure BF16 (~40 GB), and GPU LoRA fusion (`0` per-step overhead across all budgets).
//! - Multimodal Context Windows (`standard_static`, `standard_uniform`, `looped_uniform`, `batched` +
//!   `pyramid` / `overlap-linear` / `flat` fusion + `causal_window_fix`) with **Window-Fused `BlockStreamer`**
//!   (`run_windows`: streams each offloaded block over PCIe ONCE per step across all `K` windows instead of `K`x).

use crate::host_demand::{ComputedDemand, HostDemand, SampleSchedule};
use crate::host_layout::{CheckpointHost, HostLayout, HostSpec};
use anyhow::{bail, Context, Result};
use dinkster_hal::multigpu::MultiGpuCommClique;
use dinkster_hal::{ComputeBackend, CudaBackend, DType, GpuEvent, ManagedWorkspace};
use dinkster_kernels::{
    dk_cast_f32_to_bf16, dk_gated_residual_segmented_bf16, dk_h3_pack_audio_to_f32,
    dk_h3_patchify_video_to_f32, dk_h3_unpack_neg_audio_from_f32,
    dk_h3_unpatchify_neg_video_from_f32, dk_mgpu_system_barrier, dk_pdd_head_combine_f32,
    dk_qk_rms_rope_split_half_bf16, dk_rms_adaln_segmented_bf16, dk_rms_norm_bf16, dk_silu_f32,
    dk_swiglu_bf16, flash_attn_bf16_checked, has_cutlass_int8, EpilogueMode, InputAct,
};
use dinkster_nn::{
    adapter_hooks::{AdapterFactorLayout, AdapterHookRuntime, AdapterHookSpec, LayerTargetDesc},
    exec_linear, exec_linear_with_workspace, exec_usp2d_attention_bf16,
    orchestrator::{ExactFootprint, ParkableStage},
    p2p_copy_stream_to_peer, p2p_handoff_bf16_activation, pack_linear, prewarm_linear,
    prewarm_linear_exec,
    runtime_ext::{
        AttentionConfig, ContextWindowConfig, ContextWindowScheduler, PreparedMultimodalWindow,
        SegmentKind, SequenceLayout, SequenceSegment, StepCacheConfig, StepCacheStats,
    },
    shared_host::AccountedHostBuffer,
    static_lora::{StaticLoraLayerSite, StaticLoraStorageMode},
    window_plan::{
        Canonical5DShape, CompositeWindowPlan, FamilyMediaDescriptor, JointWindow,
        SequentialWarmupConfig, WindowPlanLayer,
    },
    computed_store::{ComputedPlan, ComputedRow, ComputedStore},
    BlobBuilder, BlobSink, BlockSpan, BlockStreamer, CarriedBuf, ExecutionContext, GpuLoraMerger,
    LinearScratch, LinearWorkspace,
    LinearSpec, ResidentPtrs, Usp2dAttentionContext, Usp2dConfig, Usp2dScratchLayout,
    WindowBlobSink,
};
use dinkster_safetensors::{LoraArchive, SafetensorsFile};
use dinkster_samplers::{
    CFGGuider, DiffusionVelocityModel, LatentGeometry, SamplerKind, SecondaryStreamMapping,
    SequentialWindowCarry, WindowedVelocityEvaluator,
};
use half::bf16;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

const HIDDEN_SIZE: usize = 5376;
const NUM_LAYERS: usize = 50;
const REFINER_LAYERS: usize = 2;
pub const NUM_HEADS: usize = 56;
const HEAD_DIM: usize = 128;
const ATTN_INNER: usize = NUM_HEADS * HEAD_DIM; // 7168
const QKV_DIM: usize = ATTN_INNER * 3; // 21504
const FFN_HIDDEN: usize = 14336;
const FFN_FC1_OUT: usize = FFN_HIDDEN * 2; // 28672
const VIDEO_CHANNELS: usize = 24;
const VIDEO_PATCH_DIM: usize = 96; // 24 * 1 * 2 * 2
const AUDIO_CHANNELS: usize = 32;
const TEXT_DIM: usize = 5120;
const NORM_EPS: f32 = 1e-5;
const ROT_DIM: usize = 96; // 3 axes * 16 * 2
const ROT_PAIRS: usize = 48;
const MLP_TILE_M: usize = 2048;

pub const SHIFT_VIDEO: f32 = 12.0;
pub const SHIFT_AUDIO: f32 = 3.0;
pub const AUDIO_SCALE: f32 = SHIFT_VIDEO / SHIFT_AUDIO; // 4.0
pub const VISUAL_COND_TIMESTEP: f32 = 0.999;
pub const AUDIO_COND_TIMESTEP: f32 = 1.0;

const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
const FRAME_RESCALE: f64 = 5.0 / 3.0;

#[inline]
pub fn time_shift_sigma(sigma: f32, from_shift: f32, to_shift: f32) -> f32 {
    let s = sigma as f64;
    let fs = from_shift as f64;
    let ts = to_shift as f64;
    let base = s / (fs + s * (1.0 - fs));
    ((ts * base) / (1.0 + (ts - 1.0) * base)) as f32
}

/// Exact `samplers.simple_scheduler(ModelSamplingAV(shift=12.0), steps)`.
pub fn simple_scheduler_sigmas(steps: usize) -> Vec<f32> {
    let timesteps = 1000usize;
    let mut table = Vec::with_capacity(timesteps);
    for i in 1..=timesteps {
        let t = i as f32 / timesteps as f32;
        let s = (SHIFT_VIDEO * t) / (1.0 + (SHIFT_VIDEO - 1.0) * t);
        table.push(s);
    }
    let ss = timesteps as f64 / steps as f64;
    let mut sigs = Vec::with_capacity(steps + 1);
    for x in 0..steps {
        let idx = timesteps - (1 + (x as f64 * ss) as usize);
        sigs.push(table[idx]);
    }
    sigs.push(0.0);
    sigs
}

pub fn simple_sample_schedule(steps: usize, sampler: SamplerKind) -> Result<Vec<f32>> {
    if !(1..=1000).contains(&steps) {
        bail!("Invalid MiniMax step count");
    }
    let sigmas = sampler.schedule(steps, simple_scheduler_sigmas);
    if sigmas[0] == sigmas[1] {
        bail!("MiniMax UniPC needs an extra scheduler interval; use at most 999 steps");
    }
    Ok(sigmas)
}

/// Exact `samplers.simple_scheduler(MiniMaxH3ImageModelSampling(pdd_sigmas), steps)`.
pub fn pdd_simple_scheduler_sigmas(pdd_sigmas_desc: &[f32], steps: usize) -> Vec<f32> {
    if pdd_sigmas_desc.len() < 2 || steps == 0 {
        return simple_scheduler_sigmas(steps.max(1));
    }
    let mut asc: Vec<f32> = pdd_sigmas_desc.to_vec();
    asc.reverse(); // ascending from 0.0 to 1.0
    let n = asc.len() - 1;
    let timesteps = 1000usize;
    let mut table = Vec::with_capacity(timesteps);
    for i in 1..=timesteps {
        let pos = ((i as f32) / (timesteps as f32)).clamp(0.0, 1.0) * (n as f32);
        let idx = (pos.floor() as usize).min(n - 1);
        let frac = pos - (idx as f32);
        table.push(asc[idx] + frac * (asc[idx + 1] - asc[idx]));
    }
    let ss = timesteps as f64 / steps as f64;
    let mut sigs = Vec::with_capacity(steps + 1);
    for x in 0..steps {
        let idx = timesteps - (1 + (x as f64 * ss) as usize);
        sigs.push(table[idx]);
    }
    sigs.push(0.0);
    sigs
}

/// Parses `{"transformer": {"pdd_sigmas": [...]}}` from a MiniMax-H3-Image `.safetensors` header.
pub fn parse_h3_pdd_sigmas(st: &SafetensorsFile) -> Option<Vec<f32>> {
    let cfg_str = st.metadata_str("config")?;
    let v: serde_json::Value = serde_json::from_str(cfg_str).ok()?;
    let arr = v
        .get("transformer")
        .and_then(|t| t.get("pdd_sigmas"))
        .or_else(|| v.get("pdd_sigmas"))?
        .as_array()?;
    let sigs: Vec<f32> = arr
        .iter()
        .filter_map(|x| x.as_f64().map(|f| f as f32))
        .collect();
    if sigs.len() >= 2 {
        Some(sigs)
    } else {
        None
    }
}

fn compute_pdd_head_weights8(
    pdd_steps: usize,
    grid: &[f32],
    sample_sigmas: &[f32],
    sigma: f32,
) -> [f32; 8] {
    let mut w8 = [0.0f32; 8];
    w8[0] = 1.0;
    if pdd_steps <= 1 || grid.len() < pdd_steps + 1 || sample_sigmas.is_empty() {
        return w8;
    }
    let i = sample_sigmas
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| ((*a - sigma).abs()).total_cmp(&((*b - sigma).abs())))
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    let sigma_next = sample_sigmas[(i + 1).min(sample_sigmas.len() - 1)];
    let nearest = |s: f32| -> usize {
        (0..=pdd_steps)
            .min_by(|&a, &b| ((grid[a] - s).abs()).total_cmp(&((grid[b] - s).abs())))
            .unwrap_or(0)
    };
    let start = nearest(sigma).min(pdd_steps - 1);
    let stop = nearest(sigma_next).max(start + 1).min(pdd_steps);
    let mut dt_sum = 0.0f32;
    for k in start..stop {
        dt_sum += grid[k] - grid[k + 1];
    }
    if dt_sum > 1e-8 {
        let first = start.max(1);
        for k in first..stop {
            if k < 8 {
                w8[k] = (grid[k] - grid[k + 1]) / dt_sum;
            }
        }
    }
    w8
}

// ============================================================================
// Exact PyTorch CPU MT19937 + 16-wide SIMD Box-Muller (`torch.Generator("cpu").manual_seed`)
// ============================================================================

struct Mt19937 {
    mt: [u32; 624],
    idx: usize,
    has_cached_normal: bool,
    cached_normal: f32,
}

impl Mt19937 {
    fn new(seed: u64) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = (seed & 0xFFFF_FFFF) as u32;
        for i in 1..624 {
            let prev = mt[i - 1] ^ (mt[i - 1] >> 30);
            mt[i] = prev.wrapping_mul(1812433253).wrapping_add(i as u32);
        }
        Self {
            mt,
            idx: 624,
            has_cached_normal: false,
            cached_normal: 0.0,
        }
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            for kk in 0..227 {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7FFF_FFFF);
                self.mt[kk] =
                    self.mt[kk + 397] ^ (y >> 1) ^ if (y & 1) != 0 { 0x9908_B0DF } else { 0 };
            }
            for kk in 227..623 {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7FFF_FFFF);
                self.mt[kk] =
                    self.mt[kk - 227] ^ (y >> 1) ^ if (y & 1) != 0 { 0x9908_B0DF } else { 0 };
            }
            let y = (self.mt[623] & 0x8000_0000) | (self.mt[0] & 0x7FFF_FFFF);
            self.mt[623] = self.mt[396] ^ (y >> 1) ^ if (y & 1) != 0 { 0x9908_B0DF } else { 0 };
            self.idx = 0;
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }

    #[inline]
    fn next_f32_uniform(&mut self) -> f32 {
        ((self.next_u32() & 0x00FF_FFFF) as f32) * (1.0f32 / 16777216.0f32)
    }

    fn next_scalar_normal(&mut self) -> f32 {
        if self.has_cached_normal {
            self.has_cached_normal = false;
            return self.cached_normal;
        }
        let u1 = 1.0f32 - self.next_f32_uniform();
        let u2 = self.next_f32_uniform();
        let radius = (-2.0f32 * u1.ln()).sqrt();
        let theta = 2.0f32 * std::f32::consts::PI * u2;
        self.cached_normal = radius * theta.sin();
        self.has_cached_normal = true;
        radius * theta.cos()
    }
}

/// Bit-accurate match to `torch.randn(n, generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32)`.
pub fn pytorch_cpu_randn_f32(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = Mt19937::new(seed);
    let mut out = vec![0.0f32; n];
    if n < 16 {
        for v in &mut out {
            *v = rng.next_scalar_normal();
        }
        return out;
    }
    let mut i = 0usize;
    while i + 16 <= n {
        let mut raw = [0u32; 16];
        for r in &mut raw {
            *r = rng.next_u32();
        }
        for j in 0..8 {
            let u1 = 1.0f32 - (((raw[j] & 0x00FF_FFFF) as f32) * (1.0f32 / 16777216.0f32));
            let u2 = ((raw[j + 8] & 0x00FF_FFFF) as f32) * (1.0f32 / 16777216.0f32);
            let radius = (-2.0f32 * u1.ln()).sqrt();
            let theta = 2.0f32 * std::f32::consts::PI * u2;
            out[i + j] = radius * theta.cos();
            out[i + 8 + j] = radius * theta.sin();
        }
        i += 16;
    }
    while i < n {
        out[i] = rng.next_scalar_normal();
        i += 1;
    }
    out
}

// ============================================================================
// Conditioning Types (`I2VA` / `FL2VA` / `AddGuide` / `Ref2VA` / `DenoiseMask`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct H3Keyframe {
    /// Pixel frame index on the target timeline (`0.0` for first frame, `(frame_count - 1) as f64` for last frame,
    /// or fractional when cropped onto an audio context window).
    pub resolved_frame_index: f64,
    /// Optional `[1, 24, vt, lat_h, lat_w]` normalized video latent.
    pub video_latent: Option<Vec<f32>>,
    pub vt: usize,
    pub lat_h: usize,
    pub lat_w: usize,
    /// Optional `[1, 32, 2, rt]` normalized audio latent.
    pub audio_latent: Option<Vec<f32>>,
    pub rt: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H3RefKind {
    Image,
    Audio,
    Video,
    VideoAudio,
}

impl H3RefKind {
    pub fn from_name(s: &str) -> Result<Self> {
        match s {
            "image" => Ok(Self::Image),
            "audio" => Ok(Self::Audio),
            "video" => Ok(Self::Video),
            "video_audio" => Ok(Self::VideoAudio),
            other => bail!("Unknown MiniMax H3 reference kind '{other}'"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct H3RefBlock {
    pub kind: H3RefKind,
    /// `[1, 24, latent_t, latent_h, latent_w]` normalized reference image/video latent.
    pub video_latent: Option<Vec<f32>>,
    pub latent_t: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    /// `[1, 32, 2, ref_audio_t]` normalized reference audio latent.
    pub audio_latent: Option<Vec<f32>>,
    pub ref_audio_t: usize,
    /// Optional explicit `CodecOPSD` sparse `2x2` patch token indices in `0..(latent_t * (latent_h_pad/2) * (latent_w_pad/2))`.
    pub keep_token_indices: Option<Vec<usize>>,
    /// Optional built-in pure-Rust `CodecOPSD` redundancy prune ratio in `(0.0, 0.95]` (e.g. `0.70` drops 70%
    /// of redundant `RefImg` `2x2` tokens while preserving exact 3D `(t, h, w)` RoPE angles on surviving tokens).
    pub sparse_prune_ratio: Option<f32>,
}

impl Default for H3RefBlock {
    fn default() -> Self {
        Self {
            kind: H3RefKind::Image,
            video_latent: None,
            latent_t: 1,
            latent_h: 0,
            latent_w: 0,
            audio_latent: None,
            ref_audio_t: 0,
            keep_token_indices: None,
            sparse_prune_ratio: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct H3Conditioning {
    pub keyframes: Vec<H3Keyframe>,
    pub refs: Vec<H3RefBlock>,
    pub visual_cond_noise_aug: f32,
    pub audio_cond_noise_aug: f32,
    pub seed: u64,
    /// Optional `[vid_t, mask_h, mask_w]` video denoise mask (`1.0` = generate, `0.0` = preserve).
    pub denoise_mask: Option<Vec<f32>>,
    pub denoise_mask_h: usize,
    pub denoise_mask_w: usize,
    /// Optional `[2, aud_t]` or `[aud_t]` audio denoise mask (`1.0` = generate, `0.0` = preserve).
    pub audio_denoise_mask: Option<Vec<f32>>,
    /// Optional 2D spatial tile sub-grid `((y_patch_off, x_patch_off), (full_lat_h, full_lat_w))`
    /// so spatial tiling slices the global RoPE grid instead of resetting each tile to `[0..32]`.
    pub spatial_tile_view: Option<((usize, usize), (usize, usize))>,
}

impl Default for H3Conditioning {
    fn default() -> Self {
        Self {
            keyframes: Vec::new(),
            refs: Vec::new(),
            visual_cond_noise_aug: VISUAL_COND_TIMESTEP,
            audio_cond_noise_aug: AUDIO_COND_TIMESTEP,
            seed: 0,
            denoise_mask: None,
            denoise_mask_h: 0,
            denoise_mask_w: 0,
            audio_denoise_mask: None,
            spatial_tile_view: None,
        }
    }
}

fn vec_host_bytes<T>(values: &Option<Vec<T>>) -> usize {
    values.as_ref().map_or(0, |values| values.capacity() * size_of::<T>())
}

impl H3Keyframe {
    fn host_bytes(&self) -> usize {
        vec_host_bytes(&self.video_latent) + vec_host_bytes(&self.audio_latent)
    }
}

impl H3RefBlock {
    fn host_bytes(&self) -> usize {
        vec_host_bytes(&self.video_latent)
            + vec_host_bytes(&self.audio_latent)
            + vec_host_bytes(&self.keep_token_indices)
    }
}

impl H3Conditioning {
    /// Host bytes of the latents and kept indices of the references and frame guides.
    pub(crate) fn latent_host_bytes(&self) -> usize {
        self.refs.iter().map(H3RefBlock::host_bytes).sum::<usize>()
            + self.keyframes.iter().map(H3Keyframe::host_bytes).sum::<usize>()
    }

    /// Host bytes of every vector the conditioning owns: its latents, kept indices and
    /// denoise masks.
    pub(crate) fn owned_host_bytes(&self) -> usize {
        self.latent_host_bytes()
            + vec_host_bytes(&self.denoise_mask)
            + vec_host_bytes(&self.audio_denoise_mask)
    }
}

/// The reference blocks a pass reads: a prompt's own, or a window's, which borrows the
/// prompt's blocks that the window leaves whole.
#[derive(Clone, Copy)]
enum H3Refs<'a> {
    Prompt(&'a [H3RefBlock]),
    Window(&'a [Cow<'a, H3RefBlock>]),
}

impl<'a> H3Refs<'a> {
    fn len(self) -> usize {
        match self {
            Self::Prompt(blocks) => blocks.len(),
            Self::Window(blocks) => blocks.len(),
        }
    }

    fn is_empty(self) -> bool {
        self.len() == 0
    }

    fn iter(self) -> impl Iterator<Item = &'a H3RefBlock> {
        (0..self.len()).map(move |i| match self {
            Self::Prompt(blocks) => &blocks[i],
            Self::Window(blocks) => &*blocks[i],
        })
    }
}

/// A conditioning as one forward pass reads it. The keyframes, references and masks are
/// read where their owner holds them. The spatial tile view and the two conditioning
/// noise levels are the pass's own, so a pass sets them without copying or changing the
/// conditioning it reads.
#[derive(Clone, Copy)]
pub(crate) struct H3CondView<'a> {
    keyframes: &'a [H3Keyframe],
    refs: H3Refs<'a>,
    pub(crate) visual_cond_noise_aug: f32,
    pub(crate) audio_cond_noise_aug: f32,
    seed: u64,
    denoise_mask: Option<&'a [f32]>,
    denoise_mask_h: usize,
    denoise_mask_w: usize,
    audio_denoise_mask: Option<&'a [f32]>,
    pub(crate) spatial_tile_view: Option<((usize, usize), (usize, usize))>,
}

impl<'a> From<&'a H3Conditioning> for H3CondView<'a> {
    fn from(cond: &'a H3Conditioning) -> Self {
        Self {
            keyframes: &cond.keyframes,
            refs: H3Refs::Prompt(&cond.refs),
            visual_cond_noise_aug: cond.visual_cond_noise_aug,
            audio_cond_noise_aug: cond.audio_cond_noise_aug,
            seed: cond.seed,
            denoise_mask: cond.denoise_mask.as_deref(),
            denoise_mask_h: cond.denoise_mask_h,
            denoise_mask_w: cond.denoise_mask_w,
            audio_denoise_mask: cond.audio_denoise_mask.as_deref(),
            spatial_tile_view: cond.spatial_tile_view,
        }
    }
}

/// One context window's part of a conditioning. It owns the slices the window cuts out
/// of the frame guides, masks and clip-long references, and borrows every reference the
/// window leaves whole. The host pool counts what it owns for as long as it lives.
struct H3WindowCond<'a> {
    keyframes: Vec<H3Keyframe>,
    refs: Vec<Cow<'a, H3RefBlock>>,
    denoise_mask: Option<Vec<f32>>,
    audio_denoise_mask: Option<Vec<f32>>,
    /// The conditioning the window was cut from, for everything a window does not change.
    whole: H3CondView<'a>,
    _counted: Arc<crate::unified::OwnedHostCopies>,
}

impl H3WindowCond<'_> {
    fn view(&self) -> H3CondView<'_> {
        H3CondView {
            keyframes: &self.keyframes,
            refs: H3Refs::Window(&self.refs),
            denoise_mask: self.denoise_mask.as_deref(),
            audio_denoise_mask: self.audio_denoise_mask.as_deref(),
            ..self.whole
        }
    }

    /// The window's conditioning with every vector its own. The copies made here and the
    /// slices are the caller's to count from now on.
    fn into_owned(self) -> H3Conditioning {
        H3Conditioning {
            keyframes: self.keyframes,
            refs: self.refs.into_iter().map(Cow::into_owned).collect(),
            visual_cond_noise_aug: self.whole.visual_cond_noise_aug,
            audio_cond_noise_aug: self.whole.audio_cond_noise_aug,
            seed: self.whole.seed,
            denoise_mask: self.denoise_mask,
            denoise_mask_h: self.whole.denoise_mask_h,
            denoise_mask_w: self.whole.denoise_mask_w,
            audio_denoise_mask: self.audio_denoise_mask,
            spatial_tile_view: self.whole.spatial_tile_view,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct H3SampleOptions {
    pub attn: AttentionConfig,
    pub step_cache: Option<StepCacheConfig>,
    pub conditioning: H3Conditioning,
    pub context_windows: Option<ContextWindowConfig>,
    /// Sequential window warmup + joint finish configuration.
    pub sequential_warmup: SequentialWarmupConfig,
    /// Optional N-D `CompositeWindowPlan` spatial tiling layers (e.g. `WindowPlanLayer::SpatialTile2D` for `16.82+ MP` stills on low-VRAM cards).
    pub spatial_window_layers: Vec<WindowPlanLayer>,
}

pub struct DitSampleResult {
    pub sigmas: Vec<f32>,
    pub step0_denoised_video: Vec<f32>,
    pub step0_denoised_audio: Vec<f32>,
    pub final_video_latent: Vec<f32>,
    pub final_audio_latent: Vec<f32>,
    pub load_s: f64,
    pub sample_wall_s: f64,
    pub step_times_s: Vec<f64>,
    pub num_resident_blocks: usize,
    pub cache_stats: Option<StepCacheStats>,
}

// ============================================================================
// Packed Geometry, Conditioning Patchify, Masks & Window Payload Cropping
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum H3SegKind {
    Text,
    Cond,
    CondAudio,
    RefImg,
    RefAudio,
    Audio,
    Video,
}

impl H3SegKind {
    #[inline]
    fn mod_tag(self) -> i32 {
        match self {
            Self::Text => 1,
            Self::Video | Self::Cond | Self::RefImg => 0,
            Self::Audio | Self::CondAudio | Self::RefAudio => 2,
        }
    }
}

#[derive(Clone)]
struct PackedGeometry {
    seq_len: usize,
    total_video_embed_rows: usize,
    total_audio_embed_rows: usize,
    target_audio_rows: usize,
    target_video_rows: usize,
    target_audio_start: usize,
    target_video_start: usize,
    segments: Vec<(usize, usize, H3SegKind)>,
    cos_tab: Vec<f32>, // [seq_len * 48]
    sin_tab: Vec<f32>, // [seq_len * 48]
    /// Pre-augmented & patchified conditioning video rows `[cond_video_rows, 96]` (ahead of target video).
    cond_video_rows: Vec<f32>,
    /// Pre-augmented & packed conditioning audio rows `[cond_audio_rows, 32]` (ahead of target audio).
    cond_audio_rows: Vec<f32>,
    /// Optional pooled `[target_video_rows]` patch-row mask in `[0, 1]`.
    pooled_video_mask: Option<Vec<f32>>,
    /// Optional `[target_audio_rows]` frame-row mask in `[0, 1]`.
    pooled_audio_mask: Option<Vec<f32>>,
    layout: SequenceLayout,
}

fn frame_grid(lat_h: usize, lat_w: usize) -> (Vec<(f64, f64)>, f64, f64) {
    let hp = ((lat_h + 1) / 2) * 2;
    let wp = ((lat_w + 1) / 2) * 2;
    let area = ((hp * wp) as f64).sqrt();
    let axis_fn = |dim: usize| -> Vec<f64> {
        let ratio = dim as f64 / area;
        let n = dim / 2;
        (0..n)
            .map(|i| ((i as f64) * (ratio / n as f64) + (1.0 - ratio) * 0.5) * 32.0)
            .collect()
    };
    let hh = axis_fn(hp);
    let ww = axis_fn(wp);
    let mut frame = Vec::with_capacity(hh.len() * ww.len());
    for &h_c in &hh {
        for &w_c in &ww {
            frame.push((h_c, w_c));
        }
    }
    (frame, ww[0], *ww.last().unwrap())
}

fn frame_grid_windowed(
    lat_h: usize,
    lat_w: usize,
    tile_view: Option<((usize, usize), (usize, usize))>,
) -> (Vec<(f64, f64)>, f64, f64) {
    let sub_hp = ((lat_h + 1) / 2).max(1);
    let sub_wp = ((lat_w + 1) / 2).max(1);
    if let Some(((y_poff, x_poff), (full_h, full_w))) = tile_view {
        let fhp = ((full_h + 1) / 2).max(sub_hp) * 2;
        let fwp = ((full_w + 1) / 2).max(sub_wp) * 2;
        let area = ((fhp * fwp) as f64).sqrt();
        let axis_fn = |dim: usize| -> Vec<f64> {
            let ratio = dim as f64 / area;
            let n = dim / 2;
            (0..n)
                .map(|i| ((i as f64) * (ratio / n as f64) + (1.0 - ratio) * 0.5) * 32.0)
                .collect()
        };
        let hh = axis_fn(fhp);
        let ww = axis_fn(fwp);
        let mut frame = Vec::with_capacity(sub_hp * sub_wp);
        for dy in 0..sub_hp {
            let h_c = hh[(y_poff + dy).min(hh.len() - 1)];
            for dx in 0..sub_wp {
                let w_c = ww[(x_poff + dx).min(ww.len() - 1)];
                frame.push((h_c, w_c));
            }
        }
        return (frame, ww[0], *ww.last().unwrap());
    }
    frame_grid(lat_h, lat_w)
}

#[inline]
fn video_t_spans_sum(vt: usize) -> f64 {
    (0..vt)
        .map(|k| FRAME_RESCALE * FRAME_PER_TOKEN[k % 5])
        .sum()
}

#[inline]
fn ref_t_span(blk: &H3RefBlock) -> f64 {
    match blk.kind {
        H3RefKind::Image => 1.0,
        H3RefKind::Audio => blk.ref_audio_t as f64,
        H3RefKind::Video | H3RefKind::VideoAudio => {
            (blk.ref_audio_t as f64).max(video_t_spans_sum(blk.latent_t))
        }
    }
}

fn push_video_grid(pos: &mut Vec<[f64; 3]>, vt: usize, frame: &[(f64, f64)], origin: f64) {
    let mut t_cur = origin;
    for k in 0..vt {
        for &(fh, fw) in frame {
            pos.push([t_cur, fh, fw]);
        }
        t_cur += FRAME_RESCALE * FRAME_PER_TOKEN[k % 5];
    }
}

fn push_audio_grid(pos: &mut Vec<[f64; 3]>, rt: usize, origin: f64, w_low: f64, w_high: f64) {
    for ch in 0..2 {
        let w_val = if ch == 0 { w_low } else { w_high };
        for t in 0..rt {
            pos.push([origin + t as f64, 0.0, w_val]);
        }
    }
}

/// Complete partial 2x2 patches with circular padding, as in ComfyUI's `pad_to_patch_size`.
fn patchify_video_padded(v: &[f32], vid_t: usize, orig_h: usize, orig_w: usize) -> Vec<f32> {
    let lat_h = ((orig_h + 1) / 2) * 2;
    let lat_w = ((orig_w + 1) / 2) * 2;
    let hp = lat_h / 2;
    let wp = lat_w / 2;
    let rows = vid_t * hp * wp;
    let mut out = vec![0.0f32; rows * VIDEO_PATCH_DIM];
    for t in 0..vid_t {
        for h in 0..hp {
            for w in 0..wp {
                let r = (t * hp + h) * wp + w;
                let dst = &mut out[r * VIDEO_PATCH_DIM..(r + 1) * VIDEO_PATCH_DIM];
                for c in 0..VIDEO_CHANNELS {
                    for p in 0..2 {
                        for q in 0..2 {
                            let col = (c * 2 + p) * 2 + q;
                            let yh = (2 * h + p) % orig_h;
                            let xw = (2 * w + q) % orig_w;
                            dst[col] = v[((c * vid_t + t) * orig_h + yh) * orig_w + xw];
                        }
                    }
                }
            }
        }
    }
    out
}

fn unpatchify_video_cropped(rows: &[f32], vid_t: usize, orig_h: usize, orig_w: usize) -> Vec<f32> {
    let lat_h = ((orig_h + 1) / 2) * 2;
    let lat_w = ((orig_w + 1) / 2) * 2;
    let hp = lat_h / 2;
    let wp = lat_w / 2;
    let mut out = vec![0.0f32; VIDEO_CHANNELS * vid_t * orig_h * orig_w];
    for t in 0..vid_t {
        for h in 0..hp {
            for w in 0..wp {
                let r = (t * hp + h) * wp + w;
                let src = &rows[r * VIDEO_PATCH_DIM..(r + 1) * VIDEO_PATCH_DIM];
                for c in 0..VIDEO_CHANNELS {
                    for p in 0..2 {
                        for q in 0..2 {
                            let yh = 2 * h + p;
                            let xw = 2 * w + q;
                            if yh < orig_h && xw < orig_w {
                                let col = (c * 2 + p) * 2 + q;
                                let dst_idx = ((c * vid_t + t) * orig_h + yh) * orig_w + xw;
                                out[dst_idx] = src[col];
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn pack_audio(a: &[f32], aud_t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 2 * aud_t * AUDIO_CHANNELS];
    for ch in 0..2 {
        for t in 0..aud_t {
            let r = ch * aud_t + t;
            for c in 0..AUDIO_CHANNELS {
                out[r * AUDIO_CHANNELS + c] = a[(c * 2 + ch) * aud_t + t];
            }
        }
    }
    out
}

fn unpack_audio(rows: &[f32], aud_t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; AUDIO_CHANNELS * 2 * aud_t];
    for ch in 0..2 {
        for t in 0..aud_t {
            let r = ch * aud_t + t;
            for c in 0..AUDIO_CHANNELS {
                out[(c * 2 + ch) * aud_t + t] = rows[r * AUDIO_CHANNELS + c];
            }
        }
    }
    out
}

/// Exact match to `mask_row_values` in `dinkster_inference/ldm/minimax/model.py:84-93` for latent-resolution
/// `[vid_t, lat_h, lat_w]` masks, AND supports `MVEx` causal `[1, 4, 4, 4, 4]` (`17k + 5`) pixel-resolution
/// `[real_frames, px_h, px_w]` masks downsampled onto exact `2x2` DiT patch token grids!
fn pool_video_mask_rows(
    mask: &[f32],
    vid_t: usize,
    mask_h: usize,
    mask_w: usize,
    lat_h_pad: usize,
    lat_w_pad: usize,
) -> Option<Vec<f32>> {
    if mask_h == 0 || mask_w == 0 || vid_t == 0 {
        return None;
    }
    let plane_hw = mask_h * mask_w;
    if plane_hw == 0 || mask.len() % plane_hw != 0 {
        return None;
    }
    let mask_t = mask.len() / plane_hw;
    let hp = lat_h_pad / 2;
    let wp = lat_w_pad / 2;
    if hp == 0 || wp == 0 {
        return None;
    }
    let mut vals = Vec::with_capacity(vid_t * hp * wp);
    if mask_t == vid_t && mask_h <= lat_h_pad && mask_w <= lat_w_pad {
        for t in 0..vid_t {
            for h in 0..hp {
                for w in 0..wp {
                    let mut mx = f32::NEG_INFINITY;
                    for p in 0..2 {
                        for q in 0..2 {
                            let yh = (2 * h + p).min(mask_h - 1);
                            let xw = (2 * w + q).min(mask_w - 1);
                            mx = mx.max(mask[(t * mask_h + yh) * mask_w + xw]);
                        }
                    }
                    vals.push(mx);
                }
            }
        }
    } else {
        // Pixel-space / causal `17k + 5` -> `5k + 2` `[1, 4, 4, 4, 4]` + `2x2` DiT patch token pooling:
        for t in 0..vid_t {
            let (ta, tb) = if mask_t == vid_t {
                (t, t + 1)
            } else {
                let chunk = t / 5;
                let rem = t % 5;
                let base = chunk * 17;
                let (ra, rb) = if rem == 0 {
                    (0, 1)
                } else {
                    (1 + (rem - 1) * 4, 1 + rem * 4)
                };
                let a = (base + ra).min(mask_t - 1);
                (a, (base + rb).max(a + 1).min(mask_t))
            };
            for h in 0..hp {
                let ha = (h * mask_h) / hp;
                let hb = (((h + 1) * mask_h) / hp).max(ha + 1).min(mask_h);
                for w in 0..wp {
                    let wa = (w * mask_w) / wp;
                    let wb = (((w + 1) * mask_w) / wp).max(wa + 1).min(mask_w);
                    let mut sum = 0.0f32;
                    let mut cnt = 0usize;
                    for ti in ta..tb {
                        for hi in ha..hb {
                            let roff = (ti * mask_h + hi) * mask_w;
                            for wi in wa..wb {
                                sum += mask[roff + wi];
                                cnt += 1;
                            }
                        }
                    }
                    vals.push((sum / (cnt.max(1) as f32)).clamp(0.0, 1.0));
                }
            }
        }
    }
    if vals.iter().all(|&v| v >= 1.0 - 1e-3) {
        None
    } else {
        Some(vals)
    }
}

/// Pure-Rust `CodecOPSD` sparse reference `2x2`-patch token selector (`HikariDawn/CodecOPSD-H3-Ref2VA` & `H3-Image`).
/// Scores each `2x2` patch token `r = (t * hp + h) * wp + w` (`VIDEO_PATCH_DIM = 96` floats = `24` channels x `2x2` spatial)
/// using intra-patch spatial AC detail variance + inter-frame temporal residual energy (with a coarse I-frame spatial
/// anchor grid on `t == 0`), returning sorted ascending indices in `0..(vt * hp * wp)`.
pub fn select_codec_opsd_keep_tokens(
    blk: &H3RefBlock,
    patch_rows: Option<&[f32]>,
    vt: usize,
    hp: usize,
    wp: usize,
) -> Option<Vec<usize>> {
    let frame_rows = hp * wp;
    let total = vt * frame_rows;
    if total <= 1 {
        return None;
    }
    if let Some(ref explicit) = blk.keep_token_indices {
        let mut keep: Vec<usize> = explicit.iter().copied().filter(|&i| i < total).collect();
        keep.sort_unstable();
        keep.dedup();
        if keep.is_empty() {
            keep.push(0);
        }
        if keep.len() >= total {
            return None;
        }
        return Some(keep);
    }
    let ratio = blk.sparse_prune_ratio.unwrap_or(0.0);
    if ratio <= 1e-4 {
        return None;
    }
    let clamped_ratio = ratio.clamp(0.0, 0.95);
    let keep_k = ((total as f64 * (1.0 - clamped_ratio as f64)).round() as usize).clamp(1, total);
    if keep_k >= total {
        return None;
    }
    let Some(rows) = patch_rows else {
        // Deterministic uniform subsampling fallback when geometry is inspected without latent payload:
        let mut keep: Vec<usize> = (0..keep_k)
            .map(|i| ((i * total) / keep_k).min(total - 1))
            .collect();
        keep.sort_unstable();
        keep.dedup();
        return Some(keep);
    };
    if rows.len() < total * VIDEO_PATCH_DIM {
        return None;
    }

    let mut scored: Vec<(f32, usize)> = Vec::with_capacity(total);
    for t in 0..vt {
        for h in 0..hp {
            for w in 0..wp {
                let r = (t * hp + h) * wp + w;
                let cur = &rows[r * VIDEO_PATCH_DIM..(r + 1) * VIDEO_PATCH_DIM];
                // 1. Spatial 2x2 intra-patch AC detail energy across all 24 channels:
                let mut spatial_ac = 0.0f32;
                for c in 0..VIDEO_CHANNELS {
                    let p00 = cur[c * 4];
                    let p01 = cur[c * 4 + 1];
                    let p10 = cur[c * 4 + 2];
                    let p11 = cur[c * 4 + 3];
                    let mean = 0.25 * (p00 + p01 + p10 + p11);
                    spatial_ac += (p00 - mean).abs()
                        + (p01 - mean).abs()
                        + (p10 - mean).abs()
                        + (p11 - mean).abs();
                }
                spatial_ac /= (VIDEO_CHANNELS * 4) as f32;

                // 2. Inter-frame motion / P-frame residual SAD vs `t - 1` (or I-frame priority on `t == 0`):
                let score = if t == 0 {
                    // Guarantee a sparse 4x4 anchor grid on Frame 0 so global layout/color is always anchored:
                    let grid_anchor = if (h % 4 == 0) && (w % 4 == 0) {
                        1.0e4
                    } else {
                        0.0
                    };
                    grid_anchor + 1.5 * spatial_ac + 0.05
                } else {
                    let prev_r = ((t - 1) * hp + h) * wp + w;
                    let prev = &rows[prev_r * VIDEO_PATCH_DIM..(prev_r + 1) * VIDEO_PATCH_DIM];
                    let mut sad = 0.0f32;
                    for k in 0..VIDEO_PATCH_DIM {
                        sad += (cur[k] - prev[k]).abs();
                    }
                    sad /= VIDEO_PATCH_DIM as f32;
                    sad + 0.35 * spatial_ac
                };
                scored.push((score, r));
            }
        }
    }

    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut keep: Vec<usize> = scored
        .into_iter()
        .take(keep_k)
        .map(|(_, idx)| idx)
        .collect();
    keep.sort_unstable();
    Some(keep)
}

fn pool_audio_mask_rows(mask: &[f32], aud_t: usize) -> Option<Vec<f32>> {
    if aud_t == 0 || mask.is_empty() {
        return None;
    }
    let vals: Vec<f32> = if mask.len() == 2 * aud_t {
        mask.to_vec()
    } else if mask.len() == aud_t {
        let mut v = Vec::with_capacity(2 * aud_t);
        v.extend_from_slice(mask);
        v.extend_from_slice(mask);
        v
    } else {
        return None;
    };
    if vals.iter().all(|&v| v >= 1.0 - 1e-3) {
        None
    } else {
        Some(vals)
    }
}

fn build_general_packed_geometry(
    text_len: usize,
    vid_t: usize,
    orig_h: usize,
    orig_w: usize,
    aud_t: usize,
    cond: &H3Conditioning,
    inv_freq: &[f32],
) -> PackedGeometry {
    build_packed_geometry(text_len, vid_t, orig_h, orig_w, aud_t, cond.into(), inv_freq)
}

fn build_packed_geometry(
    text_len: usize,
    vid_t: usize,
    orig_h: usize,
    orig_w: usize,
    aud_t: usize,
    cond: H3CondView<'_>,
    inv_freq: &[f32],
) -> PackedGeometry {
    let lat_h_pad = ((orig_h + 1) / 2) * 2;
    let lat_w_pad = ((orig_w + 1) / 2) * 2;
    let (frame, w_low, w_high) = frame_grid_windowed(lat_h_pad, lat_w_pad, cond.spatial_tile_view);
    let frame_rows = frame.len();

    let mut segments: Vec<(usize, usize, H3SegKind)> = Vec::new();
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut row = 0usize;

    segments.push((0, text_len, H3SegKind::Text));
    for i in 0..text_len {
        pos.push([i as f64, 0.0, 0.0]);
    }
    row += text_len;

    let mut target_cursor = text_len as f64;
    for blk in cond.refs.iter() {
        target_cursor += ref_t_span(blk);
    }

    let mut cond_video_rows = Vec::new();
    let mut cond_audio_rows = Vec::new();

    // 1. Keyframes (`I2VA` / `FL2VA` / `AddGuide`)
    for kf in cond.keyframes {
        let cond_t = target_cursor + FRAME_RESCALE * kf.resolved_frame_index;
        if let Some(ref vlat) = kf.video_latent {
            let n = kf.vt * frame_rows;
            segments.push((row, row + n, H3SegKind::Cond));
            push_video_grid(&mut pos, kf.vt, &frame, cond_t);
            row += n;

            let mut r = patchify_video_padded(vlat, kf.vt, kf.lat_h, kf.lat_w);
            if cond.visual_cond_noise_aug < 1.0 {
                let aug = cond.visual_cond_noise_aug;
                let noise = pytorch_cpu_randn_f32(cond.seed, r.len());
                for (rv, nv) in r.iter_mut().zip(noise.iter()) {
                    *rv = aug * (*rv) + (1.0 - aug) * (*nv);
                }
            }
            cond_video_rows.extend_from_slice(&r);
        }
        if let Some(ref alat) = kf.audio_latent {
            let n = kf.rt * 2;
            segments.push((row, row + n, H3SegKind::CondAudio));
            push_audio_grid(&mut pos, kf.rt, cond_t, w_low, w_high);
            row += n;

            let mut r = pack_audio(alat, kf.rt);
            if cond.audio_cond_noise_aug < 1.0 {
                let aug = cond.audio_cond_noise_aug;
                let noise = pytorch_cpu_randn_f32(cond.seed.wrapping_add(1), r.len());
                for (rv, nv) in r.iter_mut().zip(noise.iter()) {
                    *rv = aug * (*rv) + (1.0 - aug) * (*nv);
                }
            }
            cond_audio_rows.extend_from_slice(&r);
        }
    }

    // 2. Reference blocks (`Ref2VA`)
    if !cond.refs.is_empty() {
        let mut ref_cursor = text_len as f64;
        for blk in cond.refs.iter() {
            match blk.kind {
                H3RefKind::Image => {
                    let (r_frame, _, _) = frame_grid(blk.latent_h, blk.latent_w);
                    let hp = ((blk.latent_h + 1) / 2).max(1);
                    let wp = ((blk.latent_w + 1) / 2).max(1);
                    let vt_img = blk.latent_t.max(1);
                    let mut full_pos = Vec::with_capacity(vt_img * r_frame.len());
                    for _ in 0..vt_img {
                        for &(fh, fw) in &r_frame {
                            full_pos.push([ref_cursor, fh, fw]);
                        }
                    }
                    let raw_rows_opt = blk.video_latent.as_ref().map(|vlat| {
                        patchify_video_padded(vlat, vt_img, blk.latent_h, blk.latent_w)
                    });
                    let keep_opt =
                        select_codec_opsd_keep_tokens(blk, raw_rows_opt.as_deref(), vt_img, hp, wp);
                    let full_rows_opt = raw_rows_opt.map(|mut r| {
                        if cond.visual_cond_noise_aug < 1.0 {
                            let aug = cond.visual_cond_noise_aug;
                            let noise = pytorch_cpu_randn_f32(cond.seed, r.len());
                            for (rv, nv) in r.iter_mut().zip(noise.iter()) {
                                *rv = aug * (*rv) + (1.0 - aug) * (*nv);
                            }
                        }
                        r
                    });
                    if let Some(keep) = keep_opt {
                        let nk = keep.len();
                        segments.push((row, row + nk, H3SegKind::RefImg));
                        for &idx in &keep {
                            pos.push(full_pos[idx]);
                        }
                        if let Some(ref fr) = full_rows_opt {
                            for &idx in &keep {
                                cond_video_rows.extend_from_slice(
                                    &fr[idx * VIDEO_PATCH_DIM..(idx + 1) * VIDEO_PATCH_DIM],
                                );
                            }
                        }
                        row += nk;
                    } else {
                        let n = full_pos.len();
                        segments.push((row, row + n, H3SegKind::RefImg));
                        pos.extend_from_slice(&full_pos);
                        if let Some(ref fr) = full_rows_opt {
                            cond_video_rows.extend_from_slice(fr);
                        }
                        row += n;
                    }
                    ref_cursor += 1.0;
                }
                H3RefKind::Audio => {
                    let rt = blk.ref_audio_t;
                    if rt > 0 {
                        let n = rt * 2;
                        segments.push((row, row + n, H3SegKind::RefAudio));
                        push_audio_grid(&mut pos, rt, ref_cursor, w_low, w_high);
                        row += n;
                        if let Some(ref alat) = blk.audio_latent {
                            let mut r = pack_audio(alat, rt);
                            if cond.audio_cond_noise_aug < 1.0 {
                                let aug = cond.audio_cond_noise_aug;
                                let noise =
                                    pytorch_cpu_randn_f32(cond.seed.wrapping_add(1), r.len());
                                for (rv, nv) in r.iter_mut().zip(noise.iter()) {
                                    *rv = aug * (*rv) + (1.0 - aug) * (*nv);
                                }
                            }
                            cond_audio_rows.extend_from_slice(&r);
                        }
                    }
                    ref_cursor += rt as f64;
                }
                H3RefKind::Video | H3RefKind::VideoAudio => {
                    let rt = blk.ref_audio_t;
                    let vt = blk.latent_t;
                    let (r_frame, r_w_low, r_w_high) = frame_grid(blk.latent_h, blk.latent_w);
                    if rt > 0 {
                        let na = rt * 2;
                        segments.push((row, row + na, H3SegKind::RefAudio));
                        push_audio_grid(&mut pos, rt, ref_cursor, r_w_low, r_w_high);
                        row += na;
                        if let Some(ref alat) = blk.audio_latent {
                            let mut r = pack_audio(alat, rt);
                            if cond.audio_cond_noise_aug < 1.0 {
                                let aug = cond.audio_cond_noise_aug;
                                let noise =
                                    pytorch_cpu_randn_f32(cond.seed.wrapping_add(1), r.len());
                                for (rv, nv) in r.iter_mut().zip(noise.iter()) {
                                    *rv = aug * (*rv) + (1.0 - aug) * (*nv);
                                }
                            }
                            cond_audio_rows.extend_from_slice(&r);
                        }
                    }
                    let hp = ((blk.latent_h + 1) / 2).max(1);
                    let wp = ((blk.latent_w + 1) / 2).max(1);
                    let nv = vt * r_frame.len();
                    let mut full_pos = Vec::with_capacity(nv);
                    push_video_grid(&mut full_pos, vt, &r_frame, ref_cursor);
                    let raw_rows_opt = blk
                        .video_latent
                        .as_ref()
                        .map(|vlat| patchify_video_padded(vlat, vt, blk.latent_h, blk.latent_w));
                    let keep_opt =
                        select_codec_opsd_keep_tokens(blk, raw_rows_opt.as_deref(), vt, hp, wp);
                    let full_rows_opt = raw_rows_opt.map(|mut r| {
                        if cond.visual_cond_noise_aug < 1.0 {
                            let aug = cond.visual_cond_noise_aug;
                            let noise = pytorch_cpu_randn_f32(cond.seed, r.len());
                            for (rv, nv) in r.iter_mut().zip(noise.iter()) {
                                *rv = aug * (*rv) + (1.0 - aug) * (*nv);
                            }
                        }
                        r
                    });
                    if let Some(keep) = keep_opt {
                        let nk = keep.len();
                        segments.push((row, row + nk, H3SegKind::RefImg));
                        for &idx in &keep {
                            pos.push(full_pos[idx]);
                        }
                        if let Some(ref fr) = full_rows_opt {
                            for &idx in &keep {
                                cond_video_rows.extend_from_slice(
                                    &fr[idx * VIDEO_PATCH_DIM..(idx + 1) * VIDEO_PATCH_DIM],
                                );
                            }
                        }
                        row += nk;
                    } else {
                        segments.push((row, row + nv, H3SegKind::RefImg));
                        pos.extend_from_slice(&full_pos);
                        if let Some(ref fr) = full_rows_opt {
                            cond_video_rows.extend_from_slice(fr);
                        }
                        row += nv;
                    }
                    ref_cursor += (rt as f64).max(video_t_spans_sum(vt));
                }
            }
        }
    }

    // 3. Target Audio then Target Video
    let target_audio_start = row;
    let target_audio_rows = aud_t * 2;
    if aud_t > 0 {
        segments.push((row, row + target_audio_rows, H3SegKind::Audio));
        push_audio_grid(&mut pos, aud_t, target_cursor, w_low, w_high);
        row += target_audio_rows;
    }

    let target_video_start = row;
    let target_video_rows = vid_t * frame_rows;
    segments.push((row, row + target_video_rows, H3SegKind::Video));
    push_video_grid(&mut pos, vid_t, &frame, target_cursor);
    row += target_video_rows;

    let seq_len = row;
    let mut cos_tab = vec![0.0f32; seq_len * ROT_PAIRS];
    let mut sin_tab = vec![0.0f32; seq_len * ROT_PAIRS];
    for s in 0..seq_len {
        let p_f32 = [pos[s][0] as f32, pos[s][1] as f32, pos[s][2] as f32];
        for ax in 0..3 {
            for f in 0..16 {
                let ang = p_f32[ax] * inv_freq[f];
                let c = bf16::from_f32(ang.cos()).to_f32();
                let sn = bf16::from_f32(ang.sin()).to_f32();
                let idx = ax * 16 + f;
                cos_tab[s * ROT_PAIRS + idx] = c;
                sin_tab[s * ROT_PAIRS + idx] = sn;
            }
        }
    }

    let pooled_video_mask = cond.denoise_mask.and_then(|m| {
        pool_video_mask_rows(
            m,
            vid_t,
            cond.denoise_mask_h,
            cond.denoise_mask_w,
            lat_h_pad,
            lat_w_pad,
        )
    });
    let pooled_audio_mask = cond
        .audio_denoise_mask
        .and_then(|m| pool_audio_mask_rows(m, aud_t));

    let total_video_embed_rows = (cond_video_rows.len() / VIDEO_PATCH_DIM) + target_video_rows;
    let total_audio_embed_rows = (cond_audio_rows.len() / AUDIO_CHANNELS) + target_audio_rows;

    let mut rt_segs = Vec::with_capacity(segments.len());
    for &(a, b, k) in &segments {
        let rk = match k {
            H3SegKind::Text => SegmentKind::TextSink,
            H3SegKind::Cond | H3SegKind::CondAudio | H3SegKind::RefImg | H3SegKind::RefAudio => {
                SegmentKind::ConditioningRef
            }
            H3SegKind::Audio => SegmentKind::Audio1D { frames: b - a },
            H3SegKind::Video => SegmentKind::Video3D {
                t: vid_t,
                h: lat_h_pad / 2,
                w: lat_w_pad / 2,
            },
        };
        rt_segs.push(SequenceSegment {
            start: a,
            end: b,
            mod_id: k.mod_tag(),
            kind: rk,
        });
    }

    PackedGeometry {
        seq_len,
        total_video_embed_rows,
        total_audio_embed_rows,
        target_audio_rows,
        target_video_rows,
        target_audio_start,
        target_video_start,
        segments,
        cos_tab,
        sin_tab,
        cond_video_rows,
        cond_audio_rows,
        pooled_video_mask,
        pooled_audio_mask,
        layout: SequenceLayout {
            seq_len,
            segments: rt_segs,
        },
    }
}

/// Computes `(unique_t, block_seg_ids, final_seg_ids)` for one `PackedGeometry` at `(sigma_v, sigma_a)`,
/// matching `MiniMaxH3Model._forward` (`minimax/model.py:741-815`).
fn build_step_seg_ids_and_unique_t(
    geo: &PackedGeometry,
    token_tags: &[i64],
    sigma_v: f32,
    sigma_a: f32,
    vis_aug: f32,
    aud_aug: f32,
) -> (Vec<f32>, Vec<i32>, Vec<i32>) {
    let t_v = 1.0 - sigma_v;
    let t_a = 1.0 - sigma_a;
    let mut seg_t = [0.0f32; 7];
    seg_t[H3SegKind::Text as usize] = t_v;
    seg_t[H3SegKind::Video as usize] = t_v;
    seg_t[H3SegKind::Audio as usize] = t_a;
    seg_t[H3SegKind::Cond as usize] = t_v.max(vis_aug);
    seg_t[H3SegKind::RefImg as usize] = t_v.max(vis_aug);
    seg_t[H3SegKind::CondAudio as usize] = t_a.max(aud_aug);
    seg_t[H3SegKind::RefAudio as usize] = t_a.max(aud_aug);

    let t_pin_v = t_v.max(VISUAL_COND_TIMESTEP);
    let t_pin_a = t_a.max(AUDIO_COND_TIMESTEP);

    let mut video_rows_t: Option<Vec<f32>> = None;
    if let Some(ref m) = geo.pooled_video_mask {
        let rows: Vec<f32> = m
            .iter()
            .map(|&mv| (1.0 - mv * sigma_v).min(t_pin_v))
            .collect();
        let first = rows[0];
        if rows.iter().all(|&x| x.to_bits() == first.to_bits()) {
            seg_t[H3SegKind::Video as usize] = first;
        } else {
            video_rows_t = Some(rows);
        }
    }

    let mut audio_rows_t: Option<Vec<f32>> = None;
    if let Some(ref m) = geo.pooled_audio_mask {
        let rows: Vec<f32> = m
            .iter()
            .map(|&mv| (1.0 - mv * sigma_a).min(t_pin_a))
            .collect();
        let first = rows[0];
        if rows.iter().all(|&x| x.to_bits() == first.to_bits()) {
            seg_t[H3SegKind::Audio as usize] = first;
        } else {
            audio_rows_t = Some(rows);
        }
    }

    // Collect sorted `unique_t` from active segments only (avoids evaluating unused audio AdaLN row on MiniMax-H3-Image)
    let mut t_set: Vec<f32> = Vec::with_capacity(geo.segments.len() + 4);
    if geo.segments.is_empty() {
        t_set.push(t_v);
    }
    for &(_, _, k) in &geo.segments {
        t_set.push(seg_t[k as usize]);
    }
    if let Some(ref vr) = video_rows_t {
        t_set.extend_from_slice(vr);
    }
    if let Some(ref ar) = audio_rows_t {
        t_set.extend_from_slice(ar);
    }
    t_set.sort_by(|a, b| a.total_cmp(b));
    t_set.dedup_by(|a, b| a.to_bits() == b.to_bits());

    let mut t_map = BTreeMap::new();
    for (idx, &tv) in t_set.iter().enumerate() {
        t_map.insert(tv.to_bits(), idx as i32);
    }

    let mut seg_ids = vec![0i32; geo.seq_len];
    for &(a, b, k) in &geo.segments {
        let row_base = t_map[&seg_t[k as usize].to_bits()] * 3;
        match k {
            H3SegKind::Text => {
                for pos in a..b {
                    let tag = token_tags.get(pos - a).copied().unwrap_or(1) as i32;
                    seg_ids[pos] = row_base + tag;
                }
            }
            H3SegKind::Video if video_rows_t.is_some() => {
                let vr = video_rows_t.as_ref().unwrap();
                for (off, &tv) in vr.iter().enumerate() {
                    seg_ids[a + off] = t_map[&tv.to_bits()] * 3 + k.mod_tag();
                }
            }
            H3SegKind::Audio if audio_rows_t.is_some() => {
                let ar = audio_rows_t.as_ref().unwrap();
                for (off, &tv) in ar.iter().enumerate() {
                    seg_ids[a + off] = t_map[&tv.to_bits()] * 3 + k.mod_tag();
                }
            }
            _ => {
                let id = row_base + k.mod_tag();
                for s in &mut seg_ids[a..b] {
                    *s = id;
                }
            }
        }
    }

    // FinalLayer uses t_slot directly (`0 .. unique_t.len() - 1`) without `* 3 + tag`
    let mut final_seg_ids = vec![0i32; geo.target_video_rows + geo.target_audio_rows];
    if let Some(ref vr) = video_rows_t {
        for (i, &tv) in vr.iter().enumerate() {
            final_seg_ids[i] = t_map[&tv.to_bits()];
        }
    } else {
        let vid_slot = t_map[&seg_t[H3SegKind::Video as usize].to_bits()];
        for x in &mut final_seg_ids[0..geo.target_video_rows] {
            *x = vid_slot;
        }
    }
    if let Some(ref ar) = audio_rows_t {
        for (i, &tv) in ar.iter().enumerate() {
            final_seg_ids[geo.target_video_rows + i] = t_map[&tv.to_bits()];
        }
    } else if geo.target_audio_rows > 0 {
        let aud_slot = t_map[&seg_t[H3SegKind::Audio as usize].to_bits()];
        for x in &mut final_seg_ids[geo.target_video_rows..] {
            *x = aud_slot;
        }
    }

    (t_set, seg_ids, final_seg_ids)
}

pub fn latent_pixel_starts(latent_t: usize) -> Vec<f64> {
    let mut starts = Vec::with_capacity(latent_t + 1);
    starts.push(0.0);
    let mut acc = 0.0;
    for k in 0..latent_t {
        acc += FRAME_PER_TOKEN[k % 5];
        starts.push(acc);
    }
    starts
}

/// Exact match to `MiniMaxH3Model._window_payload` (`model_base.py:2339-2384`) + mask slicing!
pub fn crop_conditioning_for_window(
    cond: &H3Conditioning,
    win: &PreparedMultimodalWindow,
    vid_total: usize,
    aud_total: usize,
) -> H3Conditioning {
    crop_window(cond.into(), win, vid_total, aud_total).into_owned()
}

/// `crop_conditioning_for_window` without the copies: a reference the window leaves
/// whole is borrowed from `cond`.
fn crop_window<'a>(
    cond: H3CondView<'a>,
    win: &PreparedMultimodalWindow,
    vid_total: usize,
    aud_total: usize,
) -> H3WindowCond<'a> {
    let starts = latent_pixel_starts(vid_total);
    let first = win.video_indices[0];
    let last = *win.video_indices.last().unwrap();
    let mut origin = starts[first];
    if win.causal_anchor.is_some() {
        origin -= FRAME_PER_TOKEN[0];
    }
    let a0 = win.audio_indices.first().copied().unwrap_or(0);
    let a1 = win.audio_indices.last().map(|&x| x + 1).unwrap_or(0);

    let mut keyframes = Vec::new();
    for kf in cond.keyframes {
        let f = kf.resolved_frame_index;
        if let Some(ref vlat) = kf.video_latent {
            let vt = kf.vt;
            let guide_starts = latent_pixel_starts(vt);
            let chunks: Vec<usize> = (0..vt)
                .step_by(5)
                .filter(|&g| {
                    f + guide_starts[g] < starts[last + 1]
                        && f + guide_starts[(g + 5).min(vt)] > starts[first]
                })
                .collect();
            if !chunks.is_empty() {
                let c0 = chunks[0];
                let c1 = (chunks[chunks.len() - 1] + 5).min(vt);
                let indices: Vec<usize> = (c0..c1).collect();
                let sliced = ContextWindowScheduler::slice_5d_temporal(
                    vlat,
                    VIDEO_CHANNELS,
                    vt,
                    kf.lat_h * kf.lat_w,
                    &indices,
                );
                keyframes.push(H3Keyframe {
                    resolved_frame_index: f + guide_starts[c0] - origin,
                    video_latent: Some(sliced),
                    vt: c1 - c0,
                    lat_h: kf.lat_h,
                    lat_w: kf.lat_w,
                    audio_latent: None,
                    rt: 0,
                });
            }
        }
        if let Some(ref alat) = kf.audio_latent {
            let t = FRAME_RESCALE * f;
            let j0 = ((a0 as f64 - t).ceil().max(0.0)) as usize;
            let j1 = (((a1 as f64 - t).ceil().max(0.0)) as usize).min(kf.rt);
            if j1 > j0 {
                let indices: Vec<usize> = (j0..j1).collect();
                let sliced = ContextWindowScheduler::slice_4d_last(
                    alat,
                    AUDIO_CHANNELS * 2,
                    kf.rt,
                    &indices,
                );
                keyframes.push(H3Keyframe {
                    resolved_frame_index: (t + j0 as f64 - a0 as f64) / FRAME_RESCALE,
                    video_latent: None,
                    vt: 0,
                    lat_h: 0,
                    lat_w: 0,
                    audio_latent: Some(sliced),
                    rt: j1 - j0,
                });
            }
        }
    }

    let mut refs = Vec::with_capacity(cond.refs.len());
    let mut owned_bytes = keyframes.iter().map(H3Keyframe::host_bytes).sum::<usize>();
    for blk in cond.refs.iter() {
        if matches!(blk.kind, H3RefKind::Video | H3RefKind::VideoAudio) && blk.latent_t == vid_total
        {
            let sliced_v = blk.video_latent.as_ref().map(|vlat| {
                ContextWindowScheduler::slice_5d_temporal(
                    vlat,
                    VIDEO_CHANNELS,
                    blk.latent_t,
                    blk.latent_h * blk.latent_w,
                    &win.eval_video_indices,
                )
            });
            let (sliced_a, new_rt) = if blk.ref_audio_t > 0 && a1 > a0 {
                let end_a = a1.min(blk.ref_audio_t);
                if end_a > a0 {
                    let idxs: Vec<usize> = (a0..end_a).collect();
                    let sa = blk.audio_latent.as_ref().map(|alat| {
                        ContextWindowScheduler::slice_4d_last(
                            alat,
                            AUDIO_CHANNELS * 2,
                            blk.ref_audio_t,
                            &idxs,
                        )
                    });
                    (sa, end_a - a0)
                } else {
                    (None, 0)
                }
            } else {
                (None, 0)
            };
            let remapped_keep = blk.keep_token_indices.as_ref().map(|k_idxs| {
                let f_rows = ((blk.latent_h + 1) / 2).max(1) * ((blk.latent_w + 1) / 2).max(1);
                let mut out = Vec::new();
                for (loc_t, &glob_t) in win.eval_video_indices.iter().enumerate() {
                    let g0 = glob_t * f_rows;
                    let g1 = g0 + f_rows;
                    for &ki in k_idxs {
                        if ki >= g0 && ki < g1 {
                            out.push(loc_t * f_rows + (ki - g0));
                        }
                    }
                }
                out
            });
            let sliced = H3RefBlock {
                kind: blk.kind,
                video_latent: sliced_v,
                latent_t: win.eval_video_indices.len(),
                latent_h: blk.latent_h,
                latent_w: blk.latent_w,
                audio_latent: sliced_a,
                ref_audio_t: new_rt,
                keep_token_indices: remapped_keep,
                sparse_prune_ratio: blk.sparse_prune_ratio,
            };
            owned_bytes += sliced.host_bytes();
            refs.push(Cow::Owned(sliced));
        } else {
            refs.push(Cow::Borrowed(blk));
        }
    }

    let denoise_mask = cond.denoise_mask.map(|m| {
        ContextWindowScheduler::slice_5d_temporal(
            m,
            1,
            vid_total,
            cond.denoise_mask_h * cond.denoise_mask_w,
            &win.eval_video_indices,
        )
    });
    let audio_denoise_mask = cond.audio_denoise_mask.and_then(|m| {
        if aud_total == 0 || win.audio_indices.is_empty() {
            None
        } else if m.len() == 2 * aud_total {
            Some(ContextWindowScheduler::slice_4d_last(
                m,
                2,
                aud_total,
                &win.audio_indices,
            ))
        } else if m.len() == aud_total {
            Some(ContextWindowScheduler::slice_4d_last(
                m,
                1,
                aud_total,
                &win.audio_indices,
            ))
        } else {
            None
        }
    });

    owned_bytes += vec_host_bytes(&denoise_mask) + vec_host_bytes(&audio_denoise_mask);
    H3WindowCond {
        keyframes,
        refs,
        denoise_mask,
        audio_denoise_mask,
        whole: cond,
        _counted: crate::unified::OwnedHostCopies::counted(owned_bytes),
    }
}

// ============================================================================
// Persistent `MiniMaxH3Engine` & Dynamic / Hoisted AdaLN Evaluator
// ============================================================================

#[derive(Clone)]
pub(crate) struct DitBlockSpec {
    pub(crate) norm1_off: usize,
    pub(crate) norm2_off: usize,
    pub(crate) q_norm_off: usize,
    pub(crate) k_norm_off: usize,
    pub(crate) qkv_proj: LinearSpec,
    pub(crate) out_proj: LinearSpec,
    pub(crate) fc1: LinearSpec,
    pub(crate) fc2: LinearSpec,
}

/// Hook interface for `MiniMaxH3FunControlEngine` (`minimax_h3_fun_controlnet_union_pruned_int8_convrot`).
pub trait MiniMaxH3ControlHook: Send {
    #[allow(clippy::too_many_arguments)]
    unsafe fn on_precompute_step(
        &mut self,
        backend: &CudaBackend,
        adaln_curve: Option<(&[f32], usize, usize)>,
        unique_t: &[f32],
        h_init_bf16: *const c_void,
        seg_ids_dev: *const i32,
        cos_dev: *const f32,
        sin_dev: *const f32,
        seq_len: usize,
        cond_img_spans: &[(usize, usize)],
        audio_spans: &[(usize, usize)],
        target_video_start: usize,
        target_video_rows: usize,
        vid_t: usize,
        h_tok: usize,
        w_tok: usize,
        seq_layout: &dinkster_nn::runtime_ext::SequenceLayout,
        attn_cfg: &AttentionConfig,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    unsafe fn on_inject_after_block(
        &mut self,
        backend: &CudaBackend,
        base_block_idx: usize,
        h_bf16: *mut c_void,
        seq_len: usize,
        audio_spans: &[(usize, usize)],
        target_video_start: usize,
        vid_t: usize,
        h_tok: usize,
        w_tok: usize,
    ) -> Result<()>;
}

/// The key of the row computed for timestep `t`. Timesteps lie in `[-1, 2]`, and the offset
/// keeps the keys of neighbouring timesteps neighbours down to the lowest.
#[inline]
fn adaln_t_key(t: f32) -> u64 {
    ((t.clamp(-1.0, 2.0) * 1_000_000.0).round() as i64 + 1_000_000) as u64
}

/// Keys this close name one row. The same timestep reaches the rows through different
/// float arithmetic at admission, at warm-up and at each step, and a value at a rounding
/// boundary would otherwise miss and evaluate every layer again.
const ADALN_KEY_SLACK: u64 = 1;

/// The key `spelled` has for the timestep keyed `key`: its own, or else a neighbouring one.
fn adaln_spelled_key(spelled: &BTreeMap<u64, f32>, key: u64) -> Option<u64> {
    [key, key.wrapping_sub(ADALN_KEY_SLACK), key.wrapping_add(ADALN_KEY_SLACK)]
        .into_iter()
        .find(|near| spelled.contains_key(near))
}

struct CurveWeights {
    table: Vec<f32>,
    grid_n: usize,
    t_dim: usize,
    block_weights: Vec<(Vec<f32>, Vec<f32>)>, // 50 x ([96768, 8], [96768])
    final_weight: Vec<f32>,                   // [10752, 8]
    final_bias: Vec<f32>,                     // [10752]
}

impl CurveWeights {
    /// The checkpoint tensors a curve keeps on the host, each as `f32`.
    fn tensor_names() -> impl Iterator<Item = String> {
        let projections = (0..=NUM_LAYERS).flat_map(|i| {
            let name = projection_name(i);
            [format!("{name}.weight"), format!("{name}.bias")]
        });
        std::iter::once("adaln_t_table".to_string()).chain(projections)
    }

    /// Host bytes of the curve of the checkpoint `st`: what a call is admitted with, and
    /// what loading it must come to.
    fn host_bytes(st: &SafetensorsFile) -> Result<usize> {
        let mut bytes = 0;
        for name in Self::tensor_names() {
            bytes += st.meta(&name)?.numel() * size_of::<f32>();
        }
        Ok(bytes)
    }
}

impl HostSpec for CurveWeights {
    fn load_host(st: &SafetensorsFile, _: usize) -> Result<(Self, usize, usize)> {
        let table = st.read_f32_vec("adaln_t_table")?;
        let &[grid_n, t_dim] = st.meta("adaln_t_table")?.shape.as_slice() else {
            bail!("Expected a two-dimensional MiniMax H3 timestep table");
        };
        let block_weights: Vec<(Vec<f32>, Vec<f32>)> = (0..NUM_LAYERS)
            .into_par_iter()
            .map(|bi| -> Result<(Vec<f32>, Vec<f32>)> {
                let w = st.read_f32_vec(&format!("blocks.{bi}.adaln_proj.linear.weight"))?;
                let b = st.read_f32_vec(&format!("blocks.{bi}.adaln_proj.linear.bias"))?;
                Ok((w, b))
            })
            .collect::<Result<Vec<_>>>()?;
        let final_weight = st.read_f32_vec("final_layer.adaln_proj.linear.weight")?;
        let final_bias = st.read_f32_vec("final_layer.adaln_proj.linear.bias")?;
        let values = table.len()
            + final_weight.len()
            + final_bias.len()
            + block_weights.iter().map(|(w, b)| w.len() + b.len()).sum::<usize>();
        let bytes = values * size_of::<f32>();
        anyhow::ensure!(
            bytes == Self::host_bytes(st)?,
            "The MiniMax H3 timestep curve was read as {bytes} bytes, not the bytes its call was admitted with"
        );
        Ok((Self { table, grid_n, t_dim, block_weights, final_weight, final_bias }, bytes, 0))
    }
}

/// The `kind` of the rows a MiniMax H3 checkpoint without a timestep curve computes: for a
/// timestep, the modulation of every block and of the final layer.
const ADALN_ROWS: &str = "minimax_h3.adaln_rows";
/// Values in one row: 18 modulations a block, and the final layer's shift and scale.
const ADALN_ROW_LEN: usize = (NUM_LAYERS * 18 + 2) * HIDDEN_SIZE;

fn projection_name(i: usize) -> String {
    if i < NUM_LAYERS {
        format!("blocks.{i}.adaln_proj.linear")
    } else {
        "final_layer.adaln_proj.linear".to_string()
    }
}

/// The bytes `pack` lays out: the size of the block its weights pack into.
fn packed_bytes<T>(pack: impl FnOnce(&mut WindowBlobSink<'_>) -> Result<T>) -> Result<usize> {
    let mut layout = WindowBlobSink::measure();
    pack(&mut layout)?;
    Ok(layout.next_offset())
}

fn projection_capacities(st: &SafetensorsFile) -> Result<Vec<usize>> {
    (0..=NUM_LAYERS)
        .map(|i| packed_bytes(|b| pack_linear(st, &projection_name(i), DType::BF16, None, b)))
        .collect()
}

/// The schedule a model without a timestep curve was last told it runs.
#[derive(Default)]
struct AdalnSchedule {
    /// Its timesteps as the schedule spells them, by key. A step computes a row from this
    /// spelling, so the row does not depend on the arithmetic the step reached it by.
    spelled: BTreeMap<u64, f32>,
    /// Keeps the schedule's rows while the pool has room for them.
    plan: Option<ComputedPlan>,
}

/// What turns a timestep into the modulation of every block.
enum AdalnData {
    /// A curve the checkpoint holds, evaluated on the host at each step.
    Curve(Arc<CheckpointHost<CurveWeights>>),
    /// Rows computed through the checkpoint's projections and kept in the shared store.
    Unpruned { store: Arc<ComputedStore>, schedule: Mutex<AdalnSchedule> },
}

struct AdalnBackend {
    source: crate::DiskSourceStamp,
    data: AdalnData,
}

impl AdalnBackend {
    fn from_safetensors(st: &SafetensorsFile) -> Result<Self> {
        let data = if st.contains("adaln_t_table") {
            static HOSTS: crate::HostRegistry<CheckpointHost<CurveWeights>> = OnceLock::new();
            let host = CheckpointHost::shared(&HOSTS, st.path())?;
            host.acquire_from(st)?;
            AdalnData::Curve(host)
        } else {
            let store = ComputedStore::shared(ADALN_ROWS, st.path(), ADALN_ROW_LEN, ADALN_KEY_SLACK)?;
            AdalnData::Unpruned { store, schedule: Mutex::default() }
        };
        Ok(Self { source: crate::DiskSourceStamp::capture(st.path())?, data })
    }

    /// What keeps this model's timestep data on the host.
    fn host_owner(&self) -> Arc<dyn dinkster_hal::HostWeightOwner> {
        match &self.data {
            AdalnData::Curve(host) => host.clone(),
            AdalnData::Unpruned { store, .. } => store.clone(),
        }
    }

    fn curve(&self) -> Result<Option<Arc<HostLayout<CurveWeights>>>> {
        match &self.data {
            AdalnData::Curve(host) => host.acquire().map(Some),
            AdalnData::Unpruned { .. } => Ok(None),
        }
    }

    /// Says which timesteps the model is about to step through, and computes their rows
    /// ahead in one pass over the projections where the store allows it.
    fn prehoist(&self, backend: &Arc<CudaBackend>, t_vals: &[f32]) -> Result<()> {
        let AdalnData::Unpruned { store, schedule } = &self.data else {
            return Ok(());
        };
        let mut schedule = schedule.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // The rows of the schedule before give way before this one's are computed.
        schedule.plan = None;
        schedule.spelled = t_vals.iter().map(|&t| (adaln_t_key(t), t)).collect();
        let keys: Vec<u64> = schedule.spelled.keys().copied().collect();
        let plan = store.plan(&keys);
        let spelled = &schedule.spelled;
        store.prepare(&plan, |keys, rows| {
            let timesteps: Vec<f32> = keys.iter().map(|key| spelled[key]).collect();
            self.fill_rows(backend, &timesteps, rows)
        })?;
        schedule.plan = Some(plan);
        Ok(())
    }

    /// Computes the row of each of `missing`, in one batched pass (crucial for unpruned
    /// 32 GB checkpoints so the 13 GB `adaln_proj` matrices stream ONCE before
    /// `BlockStreamer` allocates resident VRAM).
    fn fill_rows(
        &self,
        backend: &Arc<CudaBackend>,
        missing: &[f32],
        rows: &mut [ComputedRow],
    ) -> Result<()> {
        self.source.verify()?;
        let st = SafetensorsFile::open(&self.source.canonical_path)?;
        let m_rows = missing.len();
        let freq_dim = 256usize;
        let half = freq_dim / 2;
        let w_in = st.read_f32_vec("time_embedder.proj_in.weight")?;
        let b_in = st.read_f32_vec("time_embedder.proj_in.bias")?;
        let w_out = st.read_f32_vec("time_embedder.proj_out.weight")?;
        let b_out = st.read_f32_vec("time_embedder.proj_out.bias")?;
        let t_dim = b_out.len();

        let mut freqs = vec![0.0f32; half];
        for i in 0..half {
            freqs[i] = (-10000.0f32.ln() * (i as f32) / (half as f32)).exp();
        }
        let mut t_emb_silu_bf16 = vec![bf16::ZERO; m_rows * t_dim];
        for (r, &tv) in missing.iter().enumerate() {
            let mut emb = vec![0.0f32; freq_dim];
            for i in 0..half {
                let ang = tv * freqs[i];
                emb[i] = ang.cos();
                emb[half + i] = ang.sin();
            }
            let mut hid = vec![0.0f32; b_in.len()];
            for o in 0..b_in.len() {
                let mut acc = b_in[o];
                let wr = &w_in[o * freq_dim..(o + 1) * freq_dim];
                for d in 0..freq_dim {
                    acc += emb[d] * wr[d];
                }
                hid[o] = acc / (1.0 + (-acc).exp());
            }
            for o in 0..t_dim {
                let mut acc = b_out[o];
                let wr = &w_out[o * hid.len()..(o + 1) * hid.len()];
                for d in 0..hid.len() {
                    acc += hid[d] * wr[d];
                }
                let te_bf = bf16::from_f32(acc).to_f32();
                t_emb_silu_bf16[r * t_dim + o] = bf16::from_f32(te_bf / (1.0 + (-te_bf).exp()));
            }
        }

        if crate::lane_tap::enabled() {
            let tensor = crate::lane_tap::numbered("t-emb-silu");
            crate::lane_tap::note(
                "time-rows",
                &format!(
                    "\"tensor\": \"{tensor}\", \"t\": {}",
                    crate::lane_tap::json_f32(missing)
                ),
            )?;
            crate::lane_tap::full(
                &tensor,
                "bf16",
                &[m_rows, t_dim],
                bytemuck::cast_slice(t_emb_silu_bf16.as_slice()),
            )?;
            for (name, values) in [
                ("time_embedder.proj_in.weight", &w_in),
                ("time_embedder.proj_in.bias", &b_in),
                ("time_embedder.proj_out.weight", &w_out),
                ("time_embedder.proj_out.bias", &b_out),
            ] {
                crate::lane_tap::note(
                    "weight",
                    &format!(
                        "\"tensor\": \"{name}\", \"role\": \"used\", \"dtype\": \"f32\", \"elements\": {}, \"checksum\": {}",
                        values.len(),
                        crate::lane_tap::checksum(bytemuck::cast_slice(values.as_slice())),
                    ),
                )?;
            }
        }

        let out_dim = 18 * HIDDEN_SIZE;
        let align = |x: usize| (x + 255) & !255;
        let off_te = 0usize;
        let off_out_bf16 = align(off_te + m_rows * t_dim * 2);
        let off_out_f32 = align(off_out_bf16 + m_rows * out_dim * 2);
        let off_qi8 = align(off_out_f32 + m_rows * out_dim * 4);
        let off_rsc = align(off_qi8 + m_rows * t_dim);
        let off_ci32 = align(off_rsc + m_rows * 4);
        let off_act = align(off_ci32 + (m_rows * out_dim * 4).max(48 << 20));
        let ws_bytes = align(off_act + m_rows * (3 * t_dim + out_dim) * 2 + 4096);

        let caps = projection_capacities(&st)?;
        let ws = ManagedWorkspace::with_bytes(backend, ws_bytes)?;
        let stream = backend.compute_stream();
        ws.copy_from_host_async(off_te, bytemuck::cast_slice(&t_emb_silu_bf16), stream)?;

        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
            row_scales: ws.ptr_offset(off_rsc) as *mut f32,
            c_i32: ws.ptr_offset(off_ci32) as *mut i32,
            act_buf: ws.ptr_offset(off_act),
        };

        let fout_dim = 2 * HIDDEN_SIZE;
        let mut project = |bi: usize, spec: &LinearSpec, base, be: &CudaBackend| -> Result<()> {
            let cols = if bi < NUM_LAYERS { out_dim } else { fout_dim };
            // A timestep's row must not depend on which other timesteps are computed with
            // it: a schedule computes many at once and a step only its own. The quantized
            // product is exact in integers whatever the number of rows. The library that
            // multiplies any other projection picks its kernel from the number of rows, and
            // the kernels round differently, so those run one row at a time.
            let together = match spec.encoding {
                dinkster_nn::LinearEncoding::Int8ConvRot { .. } => m_rows,
                _ => 1,
            };
            unsafe {
                for row in (0..m_rows).step_by(together) {
                    exec_linear(
                        be,
                        spec,
                        base,
                        ws.ptr_offset(off_te + row * t_dim * 2),
                        together,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(off_out_bf16 + row * cols * 2),
                        &scratch,
                    )?;
                }
                dinkster_kernels::dk_cast_bf16_to_f32(
                    ws.ptr_offset(off_out_bf16),
                    ws.ptr_offset(off_out_f32) as *mut f32,
                    (m_rows * cols) as i64,
                    stream,
                );
            }
            let raw = ws.download_vec::<f32>(off_out_f32, m_rows * cols)?;
            // A row is every block's projection and then the final layer's.
            for (r, row) in rows.iter_mut().enumerate() {
                row[bi * out_dim..][..cols].copy_from_slice(&raw[r * cols..(r + 1) * cols]);
            }
            Ok(())
        };
        for range in crate::host_layout::staging_ranges(backend, &caps) {
            let (specs, mut weights) = BlockStreamer::build_streaming_from_checkpoint_range(
                backend,
                st.path(),
                "minimax_h3.adaln_projections",
                &caps,
                range.start,
                range.end,
                0,
                |st, i, sw| pack_linear(st, &projection_name(i), DType::BF16, None, sw),
            )
            .context("Failed to load the MiniMax H3 adaln_proj weights")?;
            weights.run_all(None, |i, base, be| project(range.start + i, &specs[i], base, be))?;
            backend.sync_all()?;
        }
        drop(ws);
        Ok(())
    }

    /// Evaluates `block_mods` (`[NUM_LAYERS, 6, 3 * M, HIDDEN_SIZE]`) and `final_mods` (`[2 (shift, scale), M, HIDDEN_SIZE]`)
    /// for arbitrary `unique_t` (`len = M`).
    fn eval_step_mods(
        &self,
        backend: &Arc<CudaBackend>,
        unique_t: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let m = unique_t.len();
        let num_segs = 3 * m;
        let block_mod_stride = 6 * num_segs * HIDDEN_SIZE;
        let mut block_mods = vec![0.0f32; NUM_LAYERS * block_mod_stride];
        let mut final_mods = vec![0.0f32; 2 * m * HIDDEN_SIZE]; // [shift (m * D), scale (m * D)]

        match &self.data {
            AdalnData::Curve(host) => {
                let curve = host.acquire()?;
                let CurveWeights {
                    table,
                    grid_n,
                    t_dim,
                    block_weights,
                    final_weight,
                    final_bias,
                } = &curve.spec;
                let td = *t_dim;
                let gn = *grid_n;
                let mut t_emb = vec![0.0f32; m * td];
                for (r, &tv) in unique_t.iter().enumerate() {
                    let pos = tv.clamp(0.0, 1.0) * (gn - 1) as f32;
                    let i0 = (pos.floor() as usize).min(gn - 2);
                    let frac = pos - i0 as f32;
                    for d in 0..td {
                        let v0 = table[i0 * td + d];
                        let v1 = table[(i0 + 1) * td + d];
                        t_emb[r * td + d] = v0 + frac * (v1 - v0);
                    }
                }

                block_mods
                    .par_chunks_mut(block_mod_stride)
                    .enumerate()
                    .for_each(|(bi, dst_blk)| {
                        let (w, b) = &block_weights[bi];
                        let out_dim = b.len(); // 18 * 5376
                        let mut raw_row = vec![0.0f32; out_dim];
                        for t_slot in 0..m {
                            let te = &t_emb[t_slot * td..(t_slot + 1) * td];
                            for o in 0..out_dim {
                                let mut acc = b[o];
                                let wr = &w[o * td..(o + 1) * td];
                                for d in 0..td {
                                    acc += te[d] * wr[d];
                                }
                                raw_row[o] = acc;
                            }
                            for mod_tag in 0..3 {
                                let seg = t_slot * 3 + mod_tag;
                                for param_idx in 0..6 {
                                    let src_off = (mod_tag * 6 + param_idx) * HIDDEN_SIZE;
                                    let dst_off = (param_idx * num_segs + seg) * HIDDEN_SIZE;
                                    dst_blk[dst_off..dst_off + HIDDEN_SIZE]
                                        .copy_from_slice(&raw_row[src_off..src_off + HIDDEN_SIZE]);
                                }
                            }
                        }
                    });

                let fout_dim = final_bias.len(); // 2 * 5376
                let mut f_row = vec![0.0f32; fout_dim];
                for t_slot in 0..m {
                    let te = &t_emb[t_slot * td..(t_slot + 1) * td];
                    for o in 0..fout_dim {
                        let mut acc = final_bias[o];
                        let wr = &final_weight[o * td..(o + 1) * td];
                        for d in 0..td {
                            acc += te[d] * wr[d];
                        }
                        f_row[o] = acc;
                    }
                    final_mods[t_slot * HIDDEN_SIZE..(t_slot + 1) * HIDDEN_SIZE]
                        .copy_from_slice(&f_row[0..HIDDEN_SIZE]);
                    final_mods[(m + t_slot) * HIDDEN_SIZE..(m + t_slot + 1) * HIDDEN_SIZE]
                        .copy_from_slice(&f_row[HIDDEN_SIZE..2 * HIDDEN_SIZE]);
                }
            }
            AdalnData::Unpruned { store, schedule } => {
                // This step's timesteps, as the schedule spells them.
                let wanted: Vec<f32> = {
                    let schedule = schedule.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    let spelled = &schedule.spelled;
                    let spell = |&t: &f32| {
                        adaln_spelled_key(spelled, adaln_t_key(t)).map_or(t, |key| spelled[&key])
                    };
                    unique_t.iter().map(spell).collect()
                };
                let keys: Vec<u64> = wanted.iter().map(|&t| adaln_t_key(t)).collect();
                // The store keeps the rows through assembly: the pool can ask for memory
                // while the projection pass allocates its own workspace.
                let computed = store.rows(&keys, |missing, rows| {
                    let timestep = |key| wanted[keys.iter().position(|k| k == key).unwrap()];
                    let timesteps: Vec<f32> = missing.iter().map(timestep).collect();
                    self.fill_rows(backend, &timesteps, rows)
                })?;
                let out_dim = 18 * HIDDEN_SIZE;
                for (t_slot, row) in computed.iter().enumerate() {
                    let (b_raw, f_raw) = row.split_at(NUM_LAYERS * out_dim);
                    for bi in 0..NUM_LAYERS {
                        let dst_blk =
                            &mut block_mods[bi * block_mod_stride..(bi + 1) * block_mod_stride];
                        let src_row = &b_raw[bi * out_dim..(bi + 1) * out_dim];
                        for mod_tag in 0..3 {
                            let seg = t_slot * 3 + mod_tag;
                            for param_idx in 0..6 {
                                let src_off = (mod_tag * 6 + param_idx) * HIDDEN_SIZE;
                                let dst_off = (param_idx * num_segs + seg) * HIDDEN_SIZE;
                                dst_blk[dst_off..dst_off + HIDDEN_SIZE]
                                    .copy_from_slice(&src_row[src_off..src_off + HIDDEN_SIZE]);
                            }
                        }
                    }
                    final_mods[t_slot * HIDDEN_SIZE..(t_slot + 1) * HIDDEN_SIZE]
                        .copy_from_slice(&f_raw[0..HIDDEN_SIZE]);
                    final_mods[(m + t_slot) * HIDDEN_SIZE..(m + t_slot + 1) * HIDDEN_SIZE]
                        .copy_from_slice(&f_raw[HIDDEN_SIZE..2 * HIDDEN_SIZE]);
                }
            }
        }
        Ok((block_mods, final_mods))
    }
}

/// The norm weights and the four projections of a token refiner block.
type RefinerBlock = (usize, usize, usize, usize, LinearSpec, LinearSpec, LinearSpec, LinearSpec);

/// Packs the text projection and the token refiner.
fn pack_refiner(
    st: &SafetensorsFile,
    sw: &mut impl BlobSink,
) -> Result<(LinearSpec, Vec<RefinerBlock>, usize)> {
    let cond_proj = pack_linear(st, "condition_proj", DType::BF16, None, sw)?;
    let mut ref_blocks = Vec::with_capacity(REFINER_LAYERS);
    for i in 0..REFINER_LAYERS {
        let pfx = format!("token_refiner.blocks.{i}");
        let n1 = sw.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm1.weight"))?);
        let n2 = sw.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm2.weight"))?);
        let qn = sw.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.q_norm.weight"))?);
        let kn = sw.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.k_norm.weight"))?);
        let qkv = pack_linear(st, &format!("{pfx}.attn.qkv_proj"), DType::BF16, None, sw)?;
        let out_p = pack_linear(st, &format!("{pfx}.attn.out_proj"), DType::BF16, None, sw)?;
        let fc1 = pack_linear(st, &format!("{pfx}.mlp.fc1"), DType::BF16, None, sw)?;
        let fc2 = pack_linear(st, &format!("{pfx}.mlp.fc2"), DType::BF16, None, sw)?;
        ref_blocks.push((n1, n2, qn, kn, qkv, out_p, fc1, fc2));
    }
    let final_norm_off = sw.push_aligned(&st.read_bf16_bytes("token_refiner.final_norm.weight")?);
    Ok((cond_proj, ref_blocks, final_norm_off))
}

fn token_refiner_capacity(st: &SafetensorsFile) -> Result<usize> {
    packed_bytes(|b| pack_refiner(st, b))
}

/// Releases the projection and token refiner before the denoiser needs the device memory.
fn run_hoisted_token_refiner(
    backend: &Arc<CudaBackend>,
    st: &SafetensorsFile,
    lora_hooks: Vec<AdapterHookSpec>,
    qwen_hidden: &[f32],
    text_len: usize,
) -> Result<Vec<u8>> {
    if text_len == 0 || text_len.checked_mul(TEXT_DIM) != Some(qwen_hidden.len()) {
        bail!(
            "MiniMax H3 requires nonempty text shaped [{text_len}, {TEXT_DIM}], got {} values",
            qwen_hidden.len()
        );
    }
    backend.bind_thread();
    let ref_cap = token_refiner_capacity(st)?;
    let _refiner_lock = ExecutionContext::guard_ephemeral_stage(backend, ref_cap);
    let (mut packed, mut weights) = BlockStreamer::build_streaming_from_checkpoint(
        backend,
        st.path(),
        "minimax_h3.token_refiner",
        &[ref_cap],
        0,
        |st, _, sw| pack_refiner(st, sw),
    )
    .context("Failed to load the MiniMax H3 token refiner")?;
    let (cond_proj, ref_blocks, final_norm_off) = packed.pop().unwrap();
    let stream = backend.compute_stream();

    // Hook site 0 is `condition_proj`; block i's four linears are sites 1 + 4 i onwards.
    let (bypass_hooks, merge_hooks): (Vec<AdapterHookSpec>, Vec<AdapterHookSpec>) =
        lora_hooks.into_iter().partition(|h| h.force_bypass);
    if !merge_hooks.is_empty() && weights.in_weight_arena() {
        let mut ref_sites = vec![StaticLoraLayerSite {
            block_idx: 0,
            checkpoint_prefix: "condition_proj".to_string(),
            spec: cond_proj.clone(),
        }];
        for (i, (_, _, _, _, qkv, out_p, fc1, fc2)) in ref_blocks.iter().enumerate() {
            for (name, spec) in [
                ("attn.qkv_proj", qkv),
                ("attn.out_proj", out_p),
                ("mlp.fc1", fc1),
                ("mlp.fc2", fc2),
            ] {
                ref_sites.push(StaticLoraLayerSite {
                    block_idx: 0,
                    checkpoint_prefix: format!("token_refiner.blocks.{i}.{name}"),
                    spec: spec.clone(),
                });
            }
        }
        weights.register_static_lora_sites(ref_sites);
        weights.apply_static_lora_merge(
            Some(StaticLoraStorageMode::OnArrival),
            &merge_hooks,
            None,
        )?;
    }
    let hook_rt = if bypass_hooks.is_empty() {
        None
    } else {
        let mut targets = vec![LayerTargetDesc::single(
            "condition_proj".to_string(),
            "condition_proj".to_string(),
            cond_proj.in_features,
            cond_proj.out_features,
            false,
        )];
        for (i, (_, _, _, _, qkv, out_p, fc1, fc2)) in ref_blocks.iter().enumerate() {
            for (name, spec) in [
                ("attn.qkv_proj", qkv),
                ("attn.out_proj", out_p),
                ("mlp.fc1", fc1),
                ("mlp.fc2", fc2),
            ] {
                let id = format!("token_refiner.blocks.{i}.{name}");
                targets.push(LayerTargetDesc::single(
                    id.clone(),
                    id,
                    spec.in_features,
                    spec.out_features,
                    false,
                ));
            }
        }
        AdapterHookRuntime::compile(backend, bypass_hooks, &targets)?
    };

    let align = |x: usize| (x + 255) & !255;
    let off_in_f32 = 0usize;
    let off_in_bf16 = align(off_in_f32 + text_len * TEXT_DIM * 4);
    let off_h = align(off_in_bf16 + text_len * TEXT_DIM * 2);
    let off_qkv = align(off_h + text_len * HIDDEN_SIZE * 2);
    let off_attn = align(off_qkv + text_len * FFN_FC1_OUT * 2);
    let off_qi8 = align(off_attn + text_len * ATTN_INNER * 2);
    let off_rsc = align(off_qi8 + text_len * FFN_HIDDEN);
    let off_ci32 = align(off_rsc + text_len * 4);
    let off_act = align(off_ci32 + (text_len * FFN_FC1_OUT * 4).max(32 << 20));
    // With adapter hooks: a hooked linear's activated input, its output before it joins the
    // residual stream, and the adapters' rank-space product.
    let off_lora_x = align(off_act + text_len * (FFN_HIDDEN + HIDDEN_SIZE) * 2 + 4096);
    let off_lora_y = align(off_lora_x + text_len * FFN_HIDDEN * 2);
    let off_lora_mid = align(off_lora_y + text_len * HIDDEN_SIZE * 2);
    let total_ws = match &hook_rt {
        Some(rt) => align(off_lora_mid + rt.scratch_bytes_for_rows(text_len)),
        None => off_lora_x,
    };

    let ws = ManagedWorkspace::with_bytes(backend, total_ws)?;
    ws.upload_slice(off_in_f32, qwen_hidden, stream)?;

    let scratch = LinearScratch {
        q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
        row_scales: ws.ptr_offset(off_rsc) as *mut f32,
        c_i32: ws.ptr_offset(off_ci32) as *mut i32,
        act_buf: ws.ptr_offset(off_act),
    };

    weights.run_all(None, |_, blob_ptr, _| {
        unsafe {
            let h = ws.ptr_offset(off_h);
            // One of the refiner's linears; `into_h` adds its output into the residual stream.
            // With an adapter active at `site` the input is activated first, the adapter
            // writes its product, and the linear adds its own output to it before rounding.
            let linear = |spec: &LinearSpec,
                          x: *const c_void,
                          act: InputAct,
                          act_w: *const c_void,
                          site: usize,
                          out: *mut c_void,
                          into_h: bool|
             -> Result<()> {
                let Some(rt) = hook_rt.as_ref().filter(|rt| rt.has_active_site_idx(site)) else {
                    let (epilogue, residual) = if into_h {
                        (EpilogueMode::AddResidual, h)
                    } else {
                        (EpilogueMode::None, std::ptr::null_mut())
                    };
                    return exec_linear(
                        backend,
                        spec,
                        blob_ptr,
                        x,
                        text_len,
                        DType::BF16,
                        act,
                        act_w,
                        NORM_EPS,
                        epilogue,
                        residual,
                        std::ptr::null(),
                        std::ptr::null(),
                        out,
                        &scratch,
                    );
                };
                let k = spec.in_features;
                let xa = ws.ptr_offset(off_lora_x);
                let x_in = match act {
                    InputAct::None => x,
                    InputAct::RmsNorm => {
                        dk_rms_norm_bf16(x, act_w, xa, text_len as i64, k as i64, NORM_EPS, 0, stream);
                        xa as *const c_void
                    }
                    InputAct::SwiGlu => {
                        dk_swiglu_bf16(x, xa, text_len as i64, k as i64, stream);
                        xa as *const c_void
                    }
                    InputAct::GeluTanh => bail!("the token refiner has no GELU input"),
                };
                let dst = if into_h { ws.ptr_offset(off_lora_y) } else { out };
                let epilogue = rt.write_site_idx_bf16(
                    site,
                    x_in,
                    dst,
                    ws.ptr_offset(off_lora_mid),
                    1,
                    text_len,
                    std::ptr::null(),
                    false,
                )?;
                exec_linear(
                    backend,
                    spec,
                    blob_ptr,
                    x_in,
                    text_len,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    epilogue,
                    dst,
                    std::ptr::null(),
                    std::ptr::null(),
                    dst,
                    &scratch,
                )?;
                if into_h {
                    dinkster_kernels::dk_add_inplace_bf16(
                        h,
                        dst,
                        (text_len * spec.out_features) as i64,
                        stream,
                    );
                }
                Ok(())
            };

            dk_cast_f32_to_bf16(
                ws.ptr_offset(off_in_f32) as *const f32,
                ws.ptr_offset(off_in_bf16),
                (text_len * TEXT_DIM) as i64,
                stream,
            );
            linear(
                &cond_proj,
                ws.ptr_offset(off_in_bf16),
                InputAct::None,
                std::ptr::null(),
                0,
                h,
                false,
            )?;

            let base_u8 = blob_ptr as *const u8;
            for (i, (n1, n2, qn, kn, qkv, out_p, fc1, fc2)) in ref_blocks.iter().enumerate() {
                let site = 1 + 4 * i;
                linear(
                    qkv,
                    h,
                    InputAct::RmsNorm,
                    base_u8.add(*n1) as *const c_void,
                    site,
                    ws.ptr_offset(off_qkv),
                    false,
                )?;
                let q_ptr = ws.ptr_offset(off_qkv);
                let k_ptr = (q_ptr as *mut u8).add(ATTN_INNER * 2) as *mut c_void;
                let v_ptr = (q_ptr as *const u8).add(2 * ATTN_INNER * 2) as *const c_void;

                dk_qk_rms_rope_split_half_bf16(
                    q_ptr,
                    QKV_DIM as i64,
                    k_ptr,
                    QKV_DIM as i64,
                    base_u8.add(*qn) as *const c_void,
                    base_u8.add(*kn) as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    text_len as i64,
                    NUM_HEADS as i32,
                    NUM_HEADS as i32,
                    HEAD_DIM as i32,
                    0,
                    NORM_EPS,
                    0,
                    stream,
                );

                {
                    let _exact_attn = dinkster_kernels::AttentionStepGuard::new(
                        dinkster_kernels::AttentionPrecisionPolicy::AutoExact,
                        0,
                        1,
                    );
                    flash_attn_bf16_checked(
                        q_ptr,
                        text_len * QKV_DIM,
                        QKV_DIM,
                        k_ptr,
                        text_len * QKV_DIM,
                        QKV_DIM,
                        v_ptr,
                        text_len * QKV_DIM,
                        QKV_DIM,
                        ws.ptr_offset(off_attn),
                        1,
                        text_len,
                        text_len,
                        NUM_HEADS,
                        NUM_HEADS,
                        HEAD_DIM,
                        false,
                        stream,
                    )?;
                }

                linear(
                    out_p,
                    ws.ptr_offset(off_attn),
                    InputAct::None,
                    std::ptr::null(),
                    site + 1,
                    h,
                    true,
                )?;
                linear(
                    fc1,
                    h,
                    InputAct::RmsNorm,
                    base_u8.add(*n2) as *const c_void,
                    site + 2,
                    ws.ptr_offset(off_qkv),
                    false,
                )?;
                linear(
                    fc2,
                    ws.ptr_offset(off_qkv),
                    InputAct::SwiGlu,
                    std::ptr::null(),
                    site + 3,
                    h,
                    true,
                )?;
            }

            dk_rms_norm_bf16(
                ws.ptr_offset(off_h),
                base_u8.add(final_norm_off) as *const c_void,
                ws.ptr_offset(off_h),
                text_len as i64,
                HIDDEN_SIZE as i64,
                NORM_EPS,
                0,
                stream,
            );
        }
        Ok(())
    })?;

    let out_bf16 = ws.download_vec::<u8>(off_h, text_len * HIDDEN_SIZE * 2)?;
    backend.sync_all()?;
    drop(weights);
    drop(ws);
    backend.sync_all()?;
    Ok(out_bf16)
}

/// Where each piece of a pass's scratch memory is in the model's workspace.
///
/// A block's buffers are laid over one another where one is dead before the other is
/// written, because every byte the workspace holds is a byte weights cannot be streamed
/// through:
/// - `off_norm` is `off_attn`: a normalized state is read for the last time by the
///   projection that follows it, before attention writes its output or after the output
///   projection has read it.
/// - `off_io_f32`, the embedding and final-layer buffers, lies in the QKV region, which
///   holds nothing outside a block.
/// - The output projection's and the MLP's temporaries lie in the QKV region behind the
///   MLP tile's first projection (`off_mlp_out`), which is dead once attention has run.
/// - With `seq_q_in_scratch`, the int8 input of a projection of a whole sequence lies in
///   scratch that is idle while it runs (`seq_scratch`), and `off_qi8` holds a tile of the
///   MLP's only.
pub(crate) struct WorkspaceLayout {
    pub(crate) cap_s_len: usize,
    pub(crate) max_t_slots: usize,
    pub(crate) max_hook_rank: usize,
    pub(crate) mlp_tile_m: usize,
    pub(crate) off_h: usize,
    pub(crate) off_norm: usize,
    pub(crate) off_qkv: usize,
    pub(crate) off_attn: usize,
    /// `[mlp_tile_m, HIDDEN_SIZE]` in the QKV region, behind `[mlp_tile_m, FFN_FC1_OUT]`.
    pub(crate) off_mlp_out: usize,
    pub(crate) off_seg_ids: usize,
    pub(crate) off_cos: usize,
    pub(crate) off_sin: usize,
    pub(crate) off_step_mods: usize,
    pub(crate) off_final_mods: usize,
    pub(crate) off_final_seg: usize,
    pub(crate) off_qi8: usize,
    pub(crate) off_rsc: usize,
    pub(crate) off_ci32: usize,
    pub(crate) off_act: usize,
    pub(crate) off_io_f32: usize,
    pub(crate) off_hook_mid: usize,
    pub(crate) max_embed_rows: usize,
    /// Both projections of a whole sequence are int8, which need no activation scratch of
    /// their own while they quantize their input.
    pub(crate) seq_q_in_scratch: bool,
    pub(crate) total_ws: usize,
}

impl WorkspaceLayout {
    /// Scratch for the QKV projection and for the output projection of `s_len` rows. The
    /// first quantizes its input into the activation scratch, which nothing else uses
    /// then; the second runs when attention has read Q, K and V, and its result, its
    /// temporaries and its int8 input take their place.
    pub(crate) unsafe fn seq_scratch(
        &self,
        ws: &dinkster_hal::VmmAllocation,
        s_len: usize,
    ) -> (LinearScratch, LinearScratch) {
        let base = |q_act_i8: *mut i8, act_buf: *mut c_void| LinearScratch {
            q_act_i8,
            row_scales: ws.ptr_offset(self.off_rsc) as *mut f32,
            c_i32: ws.ptr_offset(self.off_ci32) as *mut i32,
            act_buf,
        };
        let qkv = ws.ptr_offset(self.off_qkv) as *mut u8;
        let h_bytes = (s_len * HIDDEN_SIZE * 2 + 255) & !255;
        let (act, qi8) = (
            ws.ptr_offset(self.off_act),
            ws.ptr_offset(self.off_qi8) as *mut i8,
        );
        if self.seq_q_in_scratch {
            (
                base(act as *mut i8, act),
                base(qkv.add(2 * h_bytes) as *mut i8, qkv.add(h_bytes) as *mut c_void),
            )
        } else {
            (base(qi8, act), base(qi8, qkv.add(h_bytes) as *mut c_void))
        }
    }

    /// The layout for a shape: the one that runs the MLP over all rows at once, or the one
    /// that runs it in tiles of rows where the device is small for the first.
    pub(crate) fn plan(
        backend: &CudaBackend,
        cap_s_len: usize,
        max_embed_rows: usize,
        max_t_slots: usize,
        max_hook_rank: usize,
        max_out_proj_dim: usize,
        attn_cfg: &AttentionConfig,
        seq_input_copy: bool,
    ) -> Self {
        let with_tile = |mlp_tile_m: usize| {
            Self::plan_with_tile(
                cap_s_len,
                max_embed_rows,
                max_t_slots,
                max_hook_rank,
                max_out_proj_dim,
                attn_cfg,
                mlp_tile_m,
                seq_input_copy,
            )
        };
        let whole = with_tile(cap_s_len);
        let tile_m = 3072.max(MLP_TILE_M);
        if tile_m >= cap_s_len {
            return whole;
        }
        let tiled = with_tile(tile_m);
        if ManagedWorkspace::pick(backend, &[whole.total_ws, tiled.total_ws]) == 0 {
            whole
        } else {
            tiled
        }
    }

    fn plan_with_tile(
        cap_s_len: usize,
        max_embed_rows: usize,
        max_t_slots: usize,
        max_hook_rank: usize,
        max_out_proj_dim: usize,
        attn_cfg: &AttentionConfig,
        mlp_tile_m: usize,
        seq_input_copy: bool,
    ) -> Self {
        let align = |x: usize| (x + 255) & !255;
        let hook_rank = max_hook_rank.max(64);
        let max_k = FFN_HIDDEN;
        let _ = attn_cfg;
        let cutlass_or_cublas_bytes = if has_cutlass_int8() {
            32 << 20
        } else {
            (cap_s_len * QKV_DIM).max(mlp_tile_m * FFN_FC1_OUT) * 4
        };
        let shared_scratch_bytes = cutlass_or_cublas_bytes;
        let out_p_dim = max_out_proj_dim.max(VIDEO_PATCH_DIM);
        // Embedding rows in and out as f32, and the final layer's input and output.
        let io_f32_bytes = (max_embed_rows * HIDDEN_SIZE * 4).max(max_embed_rows * out_p_dim * 4)
            + max_embed_rows * out_p_dim * 4;
        let mlp_out_rel = align(mlp_tile_m * FFN_FC1_OUT * 2);
        let qkv_region_bytes = (cap_s_len * QKV_DIM * 2)
            .max(mlp_out_rel + mlp_tile_m * HIDDEN_SIZE * 2)
            .max(io_f32_bytes);
        let block_mod_stride = 6 * (3 * max_t_slots) * HIDDEN_SIZE;

        let off_h = 0usize;
        let off_qkv = align(off_h + cap_s_len * HIDDEN_SIZE * 2);
        let off_mlp_out = off_qkv + mlp_out_rel;
        let off_io_f32 = off_qkv;
        let off_attn = align(off_qkv + qkv_region_bytes);
        let off_norm = off_attn;
        let off_seg_ids = align(off_attn + cap_s_len * ATTN_INNER * 2);
        let off_cos = align(off_seg_ids + cap_s_len * 4);
        let off_sin = align(off_cos + cap_s_len * ROT_PAIRS * 4);
        let off_step_mods = align(off_sin + cap_s_len * ROT_PAIRS * 4);
        let off_final_mods = align(off_step_mods + NUM_LAYERS * block_mod_stride * 4);
        let off_final_seg = align(off_final_mods + 2 * max_t_slots * HIDDEN_SIZE * 4);
        let off_qi8 = align(off_final_seg + cap_s_len * 4);
        // One projection's input rows as int8: all rows of the widest input a whole
        // sequence is projected from, or a tile of rows of the MLP's.
        let seq_q_in_scratch = !seq_input_copy;
        let seq_q_bytes = if seq_q_in_scratch {
            0
        } else {
            cap_s_len * ATTN_INNER
        };
        let off_rsc = align(off_qi8 + seq_q_bytes.max(mlp_tile_m * max_k) + 4096);
        let off_ci32 = align(off_rsc + cap_s_len.max(mlp_tile_m) * 4);
        let off_act = align(off_ci32 + shared_scratch_bytes);
        // An MLP tile's activation and its output before the residual, and the latents a
        // pass is given, which are staged here before they are embedded. An encoding that
        // rescales its input before it multiplies keeps the rescaled rows here too, all of a
        // sequence's for the QKV projection.
        let seq_copy_bytes = if seq_input_copy {
            cap_s_len * HIDDEN_SIZE * 2
        } else {
            // The QKV projection's int8 input.
            cap_s_len * HIDDEN_SIZE
        };
        let off_hook_mid = align(
            off_act
                + (mlp_tile_m * (max_k + HIDDEN_SIZE) * 2)
                    .max(2 * max_embed_rows * out_p_dim * 4)
                    .max(seq_copy_bytes)
                + 4096,
        );
        let total_ws = align(off_hook_mid + cap_s_len * hook_rank * 2);

        Self {
            cap_s_len,
            max_t_slots,
            max_hook_rank: hook_rank,
            mlp_tile_m,
            off_h,
            off_norm,
            off_qkv,
            off_attn,
            off_mlp_out,
            off_seg_ids,
            off_cos,
            off_sin,
            off_step_mods,
            off_final_mods,
            off_final_seg,
            off_qi8,
            off_rsc,
            off_ci32,
            off_act,
            off_io_f32,
            off_hook_mid,
            max_embed_rows,
            seq_q_in_scratch,
            total_ws,
        }
    }
}

/// Where a windowed pass keeps each window's state between blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowStatePlacement {
    None,
    Device,
    Host,
}

/// Where a pass of the denoiser ran: its weights, and the layout of its scratch memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H3Placement {
    pub weights: dinkster_nn::WeightPlacement,
    pub workspace_bytes: usize,
    /// Rows the workspace is laid out for.
    pub sequence_rows: usize,
    /// Rows the MLP runs at once; fewer than `sequence_rows` when it runs in tiles.
    pub mlp_tile_rows: usize,
    pub window_state: WindowStatePlacement,
}

enum WindowStateStorage {
    Vmm {
        buf: ManagedWorkspace,
    },
    HostPinned {
        slots: Vec<AccountedHostBuffer>,
    },
}

fn h3_cond_fingerprint(
    text_len: usize,
    vid_t: usize,
    orig_h: usize,
    orig_w: usize,
    aud_t: usize,
    cond: H3CondView<'_>,
) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    let key = |v: &Option<Vec<f32>>| v.as_deref().map(crate::conditioning_key);
    (text_len, vid_t, orig_h, orig_w, aud_t).hash(&mut h);
    cond.seed.hash(&mut h);
    cond.visual_cond_noise_aug.to_bits().hash(&mut h);
    cond.audio_cond_noise_aug.to_bits().hash(&mut h);
    cond.spatial_tile_view.hash(&mut h);
    cond.keyframes.len().hash(&mut h);
    for kf in cond.keyframes {
        kf.resolved_frame_index.to_bits().hash(&mut h);
        (kf.vt, kf.lat_h, kf.lat_w, kf.rt).hash(&mut h);
        key(&kf.video_latent).hash(&mut h);
        key(&kf.audio_latent).hash(&mut h);
    }
    cond.refs.len().hash(&mut h);
    for r in cond.refs.iter() {
        (r.kind as u8).hash(&mut h);
        (r.latent_t, r.latent_h, r.latent_w, r.ref_audio_t).hash(&mut h);
        r.sparse_prune_ratio.map(f32::to_bits).hash(&mut h);
        r.keep_token_indices.hash(&mut h);
        key(&r.video_latent).hash(&mut h);
        key(&r.audio_latent).hash(&mut h);
    }
    (cond.denoise_mask_h, cond.denoise_mask_w).hash(&mut h);
    cond.denoise_mask.map(crate::conditioning_key).hash(&mut h);
    cond.audio_denoise_mask.map(crate::conditioning_key).hash(&mut h);
    h.finish()
}

/// Pure single-step conditioning payload passed into `MiniMaxH3Model` via `DiffusionVelocityModel` / `CFGGuider`.
pub struct MiniMaxH3Cond<'a> {
    pub refined_text_bf16: &'a [u8],
    pub token_tags: &'a [i64],
    pub vid_t: usize,
    pub lat_h: usize,
    pub lat_w: usize,
    pub aud_t: usize,
    pub conditioning: &'a H3Conditioning,
    pub context_windows: Option<&'a ContextWindowConfig>,
    pub spatial_window_layers: &'a [WindowPlanLayer],
    pub attn: &'a AttentionConfig,
}

/// Pure 50-layer MiniMax H3 Joint Audio-Video & MiniMax-H3-Image DiT velocity predictor, cleanly decoupled from
/// `dinkster_samplers::CFGGuider`, schedulers, and `EasyCache`/`LazyCache`.
pub struct MiniMaxH3Model {
    backend: Arc<CudaBackend>,
    ckpt_path: PathBuf,
    lora_path: Option<PathBuf>,
    lora_strength: f32,
    inv_freq: Vec<f32>,
    adaln: AdalnBackend,
    parked: bool,
    v_patch_spec: LinearSpec,
    a_patch_spec: Option<LinearSpec>,
    final_norm_off: usize,
    v_out_spec: LinearSpec,
    a_out_spec: Option<LinearSpec>,
    pdd_steps: usize,
    pdd_sigmas: Option<Vec<f32>>,
    active_sample_sigmas: Option<Vec<f32>>,
    block_range: (usize, usize),
    specs: Vec<DitBlockSpec>,
    streamer: BlockStreamer,
    hook_targets: Vec<LayerTargetDesc>,
    hook_rt: Option<AdapterHookRuntime>,
    active_sample_max_sigma: Option<f32>,
    ws: ManagedWorkspace,
    wsl: WorkspaceLayout,
    win_storage: Option<WindowStateStorage>,
    prewarmed_s_lens: Vec<usize>,
    cached_geo: Option<(u64, PackedGeometry)>,
    cached_rope_uploaded_key: Option<u64>,
    ext_in_ev: GpuEvent,
    ext_out_ev: GpuEvent,
    load_s: f64,
    control_hooks: Vec<*mut dyn MiniMaxH3ControlHook>,
}

unsafe impl Send for MiniMaxH3Model {}
unsafe impl Sync for MiniMaxH3Model {}

/// Per-lane input descriptor for single-pass multi-batch (`B >= 2`, e.g. CFG `cond + uncond`
/// or multi-seed batching) evaluation through `MiniMaxH3Model::forward_batched_velocity_with_context`.
pub struct H3BatchLaneInput<'a> {
    pub refined_text_bf16: &'a [u8],
    pub token_tags: &'a [i64],
    pub video_x: &'a [f32],
    pub audio_carried: &'a [f32],
    pub vid_t: usize,
    pub orig_h: usize,
    pub orig_w: usize,
    pub aud_t: usize,
    pub cond: &'a H3Conditioning,
}

/// Backwards-compatible alias preserving `MiniMaxH3Engine` callers.
pub type MiniMaxH3Engine = MiniMaxH3Model;

/// The first and last layers: the patch projections, the final norm and the outputs.
type HeadSpecs = (LinearSpec, Option<LinearSpec>, usize, LinearSpec, Option<LinearSpec>);

/// Packs the layers that run before the first block and after the last.
fn pack_head(st: &SafetensorsFile, b: &mut impl BlobSink) -> Result<HeadSpecs> {
    let v_patch = pack_linear(st, "video_patch_proj", DType::F32, None, b)?;
    let a_patch = if st.contains("audio_patch_proj.weight") {
        Some(pack_linear(st, "audio_patch_proj", DType::F32, None, b)?)
    } else {
        None
    };
    let final_norm = b.push_aligned(&st.read_bf16_bytes("final_layer.norm.weight")?);
    let v_out = pack_linear(st, "final_layer.video_out", DType::F32, None, b)?;
    let a_out = if st.contains("final_layer.audio_out.weight") {
        Some(pack_linear(st, "final_layer.audio_out", DType::F32, None, b)?)
    } else {
        None
    };
    Ok((v_patch, a_patch, final_norm, v_out, a_out))
}

fn head_capacity(st: &SafetensorsFile) -> Result<usize> {
    packed_bytes(|b| pack_head(st, b))
}

const BLOCK_LINEARS: [&str; 4] = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];

/// Packs block `i`, with `lora` merged into its weights when one is given.
fn pack_block(
    st: &SafetensorsFile,
    i: usize,
    lora: Option<(&LoraArchive, &GpuLoraMerger)>,
    b: &mut impl BlobSink,
) -> Result<DitBlockSpec> {
    let pfx = format!("blocks.{i}");
    let norm1_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm1.weight"))?);
    let norm2_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm2.weight"))?);
    let q_norm_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.q_norm.weight"))?);
    let k_norm_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.k_norm.weight"))?);
    let qkv_proj = pack_linear(st, &format!("{pfx}.attn.qkv_proj"), DType::BF16, lora, b)?;
    let out_proj = pack_linear(st, &format!("{pfx}.attn.out_proj"), DType::BF16, lora, b)?;
    let fc1 = pack_linear(st, &format!("{pfx}.mlp.fc1"), DType::BF16, lora, b)?;
    let fc2 = pack_linear(st, &format!("{pfx}.mlp.fc2"), DType::BF16, lora, b)?;
    Ok(DitBlockSpec { norm1_off, norm2_off, q_norm_off, k_norm_off, qkv_proj, out_proj, fc1, fc2 })
}

/// A pack-time adapter can change the stored layout. Arena adapters are applied later.
fn block_layout<'a>(
    st: &'a SafetensorsFile,
    lora: Option<(&'a LoraArchive, &'a GpuLoraMerger)>,
) -> impl Iterator<Item = Result<(usize, DitBlockSpec)>> + 'a {
    (0..NUM_LAYERS).map(move |i| {
        let mut layout = WindowBlobSink::measure();
        let block = pack_block(st, i, lora, &mut layout)?;
        Ok((layout.next_offset(), block))
    })
}

fn block_capacities(
    st: &SafetensorsFile,
    lora: Option<(&LoraArchive, &GpuLoraMerger)>,
) -> Result<Vec<usize>> {
    block_layout(st, lora).map(|entry| entry.map(|(bytes, _)| bytes)).collect()
}

enum VelocityBuffers<'a> {
    Host(&'a [f32], &'a [f32]),
    Device {
        video: *const c_void,
        audio: *const c_void,
        input: DType,
        out_video: *mut c_void,
        out_audio: *mut c_void,
        output: DType,
    },
}

impl MiniMaxH3Model {
    pub(crate) fn replica_source(&self) -> Option<&crate::DiskSourceStamp> {
        (self.lora_path.is_none() && self.hook_rt.as_ref().is_none_or(AdapterHookRuntime::from_arrival_plan)
            && self.control_hooks.is_empty())
            .then_some(&self.adaln.source)
    }

    pub(crate) fn factor_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        self.streamer.factor_owner().into_iter()
            .chain(self.hook_rt.as_ref().and_then(AdapterHookRuntime::factor_owner)).collect()
    }

    pub(crate) fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        let mut owners: Vec<Arc<dyn dinkster_hal::HostWeightOwner>> = vec![self.adaln.host_owner()];
        for host in self.streamer.host_weight_owners() {
            owners.push(host);
        }
        owners
    }

    /// The host layout of the checkpoint at `path` run with `adapters`, with nothing on a
    /// device, and the timestep rows a call that samples `schedule` computes. With it,
    /// from the same opening, what a sequence split does if its ranks round by the rows
    /// each holds.
    pub fn host_demand(
        path: &Path,
        adapters: &[PathBuf],
        schedule: Option<SampleSchedule>,
    ) -> Result<(HostDemand, Option<crate::unified::ShareRounding>)> {
        use crate::host_layout::mapped_blocks;
        let st = SafetensorsFile::open(path)?;
        let family = crate::unified::DiffusionFamilyKind::MiniMaxH3;
        let by_share = crate::unified::ShareRounding::of(&st, family)?;
        let archives = adapters.iter().map(|p| LoraArchive::open(p, 1.0)).collect::<Result<Vec<_>>>()?;
        let mut matched = vec![false; archives.len()];
        let mut ranks = Vec::with_capacity(archives.len());
        let mut add = |layout: &mut AdapterFactorLayout, key: &str, spec: &LinearSpec, merge| -> Result<()> {
            ranks.clear();
            for (archive, found) in archives.iter().zip(&mut matched) {
                if let Some(pair) = archive.get_pair(key)? {
                    anyhow::ensure!((pair.in_features, pair.out_features) == (spec.in_features, spec.out_features),
                        "Incompatible LoRA dimensions for {key}");
                    *found = true;
                    ranks.push(pair.rank);
                }
            }
            layout.add_site(spec.in_features, spec.out_features, &ranks, merge);
            Ok(())
        };
        let mut denoiser = AdapterFactorLayout::default();
        let mut caps = Vec::with_capacity(NUM_LAYERS + 2);
        for (i, entry) in block_layout(&st, None).enumerate() {
            let (bytes, block) = entry?;
            caps.push(bytes);
            if !archives.is_empty() {
                let linears = [block.qkv_proj, block.out_proj, block.fc1, block.fc2];
                for (name, spec) in BLOCK_LINEARS.into_iter().zip(linears) {
                    let site = StaticLoraLayerSite { block_idx: i, checkpoint_prefix: format!("blocks.{i}.{name}"), spec };
                    add(&mut denoiser, &site.checkpoint_prefix, &site.spec, site.modified_span().is_some())?;
                }
            }
        }
        let streamed = mapped_blocks(&caps);
        let largest = mapped_blocks(&[*caps.iter().max().context("Empty denoiser")?]);
        caps.push(head_capacity(&st)?);
        // A new prompt loads a separate bypass blob while the denoiser is resident.
        let mut refiner = AdapterFactorLayout::default();
        caps.push(packed_bytes(|b| {
            let (condition, blocks, _) = pack_refiner(&st, b)?;
            add(&mut refiner, "condition_proj", &condition, false)?;
            for (i, (_, _, _, _, qkv, out, fc1, fc2)) in blocks.iter().enumerate() {
                for (name, spec) in BLOCK_LINEARS.into_iter().zip([qkv, out, fc1, fc2]) {
                    add(&mut refiner, &format!("token_refiner.blocks.{i}.{name}"), spec, false)?;
                }
            }
            Ok(())
        })?);
        anyhow::ensure!(matched.into_iter().all(|found| found), "No supported MiniMax H3 LoRA pairs");
        let mut demand = HostDemand {
            total: mapped_blocks(&caps) + dinkster_safetensors::OpenFileReadAhead::host_capacity(),
            streamed,
            largest,
            factors: denoiser.mapped_bytes() + refiner.mapped_bytes(),
            ..Default::default()
        };
        if st.contains("adaln_t_table") {
            demand.total += CurveWeights::host_bytes(&st)?;
            return Ok((demand, by_share));
        }
        // Without a curve the model computes a row for each timestep of the schedule,
        // reading its projections once for the rows the store lacks.
        let projections = projection_capacities(&st)?;
        let largest = projections.iter().copied().max().unwrap();
        let keys = match schedule {
            Some(schedule) => {
                Self::schedule_keys(schedule.steps, SamplerKind::from_name(schedule.sampler)?)?
            }
            None => Vec::new(),
        };
        demand.computed.push(ComputedDemand {
            kind: ADALN_ROWS,
            source: crate::DiskSourceStamp::capture(path)?,
            keys,
            row_bytes: ADALN_ROW_LEN * size_of::<f32>(),
            staging: (mapped_blocks(&projections), mapped_blocks(&[largest])),
        });
        Ok((demand, by_share))
    }

    pub(crate) fn active_timesteps(sigmas: &[f32], substeps: &[f32]) -> Vec<f32> {
        let evaluations: Vec<_> = sigmas.iter().chain(substeps).copied()
            .filter(|&s| s > 1e-6).collect();
        Self::expand_sigmas_to_adaln_t_vals(&evaluations)
    }

    /// The keys of the rows a sampler asks for over `steps` steps.
    fn schedule_keys(steps: usize, sampler: SamplerKind) -> Result<Vec<u64>> {
        let sigmas = simple_sample_schedule(steps, sampler)?;
        let guider = CFGGuider { sampler, ..Default::default() };
        let mut keys: Vec<_> = Self::active_timesteps(&sigmas, &guider.substep_sigmas(&sigmas))
            .into_iter().map(adaln_t_key).collect();
        keys.sort_unstable();
        keys.dedup();
        Ok(keys)
    }

    /// Loads a MiniMax H3 checkpoint (+ optional LoRA), reserving workspace for up to `init_cap_s_len` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        backend: &Arc<CudaBackend>,
        dit_ckpt: impl AsRef<Path>,
        lora_ckpt: Option<&Path>,
        lora_strength: f32,
        init_cap_s_len: usize,
        init_max_embed_rows: usize,
        init_max_t_slots: usize,
        attn_cfg: &AttentionConfig,
        prehoist_t_vals: Option<&[f32]>,
        extra_vmm_headroom_bytes: usize,
    ) -> Result<Self> {
        let t_load0 = Instant::now();
        backend.bind_thread();
        let ckpt_path = dit_ckpt.as_ref().to_path_buf();
        let st = SafetensorsFile::open(&ckpt_path)?;
        Self::load_from_st(
            backend,
            &st,
            ckpt_path,
            lora_ckpt,
            lora_strength,
            init_cap_s_len,
            init_max_embed_rows,
            init_max_t_slots,
            attn_cfg,
            prehoist_t_vals,
            extra_vmm_headroom_bytes,
            t_load0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_st(
        backend: &Arc<CudaBackend>,
        st: &SafetensorsFile,
        ckpt_path: PathBuf,
        lora_ckpt: Option<&Path>,
        lora_strength: f32,
        init_cap_s_len: usize,
        init_max_embed_rows: usize,
        init_max_t_slots: usize,
        attn_cfg: &AttentionConfig,
        prehoist_t_vals: Option<&[f32]>,
        // Unused: the model keeps no headroom, and a workspace asks the pool when it grows.
        _extra_vmm_headroom_bytes: usize,
        t_load0: Instant,
    ) -> Result<Self> {
        backend.bind_thread();
        let adaln = AdalnBackend::from_safetensors(st)?;
        if let Some(t_vals) = prehoist_t_vals {
            adaln.prehoist(backend, t_vals)?;
        }

        let (head_specs, head) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            &ckpt_path,
            "minimax_h3.dit_head",
            &[head_capacity(st)?],
            0,
            |st_file, _, sw| pack_head(st_file, sw),
        )
        .context("Failed to load the MiniMax H3 first and last layers")?;
        let (v_patch_spec, a_patch_spec, final_norm_off, v_out_spec, a_out_spec) =
            head_specs.into_iter().next().unwrap();
        let pdd_steps = (v_out_spec.out_features / VIDEO_PATCH_DIM).max(1);
        let pdd_sigmas = parse_h3_pdd_sigmas(st);

        let inv_freq = st.read_f32_vec("rope.inv_freq")?;
        let wsl = WorkspaceLayout::plan(
            backend,
            init_cap_s_len.max(1024),
            init_max_embed_rows.max(1024),
            init_max_t_slots.max(4),
            256,
            v_out_spec.out_features,
            attn_cfg,
            true,
        );
        // The workspace takes its memory at the first forward pass, sized for the shape in
        // hand; the capacities given at load are only a first layout.
        let ws = ManagedWorkspace::new(backend);

        // A reloadable INT8 model keeps its checkpoint backing. Other formats may need
        // a different packed layout when a LoRA is attached (notably GGUF).
        let arena_lora = lora_ckpt.filter(|_| {
            BlockStreamer::uses_weight_arena(backend)
                && (0..NUM_LAYERS).all(|i| {
                    BLOCK_LINEARS.iter().all(|name| {
                        matches!(
                            st.module_quant_spec(&format!("blocks.{i}.{name}")),
                            Ok(dinkster_safetensors::QuantSpec::Int8Tensorwise { .. })
                        )
                    })
                })
        });
        let lora_archive = lora_ckpt
            .filter(|_| arena_lora.is_none())
            .map(|path| LoraArchive::open(path, lora_strength))
            .transpose()?;
        let merger = lora_archive.as_ref()
            .map(|_| GpuLoraMerger::new(backend, 1024 << 20))
            .transpose()?;
        let lora_opt = lora_archive.as_ref().zip(merger.as_ref());
        let block_caps = block_capacities(st, lora_opt)?;
        let (specs, mut streamer) = if lora_opt.is_none() {
            BlockStreamer::build_streaming_from_checkpoint(
                backend,
                &ckpt_path,
                "minimax_h3.dit_blocks",
                &block_caps,
                0,
                |st_file, i, sw| pack_block(st_file, i, None, sw),
            )
            .context("Failed to stream-build MiniMax H3 DiT blocks")?
        } else {
            BlockStreamer::build_streaming_with_caps(
                backend,
                &block_caps,
                0,
                |i, sw| {
                    backend.bind_thread();
                    pack_block(st, i, lora_opt, sw)
                },
                |i| {
                    backend.bind_thread();
                    let mut b = BlobBuilder::with_capacity(block_caps[i]);
                    let sp = pack_block(st, i, lora_opt, &mut b)?;
                    Ok((sp, b.finish_vec()))
                },
            )
            .context("Failed to stream-build MiniMax H3 DiT blocks")?
        };
        if let Some(mg) = &merger {
            mg.sync()?;
        }
        drop(merger);

        if streamer.in_weight_arena() {
            let mut static_sites = Vec::with_capacity(NUM_LAYERS * 4);
            for (bi, sp) in specs.iter().enumerate() {
                let linears = [&sp.qkv_proj, &sp.out_proj, &sp.fc1, &sp.fc2];
                for (name, lspec) in BLOCK_LINEARS.into_iter().zip(linears) {
                    static_sites.push(StaticLoraLayerSite {
                        block_idx: bi,
                        checkpoint_prefix: format!("blocks.{bi}.{name}"),
                        spec: lspec.clone(),
                    });
                }
            }
            streamer.register_static_lora_sites(static_sites);
        }
        if let Some(path) = arena_lora {
            let mut hook = AdapterHookSpec::new_bypass(path, lora_strength);
            hook.force_bypass = false;
            // Keep the base checkpoint shareable instead of staging a second model in RAM.
            streamer.apply_static_lora_merge(
                Some(StaticLoraStorageMode::OnArrival),
                &[hook],
                Some(&ckpt_path),
            )?;
        }

        let mut hook_targets = Vec::with_capacity(NUM_LAYERS * 4);
        for bi in 0..NUM_LAYERS {
            hook_targets.push(LayerTargetDesc::single(
                format!("blk.{bi}.qkv_proj"),
                format!("blocks.{bi}.attn.qkv_proj"),
                HIDDEN_SIZE,
                QKV_DIM,
                false,
            ));
            hook_targets.push(LayerTargetDesc::single(
                format!("blk.{bi}.out_proj"),
                format!("blocks.{bi}.attn.out_proj"),
                ATTN_INNER,
                HIDDEN_SIZE,
                false,
            ));
            hook_targets.push(LayerTargetDesc::single(
                format!("blk.{bi}.fc1"),
                format!("blocks.{bi}.mlp.fc1"),
                HIDDEN_SIZE,
                FFN_FC1_OUT,
                false,
            ));
            hook_targets.push(LayerTargetDesc::single(
                format!("blk.{bi}.fc2"),
                format!("blocks.{bi}.mlp.fc2"),
                FFN_HIDDEN,
                HIDDEN_SIZE,
                false,
            ));
        }

        let ext_in_ev = GpuEvent::new_on(backend)?;
        let ext_out_ev = GpuEvent::new_on(backend)?;
        streamer.attach_stem(head);

        backend.sync_all()?;
        let load_s = t_load0.elapsed().as_secs_f64();

        Ok(Self {
            backend: Arc::clone(backend),
            ckpt_path,
            lora_path: lora_ckpt.map(Path::to_path_buf),
            lora_strength,
            inv_freq,
            adaln,
            parked: false,
            v_patch_spec,
            a_patch_spec,
            final_norm_off,
            v_out_spec,
            a_out_spec,
            pdd_steps,
            pdd_sigmas,
            active_sample_sigmas: None,
            block_range: (0, NUM_LAYERS),
            specs,
            streamer,
            hook_targets,
            hook_rt: None,
            active_sample_max_sigma: None,
            ws,
            wsl,
            win_storage: None,
            prewarmed_s_lens: Vec::new(),
            cached_geo: None,
            cached_rope_uploaded_key: None,
            ext_in_ev,
            ext_out_ev,
            load_s,
            control_hooks: Vec::new(),
        })
    }

    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }

    /// Where the last pass ran. Its output does not depend on any of this.
    pub fn placement(&self) -> H3Placement {
        H3Placement {
            weights: self.streamer.placement(),
            workspace_bytes: self.ws.mapped_bytes(),
            sequence_rows: self.wsl.cap_s_len,
            mlp_tile_rows: self.wsl.mlp_tile_m,
            window_state: match &self.win_storage {
                None => WindowStatePlacement::None,
                Some(WindowStateStorage::Vmm { .. }) => WindowStatePlacement::Device,
                Some(WindowStateStorage::HostPinned { .. }) => WindowStatePlacement::Host,
            },
        }
    }

    #[inline]
    pub fn block_range(&self) -> (usize, usize) {
        self.block_range
    }

    /// Loads a contiguous DiT block shard `start_block..end_block` onto `backend` for universal
    /// Multi-GPU Mode B (`BlockShard` / `PipelineParallel` weight splitting, including unequal
    /// ratios across heterogeneous GPUs), sharing `<= 1.0x` total host RAM across ranks.
    #[allow(clippy::too_many_arguments)]
    pub fn load_block_range(
        backend: &Arc<CudaBackend>,
        dit_ckpt: impl AsRef<Path>,
        start_block: usize,
        end_block: usize,
        init_cap_s_len: usize,
        init_max_embed_rows: usize,
        init_max_t_slots: usize,
        attn_cfg: &AttentionConfig,
        prehoist_t_vals: Option<&[f32]>,
    ) -> Result<Self> {
        let t_load0 = Instant::now();
        backend.bind_thread();
        if start_block >= end_block || end_block > NUM_LAYERS {
            bail!(
                "MiniMaxH3Model::load_block_range: invalid range {start_block}..{end_block} (NUM_LAYERS={NUM_LAYERS})"
            );
        }
        let ckpt_path = dit_ckpt.as_ref().to_path_buf();
        let st = SafetensorsFile::open(&ckpt_path)?;
        let adaln = AdalnBackend::from_safetensors(&st)?;
        if let Some(t_vals) = prehoist_t_vals {
            adaln.prehoist(backend, t_vals)?;
        }

        let (head_specs, head) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            &ckpt_path,
            "minimax_h3.dit_head",
            &[head_capacity(&st)?],
            0,
            |st_file, _, sw| pack_head(st_file, sw),
        )
        .context("Failed to load MiniMax H3 head/final layers for block shard")?;
        let (v_patch_spec, a_patch_spec, final_norm_off, v_out_spec, a_out_spec) =
            head_specs.into_iter().next().unwrap();
        let pdd_steps = (v_out_spec.out_features / VIDEO_PATCH_DIM).max(1);
        let pdd_sigmas = parse_h3_pdd_sigmas(&st);
        let inv_freq = st.read_f32_vec("rope.inv_freq")?;
        let wsl = WorkspaceLayout::plan(
            backend,
            init_cap_s_len.max(1024),
            init_max_embed_rows.max(1024),
            init_max_t_slots.max(4),
            256,
            v_out_spec.out_features,
            attn_cfg,
            true,
        );
        let ws = ManagedWorkspace::new(backend);

        let block_caps = block_capacities(&st, None)?;

        let (specs, mut streamer) = BlockStreamer::build_streaming_from_checkpoint_range(
            backend,
            &ckpt_path,
            "minimax_h3.dit_blocks",
            &block_caps,
            start_block,
            end_block,
            0,
            |st_file, i, sw| pack_block(st_file, i, None, sw),
        )
        .context("Failed to stream-build block-sharded MiniMax H3 DiT blocks")?;
        streamer.attach_stem(head);

        let ext_in_ev = GpuEvent::new_on(backend)?;
        let ext_out_ev = GpuEvent::new_on(backend)?;
        backend.sync_all()?;
        let load_s = t_load0.elapsed().as_secs_f64();

        Ok(Self {
            backend: Arc::clone(backend),
            ckpt_path,
            lora_path: None,
            lora_strength: 1.0,
            inv_freq,
            adaln,
            parked: false,
            v_patch_spec,
            a_patch_spec,
            final_norm_off,
            v_out_spec,
            a_out_spec,
            pdd_steps,
            pdd_sigmas,
            active_sample_sigmas: None,
            block_range: (start_block, end_block),
            specs,
            streamer,
            hook_targets: Vec::new(),
            hook_rt: None,
            active_sample_max_sigma: None,
            ws,
            wsl,
            win_storage: None,
            prewarmed_s_lens: Vec::new(),
            cached_geo: None,
            cached_rope_uploaded_key: None,
            ext_in_ev,
            ext_out_ev,
            load_s,
            control_hooks: Vec::new(),
        })
    }

    /// The address of the first and last layers' weights, attached as `self.streamer`'s stem.
    fn head_weights(&self) -> Result<ResidentPtrs> {
        self.streamer
            .hold_stem()?
            .context("the MiniMax H3 first and last layers are not on the device")
    }

    pub fn is_image_model(&self) -> bool {
        self.a_patch_spec.is_none()
    }

    pub(crate) fn sequence_capacity(
        &self,
        cfg: Usp2dConfig,
        text_len: usize,
        [t, h, w, audio]: [usize; 4],
        cond: &H3Conditioning,
    ) -> usize {
        let geo = build_general_packed_geometry(text_len, t, h, w, audio, cond, &self.inv_freq);
        cfg.required_large_cap_bytes(1, geo.seq_len, NUM_HEADS, NUM_HEADS, HEAD_DIM)
    }

    pub unsafe fn set_control_hooks(&mut self, hooks: Vec<*mut dyn MiniMaxH3ControlHook>) {
        let same = self.control_hooks.len() == hooks.len()
            && self
                .control_hooks
                .iter()
                .zip(hooks.iter())
                .all(|(&a, &b)| (a as *const ()) == (b as *const ()));
        self.control_hooks = hooks;
        if !same {
            self.streamer.invalidate_graphs();
        }
    }

    pub fn clear_control_hooks(&mut self) {
        if !self.control_hooks.is_empty() {
            self.control_hooks.clear();
            self.streamer.invalidate_graphs();
        }
    }

    pub fn pdd_steps(&self) -> usize {
        self.pdd_steps
    }

    pub fn pdd_sigmas(&self) -> Option<&[f32]> {
        self.pdd_sigmas.as_deref()
    }

    pub fn set_sample_sigmas(&mut self, sigmas: &[f32]) {
        self.active_sample_sigmas = Some(sigmas.to_vec());
    }

    pub fn default_sigmas(&self, steps: usize) -> Vec<f32> {
        if let Some(ref grid) = self.pdd_sigmas {
            pdd_simple_scheduler_sigmas(grid, steps)
        } else {
            simple_scheduler_sigmas(steps)
        }
    }

    fn pdd_weights8_for_sigma(&self, sigma: f32) -> [f32; 8] {
        if self.pdd_steps <= 1 {
            let mut w = [0.0f32; 8];
            w[0] = 1.0;
            return w;
        }
        let default_grid: Vec<f32>;
        let grid: &[f32] = if let Some(ref g) = self.pdd_sigmas {
            g.as_slice()
        } else {
            default_grid = simple_scheduler_sigmas(self.pdd_steps);
            default_grid.as_slice()
        };
        let sample_sigs: &[f32] = self.active_sample_sigmas.as_deref().unwrap_or(grid);
        compute_pdd_head_weights8(self.pdd_steps, grid, sample_sigs, sigma)
    }

    pub fn load_seconds(&self) -> f64 {
        self.load_s
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        let win_bytes = match &self.win_storage {
            Some(WindowStateStorage::Vmm { buf }) => buf.mapped_bytes(),
            _ => 0,
        };
        let hook_bytes = self
            .hook_rt
            .as_ref()
            .map(|h| h.exact_footprint(0).fixed_resident_bytes)
            .unwrap_or(0);
        self.streamer.mapped_vmm_bytes()
            + self.ws.mapped_bytes()
            + win_bytes
            + hook_bytes
    }

    pub fn exact_footprint(&self, scratch_override_bytes: Option<usize>) -> ExactFootprint {
        let hook_bytes = self
            .hook_rt
            .as_ref()
            .map(|h| h.exact_footprint(0).fixed_resident_bytes)
            .unwrap_or(0);
        ExactFootprint::new(
            "minimax_h3_engine",
            self.streamer.stem_caps_bytes() + hook_bytes,
            scratch_override_bytes.unwrap_or(self.wsl.total_ws),
            self.streamer.block_caps_bytes().to_vec(),
        )
    }

    /// Compiles and attaches zero-recalc dynamic/scheduled/conditioning-scoped LoRA hooks (`AdapterHookRuntime`).
    pub fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.install_hooks(hooks, false)
    }

    pub(crate) fn attach_unmerged_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.install_hooks(hooks, true)
    }

    fn install_hooks(&mut self, hooks: Vec<AdapterHookSpec>, unmerged: bool) -> Result<usize> {
        self.backend.bind_thread();
        let _ = self.backend.sync_all();
        self.hook_rt = None;
        self.prewarmed_s_lens.clear();
        self.streamer.invalidate_graphs();
        self.hook_rt = if unmerged {
            AdapterHookRuntime::compile_unmerged(&self.backend, hooks, &self.hook_targets, &self.streamer)?
        } else {
            AdapterHookRuntime::compile_paged(&self.backend, hooks, &self.hook_targets)?
        };
        if self.parked {
            if let Some(hooks) = self.hook_rt.as_mut() {
                hooks.park()?;
            }
        }
        Ok(self
            .hook_rt
            .as_ref()
            .map(|h| h.num_matched_sites())
            .unwrap_or(0))
    }

    /// Runs `forward`, one forward of this model on an explicit context, with the adapter
    /// hooks' matrices placed for it. Such a forward takes the model by shared reference
    /// and so cannot place them itself: without this it fails once hooks are attached.
    /// The matrices are held whole beside a model that is whole on its device, or its
    /// block window, and streamed beside one that streams.
    pub fn with_adapter_hooks_placed<T>(
        &mut self,
        forward: impl FnOnce(&Self) -> Result<T>,
    ) -> Result<T> {
        let pass = match self.hook_rt.as_mut() {
            Some(hooks) => hooks.begin_pass(self.streamer.streams_weights())?,
            None => None,
        };
        let out = forward(self);
        if let Some(pass) = pass {
            pass.finish()?;
        }
        out
    }

    pub fn clear_adapter_hooks(&mut self) {
        if self.hook_rt.is_some() {
            let _ = self.backend.sync_all();
            self.hook_rt = None;
            self.streamer.invalidate_graphs();
        }
    }

    pub fn update_hook_step_scales(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        if let Some(ref mut rt) = self.hook_rt {
            rt.update_step_scales(curr_sigma, max_sigma, b_lanes, lane_mult_overrides)
        } else {
            Ok(0)
        }
    }

    pub fn set_explicit_hook_strengths(
        &mut self,
        strengths: &[f32],
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        if let Some(ref mut rt) = self.hook_rt {
            rt.set_explicit_strengths(strengths, b_lanes, lane_mult_overrides)
        } else {
            Ok(0)
        }
    }

    pub fn reset_hook_schedules(&mut self) {
        if let Some(ref mut rt) = self.hook_rt {
            rt.reset_schedules();
        }
    }

    pub fn set_static_lora_merge(
        &mut self,
        mode: Option<StaticLoraStorageMode>,
        hooks: Vec<AdapterHookSpec>,
    ) -> Result<usize> {
        self.streamer
            .apply_static_lora_merge(mode, &hooks, Some(&self.ckpt_path))
    }

    pub fn clear_static_lora_merge(&mut self) -> Result<()> {
        self.streamer
            .apply_static_lora_merge(None, &[], Some(&self.ckpt_path))
            .map(|_| ())
    }

    pub(crate) fn refine_with_adapters(&self, hooks: Vec<AdapterHookSpec>, text: &[f32], len: usize) -> Result<Vec<u8>> {
        refine_minimax_h3_text_embeds_with_hooks(&self.backend, &self.ckpt_path, hooks, text, len)
    }

    /// Runs `condition_proj + token_refiner` on raw `[text_len, 5120]` Qwen3-VL embeddings, returning `[text_len, 5376]` BF16 bytes.
    pub fn refine_text_embeds(&self, qwen_hidden: &[f32], text_len: usize) -> Result<Vec<u8>> {
        refine_minimax_h3_text_embeds(
            &self.backend,
            &self.ckpt_path,
            self.lora_path.as_deref(),
            self.lora_strength,
            qwen_hidden,
            text_len,
        )
    }

    /// Runs `condition_proj + token_refiner` on a per-workflow `ExecutionContext` lane.
    pub fn refine_text_embeds_with_context(
        &self,
        ctx: &ExecutionContext,
        qwen_hidden: &[f32],
        text_len: usize,
    ) -> Result<Vec<u8>> {
        ctx.check_cancelled()?;
        refine_minimax_h3_text_embeds(
            ctx.backend(),
            &self.ckpt_path,
            self.lora_path.as_deref(),
            self.lora_strength,
            qwen_hidden,
            text_len,
        )
    }

    /// Expands sampler `sigmas` into the full set of AdaLN timesteps (`1 - sv`, `1 - sa`,
    /// clamped conditioning floors, and `0.0`) required across all denoising steps.
    pub fn expand_sigmas_to_adaln_t_vals(sigmas: &[f32]) -> Vec<f32> {
        let mut t_vals = Vec::with_capacity(sigmas.len() * 4 + 1);
        t_vals.push(0.0);
        for &s in sigmas {
            let sv = s.max(1e-6);
            let sa = time_shift_sigma(sv, SHIFT_VIDEO, SHIFT_AUDIO);
            let (tv, ta) = (1.0 - sv, 1.0 - sa);
            t_vals.extend([
                tv,
                ta,
                tv.max(VISUAL_COND_TIMESTEP),
                ta.max(AUDIO_COND_TIMESTEP),
            ]);
        }
        t_vals
    }

    /// Prehoists the AdaLN rows a sampler will ask for when it steps through `sigmas`: the
    /// video timestep `1 - sigma`, the audio timestep at the audio shift, and both clamped to
    /// the default conditioning timesteps, the same set the native sampler prehoists.
    pub fn prehoist_sigmas(&mut self, sigmas: &[f32]) -> Result<()> {
        let t_vals = Self::expand_sigmas_to_adaln_t_vals(sigmas);
        self.prehoist_timesteps(&t_vals)
    }

    pub fn prehoist_timesteps(&mut self, t_vals: &[f32]) -> Result<()> {
        self.backend.bind_thread();
        self.adaln.prehoist(&self.backend, t_vals)
    }

    pub fn leave_workspace_idle(&mut self) {
        self.ws.leave_idle();
        match &mut self.win_storage {
            Some(WindowStateStorage::Vmm { buf }) => buf.leave_idle(),
            Some(WindowStateStorage::HostPinned { .. }) => self.win_storage = None,
            None => {}
        }
    }

    fn ensure_workspace_capacity(
        &mut self,
        s_len: usize,
        embed_rows: usize,
        t_slots: usize,
        attn_cfg: &AttentionConfig,
    ) -> Result<()> {
        if !self.ws.take_active() {
            self.cached_rope_uploaded_key = None;
        }
        let req_hook_rank = self
            .hook_rt
            .as_ref()
            .map(|h| h.max_rank_sum())
            .unwrap_or(64);
        let fits = !self.ws.is_unmapped()
            && s_len <= self.wsl.cap_s_len
            && embed_rows <= self.wsl.max_embed_rows
            && t_slots <= self.wsl.max_t_slots
            && req_hook_rank <= self.wsl.max_hook_rank;
        let new_hr = req_hook_rank.max(self.wsl.max_hook_rank).max(256);
        // While weights stream the workspace follows the shape in hand; otherwise it only
        // grows.
        let streaming = self.streamer.streams_weights();
        if fits && (!streaming || s_len + 1024 > self.wsl.cap_s_len) {
            return Ok(());
        }
        let (new_s, new_e, new_t) = if streaming {
            (s_len.max(1024), embed_rows.max(1024), t_slots.max(4))
        } else {
            (
                s_len.max(self.wsl.cap_s_len).max(1024),
                embed_rows.max(self.wsl.max_embed_rows).max(1024),
                t_slots.max(self.wsl.max_t_slots).max(4),
            )
        };
        let new_wsl = WorkspaceLayout::plan(
            &self.backend,
            new_s,
            new_e,
            new_t,
            new_hr,
            self.v_out_spec.out_features,
            attn_cfg,
            self.specs.iter().any(|b| {
                [&b.qkv_proj, &b.out_proj].iter().any(|sp| {
                    !matches!(sp.encoding, dinkster_nn::LinearEncoding::Int8ConvRot { .. })
                })
            }),
        );
        // A workspace that fits the shape is replaced only when `fit` gives memory back to
        // weights that wait for it; its layout stands otherwise.
        let moved = self.ws.fit(new_wsl.total_ws)?;
        if fits && !moved {
            return Ok(());
        }
        self.backend.sync_all()?;
        self.streamer.invalidate_graphs();
        self.prewarmed_s_lens.clear();
        self.cached_rope_uploaded_key = None;
        self.wsl = new_wsl;
        Ok(())
    }

    fn ensure_prewarmed(&mut self, geo: &PackedGeometry, attn_cfg: &AttentionConfig) -> Result<()> {
        let s_len = geo.seq_len;
        if self.prewarmed_s_lens.contains(&s_len) {
            return Ok(());
        }
        let scratch = LinearScratch {
            q_act_i8: self.ws.ptr_offset(self.wsl.off_qi8) as *mut i8,
            row_scales: self.ws.ptr_offset(self.wsl.off_rsc) as *mut f32,
            c_i32: self.ws.ptr_offset(self.wsl.off_ci32) as *mut i32,
            act_buf: self.ws.ptr_offset(self.wsl.off_act),
        };
        self.streamer.govern_for_pass()?;
        let _held = self.streamer.hold_addresses();
        if let Some(dummy_blob) = self.streamer.any_block_or_slot_ptr() {
            unsafe {
                dinkster_hal::memset_async(
                    self.ws.as_mut_ptr(),
                    0,
                    self.wsl.off_seg_ids,
                    self.backend.compute_stream(),
                )?;
                let (qkv_proj_scratch, out_proj_scratch) = self.wsl.seq_scratch(&self.ws, s_len);
                prewarm_linear_exec(
                    &self.backend,
                    &self.specs[0].qkv_proj,
                    dummy_blob,
                    self.ws.ptr_offset(self.wsl.off_norm),
                    s_len,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    self.ws.ptr_offset(self.wsl.off_qkv),
                    &qkv_proj_scratch,
                )?;
                prewarm_linear_exec(
                    &self.backend,
                    &self.specs[0].out_proj,
                    dummy_blob,
                    self.ws.ptr_offset(self.wsl.off_attn),
                    s_len,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    self.ws.ptr_offset(self.wsl.off_qkv),
                    &out_proj_scratch,
                )?;
                let mut m_rem = s_len;
                while m_rem > 0 {
                    let tm = m_rem.min(self.wsl.mlp_tile_m);
                    prewarm_linear_exec(
                        &self.backend,
                        &self.specs[0].fc1,
                        dummy_blob,
                        self.ws.ptr_offset(self.wsl.off_norm),
                        tm,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        self.ws.ptr_offset(self.wsl.off_qkv),
                        &scratch,
                    )?;
                    prewarm_linear_exec(
                        &self.backend,
                        &self.specs[0].fc2,
                        dummy_blob,
                        self.ws.ptr_offset(self.wsl.off_qkv),
                        tm,
                        DType::BF16,
                        InputAct::SwiGlu,
                        std::ptr::null(),
                        self.ws.ptr_offset(self.wsl.off_norm),
                        &scratch,
                    )?;
                    // Also prewarm `InputAct::None` on `fc2` (`K = 14336`, `90 KiB` dynamic smem) so dynamically
                    // attaching bypass `adapter_hooks` (`fc2_hooked == true`) never hits default 48 KiB smem inside `CUgraph` capture!
                    prewarm_linear_exec(
                        &self.backend,
                        &self.specs[0].fc2,
                        dummy_blob,
                        self.ws.ptr_offset(self.wsl.off_qkv),
                        tm,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        self.ws.ptr_offset(self.wsl.off_norm),
                        &scratch,
                    )?;
                    m_rem -= tm;
                }
                let _ = attn_cfg;
                let q_ptr = self.ws.ptr_offset(self.wsl.off_qkv);
                let k_ptr = (q_ptr as *mut u8).add(ATTN_INNER * 2) as *mut c_void;
                let v_ptr = (q_ptr as *const u8).add(2 * ATTN_INNER * 2) as *const c_void;
                let pw_s = s_len.min(128);
                let _ = flash_attn_bf16_checked(
                    q_ptr,
                    pw_s * QKV_DIM,
                    QKV_DIM,
                    k_ptr,
                    pw_s * QKV_DIM,
                    QKV_DIM,
                    v_ptr,
                    pw_s * QKV_DIM,
                    QKV_DIM,
                    self.ws.ptr_offset(self.wsl.off_attn),
                    1,
                    pw_s,
                    pw_s,
                    NUM_HEADS,
                    NUM_HEADS,
                    HEAD_DIM,
                    false,
                    self.backend.compute_stream(),
                );
            }
        }
        prewarm_linear(
            &self.backend,
            &self.v_patch_spec,
            geo.total_video_embed_rows,
        )?;
        if geo.total_audio_embed_rows > 0 {
            if let Some(ref ap) = self.a_patch_spec {
                prewarm_linear(&self.backend, ap, geo.total_audio_embed_rows)?;
            }
        }
        prewarm_linear(&self.backend, &self.v_out_spec, geo.target_video_rows)?;
        if geo.target_audio_rows > 0 {
            if let Some(ref ao) = self.a_out_spec {
                prewarm_linear(&self.backend, ao, geo.target_audio_rows)?;
            }
        }
        self.backend.sync_compute()?;
        self.cached_rope_uploaded_key = None;
        self.prewarmed_s_lens.push(s_len);
        Ok(())
    }

    /// Embeds `[text | cond_rows | ref_rows | audio | video]` into `dst_h_ptr` (`[geo.seq_len, 5376]` BF16).
    fn embed_and_pack_into(
        &self,
        geo: &PackedGeometry,
        refined_text_bf16: &[u8],
        video_x: &[f32],
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        audio_carried: &[f32],
        aud_t: usize,
        dst_h_ptr: *mut c_void,
    ) -> Result<()> {
        let head = self.head_weights()?;
        let stream = self.backend.compute_stream();
        let scratch = LinearScratch {
            q_act_i8: self.ws.ptr_offset(self.wsl.off_qi8) as *mut i8,
            row_scales: self.ws.ptr_offset(self.wsl.off_rsc) as *mut f32,
            c_i32: self.ws.ptr_offset(self.wsl.off_ci32) as *mut i32,
            act_buf: self.ws.ptr_offset(self.wsl.off_act),
        };
        let off_patch_in = self.wsl.off_io_f32 + self.wsl.max_embed_rows * HIDDEN_SIZE * 4;

        // 1. Copy refined text `[text_len, 5376]` BF16 to `dst_h_ptr[0..text_len]`
        self.ws
            .copy_from_host_async(self.wsl.off_io_f32, refined_text_bf16, stream)?;
        unsafe {
            dinkster_hal::d2d_copy_async(
                dst_h_ptr,
                self.ws.ptr_offset(self.wsl.off_io_f32),
                refined_text_bf16.len(),
                stream,
            )?;
        }

        // 2. Project all audio rows (`cond_audio_rows` + `target_audio_rows`) and scatter to contiguous audio segments!
        if geo.total_audio_embed_rows > 0 {
            let ap = self.a_patch_spec.as_ref().context(
                "Audio tokens provided to MiniMax-H3-Image checkpoint without audio_patch_proj",
            )?;
            let mut all_a = Vec::with_capacity(geo.total_audio_embed_rows * AUDIO_CHANNELS);
            all_a.extend_from_slice(&geo.cond_audio_rows);
            if aud_t > 0 {
                all_a.extend_from_slice(&pack_audio(audio_carried, aud_t));
            }
            self.ws.upload_slice(off_patch_in, &all_a, stream)?;
            unsafe {
                exec_linear(
                    &self.backend,
                    ap,
                    head[0],
                    self.ws.ptr_offset(off_patch_in),
                    geo.total_audio_embed_rows,
                    DType::F32,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    self.ws.ptr_offset(self.wsl.off_io_f32),
                    &scratch,
                )?;
                let mut aoff = 0usize;
                for &(a, b, k) in &geo.segments {
                    if matches!(
                        k,
                        H3SegKind::CondAudio | H3SegKind::RefAudio | H3SegKind::Audio
                    ) {
                        let n = b - a;
                        dk_cast_f32_to_bf16(
                            (self.ws.ptr_offset(self.wsl.off_io_f32) as *const f32)
                                .add(aoff * HIDDEN_SIZE),
                            (dst_h_ptr as *mut u8).add(a * HIDDEN_SIZE * 2) as *mut c_void,
                            (n * HIDDEN_SIZE) as i64,
                            stream,
                        );
                        aoff += n;
                    }
                }
            }
        }

        // 3. Project all video rows (`cond_video_rows` + `target_video_rows`) and scatter to contiguous video segments!
        let mut all_v = Vec::with_capacity(geo.total_video_embed_rows * VIDEO_PATCH_DIM);
        all_v.extend_from_slice(&geo.cond_video_rows);
        all_v.extend_from_slice(&patchify_video_padded(video_x, vid_t, orig_h, orig_w));
        self.ws.upload_slice(off_patch_in, &all_v, stream)?;
        unsafe {
            exec_linear(
                &self.backend,
                &self.v_patch_spec,
                head[0],
                self.ws.ptr_offset(off_patch_in),
                geo.total_video_embed_rows,
                DType::F32,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                self.ws.ptr_offset(self.wsl.off_io_f32),
                &scratch,
            )?;
            let mut voff = 0usize;
            for &(a, b, k) in &geo.segments {
                if matches!(k, H3SegKind::Cond | H3SegKind::RefImg | H3SegKind::Video) {
                    let n = b - a;
                    dk_cast_f32_to_bf16(
                        (self.ws.ptr_offset(self.wsl.off_io_f32) as *const f32)
                            .add(voff * HIDDEN_SIZE),
                        (dst_h_ptr as *mut u8).add(a * HIDDEN_SIZE * 2) as *mut c_void,
                        (n * HIDDEN_SIZE) as i64,
                        stream,
                    );
                    voff += n;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn exec_one_block_on_state(
        specs: &[DitBlockSpec],
        wsl: &WorkspaceLayout,
        ws: &dinkster_hal::VmmAllocation,
        hook_rt: Option<&AdapterHookRuntime>,
        bi: usize,
        blob_ptr: *const c_void,
        be: &CudaBackend,
        h_ptr: *mut c_void,
        seg_ptr: *const i32,
        cos_ptr: *const f32,
        sin_ptr: *const f32,
        step_mods_base: *const f32,
        num_mod_segs: usize,
        s_len: usize,
        sigma: f32,
        sol_sigma_start: f32,
        sol_sigma_end: f32,
        seq_layout: &SequenceLayout,
        attn_cfg: &AttentionConfig,
    ) -> Result<()> {
        Self::exec_one_block_on_state_ext(
            specs,
            wsl,
            ws,
            hook_rt,
            bi,
            bi,
            blob_ptr,
            be,
            h_ptr,
            seg_ptr,
            cos_ptr,
            sin_ptr,
            step_mods_base,
            num_mod_segs,
            s_len,
            sigma,
            sol_sigma_start,
            sol_sigma_end,
            seq_layout,
            attn_cfg,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn exec_one_block_on_state_ext(
        specs: &[DitBlockSpec],
        wsl: &WorkspaceLayout,
        ws: &dinkster_hal::VmmAllocation,
        hook_rt: Option<&AdapterHookRuntime>,
        local_bi: usize,
        global_bi: usize,
        blob_ptr: *const c_void,
        be: &CudaBackend,
        h_ptr: *mut c_void,
        seg_ptr: *const i32,
        cos_ptr: *const f32,
        sin_ptr: *const f32,
        step_mods_base: *const f32,
        num_mod_segs: usize,
        s_len: usize,
        sigma: f32,
        sol_sigma_start: f32,
        sol_sigma_end: f32,
        seq_layout: &SequenceLayout,
        attn_cfg: &AttentionConfig,
        usp: Option<&Usp2dAttentionContext<'_>>,
    ) -> Result<()> {
        Self::exec_one_block_on_state_full(
            specs,
            wsl,
            ws,
            hook_rt,
            local_bi,
            global_bi,
            blob_ptr,
            be,
            h_ptr,
            seg_ptr,
            cos_ptr,
            sin_ptr,
            step_mods_base,
            num_mod_segs,
            s_len,
            sigma,
            sol_sigma_start,
            sol_sigma_end,
            seq_layout,
            attn_cfg,
            usp,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn exec_one_block_on_state_full(
        specs: &[DitBlockSpec],
        wsl: &WorkspaceLayout,
        ws: &dinkster_hal::VmmAllocation,
        hook_rt: Option<&AdapterHookRuntime>,
        local_bi: usize,
        global_bi: usize,
        blob_ptr: *const c_void,
        be: &CudaBackend,
        h_ptr: *mut c_void,
        seg_ptr: *const i32,
        cos_ptr: *const f32,
        sin_ptr: *const f32,
        step_mods_base: *const f32,
        num_mod_segs: usize,
        s_len: usize,
        sigma: f32,
        sol_sigma_start: f32,
        sol_sigma_end: f32,
        seq_layout: &SequenceLayout,
        attn_cfg: &AttentionConfig,
        usp: Option<&Usp2dAttentionContext<'_>>,
        batched_lane_spans: Option<&[(usize, usize)]>,
    ) -> Result<()> {
        let sp = &specs[local_bi];
        let _attention_block = dinkster_nn::AttentionBlockGuard::new(global_bi);
        let s_ptr = be.compute_stream();
        let base_u8 = blob_ptr as *const u8;
        let norm_ptr = ws.ptr_offset(wsl.off_norm);
        let qkv_ptr = ws.ptr_offset(wsl.off_qkv);
        let attn_ptr = ws.ptr_offset(wsl.off_attn);
        let hook_mid_ptr = ws.ptr_offset(wsl.off_hook_mid);
        let mlp_out_ptr = ws.ptr_offset(wsl.off_mlp_out);
        let site_base = global_bi * 4;
        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(wsl.off_qi8) as *mut i8,
            row_scales: ws.ptr_offset(wsl.off_rsc) as *mut f32,
            c_i32: ws.ptr_offset(wsl.off_ci32) as *mut i32,
            act_buf: ws.ptr_offset(wsl.off_act),
        };
        let (qkv_proj_scratch, out_proj_scratch) = wsl.seq_scratch(ws, s_len);

        // Sequence scratch can redirect act_buf into QKV. Only the layout bounds the product span.
        let available_bytes = wsl.off_act - wsl.off_ci32;
        let out_workspace = LinearWorkspace {
            scratch: &out_proj_scratch,
            available_bytes,
        };
        let mlp_workspace = LinearWorkspace {
            scratch: &scratch,
            available_bytes,
        };
        let block_mod_stride = 6 * num_mod_segs * HIDDEN_SIZE;
        let blk_mods = step_mods_base.add(global_bi * block_mod_stride);
        let p_stride = num_mod_segs * HIDDEN_SIZE;
        let shift_msa = blk_mods;
        let scale_msa = blk_mods.add(p_stride);
        let gate_msa = blk_mods.add(2 * p_stride);
        let shift_mlp = blk_mods.add(3 * p_stride);
        let scale_mlp = blk_mods.add(4 * p_stride);
        let gate_mlp = blk_mods.add(5 * p_stride);

        dk_rms_adaln_segmented_bf16(
            h_ptr,
            base_u8.add(sp.norm1_off) as *const c_void,
            shift_msa,
            scale_msa,
            seg_ptr,
            norm_ptr,
            s_len as i64,
            HIDDEN_SIZE as i64,
            NORM_EPS,
            0,
            s_ptr,
        );

        let tapped = global_bi == 0 && crate::lane_tap::tapping();
        if tapped {
            crate::lane_tap::rows(
                "attn-in-block0",
                "bf16",
                HIDDEN_SIZE,
                &ws.download_vec::<u8>(wsl.off_norm, s_len * HIDDEN_SIZE * 2)?,
            )?;
        }

        // An active adapter writes its product into the output first and the layer adds its
        // own output to it before rounding.
        let qkv_epilogue = match hook_rt {
            Some(rt) => rt.write_site_idx_bf16_on(
                be,
                site_base,
                norm_ptr,
                qkv_ptr,
                hook_mid_ptr,
                1,
                s_len,
                std::ptr::null(),
                false,
            )?,
            None => EpilogueMode::None,
        };
        exec_linear_with_workspace(
            be,
            &sp.qkv_proj,
            blob_ptr,
            norm_ptr,
            s_len,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            0.0,
            qkv_epilogue,
            qkv_ptr,
            std::ptr::null(),
            std::ptr::null(),
            qkv_ptr,
            &LinearWorkspace {
                scratch: &qkv_proj_scratch,
                available_bytes,
            },
        )?;

        let q_ptr = qkv_ptr;
        let k_ptr = (q_ptr as *mut u8).add(ATTN_INNER * 2) as *mut c_void;
        let v_ptr = (q_ptr as *const u8).add(2 * ATTN_INNER * 2) as *const c_void;
        dk_qk_rms_rope_split_half_bf16(
            q_ptr,
            QKV_DIM as i64,
            k_ptr,
            QKV_DIM as i64,
            base_u8.add(sp.q_norm_off) as *const c_void,
            base_u8.add(sp.k_norm_off) as *const c_void,
            cos_ptr,
            sin_ptr,
            s_len as i64,
            NUM_HEADS as i32,
            NUM_HEADS as i32,
            HEAD_DIM as i32,
            ROT_DIM as i32,
            NORM_EPS,
            0,
            s_ptr,
        );

        if tapped {
            let qkv = ws.download_vec::<u8>(wsl.off_qkv, s_len * QKV_DIM * 2)?;
            for (part, name) in ["q-block0", "k-block0", "v-block0"].into_iter().enumerate() {
                crate::lane_tap::columns(name, QKV_DIM, part * ATTN_INNER, ATTN_INNER, &qkv)?;
            }
        }

        let _ = (sigma, sol_sigma_start, sol_sigma_end, attn_cfg);
        if let Some(spans) = batched_lane_spans {
            let first_len = spans.first().map(|s| s.1).unwrap_or(0);
            let equal_lens = !spans.is_empty() && spans.iter().all(|&(_, sl)| sl == first_len);
            if equal_lens && first_len > 0 {
                dinkster_kernels::flash_attn_bf16_strided_out_checked(
                    q_ptr,
                    first_len * QKV_DIM,
                    QKV_DIM,
                    k_ptr,
                    first_len * QKV_DIM,
                    QKV_DIM,
                    v_ptr,
                    first_len * QKV_DIM,
                    QKV_DIM,
                    attn_ptr,
                    first_len * ATTN_INNER,
                    ATTN_INNER,
                    spans.len(),
                    first_len,
                    first_len,
                    NUM_HEADS,
                    NUM_HEADS,
                    HEAD_DIM,
                    false,
                    s_ptr,
                )?;
            } else {
                for &(row_off, sl) in spans {
                    if sl == 0 {
                        continue;
                    }
                    let q_lane = (q_ptr as *const u8).add(row_off * QKV_DIM * 2) as *const c_void;
                    let k_lane = (k_ptr as *const u8).add(row_off * QKV_DIM * 2) as *const c_void;
                    let v_lane = (v_ptr as *const u8).add(row_off * QKV_DIM * 2) as *const c_void;
                    let o_lane =
                        (attn_ptr as *mut u8).add(row_off * ATTN_INNER * 2) as *mut c_void;
                    dinkster_kernels::flash_attn_bf16_strided_out_checked(
                        q_lane,
                        sl * QKV_DIM,
                        QKV_DIM,
                        k_lane,
                        sl * QKV_DIM,
                        QKV_DIM,
                        v_lane,
                        sl * QKV_DIM,
                        QKV_DIM,
                        o_lane,
                        sl * ATTN_INNER,
                        ATTN_INNER,
                        1,
                        sl,
                        sl,
                        NUM_HEADS,
                        NUM_HEADS,
                        HEAD_DIM,
                        false,
                        s_ptr,
                    )?;
                }
            }
        } else if let Some(usp_ctx) = usp {
            exec_usp2d_attention_bf16(
                q_ptr,
                s_len * QKV_DIM,
                QKV_DIM,
                k_ptr,
                s_len * QKV_DIM,
                QKV_DIM,
                v_ptr,
                s_len * QKV_DIM,
                QKV_DIM,
                attn_ptr,
                1,
                s_len,
                NUM_HEADS,
                NUM_HEADS,
                HEAD_DIM,
                false,
                Some(usp_ctx),
            )?;
        } else {
            let (kv_sinks, _) =
                seq_layout.sol_sinks(dinkster_nn::runtime_ext::SinkConditioning::ExactKvAndRows);
            let _sink_hint =
                dinkster_kernels::AttentionSinkHintGuard::new((kv_sinks.1 * 64) as u32);
            // Both projections run on this stream. Between them CK can pack more
            // heads into their idle scratch without growing the model's grant.
            struct RestoreWorkspace(*mut c_void, usize);
            impl Drop for RestoreWorkspace {
                fn drop(&mut self) {
                    unsafe { dinkster_kernels::dk_set_attention_workspace(self.0, self.1) };
                }
            }
            let mut _restore = None;
            // A per-block override can still select a different kernel at dispatch.
            let ctx = dinkster_kernels::current_attention_step_context();
            if ctx.schedule.is_none()
                && ctx.effective_options().dense_blocks_mask == 0
                && ctx.resolve_effective_policy() == dinkster_kernels::AttentionPrecisionPolicy::CkInt8
            {
                let (mut ptr, mut bytes) = (std::ptr::null_mut(), 0);
                dinkster_kernels::dk_get_attention_workspace(&mut ptr, &mut bytes);
                let available = wsl.off_hook_mid - wsl.off_qi8;
                if !ptr.is_null() && available > bytes {
                    _restore = Some(RestoreWorkspace(ptr, bytes));
                    dinkster_kernels::dk_set_attention_workspace(
                        ws.ptr_offset(wsl.off_qi8),
                        available,
                    );
                }
            }
            dinkster_nn::runtime_ext::flash_attn_bf16_pag_aware(
                q_ptr,
                s_len * QKV_DIM,
                QKV_DIM,
                k_ptr,
                s_len * QKV_DIM,
                QKV_DIM,
                v_ptr,
                s_len * QKV_DIM,
                QKV_DIM,
                attn_ptr,
                1,
                s_len,
                s_len,
                NUM_HEADS,
                NUM_HEADS,
                HEAD_DIM,
                false,
                s_ptr,
            )?;
        }

        if tapped {
            crate::lane_tap::rows(
                "attn-block0",
                "bf16",
                ATTN_INNER,
                &ws.download_vec::<u8>(wsl.off_attn, s_len * ATTN_INNER * 2)?,
            )?;
        }

        let out_proj_hooked = hook_rt
            .map(|rt| rt.has_active_site_idx(site_base + 1))
            .unwrap_or(false);
        if let (true, Some(rt)) = (out_proj_hooked, hook_rt) {
            let epilogue = rt.write_site_idx_bf16_on(
                be,
                site_base + 1,
                attn_ptr,
                qkv_ptr,
                hook_mid_ptr,
                1,
                s_len,
                std::ptr::null(),
                false,
            )?;
            exec_linear_with_workspace(
                be,
                &sp.out_proj,
                blob_ptr,
                attn_ptr,
                s_len,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                epilogue,
                qkv_ptr,
                std::ptr::null(),
                std::ptr::null(),
                qkv_ptr,
                &out_workspace,
            )?;
            dk_gated_residual_segmented_bf16(
                h_ptr,
                qkv_ptr,
                gate_msa,
                seg_ptr,
                s_len as i64,
                HIDDEN_SIZE as i64,
                s_ptr,
            );
        } else {
            exec_linear_with_workspace(
                be,
                &sp.out_proj,
                blob_ptr,
                attn_ptr,
                s_len,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::SegmentedGate,
                h_ptr,
                gate_msa,
                seg_ptr,
                h_ptr,
                &out_workspace,
            )?;
        }

        dk_rms_adaln_segmented_bf16(
            h_ptr,
            base_u8.add(sp.norm2_off) as *const c_void,
            shift_mlp,
            scale_mlp,
            seg_ptr,
            norm_ptr,
            s_len as i64,
            HIDDEN_SIZE as i64,
            NORM_EPS,
            0,
            s_ptr,
        );

        let fc2_hooked = hook_rt
            .map(|rt| rt.has_active_site_idx(site_base + 3))
            .unwrap_or(false);
        let mut row0 = 0usize;
        while row0 < s_len {
            let tm = (s_len - row0).min(wsl.mlp_tile_m);
            let norm_tile = (norm_ptr as *const u8).add(row0 * HIDDEN_SIZE * 2) as *const c_void;
            let h_tile = (h_ptr as *mut u8).add(row0 * HIDDEN_SIZE * 2) as *mut c_void;
            let seg_tile = seg_ptr.add(row0);

            let fc1_epilogue = match hook_rt {
                Some(rt) => rt.write_site_idx_bf16_on(
                    be,
                    site_base + 2,
                    norm_tile,
                    qkv_ptr,
                    hook_mid_ptr,
                    1,
                    tm,
                    std::ptr::null(),
                    false,
                )?,
                None => EpilogueMode::None,
            };
            exec_linear_with_workspace(
                be,
                &sp.fc1,
                blob_ptr,
                norm_tile,
                tm,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                fc1_epilogue,
                qkv_ptr,
                std::ptr::null(),
                std::ptr::null(),
                qkv_ptr,
                &mlp_workspace,
            )?;

            if let (true, Some(rt)) = (fc2_hooked, hook_rt) {
                dk_swiglu_bf16(
                    qkv_ptr,
                    scratch.act_buf,
                    tm as i64,
                    FFN_HIDDEN as i64,
                    s_ptr,
                );
                let epilogue = rt.write_site_idx_bf16_on(
                    be,
                    site_base + 3,
                    scratch.act_buf,
                    mlp_out_ptr,
                    hook_mid_ptr,
                    1,
                    tm,
                    std::ptr::null(),
                    false,
                )?;
                exec_linear_with_workspace(
                    be,
                    &sp.fc2,
                    blob_ptr,
                    scratch.act_buf,
                    tm,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    epilogue,
                    mlp_out_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                    mlp_out_ptr,
                    &mlp_workspace,
                )?;
                dk_gated_residual_segmented_bf16(
                    h_tile,
                    mlp_out_ptr,
                    gate_mlp,
                    seg_tile,
                    tm as i64,
                    HIDDEN_SIZE as i64,
                    s_ptr,
                );
            } else {
                exec_linear_with_workspace(
                    be,
                    &sp.fc2,
                    blob_ptr,
                    qkv_ptr,
                    tm,
                    DType::BF16,
                    InputAct::SwiGlu,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::SegmentedGate,
                    h_tile,
                    gate_mlp,
                    seg_tile,
                    h_tile,
                    &mlp_workspace,
                )?;
            }

            row0 += tm;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_final_layer_and_unpatch(
        &self,
        geo: &PackedGeometry,
        src_h_ptr: *const c_void,
        final_mods: &[f32],
        final_seg_ids: &[i32],
        num_t_slots: usize,
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let head = self.head_weights()?;
        let stream = self.backend.compute_stream();
        let scratch = LinearScratch {
            q_act_i8: self.ws.ptr_offset(self.wsl.off_qi8) as *mut i8,
            row_scales: self.ws.ptr_offset(self.wsl.off_rsc) as *mut f32,
            c_i32: self.ws.ptr_offset(self.wsl.off_ci32) as *mut i32,
            act_buf: self.ws.ptr_offset(self.wsl.off_act),
        };
        self.ws
            .upload_slice(self.wsl.off_final_mods, final_mods, stream)?;
        self.ws
            .upload_slice(self.wsl.off_final_seg, final_seg_ids, stream)?;

        let (v_pred_rows, a_pred_rows) = unsafe {
            let head_base_u8 = head[0] as *const u8;
            let f_shift = self.ws.ptr_offset(self.wsl.off_final_mods) as *const f32;
            let f_scale = f_shift.add(num_t_slots * HIDDEN_SIZE);
            let v_seg_ptr = self.ws.ptr_offset(self.wsl.off_final_seg) as *const i32;
            let a_seg_ptr = v_seg_ptr.add(geo.target_video_rows);
            let out_proj_buf = self.wsl.off_io_f32 + self.wsl.max_embed_rows * HIDDEN_SIZE * 4;

            dk_rms_adaln_segmented_bf16(
                (src_h_ptr as *const u8).add(geo.target_video_start * HIDDEN_SIZE * 2)
                    as *const c_void,
                head_base_u8.add(self.final_norm_off) as *const c_void,
                f_shift,
                f_scale,
                v_seg_ptr,
                self.ws.ptr_offset(self.wsl.off_io_f32),
                geo.target_video_rows as i64,
                HIDDEN_SIZE as i64,
                NORM_EPS,
                1,
                stream,
            );
            exec_linear(
                &self.backend,
                &self.v_out_spec,
                head[0],
                self.ws.ptr_offset(self.wsl.off_io_f32),
                geo.target_video_rows,
                DType::F32,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                self.ws.ptr_offset(out_proj_buf),
                &scratch,
            )?;
            let vr = if self.pdd_steps > 1 {
                let w8 = self.pdd_weights8_for_sigma(sigma);
                dk_pdd_head_combine_f32(
                    self.ws.ptr_offset(out_proj_buf) as *const f32,
                    self.ws.ptr_offset(self.wsl.off_io_f32) as *mut f32,
                    geo.target_video_rows as i64,
                    self.pdd_steps as i32,
                    VIDEO_PATCH_DIM as i32,
                    w8.as_ptr(),
                    stream,
                );
                self.ws.download_vec::<f32>(
                    self.wsl.off_io_f32,
                    geo.target_video_rows * VIDEO_PATCH_DIM,
                )?
            } else {
                self.ws
                    .download_vec::<f32>(out_proj_buf, geo.target_video_rows * VIDEO_PATCH_DIM)?
            };

            let ar = if geo.target_audio_rows > 0 {
                if let Some(ref ao) = self.a_out_spec {
                    dk_rms_adaln_segmented_bf16(
                        (src_h_ptr as *const u8).add(geo.target_audio_start * HIDDEN_SIZE * 2)
                            as *const c_void,
                        head_base_u8.add(self.final_norm_off) as *const c_void,
                        f_shift,
                        f_scale,
                        a_seg_ptr,
                        self.ws.ptr_offset(self.wsl.off_io_f32),
                        geo.target_audio_rows as i64,
                        HIDDEN_SIZE as i64,
                        NORM_EPS,
                        1,
                        stream,
                    );
                    exec_linear(
                        &self.backend,
                        ao,
                        head[0],
                        self.ws.ptr_offset(self.wsl.off_io_f32),
                        geo.target_audio_rows,
                        DType::F32,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        self.ws.ptr_offset(out_proj_buf),
                        &scratch,
                    )?;
                    self.ws
                        .download_vec::<f32>(out_proj_buf, geo.target_audio_rows * AUDIO_CHANNELS)?
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            (vr, ar)
        };

        let mut vv = unpatchify_video_cropped(&v_pred_rows, vid_t, orig_h, orig_w);
        for v in &mut vv {
            *v = -*v;
        }
        let va = if aud_t > 0 {
            let mut tmp = unpack_audio(&a_pred_rows, aud_t);
            for a in &mut tmp {
                *a = -*a;
            }
            tmp
        } else {
            Vec::new()
        };

        Ok((vv, va))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn embed_and_pack_into_device_with_ws(
        &self,
        be: &CudaBackend,
        ws: &ManagedWorkspace,
        wsl: &WorkspaceLayout,
        geo: &PackedGeometry,
        refined_text_bf16: &[u8],
        vx_dev: *const c_void,
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        ax_dev: *const c_void,
        aud_t: usize,
        in_dtype: DType,
        dst_h_ptr: *mut c_void,
    ) -> Result<()> {
        let head = self.head_weights()?;
        let stream = be.compute_stream();
        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(wsl.off_qi8) as *mut i8,
            row_scales: ws.ptr_offset(wsl.off_rsc) as *mut f32,
            c_i32: ws.ptr_offset(wsl.off_ci32) as *mut i32,
            act_buf: ws.ptr_offset(wsl.off_act),
        };
        let off_patch_in = wsl.off_io_f32 + wsl.max_embed_rows * HIDDEN_SIZE * 4;

        ws.copy_from_host_async(wsl.off_io_f32, refined_text_bf16, stream)?;
        dinkster_hal::d2d_copy_async(
            dst_h_ptr,
            ws.ptr_offset(wsl.off_io_f32),
            refined_text_bf16.len(),
            stream,
        )?;

        if geo.total_audio_embed_rows > 0 {
            let ap = self.a_patch_spec.as_ref().context(
                "Audio tokens provided to MiniMax-H3-Image checkpoint without audio_patch_proj",
            )?;
            if !geo.cond_audio_rows.is_empty() {
                ws.upload_slice(off_patch_in, &geo.cond_audio_rows, stream)?;
            }
            if aud_t > 0 && !ax_dev.is_null() {
                dk_h3_pack_audio_to_f32(
                    ax_dev,
                    (ws.ptr_offset(off_patch_in) as *mut f32).add(geo.cond_audio_rows.len()),
                    aud_t as i32,
                    in_dtype.gemm_code(),
                    stream,
                );
            }
            exec_linear(
                be,
                ap,
                head[0],
                ws.ptr_offset(off_patch_in),
                geo.total_audio_embed_rows,
                DType::F32,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(wsl.off_io_f32),
                &scratch,
            )?;
            let mut aoff = 0usize;
            for &(a, b, k) in &geo.segments {
                if matches!(
                    k,
                    H3SegKind::CondAudio | H3SegKind::RefAudio | H3SegKind::Audio
                ) {
                    let n = b - a;
                    dk_cast_f32_to_bf16(
                        (ws.ptr_offset(wsl.off_io_f32) as *const f32).add(aoff * HIDDEN_SIZE),
                        (dst_h_ptr as *mut u8).add(a * HIDDEN_SIZE * 2) as *mut c_void,
                        (n * HIDDEN_SIZE) as i64,
                        stream,
                    );
                    aoff += n;
                }
            }
        }

        if !geo.cond_video_rows.is_empty() {
            ws.upload_slice(off_patch_in, &geo.cond_video_rows, stream)?;
        }
        dk_h3_patchify_video_to_f32(
            vx_dev,
            (ws.ptr_offset(off_patch_in) as *mut f32).add(geo.cond_video_rows.len()),
            vid_t as i32,
            orig_h as i32,
            orig_w as i32,
            in_dtype.gemm_code(),
            stream,
        );
        exec_linear(
            be,
            &self.v_patch_spec,
            head[0],
            ws.ptr_offset(off_patch_in),
            geo.total_video_embed_rows,
            DType::F32,
            InputAct::None,
            std::ptr::null(),
            0.0,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            ws.ptr_offset(wsl.off_io_f32),
            &scratch,
        )?;
        let mut voff = 0usize;
        for &(a, b, k) in &geo.segments {
            if matches!(k, H3SegKind::Cond | H3SegKind::RefImg | H3SegKind::Video) {
                let n = b - a;
                dk_cast_f32_to_bf16(
                    (ws.ptr_offset(wsl.off_io_f32) as *const f32).add(voff * HIDDEN_SIZE),
                    (dst_h_ptr as *mut u8).add(a * HIDDEN_SIZE * 2) as *mut c_void,
                    (n * HIDDEN_SIZE) as i64,
                    stream,
                );
                voff += n;
            }
        }
        Ok(())
    }

    /// GPU-native embed & pack from device pointers `vx_dev` (`[24, vid_t, orig_h, orig_w]`) and `ax_dev` (`[32, 2, aud_t]`)
    #[allow(clippy::too_many_arguments)]
    unsafe fn embed_and_pack_into_device(
        &self,
        geo: &PackedGeometry,
        refined_text_bf16: &[u8],
        vx_dev: *const c_void,
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        ax_dev: *const c_void,
        aud_t: usize,
        in_dtype: DType,
        dst_h_ptr: *mut c_void,
    ) -> Result<()> {
        self.embed_and_pack_into_device_with_ws(
            &self.backend,
            &self.ws,
            &self.wsl,
            geo,
            refined_text_bf16,
            vx_dev,
            vid_t,
            orig_h,
            orig_w,
            ax_dev,
            aud_t,
            in_dtype,
            dst_h_ptr,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_final_layer_to_device_with_ws(
        &self,
        be: &CudaBackend,
        ws: &ManagedWorkspace,
        wsl: &WorkspaceLayout,
        geo: &PackedGeometry,
        src_h_ptr: *const c_void,
        final_mods: &[f32],
        final_seg_ids: &[i32],
        num_t_slots: usize,
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        out_vx_dev: *mut c_void,
        out_ax_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        let head = self.head_weights()?;
        let stream = be.compute_stream();
        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(wsl.off_qi8) as *mut i8,
            row_scales: ws.ptr_offset(wsl.off_rsc) as *mut f32,
            c_i32: ws.ptr_offset(wsl.off_ci32) as *mut i32,
            act_buf: ws.ptr_offset(wsl.off_act),
        };
        ws.upload_slice(wsl.off_final_mods, final_mods, stream)?;
        ws.upload_slice(wsl.off_final_seg, final_seg_ids, stream)?;

        let head_base_u8 = head[0] as *const u8;
        let f_shift = ws.ptr_offset(wsl.off_final_mods) as *const f32;
        let f_scale = f_shift.add(num_t_slots * HIDDEN_SIZE);
        let v_seg_ptr = ws.ptr_offset(wsl.off_final_seg) as *const i32;
        let a_seg_ptr = v_seg_ptr.add(geo.target_video_rows);
        let out_proj_buf = wsl.off_io_f32 + wsl.max_embed_rows * HIDDEN_SIZE * 4;

        dk_rms_adaln_segmented_bf16(
            (src_h_ptr as *const u8).add(geo.target_video_start * HIDDEN_SIZE * 2) as *const c_void,
            head_base_u8.add(self.final_norm_off) as *const c_void,
            f_shift,
            f_scale,
            v_seg_ptr,
            ws.ptr_offset(wsl.off_io_f32),
            geo.target_video_rows as i64,
            HIDDEN_SIZE as i64,
            NORM_EPS,
            1,
            stream,
        );
        exec_linear(
            be,
            &self.v_out_spec,
            head[0],
            ws.ptr_offset(wsl.off_io_f32),
            geo.target_video_rows,
            DType::F32,
            InputAct::None,
            std::ptr::null(),
            0.0,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            ws.ptr_offset(out_proj_buf),
            &scratch,
        )?;
        let unpatch_src_f32 = if self.pdd_steps > 1 {
            let w8 = self.pdd_weights8_for_sigma(sigma);
            dk_pdd_head_combine_f32(
                ws.ptr_offset(out_proj_buf) as *const f32,
                ws.ptr_offset(wsl.off_io_f32) as *mut f32,
                geo.target_video_rows as i64,
                self.pdd_steps as i32,
                VIDEO_PATCH_DIM as i32,
                w8.as_ptr(),
                stream,
            );
            ws.ptr_offset(wsl.off_io_f32) as *const f32
        } else {
            ws.ptr_offset(out_proj_buf) as *const f32
        };
        dk_h3_unpatchify_neg_video_from_f32(
            unpatch_src_f32,
            out_vx_dev,
            vid_t as i32,
            orig_h as i32,
            orig_w as i32,
            out_dtype.gemm_code(),
            stream,
        );

        if geo.target_audio_rows > 0 && aud_t > 0 && !out_ax_dev.is_null() {
            if let Some(ref ao) = self.a_out_spec {
                dk_rms_adaln_segmented_bf16(
                    (src_h_ptr as *const u8).add(geo.target_audio_start * HIDDEN_SIZE * 2)
                        as *const c_void,
                    head_base_u8.add(self.final_norm_off) as *const c_void,
                    f_shift,
                    f_scale,
                    a_seg_ptr,
                    ws.ptr_offset(wsl.off_io_f32),
                    geo.target_audio_rows as i64,
                    HIDDEN_SIZE as i64,
                    NORM_EPS,
                    1,
                    stream,
                );
                exec_linear(
                    be,
                    ao,
                    head[0],
                    ws.ptr_offset(wsl.off_io_f32),
                    geo.target_audio_rows,
                    DType::F32,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(out_proj_buf),
                    &scratch,
                )?;
                dk_h3_unpack_neg_audio_from_f32(
                    ws.ptr_offset(out_proj_buf) as *const f32,
                    out_ax_dev,
                    aud_t as i32,
                    out_dtype.gemm_code(),
                    stream,
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_final_layer_to_device(
        &self,
        geo: &PackedGeometry,
        src_h_ptr: *const c_void,
        final_mods: &[f32],
        final_seg_ids: &[i32],
        num_t_slots: usize,
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        out_vx_dev: *mut c_void,
        out_ax_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        let head = self.head_weights()?;
        let stream = self.backend.compute_stream();
        let scratch = LinearScratch {
            q_act_i8: self.ws.ptr_offset(self.wsl.off_qi8) as *mut i8,
            row_scales: self.ws.ptr_offset(self.wsl.off_rsc) as *mut f32,
            c_i32: self.ws.ptr_offset(self.wsl.off_ci32) as *mut i32,
            act_buf: self.ws.ptr_offset(self.wsl.off_act),
        };
        self.ws
            .upload_slice(self.wsl.off_final_mods, final_mods, stream)?;
        self.ws
            .upload_slice(self.wsl.off_final_seg, final_seg_ids, stream)?;

        let head_base_u8 = head[0] as *const u8;
        let f_shift = self.ws.ptr_offset(self.wsl.off_final_mods) as *const f32;
        let f_scale = f_shift.add(num_t_slots * HIDDEN_SIZE);
        let v_seg_ptr = self.ws.ptr_offset(self.wsl.off_final_seg) as *const i32;
        let a_seg_ptr = v_seg_ptr.add(geo.target_video_rows);
        let out_proj_buf = self.wsl.off_io_f32 + self.wsl.max_embed_rows * HIDDEN_SIZE * 4;

        dk_rms_adaln_segmented_bf16(
            (src_h_ptr as *const u8).add(geo.target_video_start * HIDDEN_SIZE * 2) as *const c_void,
            head_base_u8.add(self.final_norm_off) as *const c_void,
            f_shift,
            f_scale,
            v_seg_ptr,
            self.ws.ptr_offset(self.wsl.off_io_f32),
            geo.target_video_rows as i64,
            HIDDEN_SIZE as i64,
            NORM_EPS,
            1,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.v_out_spec,
            head[0],
            self.ws.ptr_offset(self.wsl.off_io_f32),
            geo.target_video_rows,
            DType::F32,
            InputAct::None,
            std::ptr::null(),
            0.0,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            self.ws.ptr_offset(out_proj_buf),
            &scratch,
        )?;
        let unpatch_src_f32 = if self.pdd_steps > 1 {
            let w8 = self.pdd_weights8_for_sigma(sigma);
            dk_pdd_head_combine_f32(
                self.ws.ptr_offset(out_proj_buf) as *const f32,
                self.ws.ptr_offset(self.wsl.off_io_f32) as *mut f32,
                geo.target_video_rows as i64,
                self.pdd_steps as i32,
                VIDEO_PATCH_DIM as i32,
                w8.as_ptr(),
                stream,
            );
            self.ws.ptr_offset(self.wsl.off_io_f32) as *const f32
        } else {
            self.ws.ptr_offset(out_proj_buf) as *const f32
        };
        dk_h3_unpatchify_neg_video_from_f32(
            unpatch_src_f32,
            out_vx_dev,
            vid_t as i32,
            orig_h as i32,
            orig_w as i32,
            out_dtype.gemm_code(),
            stream,
        );

        if geo.target_audio_rows > 0 && aud_t > 0 && !out_ax_dev.is_null() {
            if let Some(ref ao) = self.a_out_spec {
                dk_rms_adaln_segmented_bf16(
                    (src_h_ptr as *const u8).add(geo.target_audio_start * HIDDEN_SIZE * 2)
                        as *const c_void,
                    head_base_u8.add(self.final_norm_off) as *const c_void,
                    f_shift,
                    f_scale,
                    a_seg_ptr,
                    self.ws.ptr_offset(self.wsl.off_io_f32),
                    geo.target_audio_rows as i64,
                    HIDDEN_SIZE as i64,
                    NORM_EPS,
                    1,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    ao,
                    head[0],
                    self.ws.ptr_offset(self.wsl.off_io_f32),
                    geo.target_audio_rows,
                    DType::F32,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    self.ws.ptr_offset(out_proj_buf),
                    &scratch,
                )?;
                dk_h3_unpack_neg_audio_from_f32(
                    self.ws.ptr_offset(out_proj_buf) as *const f32,
                    out_ax_dev,
                    aud_t as i32,
                    out_dtype.gemm_code(),
                    stream,
                );
            }
        }
        Ok(())
    }

    /// Zero-copy GPU-to-GPU single-step velocity evaluation directly on external CUDA device pointers!
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_raw_velocity_device(
        &mut self,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        vx_dev: *const c_void, // [1, 24, vid_t, orig_h, orig_w] on GPU
        ax_dev: *const c_void, // [1, 32, 2, aud_t] on GPU
        in_dtype: DType,
        out_vx_dev: *mut c_void,
        out_ax_dev: *mut c_void,
        out_dtype: DType,
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        cond: &H3Conditioning,
        attn_cfg: &AttentionConfig,
        caller_stream: *mut c_void,
    ) -> Result<()> {
        self.forward_raw_velocity_device_view(
            refined_text_bf16, token_tags, vx_dev, ax_dev, in_dtype, out_vx_dev, out_ax_dev,
            out_dtype, vid_t, orig_h, orig_w, aud_t, sigma, cond.into(), attn_cfg, caller_stream,
        )
    }

    /// `forward_raw_velocity_device` on a view of the conditioning.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn forward_raw_velocity_device_view(
        &mut self,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        vx_dev: *const c_void,
        ax_dev: *const c_void,
        in_dtype: DType,
        out_vx_dev: *mut c_void,
        out_ax_dev: *mut c_void,
        out_dtype: DType,
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        cond: H3CondView<'_>,
        attn_cfg: &AttentionConfig,
        caller_stream: *mut c_void,
    ) -> Result<()> {
        self.evaluate_velocity(
            refined_text_bf16,
            token_tags,
            VelocityBuffers::Device {
                video: vx_dev,
                audio: ax_dev,
                input: in_dtype,
                out_video: out_vx_dev,
                out_audio: out_ax_dev,
                output: out_dtype,
            },
            vid_t, orig_h, orig_w, aud_t, sigma, cond, attn_cfg, caller_stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn evaluate_velocity(
        &mut self,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        buffers: VelocityBuffers<'_>,
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        cond: H3CondView<'_>,
        attn_cfg: &AttentionConfig,
        caller_stream: *mut c_void,
    ) -> Result<()> {
        self.backend.bind_thread();
        let text_len = token_tags.len();
        let gkey = h3_cond_fingerprint(text_len, vid_t, orig_h, orig_w, aud_t, cond);
        if self.cached_geo.as_ref().map(|(k, _)| *k) != Some(gkey) {
            let g = build_packed_geometry(
                text_len,
                vid_t,
                orig_h,
                orig_w,
                aud_t,
                cond,
                &self.inv_freq,
            );
            self.cached_geo = Some((gkey, g));
            self.cached_rope_uploaded_key = None;
        }
        let (seq_len, max_embed, unique_t, seg_ids, final_seg_ids) = {
            let geo = &self.cached_geo.as_ref().unwrap().1;
            let sigma_v = sigma.max(1e-6);
            let sigma_a = time_shift_sigma(sigma_v, SHIFT_VIDEO, SHIFT_AUDIO);
            let (ut, sids, fsids) = build_step_seg_ids_and_unique_t(
                geo,
                token_tags,
                sigma_v,
                sigma_a,
                cond.visual_cond_noise_aug,
                cond.audio_cond_noise_aug,
            );
            (
                geo.seq_len,
                geo.total_video_embed_rows.max(geo.total_audio_embed_rows),
                ut,
                sids,
                fsids,
            )
        };

        self.ensure_workspace_capacity(seq_len, max_embed, unique_t.len(), attn_cfg)?;
        {
            let geo_clone_check = self.prewarmed_s_lens.contains(&seq_len);
            if !geo_clone_check {
                let (_, g) = self.cached_geo.take().unwrap();
                self.ensure_prewarmed(&g, attn_cfg)?;
                self.cached_geo = Some((gkey, g));
            }
        }

        let stream = self.backend.compute_stream();
        if !caller_stream.is_null() && caller_stream != stream {
            self.ext_in_ev.record(caller_stream)?;
            self.ext_in_ev.wait_on(stream)?;
        }

        // Under pressure the workspace may shrink during preparation. Stage only
        // after its final layout is known so both reads and writes use live pages.
        let (vx_dev, ax_dev, in_dtype, out_vx_dev, out_ax_dev, out_dtype) = match buffers {
            VelocityBuffers::Device { video, audio, input, out_video, out_audio, output } => {
                (video, audio, input, out_video, out_audio, output)
            }
            VelocityBuffers::Host(video, audio) => {
                let v = self.wsl.off_act;
                let a = (v + std::mem::size_of_val(video)).next_multiple_of(256);
                self.ws.upload_slice(v, video, stream)?;
                let vx = self.ws.ptr_offset(v);
                let ax = if aud_t > 0 {
                    self.ws.upload_slice(a, audio, stream)?;
                    self.ws.ptr_offset(a)
                } else {
                    std::ptr::null_mut()
                };
                (vx.cast_const(), ax.cast_const(), DType::F32, vx, ax, DType::F32)
            }
        };
        let _head_held = self.head_weights()?;
        let (block_mods, final_mods) = self.adaln.eval_step_mods(&self.backend, &unique_t)?;
        self.ws
            .upload_slice(self.wsl.off_seg_ids, &seg_ids, stream)?;
        if self.cached_rope_uploaded_key != Some(gkey) {
            let geo = &self.cached_geo.as_ref().unwrap().1;
            self.ws
                .upload_slice(self.wsl.off_cos, &geo.cos_tab, stream)?;
            self.ws
                .upload_slice(self.wsl.off_sin, &geo.sin_tab, stream)?;
            self.cached_rope_uploaded_key = Some(gkey);
        }
        self.ws
            .upload_slice(self.wsl.off_step_mods, &block_mods, stream)?;

        {
            let geo = &self.cached_geo.as_ref().unwrap().1;
            self.embed_and_pack_into_device(
                geo,
                refined_text_bf16,
                vx_dev,
                vid_t,
                orig_h,
                orig_w,
                ax_dev,
                aud_t,
                in_dtype,
                self.ws.ptr_offset(self.wsl.off_h),
            )?;
        }

        let _legacy_attn_guard = attn_cfg.install_fallback_guard_if_unset();
        let (sol_sigma_start, sol_sigma_end) = (0.0f32, 1.0f32);
        let step_in_sol = false;
        let num_mod_segs = 3 * unique_t.len();
        let hook_mask = self
            .hook_rt
            .as_ref()
            .map(|rt| rt.active_hook_bitmask())
            .unwrap_or(0);
        let has_ctrl = !self.control_hooks.is_empty();
        let mut ctrl_audio_spans: Vec<(usize, usize)> = Vec::new();
        let mut ctrl_target_v_start = 0usize;
        let ctrl_h_tok = orig_h.div_ceil(2);
        let ctrl_w_tok = orig_w.div_ceil(2);
        if has_ctrl {
            let mut cond_img_spans = Vec::new();
            let geo = &self.cached_geo.as_ref().unwrap().1;
            ctrl_target_v_start = geo.target_video_start;
            let tv_rows = geo.target_video_rows;
            for &(a, b_end, k) in &geo.segments {
                match k {
                    H3SegKind::Cond | H3SegKind::RefImg => cond_img_spans.push((a, b_end)),
                    H3SegKind::CondAudio | H3SegKind::RefAudio | H3SegKind::Audio => {
                        ctrl_audio_spans.push((a, b_end))
                    }
                    _ => {}
                }
            }
            let curve = self.adaln.curve()?;
            let curve_opt = curve
                .as_ref()
                .map(|w| (w.spec.table.as_slice(), w.spec.grid_n, w.spec.t_dim));
            for &hk in &self.control_hooks {
                unsafe {
                    (&mut *hk).on_precompute_step(
                        &self.backend,
                        curve_opt,
                        &unique_t,
                        self.ws.ptr_offset(self.wsl.off_h),
                        self.ws.ptr_offset(self.wsl.off_seg_ids) as *const i32,
                        self.ws.ptr_offset(self.wsl.off_cos) as *const f32,
                        self.ws.ptr_offset(self.wsl.off_sin) as *const f32,
                        seq_len,
                        &cond_img_spans,
                        &ctrl_audio_spans,
                        ctrl_target_v_start,
                        tv_rows,
                        vid_t,
                        ctrl_h_tok,
                        ctrl_w_tok,
                        &geo.layout,
                        attn_cfg,
                    )?;
                }
            }
        }

        // Adapter weights take device memory as the model's own weights leave it; a pass
        // that streams them is not replayed from a graph.
        let hook_pass = match self.hook_rt.as_mut() {
            Some(rt) => rt.begin_pass(self.streamer.streams_weights())?,
            None => None,
        };
        let graph_sig = if has_ctrl || hook_pass.is_some() {
            None
        } else {
            Some(
                (((seq_len as u64) << 16) | ((num_mod_segs as u64) << 2) | u64::from(step_in_sol))
                    ^ hook_mask.wrapping_mul(0x517C_C1B7_2722_0A95),
            )
        };

        let specs = &self.specs;
        let wsl = &self.wsl;
        let ws = &self.ws;
        let hook_rt_ref = self.hook_rt.as_ref();
        let ctrl_hooks_ref = &self.control_hooks;
        let layout_ref = &self.cached_geo.as_ref().unwrap().1.layout;
        self.streamer
            .run_all(graph_sig, |bi, blob_ptr, be| unsafe {
                Self::exec_one_block_on_state(
                    specs,
                    wsl,
                    ws,
                    hook_rt_ref,
                    bi,
                    blob_ptr,
                    be,
                    ws.ptr_offset(wsl.off_h),
                    ws.ptr_offset(wsl.off_seg_ids) as *const i32,
                    ws.ptr_offset(wsl.off_cos) as *const f32,
                    ws.ptr_offset(wsl.off_sin) as *const f32,
                    ws.ptr_offset(wsl.off_step_mods) as *const f32,
                    num_mod_segs,
                    seq_len,
                    sigma,
                    sol_sigma_start,
                    sol_sigma_end,
                    layout_ref,
                    attn_cfg,
                )?;
                if has_ctrl {
                    for &hk in ctrl_hooks_ref {
                        (&mut *hk).on_inject_after_block(
                            be,
                            bi,
                            ws.ptr_offset(wsl.off_h),
                            seq_len,
                            &ctrl_audio_spans,
                            ctrl_target_v_start,
                            vid_t,
                            ctrl_h_tok,
                            ctrl_w_tok,
                        )?;
                    }
                }
                Ok(())
            })?;
        if let Some(pass) = hook_pass {
            pass.finish()?;
        }

        {
            let geo = &self.cached_geo.as_ref().unwrap().1;
            self.run_final_layer_to_device(
                geo,
                self.ws.ptr_offset(self.wsl.off_h),
                &final_mods,
                &final_seg_ids,
                unique_t.len(),
                vid_t,
                orig_h,
                orig_w,
                aud_t,
                sigma,
                out_vx_dev,
                out_ax_dev,
                out_dtype,
            )?;
        }

        if !caller_stream.is_null() && caller_stream != stream {
            self.ext_out_ev.record(stream)?;
            self.ext_out_ev.wait_on(caller_stream)?;
        } else if caller_stream.is_null() {
            self.backend.sync_compute()?;
        }
        Ok(())
    }

    /// Evaluates a single `_forward` velocity prediction `(vel_v, vel_a_raw)` on stream-native `(video_x, audio_carried)`.
    /// Uses cached `PackedGeometry` + GPU-resident patchify/unpatchify!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_raw_velocity(
        &mut self,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        video_x: &[f32],
        audio_carried: &[f32],
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        cond: &H3Conditioning,
        attn_cfg: &AttentionConfig,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_raw_velocity_view(
            refined_text_bf16, token_tags, video_x, audio_carried, vid_t, orig_h, orig_w, aud_t,
            sigma, cond.into(), attn_cfg,
        )
    }

    /// `forward_raw_velocity` on a view of the conditioning.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_raw_velocity_view(
        &mut self,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        video_x: &[f32],
        audio_carried: &[f32],
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        cond: H3CondView<'_>,
        attn_cfg: &AttentionConfig,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let v_elems = VIDEO_CHANNELS * vid_t * orig_h * orig_w;
        let a_elems = AUDIO_CHANNELS * 2 * aud_t;
        anyhow::ensure!(video_x.len() == v_elems && audio_carried.len() == a_elems,
            "MiniMax velocity input does not match the video/audio geometry");
        unsafe {
            self.evaluate_velocity(
                refined_text_bf16,
                token_tags,
                VelocityBuffers::Host(video_x, audio_carried),
                vid_t,
                orig_h,
                orig_w,
                aud_t,
                sigma,
                cond,
                attn_cfg,
                self.backend.compute_stream(),
            )?;
        }
        let off_v_stage = self.wsl.off_act;
        let off_a_stage = (off_v_stage + v_elems * 4).next_multiple_of(256);
        let vv = self.ws.download_vec::<f32>(off_v_stage, v_elems)?;
        let va = if a_elems > 0 {
            self.ws.download_vec::<f32>(off_a_stage, a_elems)?
        } else {
            Vec::new()
        };
        let _ = (unpatchify_video_cropped, unpack_audio);
        Ok((vv, va))
    }

    /// Evaluates one single-step `_forward` velocity prediction `(vel_v, vel_a_raw)` on an
    /// explicit per-workflow `ExecutionContext` against shared immutable `&self` weights!
    /// - Runs simultaneously on independent CUDA streams + per-lane `CudaGraph`s when weights are
    ///   resident (`1.0x` device `weights_bytes`).
    /// - Automatically interleaves step-by-step via `lock_streaming_pass()` + `leave_workspace_idle()`
    ///   when streaming or under tight VRAM (`8.0 GiB`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_raw_velocity_with_context(
        &self,
        ctx: &mut ExecutionContext,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        video_x: &[f32],
        audio_carried: &[f32],
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        cond: &H3Conditioning,
        attn_cfg: &AttentionConfig,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_span_velocity_with_context(
            ctx,
            refined_text_bf16,
            token_tags,
            video_x,
            audio_carried,
            vid_t,
            orig_h,
            orig_w,
            aud_t,
            sigma,
            cond,
            attn_cfg,
            BlockSpan::whole(),
        )?
        .context("a whole forward returned no prediction")
    }

    /// Limits the blocks this model places and runs on its device to `window`, for a
    /// forward whose other blocks run on another device, or lifts the limit with `None`.
    /// See `BlockStreamer::set_block_window`.
    pub fn set_block_window(&mut self, window: Option<std::ops::Range<usize>>) -> Result<()> {
        if window.is_some() && !self.control_hooks.is_empty() {
            bail!("a block window does not carry control residuals between devices; detach the controls or run the model on one device");
        }
        self.streamer.set_block_window(window)
    }

    /// The blocks this model is limited to, when it is.
    pub fn block_window(&self) -> Option<std::ops::Range<usize>> {
        self.streamer.block_window()
    }

    /// Device memory each block takes when it is resident whole.
    pub fn block_device_bytes(&self) -> Vec<usize> {
        self.streamer.block_device_bytes()
    }

    /// Device memory this model's blocks can take on its device as the device is now.
    /// See `BlockStreamer::block_room_bytes`.
    pub fn block_room_bytes(&self) -> usize {
        self.streamer.block_room_bytes()
    }

    /// `forward_raw_velocity_with_context` over this model's block window, as one stage of
    /// a forward split over devices (`dinkster_nn::run_block_pipeline`). The first stage
    /// embeds the inputs; a later one takes the `[seq_len, HIDDEN_SIZE]` hidden state from
    /// `span.receive`. All but the last give theirs to `span.hand_on` and return `None`;
    /// the last applies the final layer and returns the prediction. Every stage computes
    /// its own step constants. With the default span and no window this is the whole
    /// forward.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_span_velocity_with_context(
        &self,
        ctx: &mut ExecutionContext,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        video_x: &[f32],
        audio_carried: &[f32],
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        cond: &H3Conditioning,
        attn_cfg: &AttentionConfig,
        span: BlockSpan<'_>,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        let window = self.streamer.block_window();
        span.blocks(window.clone(), NUM_LAYERS)?;
        let BlockSpan { receive, hand_on } = span;
        if window.is_some() && !self.control_hooks.is_empty() {
            bail!("a block window does not carry control residuals between devices");
        }
        ctx.backend().bind_thread();
        ctx.check_cancelled()?;
        let v_elems = VIDEO_CHANNELS * vid_t * orig_h * orig_w;
        let a_elems = AUDIO_CHANNELS * 2 * aud_t;
        let align256 = |x: usize| (x + 255) & !255;

        let text_len = token_tags.len();
        let gkey = h3_cond_fingerprint(text_len, vid_t, orig_h, orig_w, aud_t, cond.into());
        let geo = build_general_packed_geometry(
            text_len,
            vid_t,
            orig_h,
            orig_w,
            aud_t,
            cond,
            &self.inv_freq,
        );
        let sigma_v = sigma.max(1e-6);
        let sigma_a = time_shift_sigma(sigma_v, SHIFT_VIDEO, SHIFT_AUDIO);
        let (unique_t, seg_ids, final_seg_ids) = build_step_seg_ids_and_unique_t(
            &geo,
            token_tags,
            sigma_v,
            sigma_a,
            cond.visual_cond_noise_aug,
            cond.audio_cond_noise_aug,
        );
        let seq_len = geo.seq_len;
        let max_embed = geo
            .total_video_embed_rows
            .max(geo.total_audio_embed_rows)
            .max(1024);
        let max_hr = self
            .hook_rt
            .as_ref()
            .map(|r| r.max_rank_sum())
            .unwrap_or(0)
            .max(256);
        let has_non_int8_attn = self.specs.iter().any(|b| {
            [&b.qkv_proj, &b.out_proj].iter().any(|sp| {
                !matches!(sp.encoding, dinkster_nn::LinearEncoding::Int8ConvRot { .. })
            })
        });
        let wsl = WorkspaceLayout::plan(
            ctx.backend(),
            seq_len.max(1024),
            max_embed,
            unique_t.len().max(4),
            max_hr,
            self.v_out_spec.out_features,
            attn_cfg,
            has_non_int8_attn,
        );

        let guard = self.streamer.enter_context_pass(ctx, wsl.total_ws)?;
        let cur_ws_ptr = guard.ws_ptr();
        let be_lane = Arc::clone(ctx.backend());
        let stream = be_lane.compute_stream();

        if ctx.mark_prewarmed(seq_len as u64) {
            let _held = self.streamer.hold_addresses();
            if let Some(dummy_blob) = self.streamer.any_block_or_slot_ptr() {
                let scratch = LinearScratch {
                    q_act_i8: ctx.ws.ptr_offset(wsl.off_qi8) as *mut i8,
                    row_scales: ctx.ws.ptr_offset(wsl.off_rsc) as *mut f32,
                    c_i32: ctx.ws.ptr_offset(wsl.off_ci32) as *mut i32,
                    act_buf: ctx.ws.ptr_offset(wsl.off_act),
                };
                unsafe {
                    dinkster_hal::memset_async(
                        ctx.ws.as_mut_ptr(),
                        0,
                        wsl.off_seg_ids,
                        stream,
                    )?;
                    let (qkv_proj_scratch, out_proj_scratch) = wsl.seq_scratch(&ctx.ws, seq_len);
                    prewarm_linear_exec(
                        &be_lane,
                        &self.specs[0].qkv_proj,
                        dummy_blob,
                        ctx.ws.ptr_offset(wsl.off_norm),
                        seq_len,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        ctx.ws.ptr_offset(wsl.off_qkv),
                        &qkv_proj_scratch,
                    )?;
                    prewarm_linear_exec(
                        &be_lane,
                        &self.specs[0].out_proj,
                        dummy_blob,
                        ctx.ws.ptr_offset(wsl.off_attn),
                        seq_len,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        ctx.ws.ptr_offset(wsl.off_qkv),
                        &out_proj_scratch,
                    )?;
                    let mut m_rem = seq_len;
                    while m_rem > 0 {
                        let tm = m_rem.min(wsl.mlp_tile_m);
                        prewarm_linear_exec(
                            &be_lane,
                            &self.specs[0].fc1,
                            dummy_blob,
                            ctx.ws.ptr_offset(wsl.off_norm),
                            tm,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            ctx.ws.ptr_offset(wsl.off_qkv),
                            &scratch,
                        )?;
                        prewarm_linear_exec(
                            &be_lane,
                            &self.specs[0].fc2,
                            dummy_blob,
                            ctx.ws.ptr_offset(wsl.off_qkv),
                            tm,
                            DType::BF16,
                            InputAct::SwiGlu,
                            std::ptr::null(),
                            ctx.ws.ptr_offset(wsl.off_norm),
                            &scratch,
                        )?;
                        prewarm_linear_exec(
                            &be_lane,
                            &self.specs[0].fc2,
                            dummy_blob,
                            ctx.ws.ptr_offset(wsl.off_qkv),
                            tm,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            ctx.ws.ptr_offset(wsl.off_norm),
                            &scratch,
                        )?;
                        m_rem -= tm;
                    }
                    let q_ptr = ctx.ws.ptr_offset(wsl.off_qkv);
                    let k_ptr = (q_ptr as *mut u8).add(ATTN_INNER * 2) as *mut c_void;
                    let v_ptr = (q_ptr as *const u8).add(2 * ATTN_INNER * 2) as *const c_void;
                    let pw_s = seq_len.min(128);
                    let _ = flash_attn_bf16_checked(
                        q_ptr,
                        pw_s * QKV_DIM,
                        QKV_DIM,
                        k_ptr,
                        pw_s * QKV_DIM,
                        QKV_DIM,
                        v_ptr,
                        pw_s * QKV_DIM,
                        QKV_DIM,
                        ctx.ws.ptr_offset(wsl.off_attn),
                        1,
                        pw_s,
                        pw_s,
                        NUM_HEADS,
                        NUM_HEADS,
                        HEAD_DIM,
                        false,
                        stream,
                    );
                }
            }
        }

        let off_v_stage = wsl.off_act;
        let off_a_stage = align256(off_v_stage + v_elems * 4);
        if receive.is_none() {
            ctx.ws.upload_slice(off_v_stage, video_x, stream)?;
            if a_elems > 0 {
                ctx.ws.upload_slice(off_a_stage, audio_carried, stream)?;
            }
        }
        let vx_dev = ctx.ws.ptr_offset(off_v_stage);
        let ax_dev = if a_elems > 0 {
            ctx.ws.ptr_offset(off_a_stage)
        } else {
            std::ptr::null_mut()
        };

        let (block_mods, final_mods) = self.adaln.eval_step_mods(&be_lane, &unique_t)?;
        let tap = if receive.is_none() && window.is_none() {
            crate::lane_tap::begin_forward(geo.target_video_start)
        } else {
            None
        };
        if tap.is_some() {
            let encoding = |spec: Option<&LinearSpec>| {
                format!("{:?}", spec.map(|spec| &spec.encoding)).replace('"', "'")
            };
            crate::lane_tap::note(
                "forward",
                &format!(
                    "\"sigma\": {sigma:e}, \"unique_t\": {}, \"seq_len\": {seq_len}, \"text_len\": {text_len}, \
                     \"audio_start\": {}, \"video_start\": {}, \"seg_ids_checksum\": {}, \
                     \"video_patch_proj\": \"{}\", \"audio_patch_proj\": \"{}\", \"video_out\": \"{}\", \
                     \"audio_out\": \"{}\", \"block0_qkv_proj\": \"{}\", \"block0_out_proj\": \"{}\"",
                    crate::lane_tap::json_f32(&unique_t),
                    geo.target_audio_start,
                    geo.target_video_start,
                    crate::lane_tap::checksum(bytemuck::cast_slice(seg_ids.as_slice())),
                    encoding(Some(&self.v_patch_spec)),
                    encoding(self.a_patch_spec.as_ref()),
                    encoding(Some(&self.v_out_spec)),
                    encoding(self.a_out_spec.as_ref()),
                    encoding(Some(&self.specs[0].qkv_proj)),
                    encoding(Some(&self.specs[0].out_proj)),
                ),
            )?;
            crate::lane_tap::full(
                "in-video",
                "f32",
                &[VIDEO_CHANNELS, vid_t, orig_h, orig_w],
                bytemuck::cast_slice(video_x),
            )?;
            crate::lane_tap::full(
                "in-audio-carried",
                "f32",
                &[AUDIO_CHANNELS, 2, aud_t],
                bytemuck::cast_slice(audio_carried),
            )?;
            crate::lane_tap::full(
                "text-refined",
                "bf16",
                &[text_len, HIDDEN_SIZE],
                refined_text_bf16,
            )?;
            let block0 = 6 * 3 * unique_t.len() * HIDDEN_SIZE;
            crate::lane_tap::full(
                "mods-block0",
                "f32",
                &[6, 3 * unique_t.len(), HIDDEN_SIZE],
                bytemuck::cast_slice(&block_mods[..block0]),
            )?;
            crate::lane_tap::full(
                "mods-final",
                "f32",
                &[2, unique_t.len(), HIDDEN_SIZE],
                bytemuck::cast_slice(final_mods.as_slice()),
            )?;
        }
        ctx.ws.upload_slice(wsl.off_seg_ids, &seg_ids, stream)?;
        if !ctx.check_or_set_uploaded_key(cur_ws_ptr, gkey) {
            ctx.ws.upload_slice(wsl.off_cos, &geo.cos_tab, stream)?;
            ctx.ws.upload_slice(wsl.off_sin, &geo.sin_tab, stream)?;
        }
        ctx.ws.upload_slice(wsl.off_step_mods, &block_mods, stream)?;

        let hidden = [CarriedBuf {
            ptr: ctx.ws.ptr_offset(wsl.off_h),
            bytes: seq_len * HIDDEN_SIZE * 2,
        }];
        match receive {
            Some(receive) => receive(&be_lane, &hidden)?,
            None => unsafe {
                self.embed_and_pack_into_device_with_ws(
                    &be_lane,
                    &ctx.ws,
                    &wsl,
                    &geo,
                    refined_text_bf16,
                    vx_dev,
                    vid_t,
                    orig_h,
                    orig_w,
                    ax_dev,
                    aud_t,
                    DType::F32,
                    ctx.ws.ptr_offset(wsl.off_h),
                )?;
            },
        }

        if tap.is_some() {
            crate::lane_tap::rows(
                "rows-embed",
                "bf16",
                HIDDEN_SIZE,
                &ctx.ws.download_vec::<u8>(wsl.off_h, seq_len * HIDDEN_SIZE * 2)?,
            )?;
        }
        let _legacy_attn_guard = attn_cfg.install_fallback_guard_if_unset();
        let num_mod_segs = 3 * unique_t.len();
        let has_hooks = self.hook_rt.is_some() || !self.control_hooks.is_empty();
        let graph_sig = if has_hooks || crate::lane_tap::enabled() {
            None
        } else {
            Some(((seq_len as u64) << 16) | ((num_mod_segs as u64) << 2))
        };

        let specs = &self.specs;
        let hook_rt_ref = self.hook_rt.as_ref();
        let layout_ref = &geo.layout;
        let ws_ptr_raw = &ctx.ws as *const ManagedWorkspace;
        self.streamer
            .run_all_in_context_pass(&guard, ctx, graph_sig, |bi, blob_ptr, be| unsafe {
                let ws_ref = &*ws_ptr_raw;
                let block = Self::exec_one_block_on_state(
                    specs,
                    &wsl,
                    ws_ref,
                    hook_rt_ref,
                    bi,
                    blob_ptr,
                    be,
                    ws_ref.ptr_offset(wsl.off_h),
                    ws_ref.ptr_offset(wsl.off_seg_ids) as *const i32,
                    ws_ref.ptr_offset(wsl.off_cos) as *const f32,
                    ws_ref.ptr_offset(wsl.off_sin) as *const f32,
                    ws_ref.ptr_offset(wsl.off_step_mods) as *const f32,
                    num_mod_segs,
                    seq_len,
                    sigma,
                    0.0,
                    1.0,
                    layout_ref,
                    attn_cfg,
                );
                if block.is_ok() && crate::lane_tap::tapping() && matches!(bi, 0 | 1 | 24 | 49) {
                    crate::lane_tap::rows(
                        &format!("rows-block{bi}"),
                        "bf16",
                        HIDDEN_SIZE,
                        &ws_ref.download_vec::<u8>(wsl.off_h, seq_len * HIDDEN_SIZE * 2)?,
                    )?;
                }
                block
            })?;

        if let Some(hand_on) = hand_on {
            // The next stage copies the hidden state out of this workspace, which stays
            // as it is until the caller lets it go idle.
            be_lane.sync_compute()?;
            hand_on(&be_lane, &hidden)?;
            drop(guard);
            return Ok(None);
        }

        unsafe {
            self.run_final_layer_to_device_with_ws(
                &be_lane,
                &ctx.ws,
                &wsl,
                &geo,
                ctx.ws.ptr_offset(wsl.off_h),
                &final_mods,
                &final_seg_ids,
                unique_t.len(),
                vid_t,
                orig_h,
                orig_w,
                aud_t,
                sigma,
                vx_dev,
                ax_dev,
                DType::F32,
            )?;
        }

        let vv = ctx.ws.download_vec::<f32>(off_v_stage, v_elems)?;
        let va = if a_elems > 0 {
            ctx.ws.download_vec::<f32>(off_a_stage, a_elems)?
        } else {
            Vec::new()
        };
        if tap.is_some() {
            crate::lane_tap::full(
                "pred-video",
                "f32",
                &[VIDEO_CHANNELS, vid_t, orig_h, orig_w],
                bytemuck::cast_slice(vv.as_slice()),
            )?;
            crate::lane_tap::full(
                "pred-audio",
                "f32",
                &[AUDIO_CHANNELS, 2, aud_t],
                bytemuck::cast_slice(va.as_slice()),
            )?;
        }
        drop(tap);
        guard.finish_pass(ctx)?;
        ctx.leave_workspace_idle();
        Ok(Some((vv, va)))
    }

    /// Evaluates `B >= 2` independent lanes (e.g. `CFG` positive + negative conditioning with
    /// equal or unequal prompt lengths, or multi-seed batching) in **one** single-pass streaming
    /// evaluation over `total_rows = sum_b(seq_len_b)`:
    /// - Streams and multiplies all 50 blocks' weights (`qkv_proj`, `out_proj`, `fc1`, `fc2`) ONCE
    ///   across all `B` lanes instead of `B` times (`~2x` offloading speedup at `B = 2`).
    /// - Keeps per-lane self-attention strictly isolated (`[row_off_b .. row_off_b + seq_len_b]`),
    ///   using a single batched `B`-lane FlashAttention kernel when `seq_len`s match and exact
    ///   zero-padding slice launches when prompt lengths differ.
    pub fn forward_batched_velocity_with_context(
        &self,
        ctx: &mut ExecutionContext,
        lanes: &[H3BatchLaneInput<'_>],
        sigma: f32,
        attn_cfg: &AttentionConfig,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        if lanes.is_empty() {
            return Ok(Vec::new());
        }
        if lanes.len() == 1 {
            let l0 = &lanes[0];
            let single = self.forward_raw_velocity_with_context(
                ctx,
                l0.refined_text_bf16,
                l0.token_tags,
                l0.video_x,
                l0.audio_carried,
                l0.vid_t,
                l0.orig_h,
                l0.orig_w,
                l0.aud_t,
                sigma,
                l0.cond,
                attn_cfg,
            )?;
            return Ok(vec![single]);
        }
        if self.block_range != (0, NUM_LAYERS) {
            bail!(
                "forward_batched_velocity_with_context requires full layer range (0..{NUM_LAYERS}), got {:?}",
                self.block_range
            );
        }

        ctx.backend().bind_thread();
        ctx.check_cancelled()?;
        let align256 = |x: usize| (x + 255) & !255;
        let sigma_v = sigma.max(1e-6);
        let sigma_a = time_shift_sigma(sigma_v, SHIFT_VIDEO, SHIFT_AUDIO);

        struct LanePrepared {
            geo: PackedGeometry,
            unique_t: Vec<f32>,
            seg_ids: Vec<i32>,
            final_seg_ids: Vec<i32>,
            row_off: usize,
            v_elems: usize,
            a_elems: usize,
        }

        let mut prep = Vec::with_capacity(lanes.len());
        let mut merged_unique_t = Vec::new();
        let mut total_rows = 0usize;
        let mut max_embed = 1024usize;
        for ln in lanes {
            let geo = build_general_packed_geometry(
                ln.token_tags.len(),
                ln.vid_t,
                ln.orig_h,
                ln.orig_w,
                ln.aud_t,
                ln.cond,
                &self.inv_freq,
            );
            let (unique_t, seg_ids, final_seg_ids) = build_step_seg_ids_and_unique_t(
                &geo,
                ln.token_tags,
                sigma_v,
                sigma_a,
                ln.cond.visual_cond_noise_aug,
                ln.cond.audio_cond_noise_aug,
            );
            merged_unique_t.extend_from_slice(&unique_t);
            max_embed = max_embed
                .max(geo.total_video_embed_rows)
                .max(geo.total_audio_embed_rows);
            let row_off = total_rows;
            total_rows += geo.seq_len;
            prep.push(LanePrepared {
                geo,
                unique_t,
                seg_ids,
                final_seg_ids,
                row_off,
                v_elems: VIDEO_CHANNELS * ln.vid_t * ln.orig_h * ln.orig_w,
                a_elems: AUDIO_CHANNELS * 2 * ln.aud_t,
            });
        }
        merged_unique_t.sort_by(|a, b| a.total_cmp(b));
        merged_unique_t.dedup_by(|a, b| a.to_bits() == b.to_bits());
        let mut merged_t_map = BTreeMap::new();
        for (idx, &tv) in merged_unique_t.iter().enumerate() {
            merged_t_map.insert(tv.to_bits(), idx as i32);
        }

        let mut merged_seg_ids = Vec::with_capacity(total_rows);
        let mut merged_cos = Vec::with_capacity(total_rows * ROT_PAIRS);
        let mut merged_sin = Vec::with_capacity(total_rows * ROT_PAIRS);
        let mut lane_spans = Vec::with_capacity(lanes.len());
        let mut remapped_final_segs = Vec::with_capacity(lanes.len());
        let mut batch_hash = 0xcbf2_9ce4_8422_2325u64;
        for lp in &prep {
            lane_spans.push((lp.row_off, lp.geo.seq_len));
            batch_hash = (batch_hash ^ (lp.geo.seq_len as u64)).wrapping_mul(0x1000_0000_01b3);
            for &sid in &lp.seg_ids {
                let old_slot = (sid / 3) as usize;
                let tag = sid % 3;
                let new_slot = merged_t_map[&lp.unique_t[old_slot].to_bits()];
                merged_seg_ids.push(new_slot * 3 + tag);
            }
            merged_cos.extend_from_slice(&lp.geo.cos_tab);
            merged_sin.extend_from_slice(&lp.geo.sin_tab);
            let f_remap: Vec<i32> = lp
                .final_seg_ids
                .iter()
                .map(|&fid| merged_t_map[&lp.unique_t[fid as usize].to_bits()])
                .collect();
            remapped_final_segs.push(f_remap);
        }

        let max_hr = self
            .hook_rt
            .as_ref()
            .map(|r| r.max_rank_sum())
            .unwrap_or(0)
            .max(256);
        let has_non_int8_attn = self.specs.iter().any(|b| {
            [&b.qkv_proj, &b.out_proj].iter().any(|sp| {
                !matches!(sp.encoding, dinkster_nn::LinearEncoding::Int8ConvRot { .. })
            })
        });
        let wsl = WorkspaceLayout::plan(
            ctx.backend(),
            total_rows.max(1024),
            max_embed,
            merged_unique_t.len().max(4),
            max_hr,
            self.v_out_spec.out_features,
            attn_cfg,
            has_non_int8_attn,
        );

        let guard = self.streamer.enter_context_pass(ctx, wsl.total_ws)?;
        let _ = ctx.check_or_set_uploaded_key(guard.ws_ptr(), u64::MAX - 17);
        let be_lane = Arc::clone(ctx.backend());
        let stream = be_lane.compute_stream();

        if ctx.mark_prewarmed(((total_rows as u64) << 24) ^ 0x4241_5443) {
            let _held = self.streamer.hold_addresses();
            if let Some(dummy_blob) = self.streamer.any_block_or_slot_ptr() {
                let scratch = LinearScratch {
                    q_act_i8: ctx.ws.ptr_offset(wsl.off_qi8) as *mut i8,
                    row_scales: ctx.ws.ptr_offset(wsl.off_rsc) as *mut f32,
                    c_i32: ctx.ws.ptr_offset(wsl.off_ci32) as *mut i32,
                    act_buf: ctx.ws.ptr_offset(wsl.off_act),
                };
                unsafe {
                    dinkster_hal::memset_async(
                        ctx.ws.as_mut_ptr(),
                        0,
                        wsl.off_seg_ids,
                        stream,
                    )?;
                    let (qkv_proj_scratch, out_proj_scratch) =
                        wsl.seq_scratch(&ctx.ws, total_rows);
                    prewarm_linear_exec(
                        &be_lane,
                        &self.specs[0].qkv_proj,
                        dummy_blob,
                        ctx.ws.ptr_offset(wsl.off_norm),
                        total_rows,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        ctx.ws.ptr_offset(wsl.off_qkv),
                        &qkv_proj_scratch,
                    )?;
                    prewarm_linear_exec(
                        &be_lane,
                        &self.specs[0].out_proj,
                        dummy_blob,
                        ctx.ws.ptr_offset(wsl.off_attn),
                        total_rows,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        ctx.ws.ptr_offset(wsl.off_qkv),
                        &out_proj_scratch,
                    )?;
                    let mut m_rem = total_rows;
                    while m_rem > 0 {
                        let tm = m_rem.min(wsl.mlp_tile_m);
                        prewarm_linear_exec(
                            &be_lane,
                            &self.specs[0].fc1,
                            dummy_blob,
                            ctx.ws.ptr_offset(wsl.off_norm),
                            tm,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            ctx.ws.ptr_offset(wsl.off_qkv),
                            &scratch,
                        )?;
                        prewarm_linear_exec(
                            &be_lane,
                            &self.specs[0].fc2,
                            dummy_blob,
                            ctx.ws.ptr_offset(wsl.off_qkv),
                            tm,
                            DType::BF16,
                            InputAct::SwiGlu,
                            std::ptr::null(),
                            ctx.ws.ptr_offset(wsl.off_norm),
                            &scratch,
                        )?;
                        m_rem -= tm;
                    }
                }
            }
        }

        let (block_mods, final_mods) = self.adaln.eval_step_mods(&be_lane, &merged_unique_t)?;
        ctx.ws.upload_slice(wsl.off_seg_ids, &merged_seg_ids, stream)?;
        ctx.ws.upload_slice(wsl.off_cos, &merged_cos, stream)?;
        ctx.ws.upload_slice(wsl.off_sin, &merged_sin, stream)?;
        ctx.ws.upload_slice(wsl.off_step_mods, &block_mods, stream)?;

        for (b_idx, ln) in lanes.iter().enumerate() {
            let lp = &prep[b_idx];
            let off_v_stage = wsl.off_act;
            let off_a_stage = align256(off_v_stage + lp.v_elems * 4);
            ctx.ws.upload_slice(off_v_stage, ln.video_x, stream)?;
            if lp.a_elems > 0 {
                ctx.ws.upload_slice(off_a_stage, ln.audio_carried, stream)?;
            }
            let vx_dev = ctx.ws.ptr_offset(off_v_stage);
            let ax_dev = if lp.a_elems > 0 {
                ctx.ws.ptr_offset(off_a_stage)
            } else {
                std::ptr::null_mut()
            };
            unsafe {
                self.embed_and_pack_into_device_with_ws(
                    &be_lane,
                    &ctx.ws,
                    &wsl,
                    &lp.geo,
                    ln.refined_text_bf16,
                    vx_dev,
                    ln.vid_t,
                    ln.orig_h,
                    ln.orig_w,
                    ax_dev,
                    ln.aud_t,
                    DType::F32,
                    ctx.ws.ptr_offset(wsl.off_h + lp.row_off * HIDDEN_SIZE * 2),
                )?;
            }
        }

        let _legacy_attn_guard = attn_cfg.install_fallback_guard_if_unset();
        let num_mod_segs = 3 * merged_unique_t.len();
        let has_hooks = self.hook_rt.is_some() || !self.control_hooks.is_empty();
        let graph_sig = if has_hooks {
            None
        } else {
            Some(batch_hash ^ ((num_mod_segs as u64) << 2) ^ 0x4232_0000_0000_0000)
        };

        let specs = &self.specs;
        let hook_rt_ref = self.hook_rt.as_ref();
        let layout_ref = &prep[0].geo.layout;
        let spans_ref = lane_spans.as_slice();
        let ws_ptr_raw = &ctx.ws as *const ManagedWorkspace;
        self.streamer
            .run_all_in_context_pass(&guard, ctx, graph_sig, |bi, blob_ptr, be| unsafe {
                let ws_ref = &*ws_ptr_raw;
                Self::exec_one_block_on_state_full(
                    specs,
                    &wsl,
                    ws_ref,
                    hook_rt_ref,
                    bi,
                    bi,
                    blob_ptr,
                    be,
                    ws_ref.ptr_offset(wsl.off_h),
                    ws_ref.ptr_offset(wsl.off_seg_ids) as *const i32,
                    ws_ref.ptr_offset(wsl.off_cos) as *const f32,
                    ws_ref.ptr_offset(wsl.off_sin) as *const f32,
                    ws_ref.ptr_offset(wsl.off_step_mods) as *const f32,
                    num_mod_segs,
                    total_rows,
                    sigma,
                    0.0,
                    1.0,
                    layout_ref,
                    attn_cfg,
                    None,
                    Some(spans_ref),
                )
            })?;

        let mut outputs = Vec::with_capacity(lanes.len());
        for (b_idx, ln) in lanes.iter().enumerate() {
            let lp = &prep[b_idx];
            let off_v_stage = wsl.off_act;
            let off_a_stage = align256(off_v_stage + lp.v_elems * 4);
            let vx_dev = ctx.ws.ptr_offset(off_v_stage);
            let ax_dev = if lp.a_elems > 0 {
                ctx.ws.ptr_offset(off_a_stage)
            } else {
                std::ptr::null_mut()
            };
            unsafe {
                self.run_final_layer_to_device_with_ws(
                    &be_lane,
                    &ctx.ws,
                    &wsl,
                    &lp.geo,
                    ctx.ws.ptr_offset(wsl.off_h + lp.row_off * HIDDEN_SIZE * 2),
                    &final_mods,
                    &remapped_final_segs[b_idx],
                    merged_unique_t.len(),
                    ln.vid_t,
                    ln.orig_h,
                    ln.orig_w,
                    ln.aud_t,
                    sigma,
                    vx_dev,
                    ax_dev,
                    DType::F32,
                )?;
            }
            let vv = ctx.ws.download_vec::<f32>(off_v_stage, lp.v_elems)?;
            let va = if lp.a_elems > 0 {
                ctx.ws.download_vec::<f32>(off_a_stage, lp.a_elems)?
            } else {
                Vec::new()
            };
            outputs.push((vv, va));
        }

        guard.finish_pass(ctx)?;
        ctx.leave_workspace_idle();
        Ok(outputs)
    }

    /// Universal Multi-GPU Mode B (`BlockShard` / `PipelineParallel`): evaluates one single-step
    /// velocity prediction `(vel_v, vel_a_raw)` across contiguous block shards `0..K`, `K..N` on
    /// `stages`, transferring `[seq_len, HIDDEN_SIZE]` BF16 hidden states directly between GPUs
    /// via `p2p_handoff_bf16_activation` (`0` bytes streamed per steady step when shards fit in
    /// each GPU's budget, e.g. `19 GiB` DiT 100% resident across `2x 12 GiB` capped cards).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_sharded_velocity(
        stages: &mut [(&MiniMaxH3Model, &mut ExecutionContext)],
        clique: &MultiGpuCommClique,
        p2p_fp8: bool,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        video_x: &[f32],
        audio_carried: &[f32],
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        cond: &H3Conditioning,
        attn_cfg: &AttentionConfig,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if stages.is_empty() {
            bail!("forward_block_sharded_velocity requires at least 1 stage");
        }
        if stages.len() == 1 && stages[0].0.block_range == (0, NUM_LAYERS) {
            let (m0, ctx0) = &mut stages[0];
            return m0.forward_raw_velocity_with_context(
                ctx0,
                refined_text_bf16,
                token_tags,
                video_x,
                audio_carried,
                vid_t,
                orig_h,
                orig_w,
                aud_t,
                sigma,
                cond,
                attn_cfg,
            );
        }
        let mut expected = 0usize;
        for (m, _) in stages.iter() {
            if m.block_range.0 != expected {
                bail!(
                    "forward_block_sharded_velocity: non-contiguous block_range {:?}, expected start {expected}",
                    m.block_range
                );
            }
            expected = m.block_range.1;
        }
        if expected != NUM_LAYERS {
            bail!(
                "forward_block_sharded_velocity: stages end at {expected}, expected {NUM_LAYERS}"
            );
        }

        let first_m = stages[0].0;
        let v_elems = VIDEO_CHANNELS * vid_t * orig_h * orig_w;
        let a_elems = AUDIO_CHANNELS * 2 * aud_t;
        let align256 = |x: usize| (x + 255) & !255;

        let text_len = token_tags.len();
        let gkey = h3_cond_fingerprint(text_len, vid_t, orig_h, orig_w, aud_t, cond.into());
        let geo = build_general_packed_geometry(
            text_len,
            vid_t,
            orig_h,
            orig_w,
            aud_t,
            cond,
            &first_m.inv_freq,
        );
        let sigma_v = sigma.max(1e-6);
        let sigma_a = time_shift_sigma(sigma_v, SHIFT_VIDEO, SHIFT_AUDIO);
        let (unique_t, seg_ids, final_seg_ids) = build_step_seg_ids_and_unique_t(
            &geo,
            token_tags,
            sigma_v,
            sigma_a,
            cond.visual_cond_noise_aug,
            cond.audio_cond_noise_aug,
        );
        let seq_len = geo.seq_len;
        let max_embed = geo
            .total_video_embed_rows
            .max(geo.total_audio_embed_rows)
            .max(1024);
        let num_stages = stages.len();
        let mut prev_wsl_off_h = 0usize;
        let mut out_pair = (Vec::new(), Vec::new());

        for s_idx in 0..num_stages {
            let wsl = {
                let (m_cur, ctx_cur) = &mut stages[s_idx];
                ctx_cur.backend().bind_thread();
                ctx_cur.check_cancelled()?;
                let has_non_int8_attn = m_cur.specs.iter().any(|b| {
                    [&b.qkv_proj, &b.out_proj].iter().any(|sp| {
                        !matches!(sp.encoding, dinkster_nn::LinearEncoding::Int8ConvRot { .. })
                    })
                });
                let w = WorkspaceLayout::plan(
                    ctx_cur.backend(),
                    seq_len.max(1024),
                    max_embed,
                    unique_t.len().max(4),
                    256,
                    m_cur.v_out_spec.out_features,
                    attn_cfg,
                    has_non_int8_attn,
                );
                ctx_cur.fit_workspace(w.total_ws)?;
                w
            };

            if s_idx > 0 {
                let (left, right) = stages.split_at_mut(s_idx);
                let (_, prev_ctx) = &mut left[s_idx - 1];
                let (_, curr_ctx) = &mut right[0];
                let src_h = prev_ctx.ws.ptr_offset(prev_wsl_off_h) as *const c_void;
                let dst_h = curr_ctx.ws.ptr_offset(wsl.off_h);
                unsafe {
                    p2p_handoff_bf16_activation(
                        clique,
                        s_idx - 1,
                        prev_ctx,
                        src_h,
                        s_idx,
                        curr_ctx,
                        dst_h,
                        seq_len,
                        HIDDEN_SIZE,
                        p2p_fp8,
                    )?;
                }
                prev_ctx.leave_workspace_idle();
            }

            let (m_cur, ctx_cur) = &mut stages[s_idx];
            let guard = m_cur.streamer.enter_context_pass(ctx_cur, wsl.total_ws)?;
            let cur_ws_ptr = guard.ws_ptr();
            let be_lane = Arc::clone(ctx_cur.backend());
            let stream = be_lane.compute_stream();

            if ctx_cur.mark_prewarmed(seq_len as u64) {
                let _held = m_cur.streamer.hold_addresses();
                if let Some(dummy_blob) = m_cur.streamer.any_block_or_slot_ptr() {
                    let scratch = LinearScratch {
                        q_act_i8: ctx_cur.ws.ptr_offset(wsl.off_qi8) as *mut i8,
                        row_scales: ctx_cur.ws.ptr_offset(wsl.off_rsc) as *mut f32,
                        c_i32: ctx_cur.ws.ptr_offset(wsl.off_ci32) as *mut i32,
                        act_buf: ctx_cur.ws.ptr_offset(wsl.off_act),
                    };
                    unsafe {
                        let (qkv_proj_scratch, out_proj_scratch) =
                            wsl.seq_scratch(&ctx_cur.ws, seq_len);
                        prewarm_linear_exec(
                            &be_lane,
                            &m_cur.specs[0].qkv_proj,
                            dummy_blob,
                            ctx_cur.ws.ptr_offset(wsl.off_norm),
                            seq_len,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            ctx_cur.ws.ptr_offset(wsl.off_qkv),
                            &qkv_proj_scratch,
                        )?;
                        prewarm_linear_exec(
                            &be_lane,
                            &m_cur.specs[0].out_proj,
                            dummy_blob,
                            ctx_cur.ws.ptr_offset(wsl.off_attn),
                            seq_len,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            ctx_cur.ws.ptr_offset(wsl.off_qkv),
                            &out_proj_scratch,
                        )?;
                        let mut m_rem = seq_len;
                        while m_rem > 0 {
                            let tm = m_rem.min(wsl.mlp_tile_m);
                            prewarm_linear_exec(
                                &be_lane,
                                &m_cur.specs[0].fc1,
                                dummy_blob,
                                ctx_cur.ws.ptr_offset(wsl.off_norm),
                                tm,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                ctx_cur.ws.ptr_offset(wsl.off_qkv),
                                &scratch,
                            )?;
                            prewarm_linear_exec(
                                &be_lane,
                                &m_cur.specs[0].fc2,
                                dummy_blob,
                                ctx_cur.ws.ptr_offset(wsl.off_qkv),
                                tm,
                                DType::BF16,
                                InputAct::SwiGlu,
                                std::ptr::null(),
                                ctx_cur.ws.ptr_offset(wsl.off_norm),
                                &scratch,
                            )?;
                            m_rem -= tm;
                        }
                    }
                }
            }

            let off_v_stage = wsl.off_act;
            let off_a_stage = align256(off_v_stage + v_elems * 4);
            let (block_mods, final_mods) = m_cur.adaln.eval_step_mods(&be_lane, &unique_t)?;
            ctx_cur.ws.upload_slice(wsl.off_seg_ids, &seg_ids, stream)?;
            if !ctx_cur.check_or_set_uploaded_key(cur_ws_ptr, gkey) {
                ctx_cur.ws.upload_slice(wsl.off_cos, &geo.cos_tab, stream)?;
                ctx_cur.ws.upload_slice(wsl.off_sin, &geo.sin_tab, stream)?;
            }
            ctx_cur
                .ws
                .upload_slice(wsl.off_step_mods, &block_mods, stream)?;

            if s_idx == 0 {
                ctx_cur.ws.upload_slice(off_v_stage, video_x, stream)?;
                if a_elems > 0 {
                    ctx_cur
                        .ws
                        .upload_slice(off_a_stage, audio_carried, stream)?;
                }
                let vx_dev = ctx_cur.ws.ptr_offset(off_v_stage);
                let ax_dev = if a_elems > 0 {
                    ctx_cur.ws.ptr_offset(off_a_stage)
                } else {
                    std::ptr::null_mut()
                };
                unsafe {
                    m_cur.embed_and_pack_into_device_with_ws(
                        &be_lane,
                        &ctx_cur.ws,
                        &wsl,
                        &geo,
                        refined_text_bf16,
                        vx_dev,
                        vid_t,
                        orig_h,
                        orig_w,
                        ax_dev,
                        aud_t,
                        DType::F32,
                        ctx_cur.ws.ptr_offset(wsl.off_h),
                    )?;
                }
            }

            let _legacy_attn_guard = attn_cfg.install_fallback_guard_if_unset();
            let num_mod_segs = 3 * unique_t.len();
            let start_blk = m_cur.block_range.0;
            let graph_sig = Some(
                ((seq_len as u64) << 16)
                    | ((num_mod_segs as u64) << 2)
                    | ((start_blk as u64) << 40),
            );
            let specs_ref = &m_cur.specs;
            let layout_ref = &geo.layout;
            let ws_ptr_raw = &ctx_cur.ws as *const ManagedWorkspace;
            m_cur
                .streamer
                .run_all_in_context_pass(&guard, ctx_cur, graph_sig, |bi, blob_ptr, be| unsafe {
                    let ws_ref = &*ws_ptr_raw;
                    Self::exec_one_block_on_state_ext(
                        specs_ref,
                        &wsl,
                        ws_ref,
                        None,
                        bi,
                        start_blk + bi,
                        blob_ptr,
                        be,
                        ws_ref.ptr_offset(wsl.off_h),
                        ws_ref.ptr_offset(wsl.off_seg_ids) as *const i32,
                        ws_ref.ptr_offset(wsl.off_cos) as *const f32,
                        ws_ref.ptr_offset(wsl.off_sin) as *const f32,
                        ws_ref.ptr_offset(wsl.off_step_mods) as *const f32,
                        num_mod_segs,
                        seq_len,
                        sigma,
                        0.0,
                        1.0,
                        layout_ref,
                        attn_cfg,
                        None,
                    )
                })?;

            if s_idx + 1 == num_stages {
                let vx_dev = ctx_cur.ws.ptr_offset(off_v_stage);
                let ax_dev = if a_elems > 0 {
                    ctx_cur.ws.ptr_offset(off_a_stage)
                } else {
                    std::ptr::null_mut()
                };
                unsafe {
                    m_cur.run_final_layer_to_device_with_ws(
                        &be_lane,
                        &ctx_cur.ws,
                        &wsl,
                        &geo,
                        ctx_cur.ws.ptr_offset(wsl.off_h),
                        &final_mods,
                        &final_seg_ids,
                        unique_t.len(),
                        vid_t,
                        orig_h,
                        orig_w,
                        aud_t,
                        sigma,
                        vx_dev,
                        ax_dev,
                        DType::F32,
                    )?;
                }
                let vv = ctx_cur.ws.download_vec::<f32>(off_v_stage, v_elems)?;
                let va = if a_elems > 0 {
                    ctx_cur.ws.download_vec::<f32>(off_a_stage, a_elems)?
                } else {
                    Vec::new()
                };
                guard.finish_pass(ctx_cur)?;
                ctx_cur.leave_workspace_idle();
                out_pair = (vv, va);
            } else {
                be_lane.sync_compute()?;
                drop(guard);
                prev_wsl_off_h = wsl.off_h;
            }
        }
        Ok(out_pair)
    }

    /// Universal Multi-GPU Mode C (`1x`-Host-RAM `2D USP`: `Ulysses` `AllToAll` x Overlapped
    /// `LSE Ring Attention` + optional `FP8 E4M3` P2P compression): partitions sequence tokens
    /// across `ranks_and_ctxs` (`world_size = ulysses_degree * ring_degree`) so every rank runs
    /// all 50 DiT blocks on `1 / P` tokens simultaneously while sharing `1x` `Arc<SharedHostWeights>`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_usp2d_velocity(
        ranks_and_ctxs: &mut [(&MiniMaxH3Model, &mut ExecutionContext)],
        clique: &MultiGpuCommClique,
        usp_cfg: Usp2dConfig,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        video_x: &[f32],
        audio_carried: &[f32],
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        cond: &H3Conditioning,
        attn_cfg: &AttentionConfig,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let p = usp_cfg.world_size();
        if ranks_and_ctxs.len() != p || clique.world_size() != p {
            bail!(
                "forward_usp2d_velocity: ranks={}, clique={}, usp_cfg.world_size()={p} must all match",
                ranks_and_ctxs.len(),
                clique.world_size()
            );
        }
        if p <= 1 {
            let (m0, ctx0) = &mut ranks_and_ctxs[0];
            return m0.forward_raw_velocity_with_context(
                ctx0,
                refined_text_bf16,
                token_tags,
                video_x,
                audio_carried,
                vid_t,
                orig_h,
                orig_w,
                aud_t,
                sigma,
                cond,
                attn_cfg,
            );
        }

        for (rank, (model, ctx)) in ranks_and_ctxs.iter().enumerate() {
            if model.hook_rt.is_some() || !model.control_hooks.is_empty() {
                bail!("MiniMax-H3 sequence splitting cannot apply adapter or control hooks");
            }
            if !Arc::ptr_eq(ctx.backend(), clique.backend(rank)) {
                bail!("USP rank {rank} does not match its communication lane");
            }
        }
        if !NUM_HEADS.is_multiple_of(usp_cfg.ulysses_degree)
            || refined_text_bf16.len() != token_tags.len() * HIDDEN_SIZE * 2
            || video_x.len() != VIDEO_CHANNELS * vid_t * orig_h * orig_w
            || audio_carried.len() != AUDIO_CHANNELS * 2 * aud_t
        {
            bail!("Invalid MiniMax-H3 sequence partition or input dimensions");
        }
        let first_m = ranks_and_ctxs[0].0;
        let v_elems = VIDEO_CHANNELS * vid_t * orig_h * orig_w;
        let a_elems = AUDIO_CHANNELS * 2 * aud_t;
        let align256 = |x: usize| (x + 255) & !255;

        let text_len = token_tags.len();
        let geo = build_general_packed_geometry(
            text_len,
            vid_t,
            orig_h,
            orig_w,
            aud_t,
            cond,
            &first_m.inv_freq,
        );
        let sigma_v = sigma.max(1e-6);
        let sigma_a = time_shift_sigma(sigma_v, SHIFT_VIDEO, SHIFT_AUDIO);
        let (unique_t, seg_ids, final_seg_ids) = build_step_seg_ids_and_unique_t(
            &geo,
            token_tags,
            sigma_v,
            sigma_a,
            cond.visual_cond_noise_aug,
            cond.audio_cond_noise_aug,
        );
        let seq_len = geo.seq_len;
        let (s_padded, s_local, _) = usp_cfg.partition_seq(seq_len);
        if s_local * HIDDEN_SIZE * 2 > clique.large_cap_bytes() {
            bail!(
                "forward_usp2d_velocity: s_local={} hidden bytes exceeds clique.large_cap_bytes()={}",
                s_local,
                clique.large_cap_bytes()
            );
        }

        let mut seg_ids_padded = vec![0i32; s_padded];
        seg_ids_padded[..seq_len].copy_from_slice(&seg_ids);
        let rope_pairs = ROT_DIM / 2;
        let mut cos_padded = vec![1.0f32; s_padded * rope_pairs];
        let mut sin_padded = vec![0.0f32; s_padded * rope_pairs];
        cos_padded[..seq_len * rope_pairs].copy_from_slice(&geo.cos_tab);
        sin_padded[..seq_len * rope_pairs].copy_from_slice(&geo.sin_tab);

        let max_embed = geo
            .total_video_embed_rows
            .max(geo.total_audio_embed_rows)
            .max(1024);

        // The rank threads meet twice on the host: before any of them waits in a kernel, and
        // after the part of the pass they run together.
        let rank_results = {
            let geo_ref = &geo;
            let unique_t_ref = &unique_t;
            let seg_pad_ref = &seg_ids_padded;
            let cos_pad_ref = &cos_padded;
            let sin_pad_ref = &sin_padded;
            let final_seg_ref = &final_seg_ids;
            let lanes = ranks_and_ctxs.iter_mut().map(|(model, ctx)| (*model, &mut **ctx));
            let run_rank = |pass_guard: dinkster_nn::SequenceRank<'_>,
                            (m_cur, ctx_cur): (&MiniMaxH3Model, &mut ExecutionContext)|
             -> Result<Option<(Vec<f32>, Vec<f32>)>> {
                let rank = pass_guard.rank;
                ctx_cur.check_cancelled()?;
                let has_non_int8_attn = m_cur.specs.iter().any(|b| {
                    [&b.qkv_proj, &b.out_proj].iter().any(|sp| {
                        !matches!(sp.encoding, dinkster_nn::LinearEncoding::Int8ConvRot { .. })
                    })
                });
                let cap_s = if rank == 0 {
                    seq_len.max(s_local).max(1024)
                } else {
                    s_local.max(1024)
                };
                let wsl = WorkspaceLayout::plan(
                    ctx_cur.backend(),
                    cap_s,
                    max_embed,
                    unique_t_ref.len().max(4),
                    256,
                    m_cur.v_out_spec.out_features,
                    attn_cfg,
                    has_non_int8_attn,
                );
                let usp_scratch = Usp2dScratchLayout::plan(
                    wsl.total_ws,
                    pass_guard.config,
                    1,
                    seq_len,
                    NUM_HEADS,
                    HEAD_DIM,
                );
                let off_h_full = align256(wsl.total_ws + usp_scratch.total_bytes);
                let total_ws = if rank == 0 {
                    align256(off_h_full + s_padded * HIDDEN_SIZE * 2)
                } else {
                    off_h_full
                };

                let guard = m_cur.streamer.enter_context_pass(ctx_cur, total_ws)?;
                // On error notify peers and drain this lane before dropping the weight lease.
                let pass_guard = pass_guard;
                let be_lane = Arc::clone(ctx_cur.backend());
                let stream = be_lane.compute_stream();

                if ctx_cur.mark_prewarmed(((s_local as u64) << 32) | 0x5553_5032) {
                    let _held = m_cur.streamer.hold_addresses();
                    if let Some(dummy_blob) = m_cur.streamer.any_block_or_slot_ptr() {
                        let scratch = LinearScratch {
                            q_act_i8: ctx_cur.ws.ptr_offset(wsl.off_qi8) as *mut i8,
                            row_scales: ctx_cur.ws.ptr_offset(wsl.off_rsc) as *mut f32,
                            c_i32: ctx_cur.ws.ptr_offset(wsl.off_ci32) as *mut i32,
                            act_buf: ctx_cur.ws.ptr_offset(wsl.off_act),
                        };
                        unsafe {
                            let (qkv_proj_scratch, out_proj_scratch) =
                                wsl.seq_scratch(&ctx_cur.ws, s_local);
                            prewarm_linear_exec(
                                &be_lane,
                                &m_cur.specs[0].qkv_proj,
                                dummy_blob,
                                ctx_cur.ws.ptr_offset(wsl.off_norm),
                                s_local,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                ctx_cur.ws.ptr_offset(wsl.off_qkv),
                                &qkv_proj_scratch,
                            )?;
                            prewarm_linear_exec(
                                &be_lane,
                                &m_cur.specs[0].out_proj,
                                dummy_blob,
                                ctx_cur.ws.ptr_offset(wsl.off_attn),
                                s_local,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                ctx_cur.ws.ptr_offset(wsl.off_qkv),
                                &out_proj_scratch,
                            )?;
                            let mut m_rem = s_local;
                            while m_rem > 0 {
                                let tm = m_rem.min(wsl.mlp_tile_m);
                                prewarm_linear_exec(
                                    &be_lane,
                                    &m_cur.specs[0].fc1,
                                    dummy_blob,
                                    ctx_cur.ws.ptr_offset(wsl.off_norm),
                                    tm,
                                    DType::BF16,
                                    InputAct::None,
                                    std::ptr::null(),
                                    ctx_cur.ws.ptr_offset(wsl.off_qkv),
                                    &scratch,
                                )?;
                                prewarm_linear_exec(
                                    &be_lane,
                                    &m_cur.specs[0].fc2,
                                    dummy_blob,
                                    ctx_cur.ws.ptr_offset(wsl.off_qkv),
                                    tm,
                                    DType::BF16,
                                    InputAct::SwiGlu,
                                    std::ptr::null(),
                                    ctx_cur.ws.ptr_offset(wsl.off_norm),
                                    &scratch,
                                )?;
                                m_rem -= tm;
                            }
                        }
                    }
                }

                let (block_mods, final_mods) =
                    m_cur.adaln.eval_step_mods(&be_lane, unique_t_ref)?;
                let tok_start = pass_guard.first();
                let tok_end = tok_start + s_local;
                ctx_cur.ws.upload_slice(
                    wsl.off_seg_ids,
                    &seg_pad_ref[tok_start..tok_end],
                    stream,
                )?;
                // Always upload rank-local RoPE slice (`s_local` tokens) and invalidate single-GPU RoPE tag.
                let _ = ctx_cur.check_or_set_uploaded_key(guard.ws_ptr(), u64::MAX - (rank as u64));
                ctx_cur.ws.upload_slice(
                    wsl.off_cos,
                    &cos_pad_ref[tok_start * rope_pairs..tok_end * rope_pairs],
                    stream,
                )?;
                ctx_cur.ws.upload_slice(
                    wsl.off_sin,
                    &sin_pad_ref[tok_start * rope_pairs..tok_end * rope_pairs],
                    stream,
                )?;
                ctx_cur
                    .ws
                    .upload_slice(wsl.off_step_mods, &block_mods, stream)?;

                let off_v_stage = wsl.off_act;
                let off_a_stage = align256(off_v_stage + v_elems * 4);
                let slice_bytes = s_local * HIDDEN_SIZE * 2;
                let (bar_seq, bar_ready) = clique.barrier_ptrs(rank);

                // 1. Rank 0 embeds full `[seq_len, HIDDEN_SIZE]`, pads tail to `s_padded`, and
                //    scatters each rank's `[s_local, HIDDEN_SIZE]` slice via P2P.
                if rank == 0 {
                    ctx_cur.ws.upload_slice(off_v_stage, video_x, stream)?;
                    if a_elems > 0 {
                        ctx_cur
                            .ws
                            .upload_slice(off_a_stage, audio_carried, stream)?;
                    }
                    let vx_dev = ctx_cur.ws.ptr_offset(off_v_stage);
                    let ax_dev = if a_elems > 0 {
                        ctx_cur.ws.ptr_offset(off_a_stage)
                    } else {
                        std::ptr::null_mut()
                    };
                    unsafe {
                        if s_padded > seq_len {
                            dinkster_hal::memset_async(
                                ctx_cur
                                    .ws
                                    .ptr_offset(off_h_full + seq_len * HIDDEN_SIZE * 2),
                                0,
                                (s_padded - seq_len) * HIDDEN_SIZE * 2,
                                stream,
                            )?;
                        }
                        m_cur.embed_and_pack_into_device_with_ws(
                            &be_lane,
                            &ctx_cur.ws,
                            &wsl,
                            geo_ref,
                            refined_text_bf16,
                            vx_dev,
                            vid_t,
                            orig_h,
                            orig_w,
                            ax_dev,
                            aud_t,
                            DType::F32,
                            ctx_cur.ws.ptr_offset(off_h_full),
                        )?;
                        dinkster_hal::d2d_copy_async(
                            ctx_cur.ws.ptr_offset(wsl.off_h),
                            ctx_cur.ws.ptr_offset(off_h_full) as *const c_void,
                            slice_bytes,
                            stream,
                        )?;
                        for peer_r in 1..p {
                            p2p_copy_stream_to_peer(
                                clique,
                                clique.large_rank_ptr(peer_r),
                                clique.backend(peer_r),
                                ctx_cur
                                    .ws
                                    .ptr_offset(off_h_full + peer_r * slice_bytes)
                                    as *const c_void,
                                &be_lane,
                                slice_bytes,
                                stream,
                                None,
                            )?;
                        }
                    }
                }

                // Allocate `Usp2dAttentionContext` events BEFORE entering any cross-rank GPU
                // spin-barrier so no rank calls `cudaEventCreate` / driver APIs while a sibling
                // stream on the same physical GPU is spinning in `dk_mgpu_system_barrier`.
                let ws_base = ctx_cur.ws.ptr_offset(0) as *mut u8;
                let usp_ctx = pass_guard.attention(&be_lane, ws_base, &usp_scratch)?;
                let ws_ptr_raw = &ctx_cur.ws as *const ManagedWorkspace;
                // The ranks meet at the first block the pass runs: beginning the pass can
                // bring the weights back to the device and read them, which lets go of
                // page-locked memory, and that call does not return while a peer's kernel
                // waits for this rank ahead of a copy between the devices.
                let meet = || -> Result<()> {
                    pass_guard.meet()?;
                    unsafe {
                        dk_mgpu_system_barrier(
                            bar_seq,
                            bar_ready,
                            rank as i32,
                            p as i32,
                            stream,
                        );
                        if rank > 0 {
                            dinkster_hal::d2d_copy_async(
                                (*ws_ptr_raw).ptr_offset(wsl.off_h),
                                clique.large_rank_ptr(rank) as *const c_void,
                                slice_bytes,
                                stream,
                            )?;
                        }
                        dk_mgpu_system_barrier(
                            bar_seq,
                            bar_ready,
                            rank as i32,
                            p as i32,
                            stream,
                        );
                    }
                    Ok(())
                };
                let mut met = false;

                // 2. Run all 50 DiT blocks on `s_local` tokens with `exec_usp2d_attention_bf16`.
                let _legacy_attn_guard = attn_cfg.install_fallback_guard_if_unset();
                let num_mod_segs = 3 * unique_t_ref.len();
                let specs_ref = &m_cur.specs;
                let layout_ref = &geo_ref.layout;
                m_cur.streamer.run_all_in_context_pass(
                    &guard,
                    ctx_cur,
                    // No graph of a block: a replayed one would leave out the meeting.
                    None,
                    |bi, blob_ptr, be| unsafe {
                        if !met {
                            meet()?;
                            met = true;
                        }
                        let ws_ref = &*ws_ptr_raw;
                        Self::exec_one_block_on_state_ext(
                            specs_ref,
                            &wsl,
                            ws_ref,
                            None,
                            bi,
                            bi,
                            blob_ptr,
                            be,
                            ws_ref.ptr_offset(wsl.off_h),
                            ws_ref.ptr_offset(wsl.off_seg_ids) as *const i32,
                            ws_ref.ptr_offset(wsl.off_cos) as *const f32,
                            ws_ref.ptr_offset(wsl.off_sin) as *const f32,
                            ws_ref.ptr_offset(wsl.off_step_mods) as *const f32,
                            num_mod_segs,
                            s_local,
                            sigma,
                            0.0,
                            1.0,
                            layout_ref,
                            attn_cfg,
                            Some(&usp_ctx),
                        )
                    },
                )?;
                if !met {
                    // Every block was skipped.
                    meet()?;
                }

                // 3. Gather `[s_local, HIDDEN_SIZE]` slices back to Rank 0's `off_h_full`.
                let valid_rows = pass_guard.valid();
                let valid_bytes = valid_rows * HIDDEN_SIZE * 2;
                unsafe {
                    if rank == 0 {
                        if valid_bytes > 0 {
                            dinkster_hal::d2d_copy_async(
                                ctx_cur.ws.ptr_offset(off_h_full),
                                ctx_cur.ws.ptr_offset(wsl.off_h) as *const c_void,
                                valid_bytes,
                                stream,
                            )?;
                        }
                    } else if valid_bytes > 0 {
                        dinkster_hal::d2d_copy_async(
                            clique.large_rank_ptr(rank),
                            ctx_cur.ws.ptr_offset(wsl.off_h) as *const c_void,
                            valid_bytes,
                            stream,
                        )?;
                    }
                    dk_mgpu_system_barrier(
                        bar_seq,
                        bar_ready,
                        rank as i32,
                        p as i32,
                        stream,
                    );
                    if rank == 0 {
                        for peer_r in 1..p {
                            let peer_valid =
                                seq_len.saturating_sub(peer_r * s_local).min(s_local);
                            if peer_valid > 0 {
                                // Pull from `clique.large_rank_ptr(peer_r)` into Rank 0's local
                                // `off_h_full`: on direct-P2P hosts `cuMemcpyPeerAsync` runs on
                                // Rank 0's `stream`; on non-P2P hosts `large_rank_ptr(peer_r)`
                                // is a coherent portable mapped buffer so passing `&be_lane` as
                                // `src_be` queues async `cudaMemcpyHostToDevice` on `stream`
                                // with `0` `cudaEventCreate` calls while peers wait in barrier!
                                let eff_src_be = if clique.has_direct_p2p() {
                                    clique.backend(peer_r)
                                } else {
                                    &be_lane
                                };
                                p2p_copy_stream_to_peer(
                                    clique,
                                    ctx_cur
                                        .ws
                                        .ptr_offset(off_h_full + peer_r * slice_bytes),
                                    &be_lane,
                                    clique.large_rank_ptr(peer_r) as *const c_void,
                                    eff_src_be,
                                    peer_valid * HIDDEN_SIZE * 2,
                                    stream,
                                    None,
                                )?;
                            }
                        }
                    }
                    dk_mgpu_system_barrier(
                        bar_seq,
                        bar_ready,
                        rank as i32,
                        p as i32,
                        stream,
                    );
                }
                be_lane.sync_compute()?;
                // A request can arrive while the last queued blocks run on the GPU.
                ctx_cur.check_cancelled()?;
                pass_guard.meet()?;

                if rank == 0 {
                    let vx_dev = ctx_cur.ws.ptr_offset(off_v_stage);
                    let ax_dev = if a_elems > 0 {
                        ctx_cur.ws.ptr_offset(off_a_stage)
                    } else {
                        std::ptr::null_mut()
                    };
                    unsafe {
                        m_cur.run_final_layer_to_device_with_ws(
                            &be_lane,
                            &ctx_cur.ws,
                            &wsl,
                            geo_ref,
                            ctx_cur.ws.ptr_offset(off_h_full),
                            &final_mods,
                            final_seg_ref,
                            unique_t_ref.len(),
                            vid_t,
                            orig_h,
                            orig_w,
                            aud_t,
                            sigma,
                            vx_dev,
                            ax_dev,
                            DType::F32,
                        )?;
                    }
                    let vv = ctx_cur.ws.download_vec::<f32>(off_v_stage, v_elems)?;
                    let va = if a_elems > 0 {
                        ctx_cur.ws.download_vec::<f32>(off_a_stage, a_elems)?
                    } else {
                        Vec::new()
                    };
                    guard.finish_pass(ctx_cur)?;
                    ctx_cur.leave_workspace_idle();
                    pass_guard.finish();
                    Ok(Some((vv, va)))
                } else {
                    be_lane.sync_compute()?;
                    guard.finish_pass(ctx_cur)?;
                    ctx_cur.leave_workspace_idle();
                    pass_guard.finish();
                    Ok(None)
                }
            };
            let attention = dinkster_nn::SequenceAttention {
                heads: NUM_HEADS,
                key_heads: NUM_HEADS,
                head_dim: HEAD_DIM,
                local: &[],
            };
            dinkster_nn::run_sequence_ranks(
                clique, usp_cfg, seq_len, NUM_LAYERS, attention, lanes, run_rank,
            )?
        };

        ExecutionContext::finish_rank_pass(ranks_and_ctxs, clique, rank_results)?
            .context("forward_usp2d_velocity: missing rank 0 output")
    }

    /// Runs full `res_multistep` denoising over `sigmas` on an explicit per-workflow
    /// `ExecutionContext` against shared `&self` weights!
    #[allow(clippy::too_many_arguments)]
    pub fn sample_with_context(
        &self,
        ctx: &mut ExecutionContext,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        noise_video: &[f32],
        noise_audio: &[f32],
        vid_t: usize,
        lat_h: usize,
        lat_w: usize,
        aud_t: usize,
        sigmas: &[f32],
        options: &H3SampleOptions,
    ) -> Result<DitSampleResult> {
        struct H3CtxVelocityEval<'a> {
            model: &'a MiniMaxH3Model,
            ctx: &'a mut ExecutionContext,
        }
        impl<'a> DiffusionVelocityModel for H3CtxVelocityEval<'a> {
            type Cond<'c> = MiniMaxH3Cond<'c>;
            fn num_resident_blocks(&self) -> usize {
                self.model.num_resident_blocks()
            }
            fn load_seconds(&self) -> f64 {
                self.model.load_seconds()
            }
            fn forward_step_velocity(
                &mut self,
                x_primary: &[f32],
                x_secondary: &[f32],
                sigma: f32,
                _step_idx: usize,
                cond: &Self::Cond<'_>,
            ) -> Result<(Vec<f32>, Vec<f32>)> {
                self.model.forward_raw_velocity_with_context(
                    self.ctx,
                    cond.refined_text_bf16,
                    cond.token_tags,
                    x_primary,
                    x_secondary,
                    cond.vid_t,
                    cond.lat_h,
                    cond.lat_w,
                    cond.aud_t,
                    sigma,
                    cond.conditioning,
                    cond.attn,
                )
            }
        }

        let cond = MiniMaxH3Cond {
            refined_text_bf16,
            token_tags,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            conditioning: &options.conditioning,
            context_windows: None,
            spatial_window_layers: &options.spatial_window_layers,
            attn: &options.attn,
        };
        let geo = LatentGeometry {
            primary_channels: VIDEO_CHANNELS,
            vid_f: vid_t,
            vid_h: lat_h,
            vid_w: lat_w,
            secondary_channels: AUDIO_CHANNELS,
            secondary_spatial_per_t: 2,
            aud_t,
        };
        let legacy_attn_opts = options.attn.to_attention_options();
        let guider = CFGGuider {
            cfg_scale: 1.0,
            sampler: SamplerKind::ResMultistep,
            attention_policy: legacy_attn_opts
                .map(|o| o.policy)
                .unwrap_or(dinkster_kernels::AttentionPrecisionPolicy::AutoExact),
            attention_options: legacy_attn_opts,
            secondary_mapping: if aud_t == 0 || self.is_image_model() {
                SecondaryStreamMapping::Identity
            } else {
                SecondaryStreamMapping::ShiftedCarry {
                    primary_shift: SHIFT_VIDEO,
                    secondary_shift: SHIFT_AUDIO,
                    latent_scale: AUDIO_SCALE,
                }
            },
            step_cache: options.step_cache.clone(),
            cache_shift_hint: SHIFT_VIDEO as f64,
            denoise_mask: options.conditioning.denoise_mask.as_deref(),
            secondary_denoise_mask: options.conditioning.audio_denoise_mask.as_deref(),
            ..Default::default()
        };
        let mut eval = H3CtxVelocityEval { model: self, ctx };
        let gres = guider.sample(&mut eval, &cond, None, noise_video, noise_audio, sigmas, &geo)?;
        ctx.backend().sync_all()?;
        ctx.leave_workspace_idle();

        Ok(DitSampleResult {
            sigmas: gres.sigmas,
            step0_denoised_video: gres.step0_denoised_video,
            step0_denoised_audio: gres.step0_denoised_audio,
            final_video_latent: gres.final_video_latent,
            final_audio_latent: gres.final_audio_latent,
            load_s: gres.load_s,
            sample_wall_s: gres.sample_wall_s,
            step_times_s: gres.step_times_s,
            num_resident_blocks: gres.num_resident_blocks,
            cache_stats: gres.cache_stats,
        })
    }

    /// Evaluates ALL `K` active Multimodal Context Windows for `step_idx` in a **SINGLE `0..50` `BlockStreamer::run_windows` pass**.
    /// Streams offloaded weights over PCIe ONCE per step regardless of `K`, and fuses outputs via `ContextWindowScheduler`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_windowed_velocity(
        &mut self,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        video_x: &[f32],
        audio_carried: &[f32],
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        step_idx: usize,
        cond: &H3Conditioning,
        cw_cfg: &ContextWindowConfig,
        attn_cfg: &AttentionConfig,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_windowed_velocity_view(
            refined_text_bf16, token_tags, video_x, audio_carried, vid_t, orig_h, orig_w, aud_t,
            sigma, step_idx, cond.into(), cw_cfg, attn_cfg,
        )
    }

    /// `forward_windowed_velocity` on a view of the conditioning. Each window reads the
    /// references it leaves whole where `cond` has them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_windowed_velocity_view(
        &mut self,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        video_x: &[f32],
        audio_carried: &[f32],
        vid_t: usize,
        orig_h: usize,
        orig_w: usize,
        aud_t: usize,
        sigma: f32,
        step_idx: usize,
        cond: H3CondView<'_>,
        cw_cfg: &ContextWindowConfig,
        attn_cfg: &AttentionConfig,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let _legacy_attn_guard = attn_cfg.install_fallback_guard_if_unset();
        if !ContextWindowScheduler::should_use_context(cw_cfg, vid_t) {
            return self.forward_raw_velocity_view(
                refined_text_bf16,
                token_tags,
                video_x,
                audio_carried,
                vid_t,
                orig_h,
                orig_w,
                aud_t,
                sigma,
                cond,
                attn_cfg,
            );
        }

        let plan = CompositeWindowPlan::compile(
            FamilyMediaDescriptor::minimax_h3_av(),
            Canonical5DShape::bcthw(1, VIDEO_CHANNELS, vid_t, orig_h, orig_w),
            aud_t,
            vec![WindowPlanLayer::Temporal {
                config: cw_cfg.clone(),
                warmup: SequentialWarmupConfig::default(),
                retain_indices: Vec::new(),
            }],
        )?;
        let joint_windows = plan.windows_for_step(step_idx)?;
        let windows: Vec<PreparedMultimodalWindow> = joint_windows
            .iter()
            .map(|jw| {
                let causal_anchor = if jw.t_skip_front > 0 {
                    Some(jw.eval_t_indices[0])
                } else {
                    None
                };
                PreparedMultimodalWindow {
                    video_indices: jw.t_indices.clone(),
                    causal_anchor,
                    eval_video_indices: jw.eval_t_indices.clone(),
                    audio_indices: jw.secondary_t_indices.clone(),
                    audio_overlap: 0,
                }
            })
            .collect();
        let k_wins = windows.len();
        let text_len = token_tags.len();
        let sigma_v = sigma.max(1e-6);
        let sigma_a = time_shift_sigma(sigma_v, SHIFT_VIDEO, SHIFT_AUDIO);

        struct PerWinPrep {
            geo: PackedGeometry,
            unique_t: Vec<f32>,
            seg_ids: Vec<i32>,
            final_seg_ids: Vec<i32>,
            block_mods: Vec<f32>,
            final_mods: Vec<f32>,
        }

        let mut preps = Vec::with_capacity(k_wins);
        let mut max_s_len = 0usize;
        let mut max_embed = 0usize;
        let mut max_t_slots = 0usize;

        for w in &windows {
            let win_cond = crop_window(cond, w, vid_t, aud_t);
            let geo = build_packed_geometry(
                text_len,
                w.eval_video_indices.len(),
                orig_h,
                orig_w,
                w.audio_indices.len(),
                win_cond.view(),
                &self.inv_freq,
            );
            let (unique_t, seg_ids, final_seg_ids) = build_step_seg_ids_and_unique_t(
                &geo,
                token_tags,
                sigma_v,
                sigma_a,
                cond.visual_cond_noise_aug,
                cond.audio_cond_noise_aug,
            );
            let (block_mods, final_mods) = self.adaln.eval_step_mods(&self.backend, &unique_t)?;
            max_s_len = max_s_len.max(geo.seq_len);
            max_embed = max_embed
                .max(geo.total_video_embed_rows)
                .max(geo.total_audio_embed_rows);
            max_t_slots = max_t_slots.max(unique_t.len());
            preps.push(PerWinPrep {
                geo,
                unique_t,
                seg_ids,
                final_seg_ids,
                block_mods,
                final_mods,
            });
        }

        self.ensure_workspace_capacity(max_s_len, max_embed, max_t_slots, attn_cfg)?;
        for p in &preps {
            self.ensure_prewarmed(&p.geo, attn_cfg)?;
        }

        // Per-window slot layout when VMM-resident: `[h_bf16 | seg_ids | cos | sin | step_mods]`
        let align256 = |x: usize| (x + 255) & !255;
        let slot_off_h = 0usize;
        let slot_off_seg = align256(slot_off_h + max_s_len * HIDDEN_SIZE * 2);
        let slot_off_cos = align256(slot_off_seg + max_s_len * 4);
        let slot_off_sin = align256(slot_off_cos + max_s_len * ROT_PAIRS * 4);
        let slot_off_mods = align256(slot_off_sin + max_s_len * ROT_PAIRS * 4);
        let max_mods_bytes = NUM_LAYERS * 6 * (3 * max_t_slots) * HIDDEN_SIZE * 4;
        let slot_stride = align256(slot_off_mods + max_mods_bytes);
        let needed_vmm = k_wins
            .checked_mul(slot_stride)
            .context("window storage size overflow")?;

        let mut win_storage = self.win_storage.take();
        let need_alloc = match &mut win_storage {
            None => true,
            Some(WindowStateStorage::Vmm { buf }) => {
                !buf.take_active() || buf.len_bytes() < needed_vmm
            }
            Some(WindowStateStorage::HostPinned { slots }) => {
                slots.len() < k_wins || slots[0].as_slice().len() < max_s_len * HIDDEN_SIZE * 2
            }
        };
        if need_alloc {
            win_storage = None;
            // Window state stays on the device, weights giving way for it, while it is a
            // small share of the memory within reach: on the host every block of every
            // window copies its state both ways, which costs far more than the weights the
            // state displaces. Beyond that share, or when it is refused, it is on the host.
            if ManagedWorkspace::pick(&self.backend, &[needed_vmm, 0]) == 0 {
                if let Ok(buf) = ManagedWorkspace::with_bytes(&self.backend, needed_vmm) {
                    win_storage = Some(WindowStateStorage::Vmm { buf });
                }
            }
            if win_storage.is_none() {
                let mut slots = Vec::with_capacity(k_wins);
                for _ in 0..k_wins {
                    slots.push(AccountedHostBuffer::pinned(max_s_len * HIDDEN_SIZE * 2)?);
                }
                win_storage = Some(WindowStateStorage::HostPinned { slots });
            }
        }

        let hw = orig_h * orig_w;
        let _head_held = self.head_weights()?;
        let stream = self.backend.compute_stream();

        // Only the allocation survives a layout change. Use this pass's stride
        // for every upload, block evaluation and output read.
        match win_storage.as_mut().unwrap() {
            WindowStateStorage::Vmm { buf } => {
                for (wi, (w, p)) in windows.iter().zip(preps.iter()).enumerate() {
                    let base = wi * slot_stride;
                    let sub_v = ContextWindowScheduler::slice_5d_temporal(
                        video_x,
                        VIDEO_CHANNELS,
                        vid_t,
                        hw,
                        &w.eval_video_indices,
                    );
                    let sub_a = if aud_t > 0 {
                        ContextWindowScheduler::slice_4d_last(
                            audio_carried,
                            AUDIO_CHANNELS * 2,
                            aud_t,
                            &w.audio_indices,
                        )
                    } else {
                        Vec::new()
                    };
                    buf.upload_slice(base + slot_off_seg, &p.seg_ids, stream)?;
                    buf.upload_slice(base + slot_off_cos, &p.geo.cos_tab, stream)?;
                    buf.upload_slice(base + slot_off_sin, &p.geo.sin_tab, stream)?;
                    buf.upload_slice(base + slot_off_mods, &p.block_mods, stream)?;
                    self.embed_and_pack_into(
                        &p.geo,
                        refined_text_bf16,
                        &sub_v,
                        w.eval_video_indices.len(),
                        orig_h,
                        orig_w,
                        &sub_a,
                        w.audio_indices.len(),
                        buf.ptr_offset(base + slot_off_h),
                    )?;
                }
            }
            WindowStateStorage::HostPinned { slots } => {
                for (wi, (w, p)) in windows.iter().zip(preps.iter()).enumerate() {
                    let sub_v = ContextWindowScheduler::slice_5d_temporal(
                        video_x,
                        VIDEO_CHANNELS,
                        vid_t,
                        hw,
                        &w.eval_video_indices,
                    );
                    let sub_a = if aud_t > 0 {
                        ContextWindowScheduler::slice_4d_last(
                            audio_carried,
                            AUDIO_CHANNELS * 2,
                            aud_t,
                            &w.audio_indices,
                        )
                    } else {
                        Vec::new()
                    };
                    self.embed_and_pack_into(
                        &p.geo,
                        refined_text_bf16,
                        &sub_v,
                        w.eval_video_indices.len(),
                        orig_h,
                        orig_w,
                        &sub_a,
                        w.audio_indices.len(),
                        self.ws.ptr_offset(self.wsl.off_h),
                    )?;
                    let h_bytes = p.geo.seq_len * HIDDEN_SIZE * 2;
                    self.ws.copy_to_host_async(
                        self.wsl.off_h,
                        &mut slots[wi].inner_mut().as_mut_slice()[..h_bytes],
                        stream,
                    )?;
                    self.backend.sync_compute()?;
                }
            }
        }

        let (sol_sigma_start, sol_sigma_end) = (0.0f32, 1.0f32);

        let specs = &self.specs;
        let wsl = &self.wsl;
        let ws = &self.ws;
        let hook_pass = match self.hook_rt.as_mut() {
            Some(rt) => rt.begin_pass(self.streamer.streams_weights())?,
            None => None,
        };
        let hook_rt_ref = self.hook_rt.as_ref();
        let hook_mask = hook_rt_ref.map(|rt| rt.active_hook_bitmask()).unwrap_or(0);

        match win_storage.as_mut().unwrap() {
            WindowStateStorage::Vmm { buf } => {
                use std::hash::{DefaultHasher, Hash, Hasher};
                let window_sigs: Vec<Option<u64>> = preps
                    .iter()
                    .enumerate()
                    .map(|(wi, p)| {
                        hook_pass.is_none().then(|| {
                            // A neighboring window can change this window's captured
                            // addresses even when its own token count is unchanged.
                            let mut h = DefaultHasher::new();
                            buf.ptr_offset(wi * slot_stride).hash(&mut h);
                            (slot_off_seg, slot_off_cos, slot_off_sin, slot_off_mods).hash(&mut h);
                            (hook_mask, p.geo.seq_len, p.unique_t.len()).hash(&mut h);
                            p.geo.layout
                                .sol_sinks(dinkster_nn::runtime_ext::SinkConditioning::ExactKvAndRows)
                                .hash(&mut h);
                            h.finish()
                        })
                    })
                    .collect();

                self.streamer
                    .run_windows(&window_sigs, |wi, bi, blob_ptr, be| unsafe {
                        let p = &preps[wi];
                        let base = wi * slot_stride;
                        let num_mod_segs = 3 * p.unique_t.len();
                        Self::exec_one_block_on_state(
                            specs,
                            wsl,
                            ws,
                            hook_rt_ref,
                            bi,
                            blob_ptr,
                            be,
                            buf.ptr_offset(base + slot_off_h),
                            buf.ptr_offset(base + slot_off_seg) as *const i32,
                            buf.ptr_offset(base + slot_off_cos) as *const f32,
                            buf.ptr_offset(base + slot_off_sin) as *const f32,
                            buf.ptr_offset(base + slot_off_mods) as *const f32,
                            num_mod_segs,
                            p.geo.seq_len,
                            sigma,
                            sol_sigma_start,
                            sol_sigma_end,
                            &p.geo.layout,
                            attn_cfg,
                        )
                    })?;
            }
            WindowStateStorage::HostPinned { slots } => {
                let window_sigs = vec![None; k_wins];
                self.streamer
                    .run_windows(&window_sigs, |wi, bi, blob_ptr, be| unsafe {
                        let p = &preps[wi];
                        let s_ptr = be.compute_stream();
                        let h_bytes = p.geo.seq_len * HIDDEN_SIZE * 2;
                        let blk_mod_stride = 6 * (3 * p.unique_t.len()) * HIDDEN_SIZE;
                        ws.copy_from_host_async(
                            wsl.off_h,
                            &slots[wi].as_slice()[..h_bytes],
                            s_ptr,
                        )?;
                        ws.upload_slice(wsl.off_seg_ids, &p.seg_ids, s_ptr)?;
                        ws.upload_slice(wsl.off_cos, &p.geo.cos_tab, s_ptr)?;
                        ws.upload_slice(wsl.off_sin, &p.geo.sin_tab, s_ptr)?;
                        ws.upload_slice(
                            wsl.off_step_mods + bi * blk_mod_stride * 4,
                            &p.block_mods[bi * blk_mod_stride..(bi + 1) * blk_mod_stride],
                            s_ptr,
                        )?;
                        Self::exec_one_block_on_state(
                            specs,
                            wsl,
                            ws,
                            hook_rt_ref,
                            bi,
                            blob_ptr,
                            be,
                            ws.ptr_offset(wsl.off_h),
                            ws.ptr_offset(wsl.off_seg_ids) as *const i32,
                            ws.ptr_offset(wsl.off_cos) as *const f32,
                            ws.ptr_offset(wsl.off_sin) as *const f32,
                            ws.ptr_offset(wsl.off_step_mods) as *const f32,
                            3 * p.unique_t.len(),
                            p.geo.seq_len,
                            sigma,
                            sol_sigma_start,
                            sol_sigma_end,
                            &p.geo.layout,
                            attn_cfg,
                        )?;
                        ws.copy_to_host_async(
                            wsl.off_h,
                            &mut slots[wi].inner_mut().as_mut_slice()[..h_bytes],
                            s_ptr,
                        )?;
                        be.sync_compute()
                    })?;
            }
        }
        if let Some(pass) = hook_pass {
            pass.finish()?;
        }

        // Run FinalLayer on each window and fuse via `ContextWindowScheduler`.
        let mut win_v_outs: Vec<Vec<f32>> = Vec::with_capacity(k_wins);
        let mut win_a_outs: Vec<Vec<f32>> = Vec::with_capacity(k_wins);
        for (wi, (w, p)) in windows.iter().zip(preps.iter()).enumerate() {
            let src_h_ptr = match win_storage.as_ref().unwrap() {
                WindowStateStorage::Vmm { buf } => {
                    buf.ptr_offset(wi * slot_stride + slot_off_h) as *const c_void
                }
                WindowStateStorage::HostPinned { slots } => {
                    let h_bytes = p.geo.seq_len * HIDDEN_SIZE * 2;
                    self.ws.copy_from_host_async(
                        self.wsl.off_h,
                        &slots[wi].as_slice()[..h_bytes],
                        self.backend.compute_stream(),
                    )?;
                    self.ws.ptr_offset(self.wsl.off_h) as *const c_void
                }
            };
            let (vv, va) = self.run_final_layer_and_unpatch(
                &p.geo,
                src_h_ptr,
                &p.final_mods,
                &p.final_seg_ids,
                p.unique_t.len(),
                w.eval_video_indices.len(),
                orig_h,
                orig_w,
                w.audio_indices.len(),
                sigma,
            )?;
            win_v_outs.push(vv);
            win_a_outs.push(va);
        }

        let v_refs: Vec<&[f32]> = win_v_outs.iter().map(|v| v.as_slice()).collect();
        let fused_v = plan.fuse_cpu_f32(&joint_windows, &v_refs)?;

        let fused_a = if aud_t > 0 {
            let a_refs: Vec<&[f32]> = win_a_outs.iter().map(|a| a.as_slice()).collect();
            plan.fuse_secondary_cpu_f32(AUDIO_CHANNELS * 2, &joint_windows, &a_refs)?
        } else {
            Vec::new()
        };

        self.win_storage = win_storage;
        Ok((fused_v, fused_a))
    }

    /// Runs full `res_multistep` denoising over `sigmas` via `dinkster_samplers::CFGGuider`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_with_refined_text(
        &mut self,
        refined_text_bf16: &[u8],
        token_tags: &[i64],
        noise_video: &[f32],
        noise_audio: &[f32],
        vid_t: usize,
        lat_h: usize,
        lat_w: usize,
        aud_t: usize,
        sigmas: &[f32],
        options: &H3SampleOptions,
    ) -> Result<DitSampleResult> {
        if let Some(ref mut rt) = self.hook_rt {
            rt.initialize_schedules(|pct| {
                dinkster_nn::runtime_ext::percent_to_sigma_shifted(SHIFT_VIDEO as f64, pct as f64)
            });
            rt.reset_schedules();
        }
        self.active_sample_max_sigma = sigmas.first().copied();
        self.active_sample_sigmas = Some(sigmas.to_vec());

        let cond = MiniMaxH3Cond {
            refined_text_bf16,
            token_tags,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            conditioning: &options.conditioning,
            context_windows: options.context_windows.as_ref(),
            spatial_window_layers: &options.spatial_window_layers,
            attn: &options.attn,
        };
        let geo = LatentGeometry {
            primary_channels: VIDEO_CHANNELS,
            vid_f: vid_t,
            vid_h: lat_h,
            vid_w: lat_w,
            secondary_channels: AUDIO_CHANNELS,
            secondary_spatial_per_t: 2,
            aud_t,
        };
        let legacy_attn_opts = options.attn.to_attention_options();
        let guider = CFGGuider {
            cfg_scale: 1.0,
            sampler: SamplerKind::ResMultistep,
            attention_policy: legacy_attn_opts
                .map(|o| o.policy)
                .unwrap_or(dinkster_kernels::AttentionPrecisionPolicy::AutoExact),
            attention_options: legacy_attn_opts,
            secondary_mapping: if aud_t == 0 || self.is_image_model() {
                SecondaryStreamMapping::Identity
            } else {
                SecondaryStreamMapping::ShiftedCarry {
                    primary_shift: SHIFT_VIDEO,
                    secondary_shift: SHIFT_AUDIO,
                    latent_scale: AUDIO_SCALE,
                }
            },
            step_cache: options.step_cache.clone(),
            cache_shift_hint: SHIFT_VIDEO as f64,
            denoise_mask: options.conditioning.denoise_mask.as_deref(),
            secondary_denoise_mask: options.conditioning.audio_denoise_mask.as_deref(),
            ..Default::default()
        };

        let run_core761_warmup = options.sequential_warmup.sequential_steps > 0
            && options
                .context_windows
                .as_ref()
                .map(|cw| ContextWindowScheduler::should_use_context(cw, vid_t))
                .unwrap_or(false);

        let gres_res = if run_core761_warmup {
            let cw_cfg = options.context_windows.as_ref().unwrap();
            let plan = CompositeWindowPlan::compile(
                FamilyMediaDescriptor::minimax_h3_av(),
                Canonical5DShape::bcthw(1, VIDEO_CHANNELS, vid_t, lat_h, lat_w),
                aud_t,
                vec![WindowPlanLayer::Temporal {
                    config: cw_cfg.clone(),
                    warmup: options.sequential_warmup.clone(),
                    retain_indices: Vec::new(),
                }],
            )?;
            struct H3WindowedEval<'m, 'c> {
                model: &'m mut MiniMaxH3Model,
                cond: &'c MiniMaxH3Cond<'c>,
                cw_cfg: &'c ContextWindowConfig,
            }
            impl<'m, 'c> WindowedVelocityEvaluator for H3WindowedEval<'m, 'c> {
                fn num_resident_blocks(&self) -> usize {
                    self.model.num_resident_blocks()
                }
                fn load_seconds(&self) -> f64 {
                    self.model.load_seconds()
                }
                fn has_negative_cond(&self) -> bool {
                    false
                }
                fn forward_window_velocity(
                    &mut self,
                    x_win_primary: &[f32],
                    x_win_secondary: &[f32],
                    sigma: f32,
                    step_idx: usize,
                    _is_negative: bool,
                    window: &JointWindow,
                    warmup_carry: Option<&SequentialWindowCarry<'_>>,
                ) -> Result<(Vec<f32>, Vec<f32>)> {
                    if let Some(max_s) = self.model.active_sample_max_sigma {
                        if step_idx == 0 {
                            self.model.reset_hook_schedules();
                        }
                        let _ = self.model.update_hook_step_scales(sigma, max_s, 1, None)?;
                    }
                    let pw = PreparedMultimodalWindow {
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
                    let mut win_cond = crop_conditioning_for_window(
                        self.cond.conditioning,
                        &pw,
                        self.cond.vid_t,
                        self.cond.aud_t,
                    );
                    let sub_vt = window.eval_t_indices.len();
                    let sub_at = window.secondary_t_indices.len();
                    let mut eff_v = x_win_primary.to_vec();
                    let mut eff_a = x_win_secondary.to_vec();

                    if let Some(carry) = warmup_carry {
                        // Sequential window warmup carry (`comfy/model_base.py`):
                        // Held carry video frames inject `0.999 * clean_v + 0.001 * noise_v` with `denoise_mask = 0.0`,
                        // and held carry audio frames inject `(sigma_v / sigma_a) * clean_a_unscaled` with `audio_denoise_mask = 0.0`.
                        let hw = self.cond.lat_h * self.cond.lat_w;
                        if let Some(pm) = carry.primary_mask_1d {
                            for (ti, &m) in pm.iter().enumerate() {
                                if m < 0.5 && ti < sub_vt {
                                    for c in 0..VIDEO_CHANNELS {
                                        let base = (c * sub_vt + ti) * hw;
                                        for p in 0..hw {
                                            eff_v[base + p] = VISUAL_COND_TIMESTEP
                                                * carry.clean_primary[base + p]
                                                + (1.0 - VISUAL_COND_TIMESTEP)
                                                    * carry.noise_primary[base + p];
                                        }
                                    }
                                }
                            }
                            if let Some(ref mut dm) = win_cond.denoise_mask {
                                let mhw = win_cond.denoise_mask_h * win_cond.denoise_mask_w;
                                for (ti, &m) in pm.iter().enumerate() {
                                    if ti < sub_vt {
                                        for p in 0..mhw {
                                            dm[ti * mhw + p] *= m;
                                        }
                                    }
                                }
                            } else {
                                win_cond.denoise_mask = Some(pm.to_vec());
                                win_cond.denoise_mask_h = 1;
                                win_cond.denoise_mask_w = 1;
                            }
                        }
                        if let Some(sm) = carry.secondary_mask_1d {
                            let s_v = sigma.max(1e-6);
                            let s_a = time_shift_sigma(s_v, SHIFT_VIDEO, SHIFT_AUDIO).max(1e-6);
                            // Note: `carry.clean_secondary` inside `sample_windowed` warmup is scaled by `AUDIO_SCALE`,
                            // while `x_win_secondary` passed to `forward_window_velocity` is `audio_carried = x_a_scaled / AUDIO_SCALE`
                            // wait: `sample_from_state` passes `audio_carried = x_a * (sigma_a / sigma_v)` into `DiffusionVelocityModel`.
                            // Let's compute exact carried audio for `x_a_clean_unscaled = carry.clean_secondary / AUDIO_SCALE`:
                            // In `MiniMaxH3Model._forward`, `audio_carried` is `x_audio_input` directly (not rescaled by `sigma_v/sigma_a`),
                            // so `x_audio_input = clean_audio_unscaled` when `audio_denoise_mask == 0`.
                            let _ = s_a;
                            for (ti, &m) in sm.iter().enumerate() {
                                if m < 0.5 && ti < sub_at {
                                    for ch in 0..(AUDIO_CHANNELS * 2) {
                                        let idx = ch * sub_at + ti;
                                        eff_a[idx] = carry.clean_secondary[idx] / AUDIO_SCALE;
                                    }
                                }
                            }
                            if let Some(ref mut adm) = win_cond.audio_denoise_mask {
                                if adm.len() == 2 * sub_at {
                                    for (ti, &m) in sm.iter().enumerate() {
                                        adm[ti] *= m;
                                        adm[sub_at + ti] *= m;
                                    }
                                } else if adm.len() == sub_at {
                                    for (ti, &m) in sm.iter().enumerate() {
                                        adm[ti] *= m;
                                    }
                                }
                            } else {
                                win_cond.audio_denoise_mask = Some(sm.to_vec());
                            }
                        }
                    }

                    self.model.forward_raw_velocity(
                        self.cond.refined_text_bf16,
                        self.cond.token_tags,
                        &eff_v,
                        &eff_a,
                        sub_vt,
                        self.cond.lat_h,
                        self.cond.lat_w,
                        sub_at,
                        sigma,
                        &win_cond,
                        self.cond.attn,
                    )
                }

                fn forward_joint_windows_override(
                    &mut self,
                    x_primary: &[f32],
                    x_secondary: &[f32],
                    sigma: f32,
                    step_idx: usize,
                    _is_negative: bool,
                ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
                    if let Some(max_s) = self.model.active_sample_max_sigma {
                        let _ = self.model.update_hook_step_scales(sigma, max_s, 1, None)?;
                    }
                    let res = self.model.forward_windowed_velocity(
                        self.cond.refined_text_bf16,
                        self.cond.token_tags,
                        x_primary,
                        x_secondary,
                        self.cond.vid_t,
                        self.cond.lat_h,
                        self.cond.lat_w,
                        self.cond.aud_t,
                        sigma,
                        step_idx,
                        self.cond.conditioning,
                        self.cw_cfg,
                        self.cond.attn,
                    )?;
                    Ok(Some(res))
                }
            }
            let mut weval = H3WindowedEval {
                model: self,
                cond: &cond,
                cw_cfg,
            };
            guider.sample_windowed(&mut weval, &plan, noise_video, noise_audio, sigmas, &geo)
        } else {
            guider.sample(self, &cond, None, noise_video, noise_audio, sigmas, &geo)
        };
        self.active_sample_max_sigma = None;
        self.active_sample_sigmas = None;
        let gres = gres_res?;
        let _ = dk_silu_f32;
        self.backend.sync_all()?;

        Ok(DitSampleResult {
            sigmas: gres.sigmas,
            step0_denoised_video: gres.step0_denoised_video,
            step0_denoised_audio: gres.step0_denoised_audio,
            final_video_latent: gres.final_video_latent,
            final_audio_latent: gres.final_audio_latent,
            load_s: gres.load_s,
            sample_wall_s: gres.sample_wall_s,
            step_times_s: gres.step_times_s,
            num_resident_blocks: gres.num_resident_blocks,
            cache_stats: gres.cache_stats,
        })
    }
}

impl ParkableStage for MiniMaxH3Model {
    fn stage_name(&self) -> &str {
        "minimax_h3_engine"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        let mut freed = 0usize;
        self.prewarmed_s_lens.clear();
        self.cached_rope_uploaded_key = None;
        if let Some(WindowStateStorage::Vmm { buf }) = self.win_storage.take() {
            freed += buf.mapped_bytes();
        }
        freed += self.ws.release()?;
        if let Some(hooks) = self.hook_rt.as_mut() {
            freed += hooks.park()?;
        }
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = 0usize;
        if let Some(hooks) = self.hook_rt.as_mut() {
            mapped += hooks.resume()?;
        }
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}

impl DiffusionVelocityModel for MiniMaxH3Model {
    type Cond<'a> = MiniMaxH3Cond<'a>;

    fn num_resident_blocks(&self) -> usize {
        MiniMaxH3Model::num_resident_blocks(self)
    }

    fn load_seconds(&self) -> f64 {
        MiniMaxH3Model::load_seconds(self)
    }

    fn forward_step_velocity(
        &mut self,
        x_primary: &[f32],
        x_secondary: &[f32],
        sigma: f32,
        step_idx: usize,
        cond: &Self::Cond<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if let Some(max_s) = self.active_sample_max_sigma {
            let _ = self.update_hook_step_scales(sigma, max_s, 1, None)?;
        }
        if !cond.spatial_window_layers.is_empty() {
            let plan = CompositeWindowPlan::compile(
                FamilyMediaDescriptor::flux_mmdit(),
                Canonical5DShape::bcthw(1, VIDEO_CHANNELS, cond.vid_t, cond.lat_h, cond.lat_w),
                0,
                cond.spatial_window_layers.to_vec(),
            )?;
            let wins = plan.windows_for_step(step_idx)?;
            if wins.len() > 1 {
                let mut sub_outs = Vec::with_capacity(wins.len());
                for w in &wins {
                    let sub_v = plan.gather_cpu_f32(x_primary, w)?;
                    let y0 = w.h_indices.first().copied().unwrap_or(0);
                    let x0 = w.w_indices.first().copied().unwrap_or(0);
                    let mut sub_cond = cond.conditioning.clone();
                    sub_cond.spatial_tile_view = Some(((y0 / 2, x0 / 2), (cond.lat_h, cond.lat_w)));
                    let (vv, _) = self.forward_raw_velocity(
                        cond.refined_text_bf16,
                        cond.token_tags,
                        &sub_v,
                        &[],
                        w.eval_t_indices.len(),
                        w.h_indices.len(),
                        w.w_indices.len(),
                        0,
                        sigma,
                        &sub_cond,
                        cond.attn,
                    )?;
                    sub_outs.push(vv);
                }
                let refs: Vec<&[f32]> = sub_outs.iter().map(|v| v.as_slice()).collect();
                let fused = plan.fuse_cpu_f32(&wins, &refs)?;
                return Ok((fused, Vec::new()));
            }
        }
        if let Some(cw_cfg) = cond.context_windows {
            self.forward_windowed_velocity(
                cond.refined_text_bf16,
                cond.token_tags,
                x_primary,
                x_secondary,
                cond.vid_t,
                cond.lat_h,
                cond.lat_w,
                cond.aud_t,
                sigma,
                step_idx,
                cond.conditioning,
                cw_cfg,
                cond.attn,
            )
        } else {
            self.forward_raw_velocity(
                cond.refined_text_bf16,
                cond.token_tags,
                x_primary,
                x_secondary,
                cond.vid_t,
                cond.lat_h,
                cond.lat_w,
                cond.aud_t,
                sigma,
                cond.conditioning,
                cond.attn,
            )
        }
    }
}

// ============================================================================
// Standalone High-Level Entrypoints (Backwards-Compatible with Existing CLI & Benches)
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn sample_minimax_h3(
    backend: &Arc<CudaBackend>,
    dit_ckpt: impl AsRef<Path>,
    lora_ckpt: Option<&Path>,
    lora_strength: f32,
    qwen_hidden: &[f32],
    token_tags: &[i64],
    noise_video: &[f32],
    noise_audio: &[f32],
    vid_t: usize,
    lat_h: usize,
    lat_w: usize,
    aud_t: usize,
    steps: usize,
) -> Result<DitSampleResult> {
    sample_minimax_h3_with_options(
        backend,
        dit_ckpt,
        lora_ckpt,
        lora_strength,
        qwen_hidden,
        token_tags,
        noise_video,
        noise_audio,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
        steps,
        &H3SampleOptions::default(),
    )
}

impl Drop for MiniMaxH3Model {
    fn drop(&mut self) {
        let _ = self.backend.sync_all();
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sample_minimax_h3_with_options(
    backend: &Arc<CudaBackend>,
    dit_ckpt: impl AsRef<Path>,
    lora_ckpt: Option<&Path>,
    lora_strength: f32,
    qwen_hidden: &[f32],
    token_tags: &[i64],
    noise_video: &[f32],
    noise_audio: &[f32],
    vid_t: usize,
    lat_h: usize,
    lat_w: usize,
    aud_t: usize,
    steps: usize,
    options: &H3SampleOptions,
) -> Result<DitSampleResult> {
    let t_total0 = Instant::now();
    let text_len = token_tags.len();

    // Finish text refinement before allocating the denoiser's resident weights.
    let ckpt_buf = dit_ckpt.as_ref().to_path_buf();
    let st = SafetensorsFile::open(&ckpt_buf)?;
    let sigmas = if let Some(pdd_grid) = parse_h3_pdd_sigmas(&st) {
        pdd_simple_scheduler_sigmas(&pdd_grid, steps)
    } else {
        simple_scheduler_sigmas(steps)
    };
    let refined_text_bf16 = run_hoisted_token_refiner(
        backend,
        &st,
        lora_ckpt
            .map(|lp| AdapterHookSpec::new_bypass(lp, lora_strength))
            .into_iter()
            .collect(),
        qwen_hidden,
        text_len,
    )?;

    // 2. Compute exact initial workspace bounds (sizing to a single tile when `spatial_window_layers` is active)
    let dummy_inv = [1.0f32; 16];
    let (eff_h, eff_w) = if !options.spatial_window_layers.is_empty() {
        let plan = CompositeWindowPlan::compile(
            FamilyMediaDescriptor::flux_mmdit(),
            Canonical5DShape::bcthw(1, VIDEO_CHANNELS, vid_t, lat_h, lat_w),
            0,
            options.spatial_window_layers.clone(),
        )?;
        let ws0 = plan.windows_for_step(0)?;
        let mh = ws0.iter().map(|w| w.h_indices.len()).max().unwrap_or(lat_h);
        let mw = ws0.iter().map(|w| w.w_indices.len()).max().unwrap_or(lat_w);
        (mh, mw)
    } else {
        (lat_h, lat_w)
    };
    let (init_s_len, init_embed_rows, extra_win_vmm) = if let Some(ref cw) = options.context_windows
    {
        if ContextWindowScheduler::should_use_context(cw, vid_t) {
            let wins = ContextWindowScheduler::prepare_multimodal_windows(
                cw,
                vid_t,
                aud_t,
                0,
                ContextWindowScheduler::map_h3_window_to_audio,
            );
            let mut ms = 0usize;
            let mut me = 0usize;
            for w in &wins {
                let wc = crop_conditioning_for_window(&options.conditioning, w, vid_t, aud_t);
                let g = build_general_packed_geometry(
                    text_len,
                    w.eval_video_indices.len(),
                    eff_h,
                    eff_w,
                    w.audio_indices.len(),
                    &wc,
                    &dummy_inv,
                );
                ms = ms.max(g.seq_len);
                me = me
                    .max(g.total_video_embed_rows)
                    .max(g.total_audio_embed_rows);
            }
            (ms, me, 0)
        } else {
            let g = build_general_packed_geometry(
                text_len,
                vid_t,
                eff_h,
                eff_w,
                aud_t,
                &options.conditioning,
                &dummy_inv,
            );
            (
                g.seq_len,
                g.total_video_embed_rows.max(g.total_audio_embed_rows),
                0,
            )
        }
    } else {
        let g = build_general_packed_geometry(
            text_len,
            vid_t,
            eff_h,
            eff_w,
            aud_t,
            &options.conditioning,
            &dummy_inv,
        );
        (
            g.seq_len,
            g.total_video_embed_rows.max(g.total_audio_embed_rows),
            0,
        )
    };

    let has_cond_or_mask = !options.conditioning.keyframes.is_empty()
        || !options.conditioning.refs.is_empty()
        || options.conditioning.denoise_mask.is_some()
        || options.conditioning.audio_denoise_mask.is_some();
    let init_t_slots = if has_cond_or_mask { 4 } else { 2 };

    let mut prehoist_ts = Vec::with_capacity(steps * 4);
    for s in 0..steps {
        let sv = sigmas[s].max(1e-6);
        let sa = time_shift_sigma(sv, SHIFT_VIDEO, SHIFT_AUDIO);
        let tv = 1.0 - sv;
        let ta = 1.0 - sa;
        prehoist_ts.push(tv);
        prehoist_ts.push(ta);
        if has_cond_or_mask {
            prehoist_ts.push(tv.max(options.conditioning.visual_cond_noise_aug));
            prehoist_ts.push(ta.max(options.conditioning.audio_cond_noise_aug));
        }
    }

    let mut engine = MiniMaxH3Model::load_from_st(
        backend,
        &st,
        ckpt_buf,
        lora_ckpt,
        lora_strength,
        init_s_len,
        init_embed_rows,
        init_t_slots,
        &options.attn,
        Some(&prehoist_ts),
        extra_win_vmm,
        t_total0,
    )?;
    drop(st);

    // Prewarm initial geometry BEFORE starting sampling stopwatch so `load_s` includes all setup!
    let full_geo = if let Some(ref cw) = options.context_windows {
        if ContextWindowScheduler::should_use_context(cw, vid_t) {
            let wins = ContextWindowScheduler::prepare_multimodal_windows(
                cw,
                vid_t,
                aud_t,
                0,
                ContextWindowScheduler::map_h3_window_to_audio,
            );
            for w in &wins {
                let wc = crop_conditioning_for_window(&options.conditioning, w, vid_t, aud_t);
                let g = build_general_packed_geometry(
                    text_len,
                    w.eval_video_indices.len(),
                    lat_h,
                    lat_w,
                    w.audio_indices.len(),
                    &wc,
                    &engine.inv_freq.clone(),
                );
                engine.ensure_prewarmed(&g, &options.attn)?;
            }
            None
        } else {
            Some(build_general_packed_geometry(
                text_len,
                vid_t,
                eff_h,
                eff_w,
                aud_t,
                &options.conditioning,
                &engine.inv_freq,
            ))
        }
    } else {
        Some(build_general_packed_geometry(
            text_len,
            vid_t,
            eff_h,
            eff_w,
            aud_t,
            &options.conditioning,
            &engine.inv_freq,
        ))
    };
    if let Some(ref g) = full_geo {
        engine.ensure_prewarmed(g, &options.attn)?;
    }
    let total_load_s = t_total0.elapsed().as_secs_f64();

    let mut res = engine.sample_with_refined_text(
        &refined_text_bf16,
        token_tags,
        noise_video,
        noise_audio,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
        &sigmas,
        options,
    )?;
    res.load_s = total_load_s;
    Ok(res)
}

/// Host bytes of the refined text of a prompt whose text is `text_values` values: a
/// `[rows, 5376]` row of BF16 for each `[rows, 5120]` row of text.
pub fn refined_text_host_bytes(text_values: usize) -> Option<usize> {
    text_values.div_ceil(TEXT_DIM).checked_mul(HIDDEN_SIZE * size_of::<bf16>())
}

/// Standalone `condition_proj + token_refiner` execution that runs before resident DiT blocks are loaded,
/// allowing 8 GiB VRAM workflows to evaluate `token_refiner` (~1.1 GiB temporary VMM) and immediately reclaim
/// 100% of that VRAM before `BlockStreamer` packs resident DiT blocks!
pub fn refine_minimax_h3_text_embeds(
    backend: &Arc<CudaBackend>,
    ckpt_path: &Path,
    lora_ckpt: Option<&Path>,
    lora_strength: f32,
    qwen_hidden: &[f32],
    text_len: usize,
) -> Result<Vec<u8>> {
    let hooks: Vec<AdapterHookSpec> = lora_ckpt
        .map(|lp| AdapterHookSpec::new_bypass(lp, lora_strength))
        .into_iter()
        .collect();
    refine_minimax_h3_text_embeds_with_hooks(backend, ckpt_path, hooks, qwen_hidden, text_len)
}

pub fn refine_minimax_h3_text_embeds_with_hooks(
    backend: &Arc<CudaBackend>,
    ckpt_path: &Path,
    lora_hooks: Vec<AdapterHookSpec>,
    qwen_hidden: &[f32],
    text_len: usize,
) -> Result<Vec<u8>> {
    let st = SafetensorsFile::open(ckpt_path)?;
    run_hoisted_token_refiner(backend, &st, lora_hooks, qwen_hidden, text_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dinkster_nn::runtime_ext::{ContextFuseKind, ContextScheduleKind};

    #[test]
    fn control_progress_undoes_the_video_schedule_shift() {
        use crate::unified::{family_sigma_to_percent, DiffusionFamilyKind};
        for (sigma, expected) in simple_scheduler_sigmas(4).into_iter().zip([0., 0.25, 0.5, 0.75, 1.]) {
            let progress = family_sigma_to_percent(DiffusionFamilyKind::MiniMaxH3, sigma, 1.0);
            assert!((progress - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn a_schedule_names_each_stream_and_substep_once() {
        let keys = MiniMaxH3Model::schedule_keys;
        assert!(keys(1000, SamplerKind::Euler).is_ok());
        for sampler in [SamplerKind::UniPc, SamplerKind::UniPcBh2] {
            assert!(keys(999, sampler).is_ok());
            assert!(keys(1000, sampler).is_err());
        }
        // Both streams start at zero. Held video and audio use distinct conditioning floors.
        let at = |timesteps: [f32; 3]| timesteps.map(adaln_t_key);
        assert_eq!(keys(1, SamplerKind::Res3s).unwrap(), at([0.0, 0.999, 1.0]));
        assert_eq!(at([0.0, 0.999, 1.0]), [1_000_000, 1_999_000, 2_000_000]);
        let rows = |steps, sampler| keys(steps, sampler).unwrap().len();
        assert_eq!(rows(2, SamplerKind::ResMultistep), 5);
        assert_eq!(rows(2, SamplerKind::Res2s), 7);
        assert_eq!(rows(2, SamplerKind::Res3s), 9);
        assert_eq!(rows(3, SamplerKind::Res3s), 15);
        // A timestep keeps its neighbours on both sides down to the lowest one.
        assert_eq!(adaln_t_key(-1.0), 0);
        assert_eq!(adaln_t_key(-1e-6) + 1, adaln_t_key(0.0));
        assert_eq!(adaln_t_key(0.0) + 1, adaln_t_key(1e-6));
    }

    #[test]
    fn test_pytorch_cpu_randn_exact_mt19937_parity() {
        let r = pytorch_cpu_randn_f32(42, 32);
        // Exact values verified against `torch.randn(32, generator=torch.Generator("cpu").manual_seed(42))`
        let expected_0_4 = [1.9269153f32, 1.4872841, 0.9007172, -2.105521];
        let expected_8_12 = [-0.7521353f32, 1.648723, -0.39247864, -1.4036071];
        for i in 0..4 {
            assert!(
                (r[i] - expected_0_4[i]).abs() < 2e-6,
                "mismatch at {i}: {} vs {}",
                r[i],
                expected_0_4[i]
            );
            assert!(
                (r[8 + i] - expected_8_12[i]).abs() < 2e-6,
                "mismatch at {}: {} vs {}",
                8 + i,
                r[8 + i],
                expected_8_12[i]
            );
        }
    }

    #[test]
    fn test_packed_geometry_i2va_and_ref2va_segments() {
        let inv_freq = [0.01f32; 16];
        let cond = H3Conditioning {
            keyframes: vec![
                H3Keyframe {
                    resolved_frame_index: 0.0,
                    video_latent: Some(vec![0.1f32; 24 * 1 * 30 * 52]),
                    vt: 1,
                    lat_h: 30,
                    lat_w: 52,
                    audio_latent: None,
                    rt: 0,
                },
                H3Keyframe {
                    resolved_frame_index: 64.0,
                    video_latent: Some(vec![0.2f32; 24 * 1 * 30 * 52]),
                    vt: 1,
                    lat_h: 30,
                    lat_w: 52,
                    audio_latent: None,
                    rt: 0,
                },
            ],
            refs: vec![H3RefBlock {
                kind: H3RefKind::Image,
                video_latent: Some(vec![0.3f32; 24 * 1 * 16 * 16]),
                latent_t: 1,
                latent_h: 16,
                latent_w: 16,
                audio_latent: None,
                ref_audio_t: 0,
                ..Default::default()
            }],
            ..Default::default()
        };
        let geo = build_general_packed_geometry(100, 17, 30, 52, 94, &cond, &inv_freq);
        // frame_rows(30, 52) = 15 * 26 = 390; ref_img(16, 16) = 8 * 8 = 64
        // total = 100 (text) + 390 (kf0) + 390 (kf1) + 64 (ref_img) + 188 (audio) + 6630 (video) = 7762
        assert_eq!(geo.seq_len, 7762);
        assert_eq!(geo.cond_video_rows.len(), (390 + 390 + 64) * 96);
        assert_eq!(geo.target_audio_start, 100 + 390 + 390 + 64);
        assert_eq!(geo.target_video_start, 100 + 390 + 390 + 64 + 188);
    }

    #[test]
    fn odd_video_patches_wrap_within_the_same_channel_and_frame() {
        let video: Vec<_> = (1..=VIDEO_CHANNELS * 2 * 3 * 5).map(|i| i as f32).collect();
        let rows = patchify_video_padded(&video, 2, 3, 5);
        let patch = |i: usize| &rows[i * VIDEO_PATCH_DIM..i * VIDEO_PATCH_DIM + 4];
        assert_eq!(patch(2), [5., 1., 10., 6.]);
        assert_eq!(patch(3), [11., 12., 1., 2.]);
        assert_eq!(patch(11), [30., 26., 20., 16.]);
        assert_eq!(unpatchify_video_cropped(&rows, 2, 3, 5), video);
    }

    #[test]
    fn cuda_video_patches_match_host_padding_at_720p() -> Result<()> {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new_on_device(0, 8 << 30)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(());
        }
        let stream = be.compute_stream();
        for (h, w) in [(45, 80), (3, 5)] {
            let video: Vec<_> = (1..=VIDEO_CHANNELS * h * w).map(|i| i as f32).collect();
            let expected = patchify_video_padded(&video, 1, h, w);
            let mut rows = vec![0f32; expected.len()];
            let offset = (video.len() * 4).next_multiple_of(256);
            let ws = ManagedWorkspace::with_bytes(&be, offset + rows.len() * 4)?;
            ws.copy_from_host_async(0, bytemuck::cast_slice(&video), stream)?;
            unsafe {
                dk_h3_patchify_video_to_f32(
                    ws.ptr_offset(0),
                    ws.ptr_offset(offset).cast(),
                    1,
                    h as i32,
                    w as i32,
                    DType::F32.gemm_code(),
                    stream,
                );
            }
            ws.copy_to_host_async(offset, bytemuck::cast_slice_mut(&mut rows), stream)?;
            be.sync_compute()?;
            assert!(rows == expected, "CUDA patch mismatch at {h}x{w}");
        }
        Ok(())
    }

    #[test]
    fn test_window_payload_keyframe_cropping() {
        // A window's crop of the conditioning counts in the process's host pool, which other
        // tests measure.
        let _device = dinkster_hal::device_test_guard();
        let cond = H3Conditioning {
            keyframes: vec![
                H3Keyframe {
                    resolved_frame_index: 0.0,
                    video_latent: Some(vec![1.0f32; 24 * 1 * 4 * 4]),
                    vt: 1,
                    lat_h: 4,
                    lat_w: 4,
                    audio_latent: None,
                    rt: 0,
                },
                H3Keyframe {
                    resolved_frame_index: 123.0,
                    video_latent: Some(vec![2.0f32; 24 * 1 * 4 * 4]),
                    vt: 1,
                    lat_h: 4,
                    lat_w: 4,
                    audio_latent: None,
                    rt: 0,
                },
            ],
            ..Default::default()
        };
        let cw = ContextWindowConfig {
            schedule: ContextScheduleKind::StandardStatic,
            fuse_method: ContextFuseKind::Pyramid,
            context_length: 17,
            context_overlap: 5,
            context_stride: 1,
            closed_loop: false,
            causal_window_fix: true,
        };
        let wins = ContextWindowScheduler::prepare_multimodal_windows(
            &cw,
            37,
            204,
            0,
            ContextWindowScheduler::map_h3_window_to_audio,
        );
        let c0 = crop_conditioning_for_window(&cond, &wins[0], 37, 204);
        let c1 = crop_conditioning_for_window(&cond, &wins[1], 37, 204);
        let c2 = crop_conditioning_for_window(&cond, &wins[2], 37, 204);
        assert_eq!(c0.keyframes.len(), 1);
        assert_eq!(c0.keyframes[0].resolved_frame_index, 0.0);
        assert_eq!(c1.keyframes.len(), 0);
        assert_eq!(c2.keyframes.len(), 1);

        // Two 22-frame windows share pixel frames 17 through 21.
        let cw = ContextWindowConfig {
            context_length: 7,
            context_overlap: 2,
            causal_window_fix: false,
            ..cw
        };
        let wins = ContextWindowScheduler::prepare_multimodal_windows(
            &cw,
            12,
            65,
            0,
            ContextWindowScheduler::map_h3_window_to_audio,
        );
        let guides = H3Conditioning {
            keyframes: [16., 17., 19., 21., 22.]
                .into_iter()
                .map(|index| H3Keyframe {
                    resolved_frame_index: index,
                    ..cond.keyframes[0].clone()
                })
                .collect(),
            ..Default::default()
        };
        let positions: Vec<Vec<_>> = wins
            .iter()
            .map(|window| {
                crop_conditioning_for_window(&guides, window, 12, 65)
                    .keyframes
                    .iter()
                    .map(|guide| guide.resolved_frame_index)
                    .collect()
            })
            .collect();
        assert_eq!(positions, [vec![16., 17., 19., 21.], vec![0., 2., 4., 5.]]);
    }

    fn test_inv_freq() -> Vec<f32> {
        (0..16).map(|i| (1.0f64 / 10000.0f64.powf((2 * i) as f64 / 32.0)) as f32).collect()
    }

    /// Everything of a packed geometry that a conditioning decides.
    fn packed(text: usize, [t, h, w, audio]: [usize; 4], cond: H3CondView<'_>) -> impl PartialEq {
        let geo = build_packed_geometry(text, t, h, w, audio, cond, &test_inv_freq());
        (
            (geo.seq_len, geo.segments.len(), geo.target_video_start, geo.target_audio_start),
            (geo.cos_tab, geo.sin_tab, geo.cond_video_rows, geo.cond_audio_rows),
            (geo.pooled_video_mask, geo.pooled_audio_mask),
        )
    }

    /// A pass that sets a tile view and noise levels of its own reads the prompt's
    /// keyframes, references and masks where the prompt holds them, sees what a copy of
    /// the prompt with those settings would show, and leaves the prompt as it was.
    #[test]
    fn a_pass_sets_its_tile_view_and_noise_levels_on_a_view_and_reads_the_prompt_in_place() {
        let prompt = H3Conditioning {
            keyframes: vec![H3Keyframe {
                resolved_frame_index: 0.0,
                video_latent: Some(vec![0.5; VIDEO_CHANNELS * 4 * 4]),
                vt: 1,
                lat_h: 4,
                lat_w: 4,
                audio_latent: None,
                rt: 0,
            }],
            refs: vec![H3RefBlock {
                video_latent: Some(vec![0.75; VIDEO_CHANNELS * 4 * 4]),
                latent_h: 4,
                latent_w: 4,
                ..Default::default()
            }],
            denoise_mask: Some(vec![1.0, 0.0, 1.0]),
            denoise_mask_h: 1,
            denoise_mask_w: 1,
            ..Default::default()
        };
        let tile = Some(((1, 2), (8, 12)));
        let key = |cond: H3CondView<'_>| h3_cond_fingerprint(10, 3, 4, 4, 0, cond);
        let shape = [3, 4, 4, 0];
        for (tile, visual, audio) in [
            (tile, VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP),
            (None, 0.5, AUDIO_COND_TIMESTEP),
            (tile, 0.5, 0.25),
        ] {
            let mut pass = H3CondView::from(&prompt);
            pass.spatial_tile_view = tile;
            pass.visual_cond_noise_aug = visual;
            pass.audio_cond_noise_aug = audio;
            assert!(std::ptr::eq(pass.keyframes, &prompt.keyframes[..]));
            assert!(matches!(pass.refs, H3Refs::Prompt(blocks) if std::ptr::eq(blocks, &prompt.refs[..])));
            assert!(std::ptr::eq(pass.denoise_mask.unwrap(), &prompt.denoise_mask.as_ref().unwrap()[..]));

            let copy = H3Conditioning {
                spatial_tile_view: tile,
                visual_cond_noise_aug: visual,
                audio_cond_noise_aug: audio,
                ..prompt.clone()
            };
            assert_eq!(key(pass), key((&copy).into()));
            assert_ne!(key(pass), key((&prompt).into()));
            assert!(packed(10, shape, pass) == packed(10, shape, (&copy).into()));
            assert!(packed(10, shape, pass) != packed(10, shape, (&prompt).into()));
        }

        assert_eq!(prompt.spatial_tile_view, None);
        assert_eq!(
            (prompt.visual_cond_noise_aug, prompt.audio_cond_noise_aug),
            (VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP)
        );
    }

    /// A window owns only what it cuts: slices of the frame guides, the masks and a
    /// clip-long reference. A reference it leaves whole is read where the prompt holds
    /// it. The pool counts exactly what the window owns, and a pass reads the window as
    /// it would read a full copy of it.
    #[test]
    fn a_window_borrows_the_references_it_leaves_whole_and_counts_what_it_cuts() {
        use crate::unified::HostCopy;
        // Counts in the process's host pool, which other tests measure.
        let _device = dinkster_hal::device_test_guard();
        // The second frame guide lies past the first window.
        let guide = |frame: f64| H3Keyframe {
            resolved_frame_index: frame,
            video_latent: Some(vec![0.5; VIDEO_CHANNELS * 2 * 2]),
            vt: 1,
            lat_h: 2,
            lat_w: 2,
            audio_latent: None,
            rt: 0,
        };
        let prompt = H3Conditioning {
            keyframes: vec![guide(0.0), guide(22.0)],
            refs: vec![
                H3RefBlock {
                    video_latent: Some(vec![0.75; VIDEO_CHANNELS * 4 * 4]),
                    latent_h: 4,
                    latent_w: 4,
                    ..Default::default()
                },
                H3RefBlock {
                    kind: H3RefKind::Video,
                    video_latent: Some((0..VIDEO_CHANNELS * 12 * 2 * 2).map(|i| i as f32 / 1e3).collect()),
                    latent_t: 12,
                    latent_h: 2,
                    latent_w: 2,
                    ..Default::default()
                },
            ],
            denoise_mask: Some((0..12).map(|i| (i % 2) as f32).collect()),
            denoise_mask_h: 1,
            denoise_mask_w: 1,
            ..Default::default()
        };
        let cw = ContextWindowConfig {
            schedule: ContextScheduleKind::StandardStatic,
            fuse_method: ContextFuseKind::Pyramid,
            context_length: 7,
            context_overlap: 2,
            context_stride: 1,
            closed_loop: false,
            causal_window_fix: false,
        };
        let wins = ContextWindowScheduler::prepare_multimodal_windows(
            &cw,
            12,
            65,
            0,
            ContextWindowScheduler::map_h3_window_to_audio,
        );
        let window = &wins[0];
        let frames = window.eval_video_indices.len();
        assert!(frames < 12);

        let cut = crop_window((&prompt).into(), window, 12, 65);
        assert!(matches!(&cut.refs[0], Cow::Borrowed(whole) if std::ptr::eq(*whole, &prompt.refs[0])));
        assert!(matches!(&cut.refs[1], Cow::Owned(sliced) if sliced.latent_t == frames));
        assert_eq!(cut.keyframes.len(), 1);
        let owned = cut.keyframes[0].host_bytes()
            + cut.refs[1].host_bytes()
            + vec_host_bytes(&cut.denoise_mask);
        assert!(cut.refs[1].host_bytes() >= VIDEO_CHANNELS * frames * 2 * 2 * size_of::<f32>());
        assert_eq!(cut._counted.counted_bytes(), owned);

        let copy = crop_conditioning_for_window(&prompt, window, 12, 65);
        assert_eq!(copy.owned_host_bytes(), owned + prompt.refs[0].host_bytes());
        let shape = [frames, 2, 2, window.audio_indices.len()];
        assert!(packed(10, shape, cut.view()) == packed(10, shape, (&copy).into()));
        assert!(packed(10, shape, cut.view()) != packed(10, shape, (&prompt).into()));
    }

    #[test]
    fn test_codec_opsd_sparse_ref2va_preserves_exact_3d_rope_coordinates() {
        let inv_freq: Vec<f32> = (0..16)
            .map(|i| (1.0f64 / 10000.0f64.powf((2 * i) as f64 / 32.0)) as f32)
            .collect();
        // 5 latent frames x 8x8 latent (4x4 = 16 patch tokens/frame -> 80 RefImg tokens total):
        let vt = 5usize;
        let lh = 8usize;
        let lw = 8usize;
        let mut ref_vlat = vec![0.1f32; VIDEO_CHANNELS * vt * lh * lw];
        // Inject strong motion delta on frame t=3, patch (h=1, w=2) -> token index `3*16 + 1*4 + 2 = 54`.
        for c in 0..VIDEO_CHANNELS {
            for p in 0..2 {
                for q in 0..2 {
                    let yh = 2 * 1 + p;
                    let xw = 2 * 2 + q;
                    ref_vlat[((c * vt + 3) * lh + yh) * lw + xw] = 5.0 + (p as f32) - (q as f32);
                }
            }
        }

        let dense_cond = H3Conditioning {
            refs: vec![H3RefBlock {
                kind: H3RefKind::Video,
                video_latent: Some(ref_vlat.clone()),
                latent_t: vt,
                latent_h: lh,
                latent_w: lw,
                ..Default::default()
            }],
            ..Default::default()
        };
        let sparse_cond = H3Conditioning {
            refs: vec![H3RefBlock {
                kind: H3RefKind::Video,
                video_latent: Some(ref_vlat),
                latent_t: vt,
                latent_h: lh,
                latent_w: lw,
                sparse_prune_ratio: Some(0.70), // Prune 70% -> keep 24 of 80 tokens!
                ..Default::default()
            }],
            ..Default::default()
        };

        let dense_geo = build_general_packed_geometry(10, 5, 8, 8, 12, &dense_cond, &inv_freq);
        let sparse_geo = build_general_packed_geometry(10, 5, 8, 8, 12, &sparse_cond, &inv_freq);

        // Dense RefImg = 80 tokens; Sparse RefImg = 24 tokens (56 tokens pruned = 70.0% reduction)
        assert_eq!(dense_geo.seq_len - sparse_geo.seq_len, 56);
        assert_eq!(sparse_geo.cond_video_rows.len(), 24 * VIDEO_PATCH_DIM);

        // Verify high-motion token 54 survived AND its 3D RoPE `cos_tab`/`sin_tab` row in `sparse_geo`
        // matches `dense_geo` row `10 + 54 = 64` bit-for-bit, AND target video RoPE (`target_cursor`) is unchanged!
        let rows_dense = patchify_video_padded(
            dense_cond.refs[0].video_latent.as_ref().unwrap(),
            vt,
            lh,
            lw,
        );
        let keep = select_codec_opsd_keep_tokens(&sparse_cond.refs[0], Some(&rows_dense), vt, 4, 4)
            .expect("expected 70% sparse keep indices");
        assert_eq!(keep.len(), 24);
        assert!(keep.contains(&54), "high-motion patch 54 must be retained");
        for (sparse_pos, &orig_tok) in keep.iter().enumerate() {
            let d_row = 10 + orig_tok;
            let s_row = 10 + sparse_pos;
            assert_eq!(
                &dense_geo.cos_tab[d_row * ROT_PAIRS..(d_row + 1) * ROT_PAIRS],
                &sparse_geo.cos_tab[s_row * ROT_PAIRS..(s_row + 1) * ROT_PAIRS],
                "3D RoPE cos_tab mismatch at sparse_pos={sparse_pos} (orig_tok={orig_tok})"
            );
            assert_eq!(
                &dense_geo.sin_tab[d_row * ROT_PAIRS..(d_row + 1) * ROT_PAIRS],
                &sparse_geo.sin_tab[s_row * ROT_PAIRS..(s_row + 1) * ROT_PAIRS],
                "3D RoPE sin_tab mismatch at sparse_pos={sparse_pos} (orig_tok={orig_tok})"
            );
        }
        // Target video RoPE angles must also match bit-for-bit (ref_cursor span preserved):
        let d_tv = dense_geo.target_video_start;
        let s_tv = sparse_geo.target_video_start;
        assert_eq!(
            &dense_geo.cos_tab[d_tv * ROT_PAIRS..(d_tv + 1) * ROT_PAIRS],
            &sparse_geo.cos_tab[s_tv * ROT_PAIRS..(s_tv + 1) * ROT_PAIRS]
        );
    }
}
