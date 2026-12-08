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
    flux::FluxEngine, nextdit::NextDiTEngine, qwen_image::QwenImageEngine, unet::ConvUNetEngine,
    wan::WanEngine,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, VmmAllocation};
use dinkster_nn::{
    adapter_hooks::AdapterHookSpec,
    orchestrator::ParkableStage,
    window_plan::{Canonical5DShape, CompositeWindowPlan, FamilyMediaDescriptor, JointWindow, WindowPlanLayer},
};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::{
    multigpu::{MultiGpuDiffusionMode, MultiGpuRankEvaluator, PersistentDiffusionWorkgroup},
    CFGGuider, DiffusionVelocityModel, GuiderSampleResult, LatentGeometry, SamplerKind,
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
        }
    }

    pub fn is_video_3d(self) -> bool {
        matches!(self, Self::Wan)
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
            DiffusionFamilyKind::Wan => {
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

pub struct UnifiedFluxModel {
    backend: Arc<CudaBackend>,
    kind: DiffusionFamilyKind,
    pub engine: FluxEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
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
        self.engine.park_to_host()
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.engine.resume_on_gpu(headroom_bytes)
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
        self.engine.mapped_vmm_bytes()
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
    unsafe fn forward_raw_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if self.engine.is_parked() {
            self.engine.resume_on_gpu(512 << 20)?;
        }
        let (ctx_ptr, _, y_ptr, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let g_arr = cond.guidance.map(|g| [g]);
        if tile_yx_patch_offset.0.abs() > 1e-6 || tile_yx_patch_offset.1.abs() > 1e-6 {
            self.engine.forward_single_tile_device(
                x_dev,
                x_dtype,
                timesteps,
                ctx_ptr,
                cond.s_txt,
                y_ptr,
                g_arr.as_ref().map(|a| a.as_slice()),
                out_dev,
                out_dtype,
                shape.b * shape.f,
                shape.h,
                shape.w,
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
                y_ptr,
                g_arr.as_ref().map(|a| a.as_slice()),
                out_dev,
                out_dtype,
                shape.b * shape.f,
                shape.h,
                shape.w,
            )
        }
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

pub struct UnifiedNextDiTModel {
    backend: Arc<CudaBackend>,
    pub engine: NextDiTEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
}

impl UnifiedNextDiTModel {
    pub fn new(backend: Arc<CudaBackend>, engine: NextDiTEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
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
        self.engine.park_to_host()
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.engine.resume_on_gpu(headroom_bytes)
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
        self.engine.mapped_vmm_bytes()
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
    unsafe fn forward_raw_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if self.engine.is_parked() {
            self.engine.resume_on_gpu(512 << 20)?;
        }
        let (ctx_ptr, _, _, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let b = shape.b * shape.f;
        let b_ctx = cond.b_ctx.max(1);
        if tile_yx_patch_offset.0.abs() > 1e-6 || tile_yx_patch_offset.1.abs() > 1e-6 {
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
        }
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

pub struct UnifiedQwenImageModel {
    backend: Arc<CudaBackend>,
    pub engine: QwenImageEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
}

impl UnifiedQwenImageModel {
    pub fn new(backend: Arc<CudaBackend>, engine: QwenImageEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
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
        self.engine.park_to_host()
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.engine.resume_on_gpu(headroom_bytes)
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
        self.engine.mapped_vmm_bytes()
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
        if tile_yx_patch_offset.0.abs() > 1e-6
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
        }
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

pub struct UnifiedWanModel {
    backend: Arc<CudaBackend>,
    pub engine: WanEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
}

impl UnifiedWanModel {
    pub fn new(backend: Arc<CudaBackend>, engine: WanEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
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
        self.engine.park_to_host()
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.engine.resume_on_gpu(headroom_bytes)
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
        self.engine.mapped_vmm_bytes()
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
    unsafe fn forward_raw_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if self.engine.is_parked() {
            self.engine.resume_on_gpu(512 << 20)?;
        }
        let (ctx_ptr, ctx_fp, _, clip_ptr, vace_ptr) =
            self.cond_cache.ensure_cond(&self.backend, cond)?;
        let b_ctx = cond.b_ctx.max(1);
        if !vace_ptr.is_null() && self.engine.has_vace() {
            let vace_s = [cond.vace_strength];
            self.engine.forward_vace_device(
                x_dev,
                x_dtype,
                timesteps,
                ctx_ptr,
                b_ctx,
                cond.s_txt,
                ctx_fp,
                clip_ptr,
                cond.s_clip,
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
                x_dev,
                x_dtype,
                timesteps,
                ctx_ptr,
                b_ctx,
                cond.s_txt,
                ctx_fp,
                clip_ptr,
                cond.s_clip,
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
                x_dev,
                x_dtype,
                timesteps,
                ctx_ptr,
                b_ctx,
                cond.s_txt,
                ctx_fp,
                clip_ptr,
                cond.s_clip,
                out_dev,
                out_dtype,
                shape.b,
                shape.f,
                shape.h,
                shape.w,
            )
        }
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

pub struct UnifiedConvUNetModel {
    backend: Arc<CudaBackend>,
    pub engine: ConvUNetEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
}

impl UnifiedConvUNetModel {
    pub fn new(backend: Arc<CudaBackend>, engine: ConvUNetEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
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
        self.engine.park_to_host()
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.engine.resume_on_gpu(headroom_bytes)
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
        self.engine.mapped_vmm_bytes()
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
        if self.engine.is_parked() {
            self.engine.resume_on_gpu(512 << 20)?;
        }
        let (ctx_ptr, ctx_fp, y_ptr, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let n_batch = shape.b * shape.f;
        self.engine.forward_device(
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
        _x_secondary: &[f32],
        sigma: f32,
        _step_idx: usize,
        cond: &Self::Cond<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let _ = self
            .model
            .update_hook_step_scales(sigma, self.max_sigma, self.shape.b.max(1), None)?;
        let vel =
            self.model
                .eval_velocity_host_f32(x_primary, self.shape, sigma, cond, (0.0, 0.0), None)?;
        Ok((vel, Vec::new()))
    }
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
    if sigmas.len() < 2 {
        bail!("sigmas schedule requires at least 2 entries");
    }
    if !window_layers.is_empty() {
        model.set_window_plan_layers(window_layers.to_vec());
    }
    let max_sigma = sigmas[0];
    let geo = shape.to_latent_geometry(model.out_channels());
    let guider = CFGGuider {
        cfg_scale,
        sampler,
        ..Default::default()
    };
    let mut adapter = SingleGpuVelocityAdapter {
        model,
        shape,
        max_sigma,
    };
    let res = guider.sample_from_state(
        &mut adapter,
        pos_cond,
        neg_cond,
        init_latent_f32,
        Vec::new(),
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

// ============================================================================
// Blanket Multi-GPU Engine (`UniversalMultiGpuEngine`) across ALL Families!
// ============================================================================

#[derive(Clone, Debug)]
pub struct UniversalRankTaskCond {
    pub cond: DiffusionConditioning,
    pub batch_size: usize,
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
        let c_in = self.model.in_channels();
        let shape = DiffusionTensorShape {
            b,
            c: c_in,
            f: geo.vid_f.max(1),
            h: geo.vid_h,
            w: geo.vid_w,
        };
        let p = self.model.patch_size().max(1);
        let tile_off = if let Some(jw) = window {
            let y0 = jw.h_indices.first().copied().unwrap_or(0);
            let x0 = jw.w_indices.first().copied().unwrap_or(0);
            ((y0 / p) as f32, (x0 / p) as f32)
        } else {
            (0.0, 0.0)
        };
        let full_hw = if window.is_some() {
            Some(cond.full_spatial_hw)
        } else {
            None
        };
        let _ = self
            .model
            .update_hook_step_scales(sigma, cond.max_sigma, b, None)?;
        let vel = self.model.eval_velocity_host_f32(
            primary_x,
            shape,
            sigma,
            &cond.cond,
            tile_off,
            full_hw,
        )?;
        if vel.len() != out_primary.len() {
            bail!(
                "UniversalDiffusionRank output length mismatch: got {}, expected {}",
                vel.len(),
                out_primary.len()
            );
        }
        out_primary.copy_from_slice(&vel);
        out_secondary.fill(0.0);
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
            full_spatial_hw: (shape.h, shape.w),
            max_sigma,
        };
        let neg_rc = neg_cond.map(|nc| UniversalRankTaskCond {
            cond: nc.clone(),
            batch_size: shape.b,
            full_spatial_hw: (shape.h, shape.w),
            max_sigma,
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
            full_spatial_hw: (shape.h, shape.w),
            max_sigma,
        };
        let neg_rc = neg_cond.map(|nc| UniversalRankTaskCond {
            cond: nc.clone(),
            batch_size: shape.b,
            full_spatial_hw: (shape.h, shape.w),
            max_sigma,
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
