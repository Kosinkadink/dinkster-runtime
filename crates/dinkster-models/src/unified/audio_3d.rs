//! Unified Audio/Music & 3D Generative Diffusion Adapters (`StableAudioOpen`, `AceStepV1`,
//! `AceStepV15`, `Trellis2`, `Hunyuan3D`, and `TripoSplat`).

use super::*;
use crate::audio_music::{AceStepV15Engine, AceStepV1Engine, StableAudioOpenEngine};
use crate::three_d::{Hunyuan3DEngine, Trellis2Engine, TripoSplatEngine};
use dinkster_kernels::dk_cast_f32_to_bf16;

unsafe fn upload_host_f32_to_device(
    backend: &CudaBackend,
    vals: &[f32],
    dst_dev: *mut c_void,
    dst_dtype: DType,
) -> Result<()> {
    match dst_dtype {
        DType::F32 => backend.h2d_copy_sync(dst_dev, bytemuck::cast_slice(vals)),
        DType::BF16 => {
            let bf: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
            backend.h2d_copy_sync(dst_dev, bytemuck::cast_slice(&bf))
        }
        other => {
            let _ = dk_cast_f32_to_bf16;
            bail!("upload_host_f32_to_device: unsupported dtype {:?}", other)
        }
    }
}

fn seq_media_descriptor(family_name: &'static str) -> FamilyMediaDescriptor {
    FamilyMediaDescriptor {
        family_name,
        has_temporal: false,
        temporal_wrappable: false,
        spatial_wrappable: false,
        temporal_chunk_rule: None,
        secondary_temporal_profile: None,
    }
}

// ============================================================================
// 1. UnifiedStableAudioModel (`V_PREDICTION_CONTINUOUS`)
// ============================================================================

pub struct UnifiedStableAudioModel {
    backend: Arc<CudaBackend>,
    pub engine: StableAudioOpenEngine,
}

impl UnifiedStableAudioModel {
    pub fn new(backend: Arc<CudaBackend>, engine: StableAudioOpenEngine) -> Self {
        Self { backend, engine }
    }
}

impl ParkableStage for UnifiedStableAudioModel {
    fn stage_name(&self) -> &str {
        self.engine.stage_name()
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

impl DiffusionModel for UnifiedStableAudioModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::StableAudio
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        seq_media_descriptor("stable_audio")
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        self.engine.io_channels
    }
    fn out_channels(&self) -> usize {
        self.engine.io_channels
    }
    fn context_dim(&self) -> usize {
        self.engine.cross_context_dim()
    }
    fn patch_size(&self) -> usize {
        1
    }
    fn num_resident_blocks(&self) -> usize {
        self.engine.depth
    }
    fn total_blocks(&self) -> usize {
        self.engine.depth
    }
    fn mapped_vmm_bytes(&self) -> usize {
        self.engine.mapped_vmm_bytes()
    }
    fn attach_adapter_hooks(&mut self, _hooks: Vec<AdapterHookSpec>) -> Result<usize> {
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
    fn set_window_plan_layers(&mut self, _layers: Vec<WindowPlanLayer>) {}
    fn clear_window_plan(&mut self) {}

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
        let x_host = download_device_tensor_to_f32(&self.backend, x_dev, x_dtype, shape.numel())?;
        let out_host = self.forward_raw_host_f32(
            &x_host,
            shape,
            timesteps,
            cond,
            tile_yx_patch_offset,
            full_spatial_hw,
        )?;
        upload_host_f32_to_device(&self.backend, &out_host, out_dev, out_dtype)
    }

    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let t_len = shape.f * shape.h * shape.w;
        let t_phi = timesteps.first().copied().unwrap_or(0.5);
        let (sec_start, sec_total) = match cond.pooled_f32.as_deref() {
            Some(p) if p.len() >= 2 => (p[0], p[1]),
            _ => (0.0, (t_len as f32) * 2048.0 / 44100.0),
        };
        self.engine.forward_f32(
            x_f32,
            shape.b,
            t_len,
            t_phi,
            &cond.context_f32,
            cond.s_txt,
            cond.txt_dim,
            sec_start,
            sec_total,
        )
    }

    fn eval_velocity_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        sigma: f32,
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        // ComfyUI `V_PREDICTION` continuous (`t = atan(sigma) / (pi / 2)`, `c_in = 1 / sqrt(sigma^2 + 1)`,
        // `denoised = x / (sigma^2 + 1) - v_pred * sigma / sqrt(sigma^2 + 1)` -> `velocity = (x - denoised) / sigma`):
        let s2_1 = sigma * sigma + 1.0f32;
        let c_in = 1.0f32 / s2_1.sqrt();
        let x_scaled: Vec<f32> = x_f32.iter().map(|&v| v * c_in).collect();
        let t_phi = sigma.atan() * std::f32::consts::FRAC_2_PI;
        let ts = vec![t_phi; shape.b.max(1)];
        let v_pred = self.forward_raw_host_f32(
            &x_scaled,
            shape,
            &ts,
            cond,
            tile_yx_patch_offset,
            full_spatial_hw,
        )?;
        let wx = sigma / s2_1;
        Ok(x_f32
            .iter()
            .zip(v_pred.iter())
            .map(|(&xv, &vp)| xv * wx + vp * c_in)
            .collect())
    }
}

// ============================================================================
// 2. UnifiedAceStepV1Model (`ACE-Step v1 3.5B`, `[B, 8, 16, T]`, `DiscreteFlow`)
// ============================================================================

pub struct UnifiedAceStepV1Model {
    backend: Arc<CudaBackend>,
    pub engine: AceStepV1Engine,
}

impl UnifiedAceStepV1Model {
    pub fn new(backend: Arc<CudaBackend>, engine: AceStepV1Engine) -> Self {
        Self { backend, engine }
    }
}

impl ParkableStage for UnifiedAceStepV1Model {
    fn stage_name(&self) -> &str {
        self.engine.stage_name()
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

impl DiffusionModel for UnifiedAceStepV1Model {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::AceStepV1
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        seq_media_descriptor("ace_step_v1")
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        8
    }
    fn out_channels(&self) -> usize {
        8
    }
    fn context_dim(&self) -> usize {
        768
    }
    fn patch_size(&self) -> usize {
        1
    }
    fn num_resident_blocks(&self) -> usize {
        self.engine.num_layers
    }
    fn total_blocks(&self) -> usize {
        self.engine.num_layers
    }
    fn mapped_vmm_bytes(&self) -> usize {
        self.engine.mapped_vmm_bytes()
    }
    fn default_cache_shift_hint(&self) -> f64 {
        3.0
    }
    fn attach_adapter_hooks(&mut self, _hooks: Vec<AdapterHookSpec>) -> Result<usize> {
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
    fn set_window_plan_layers(&mut self, _layers: Vec<WindowPlanLayer>) {}
    fn clear_window_plan(&mut self) {}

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
        let x_host = download_device_tensor_to_f32(&self.backend, x_dev, x_dtype, shape.numel())?;
        let out_host = self.forward_raw_host_f32(
            &x_host,
            shape,
            timesteps,
            cond,
            tile_yx_patch_offset,
            full_spatial_hw,
        )?;
        upload_host_f32_to_device(&self.backend, &out_host, out_dev, out_dtype)
    }

    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        if shape.c != 8 || shape.h != 16 {
            bail!(
                "ACE-Step v1 expects [B, 8, 16, T] latent shape, got [B={}, C={}, H={}, W={}]",
                shape.b,
                shape.c,
                shape.h,
                shape.w
            );
        }
        let sigma = timesteps.first().copied().unwrap_or(1.0);
        let sigma_norm = if sigma > 1.0001 { sigma * 0.001 } else { sigma };
        self.engine.forward_f32(
            x_f32,
            shape.b,
            shape.w,
            sigma_norm,
            &cond.context_f32,
            cond.s_txt,
            cond.txt_dim,
            cond.pooled_f32.as_deref().map(|v| v.as_slice()),
        )
    }
}

// ============================================================================
// 3. UnifiedAceStepV15Model (`ACE-Step v1.5`, `[B, 64, T]`, `CONST` Flow)
// ============================================================================

pub struct UnifiedAceStepV15Model {
    backend: Arc<CudaBackend>,
    pub engine: AceStepV15Engine,
}

impl UnifiedAceStepV15Model {
    pub fn new(backend: Arc<CudaBackend>, engine: AceStepV15Engine) -> Self {
        Self { backend, engine }
    }
}

impl ParkableStage for UnifiedAceStepV15Model {
    fn stage_name(&self) -> &str {
        self.engine.stage_name()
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

impl DiffusionModel for UnifiedAceStepV15Model {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::AceStepV15
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        seq_media_descriptor("ace_step_v15")
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        64
    }
    fn out_channels(&self) -> usize {
        64
    }
    fn context_dim(&self) -> usize {
        self.engine.text_in_dim()
    }
    fn patch_size(&self) -> usize {
        2
    }
    fn num_resident_blocks(&self) -> usize {
        self.engine.num_layers
    }
    fn total_blocks(&self) -> usize {
        self.engine.num_layers
    }
    fn mapped_vmm_bytes(&self) -> usize {
        self.engine.mapped_vmm_bytes()
    }
    fn attach_adapter_hooks(&mut self, _hooks: Vec<AdapterHookSpec>) -> Result<usize> {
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
    fn set_window_plan_layers(&mut self, _layers: Vec<WindowPlanLayer>) {}
    fn clear_window_plan(&mut self) {}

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
        let x_host = download_device_tensor_to_f32(&self.backend, x_dev, x_dtype, shape.numel())?;
        let out_host = self.forward_raw_host_f32(
            &x_host,
            shape,
            timesteps,
            cond,
            tile_yx_patch_offset,
            full_spatial_hw,
        )?;
        upload_host_f32_to_device(&self.backend, &out_host, out_dev, out_dtype)
    }

    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let t_len = shape.f * shape.h * shape.w;
        let sigma = timesteps.first().copied().unwrap_or(1.0);
        let sigma_norm = if sigma > 1.0001 { sigma * 0.001 } else { sigma };
        let lyric_opt = cond
            .clip_fea_f32
            .as_deref()
            .filter(|v| !v.is_empty() && cond.s_clip > 0)
            .map(|v| (v.as_slice(), cond.s_clip));
        let ref_aud_opt = cond
            .vace_context_f32
            .as_deref()
            .filter(|v| v.len() >= shape.b * 64 && v.len() % (shape.b * 64) == 0)
            .map(|v| (v.as_slice(), v.len() / (shape.b * 64)));
        self.engine.forward_f32(
            x_f32,
            shape.b,
            t_len,
            sigma_norm,
            &cond.context_f32,
            cond.s_txt,
            cond.txt_dim,
            lyric_opt,
            ref_aud_opt,
        )
    }
}

// ============================================================================
// 4. UnifiedTrellis2Model (`Trellis 2` Structure / Shape / Texture Flow)
// ============================================================================

pub struct UnifiedTrellis2Model {
    backend: Arc<CudaBackend>,
    pub engine: Trellis2Engine,
    active_out_channels: usize,
}

impl UnifiedTrellis2Model {
    pub fn new(backend: Arc<CudaBackend>, engine: Trellis2Engine) -> Self {
        let (_, oc) = engine.default_in_out_channels();
        Self {
            backend,
            engine,
            active_out_channels: oc,
        }
    }
}

impl ParkableStage for UnifiedTrellis2Model {
    fn stage_name(&self) -> &str {
        self.engine.stage_name()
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

impl DiffusionModel for UnifiedTrellis2Model {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::Trellis2
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        seq_media_descriptor("trellis2")
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        self.engine.default_in_out_channels().0
    }
    fn out_channels(&self) -> usize {
        self.active_out_channels
    }
    fn context_dim(&self) -> usize {
        self.engine.default_cond_channels()
    }
    fn patch_size(&self) -> usize {
        1
    }
    fn num_resident_blocks(&self) -> usize {
        self.engine.default_num_blocks()
    }
    fn total_blocks(&self) -> usize {
        self.engine.default_num_blocks()
    }
    fn mapped_vmm_bytes(&self) -> usize {
        self.engine.mapped_vmm_bytes()
    }
    fn attach_adapter_hooks(&mut self, _hooks: Vec<AdapterHookSpec>) -> Result<usize> {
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
    fn set_window_plan_layers(&mut self, _layers: Vec<WindowPlanLayer>) {}
    fn clear_window_plan(&mut self) {}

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
        let x_host = download_device_tensor_to_f32(&self.backend, x_dev, x_dtype, shape.numel())?;
        let out_host = self.forward_raw_host_f32(
            &x_host,
            shape,
            timesteps,
            cond,
            tile_yx_patch_offset,
            full_spatial_hw,
        )?;
        upload_host_f32_to_device(&self.backend, &out_host, out_dev, out_dtype)
    }

    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let seq_len = shape.f * shape.h * shape.w;
        let sigma = timesteps.first().copied().unwrap_or(1.0);
        let sigma_norm = if sigma > 1.0001 { sigma * 0.001 } else { sigma };
        let coords_opt: Option<Vec<[f32; 3]>> = cond
            .clip_fea_f32
            .as_deref()
            .filter(|v| v.len() == seq_len * 3)
            .map(|v| {
                v.chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect::<Vec<[f32; 3]>>()
            });
        let proj_opt = cond
            .vace_context_f32
            .as_deref()
            .filter(|v| !v.is_empty() && v.len() % (shape.b * seq_len) == 0)
            .map(|v| (v.as_slice(), v.len() / (shape.b * seq_len)));
        let out = self.engine.forward_stage_f32(
            x_f32,
            shape.b,
            shape.c,
            seq_len,
            sigma_norm,
            &cond.context_f32,
            cond.s_txt,
            cond.txt_dim,
            coords_opt.as_deref(),
            proj_opt,
            None,
        )?;
        self.active_out_channels = out.len() / (shape.b * seq_len).max(1);
        Ok(out)
    }
}

// ============================================================================
// 5. UnifiedHunyuan3DModel (`Hunyuan3D v2.0` & `v2.1` Sparse-MoE)
// ============================================================================

pub struct UnifiedHunyuan3DModel {
    backend: Arc<CudaBackend>,
    pub engine: Hunyuan3DEngine,
}

impl UnifiedHunyuan3DModel {
    pub fn new(backend: Arc<CudaBackend>, engine: Hunyuan3DEngine) -> Self {
        Self { backend, engine }
    }
}

impl ParkableStage for UnifiedHunyuan3DModel {
    fn stage_name(&self) -> &str {
        self.engine.stage_name()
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

impl DiffusionModel for UnifiedHunyuan3DModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::Hunyuan3D
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        seq_media_descriptor("hunyuan_3d")
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        self.engine.in_channels
    }
    fn out_channels(&self) -> usize {
        self.engine.in_channels
    }
    fn context_dim(&self) -> usize {
        self.engine.context_dim
    }
    fn patch_size(&self) -> usize {
        1
    }
    fn num_resident_blocks(&self) -> usize {
        self.engine.num_blocks()
    }
    fn total_blocks(&self) -> usize {
        self.engine.num_blocks()
    }
    fn mapped_vmm_bytes(&self) -> usize {
        self.engine.mapped_vmm_bytes()
    }
    fn attach_adapter_hooks(&mut self, _hooks: Vec<AdapterHookSpec>) -> Result<usize> {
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
    fn set_window_plan_layers(&mut self, _layers: Vec<WindowPlanLayer>) {}
    fn clear_window_plan(&mut self) {}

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
        let x_host = download_device_tensor_to_f32(&self.backend, x_dev, x_dtype, shape.numel())?;
        let out_host = self.forward_raw_host_f32(
            &x_host,
            shape,
            timesteps,
            cond,
            tile_yx_patch_offset,
            full_spatial_hw,
        )?;
        upload_host_f32_to_device(&self.backend, &out_host, out_dev, out_dtype)
    }

    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let n_lat = shape.f * shape.h * shape.w;
        let sigma = timesteps.first().copied().unwrap_or(1.0);
        let sigma_norm = if sigma > 1.0001 { sigma * 0.001 } else { sigma };
        self.engine.forward_f32(
            x_f32,
            shape.b,
            n_lat,
            sigma_norm,
            &cond.context_f32,
            cond.s_txt,
            cond.txt_dim,
            cond.guidance,
        )
    }
}

// ============================================================================
// 6. UnifiedTripoSplatModel (2-Stream Joint `[B, 16, 8192]` + Camera `[B, 5]`)
// ============================================================================

pub struct UnifiedTripoSplatModel {
    backend: Arc<CudaBackend>,
    pub engine: TripoSplatEngine,
}

impl UnifiedTripoSplatModel {
    pub fn new(backend: Arc<CudaBackend>, engine: TripoSplatEngine) -> Self {
        Self { backend, engine }
    }
}

impl ParkableStage for UnifiedTripoSplatModel {
    fn stage_name(&self) -> &str {
        self.engine.stage_name()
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

impl DiffusionModel for UnifiedTripoSplatModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::TripoSplat
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        seq_media_descriptor("triposplat")
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        self.engine.in_channels
    }
    fn out_channels(&self) -> usize {
        self.engine.in_channels
    }
    fn context_dim(&self) -> usize {
        self.engine.cond_channels
    }
    fn patch_size(&self) -> usize {
        1
    }
    fn num_resident_blocks(&self) -> usize {
        self.engine.num_blocks()
    }
    fn total_blocks(&self) -> usize {
        self.engine.num_blocks()
    }
    fn mapped_vmm_bytes(&self) -> usize {
        self.engine.mapped_vmm_bytes()
    }
    fn secondary_channels(&self) -> usize {
        self.engine.cam_channels
    }
    fn secondary_spatial_per_t(&self) -> usize {
        1
    }
    fn attach_adapter_hooks(&mut self, _hooks: Vec<AdapterHookSpec>) -> Result<usize> {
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
    fn set_window_plan_layers(&mut self, _layers: Vec<WindowPlanLayer>) {}
    fn clear_window_plan(&mut self) {}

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
        let x_host = download_device_tensor_to_f32(&self.backend, x_dev, x_dtype, shape.numel())?;
        let out_host = self.forward_raw_host_f32(
            &x_host,
            shape,
            timesteps,
            cond,
            tile_yx_patch_offset,
            full_spatial_hw,
        )?;
        upload_host_f32_to_device(&self.backend, &out_host, out_dev, out_dtype)
    }

    fn forward_raw_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        let n_tok = shape.f * shape.h * shape.w;
        let sigma = timesteps.first().copied().unwrap_or(1.0);
        let sigma_norm = if sigma > 1.0001 { sigma * 0.001 } else { sigma };
        let cam_zero = vec![0.0f32; shape.b * self.engine.cam_channels];
        let cam_in = cond
            .pooled_f32
            .as_deref()
            .filter(|p| p.len() >= shape.b * self.engine.cam_channels)
            .map(|p| &p[..shape.b * self.engine.cam_channels])
            .unwrap_or(&cam_zero);
        let flux2_opt = cond
            .clip_fea_f32
            .as_deref()
            .filter(|v| !v.is_empty() && cond.s_clip > 0)
            .map(|v| (v.as_slice(), cond.s_clip));
        let (v_shape, _v_cam) = self.engine.forward_joint_f32(
            x_f32,
            cam_in,
            shape.b,
            n_tok,
            sigma_norm,
            &cond.context_f32,
            cond.s_txt,
            cond.txt_dim,
            flux2_opt,
        )?;
        Ok(v_shape)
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
        let n_tok = shape.f * shape.h * shape.w;
        let sigma_norm = if sigma > 1.0001 { sigma * 0.001 } else { sigma };
        let cam_need = shape.b * self.engine.cam_channels;
        let cam_zero = vec![0.0f32; cam_need];
        let cam_in = if x_secondary_f32.len() >= cam_need {
            &x_secondary_f32[..cam_need]
        } else {
            &cam_zero
        };
        let flux2_opt = cond
            .clip_fea_f32
            .as_deref()
            .filter(|v| !v.is_empty() && cond.s_clip > 0)
            .map(|v| (v.as_slice(), cond.s_clip));
        let (v_shape, v_cam) = self.engine.forward_joint_f32(
            x_primary_f32,
            cam_in,
            shape.b,
            n_tok,
            sigma_norm,
            &cond.context_f32,
            cond.s_txt,
            cond.txt_dim,
            flux2_opt,
        )?;
        let sec_out = if aud_t > 0 && !x_secondary_f32.is_empty() {
            v_cam
        } else {
            Vec::new()
        };
        Ok((v_shape, sec_out))
    }
}
