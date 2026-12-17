//! Multi-GPU Diffusion Workgroup and Borrowed Per-Device Gang Sampling (`UniversalMultiGpuEngine`).

use super::*;

#[cfg(test)]
mod tests;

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

        let (meta_tx, meta_rx) =
            std::sync::mpsc::channel::<(FamilyMediaDescriptor, usize, usize, usize, usize)>();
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

/// Multi-GPU gang sampling directly across `P` borrowed per-device `DiffusionModel` instances
/// leased from per-GPU daemon caches (`0` duplicate VRAM across mixed single-GPU and multi-GPU workflows).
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
    // A window plan changes the prediction. Splitting guidance must never bypass it.
    let split_cfg = matches!(
        mode,
        MultiGpuDiffusionMode::Auto | MultiGpuDiffusionMode::Guidance
    ) && neg_cond.is_some()
        && (guider_template.cfg_scale - 1.0).abs() > 1e-6;
    if ranks.len() == 1 || !window_layers.is_empty() || !split_cfg {
        let (first, peers) = ranks.split_first_mut().unwrap();
        return sample_with_window_ranks(
            *first,
            peers,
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

    let eff_aud_t = if init_secondary_f32.is_empty() {
        0
    } else {
        aud_t
    };
    let out_channels = ranks[0].out_channels();
    let sec_channels = ranks[0].secondary_channels();
    let sec_spatial = ranks[0].secondary_spatial_per_t();
    let num_res_min = ranks
        .iter()
        .map(|r| r.num_resident_blocks())
        .min()
        .unwrap_or(0);

    let geo = shape.to_dual_latent_geometry(out_channels, sec_channels, sec_spatial, eff_aud_t);
    let max_sigma = sigmas[0];
    let cfg_scale = guider_template.cfg_scale;

    let tagged_neg = neg_cond.unwrap().clone().as_uncond_lane(true);

    struct BorrowedGangModel<'r, 'm, 'c> {
        ranks: &'r mut [&'m mut dyn DiffusionModel],
        shape: DiffusionTensorShape,
        aud_t: usize,
        max_sigma: f32,
        cfg_scale: f32,
        pos_cond: &'c DiffusionConditioning,
        neg_cond: &'c DiffusionConditioning,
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
            _step_idx: usize,
            _cond: &Self::Cond<'_>,
        ) -> Result<(Vec<f32>, Vec<f32>)> {
            let shape = self.shape;
            let aud_t = self.aud_t;
            let max_sigma = self.max_sigma;
            let pos_c = self.pos_cond;
            let neg_ref = self.neg_cond;
            let cfg_w = self.cfg_scale;
            let attn_ctx = dinkster_nn::current_attention_step_context();

            let (first, rest) = self.ranks.split_at_mut(1);
            let r_pos: &mut dyn DiffusionModel = first[0];
            let r_neg: &mut dyn DiffusionModel = rest[0];

            let (res_pos, res_neg) = std::thread::scope(|s| {
                let h_pos = s.spawn(move || -> Result<(Vec<f32>, Vec<f32>)> {
                    let _attn_guard = attn_ctx.install();
                    r_pos.backend().bind_thread();
                    let _ =
                        r_pos.update_hook_step_scales(sigma, max_sigma, shape.b.max(1), None)?;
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
                    let _attn_guard = attn_ctx.install();
                    r_neg.backend().bind_thread();
                    let ovr = if shape.b == 1 {
                        Some([0.0f32, 1.0f32])
                    } else {
                        None
                    };
                    if let Some(ref o) = ovr {
                        let _ = r_neg.update_hook_step_scales(sigma, max_sigma, 2, Some(o))?;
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
            Ok((vp, vs))
        }
    }

    let mut precombined = guider_template.clone_with_cfg_scale(1.0);
    precombined.secondary_mapping = ranks[0].secondary_stream_mapping(eff_aud_t);
    if (precombined.cache_shift_hint - 1.0).abs() < 1e-6 {
        precombined.cache_shift_hint = ranks[0].default_cache_shift_hint();
    }
    let mut gang_model = BorrowedGangModel {
        ranks,
        shape,
        aud_t: eff_aud_t,
        max_sigma,
        cfg_scale,
        pos_cond,
        neg_cond: &tagged_neg,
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

pub(super) struct WindowRanks<'a, E> {
    pub workers: Vec<E>,
    pub plan: &'a CompositeWindowPlan,
    pub sec_outer: usize,
    pub cancel: Option<&'a std::sync::atomic::AtomicBool>,
}

impl<E: dinkster_samplers::WindowedVelocityEvaluator + Send>
    dinkster_samplers::WindowedVelocityEvaluator for WindowRanks<'_, E>
{
    fn num_resident_blocks(&self) -> usize {
        self.workers
            .iter()
            .map(|w| w.num_resident_blocks())
            .min()
            .unwrap()
    }
    fn load_seconds(&self) -> f64 {
        0.0
    }
    fn has_negative_cond(&self) -> bool {
        self.workers[0].has_negative_cond()
    }

    fn forward_window_velocity(
        &mut self,
        video: &[f32],
        audio: &[f32],
        sigma: f32,
        step: usize,
        negative: bool,
        window: &JointWindow,
        carry: Option<&dinkster_samplers::SequentialWindowCarry<'_>>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        // Warmup windows depend on the preceding window's result.
        self.workers[0].forward_window_velocity(video, audio, sigma, step, negative, window, carry)
    }

    fn forward_joint_windows_override(
        &mut self,
        x_primary: &[f32],
        x_secondary: &[f32],
        sigma: f32,
        step_idx: usize,
        negative: bool,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        let attn_ctx = dinkster_nn::current_attention_step_context();
        let windows = self.plan.windows_for_step(step_idx)?;
        let num_wins = windows.len();
        let p_ranks = self.workers.len();
        let plan_ref = self.plan;
        let sec_outer = self.sec_outer;
        let cancel = self.cancel;

        let rank_batches: Vec<Vec<(usize, Vec<f32>, Vec<f32>)>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(p_ranks);
            for (r_idx, worker) in self.workers.iter_mut().take(num_wins).enumerate() {
                let win_ref = &windows;
                handles.push(
                    s.spawn(move || -> Result<Vec<(usize, Vec<f32>, Vec<f32>)>> {
                        let _attn_guard = attn_ctx.install();
                        let mut outs = Vec::new();
                        for (wi, jw) in win_ref.iter().enumerate().skip(r_idx).step_by(p_ranks) {
                            if cancel
                                .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
                            {
                                return Err(dinkster_hal::RequestCancelledError.into());
                            }
                            let sub_p = plan_ref.gather_cpu_f32(x_primary, jw)?;
                            let sub_s =
                                if plan_ref.secondary_t_extent > 0 && !x_secondary.is_empty() {
                                    plan_ref.gather_secondary_cpu_f32(x_secondary, sec_outer, jw)?
                                } else {
                                    Vec::new()
                                };
                            let (vp, vs) = worker.forward_window_velocity(
                                &sub_p, &sub_s, sigma, step_idx, negative, jw, None,
                            )?;
                            outs.push((wi, vp, vs));
                        }
                        Ok(outs)
                    }),
                );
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
        Ok(Some((fused_p, fused_s)))
    }
}
