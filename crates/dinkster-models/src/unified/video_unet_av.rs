//! Unified Video DiT, ConvUNet, and Dual-Stream Audio-Video Adapters (`Wan`, `ConvUNet`, `MiniMax-H3`, `LTX-2.5`).

use super::*;

enum WanLoadedSlot {
    StructuralConcat {
        runner: WanStructuralConcatRunner,
        concat_vmm: Option<ManagedWorkspace>,
    },
    WanVace {
        vace_context_f32: Arc<ConditioningBuffer>,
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
        ctrl_in_vmm: Option<ManagedWorkspace>,
    },
    WanCamera {
        rays_f32: Arc<ConditioningBuffer>,
        b_cam: usize,
        c_cam: usize,
        f_cam: usize,
        h_px: usize,
        w_px: usize,
        envelope: ControlSlotEnvelope,
    },
    WanS2v {
        audio_f32: Option<Arc<ConditioningBuffer>>,
        control_video_f32: Option<Arc<Vec<f32>>>,
        envelope: ControlSlotEnvelope,
    },
    WanAnimate {
        pose_latents_f32: Option<(Arc<ConditioningBuffer>, usize)>,
        face_f32: Option<(Arc<Vec<f32>>, usize, usize)>,
        envelope: ControlSlotEnvelope,
    },
}

/// `x_host`, a latent of `channels` channels, with the channels `runner` joins to it at
/// the step `step` names. A prompt that runs alone as the unconditional one takes the
/// strengths of the second lane.
#[allow(clippy::too_many_arguments)]
fn joined_latent(
    runner: &WanStructuralConcatRunner,
    x_host: &[f32],
    b_lanes: usize,
    channels: usize,
    shape: DiffusionTensorShape,
    percent: f32,
    step_ss: &ActiveStepState,
    uncond_lane: bool,
) -> Result<Vec<f32>> {
    if b_lanes == 1 && uncond_lane {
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
        tmp_r.envelope.latent_keyframes =
            Some(dinkster_nn::control_slots::ControlLatentKeyframeGroup {
                index_strengths: lkf,
                default_strength: 0.0,
            });
        tmp_r.concat_with_noisy_x(
            x_host,
            b_lanes,
            channels,
            shape.f,
            shape.h,
            shape.w,
            percent,
            step_ss.active_t_indices.as_deref(),
            step_ss.y_norm,
            step_ss.x_norm,
        )
    } else {
        runner.concat_with_noisy_x(
            x_host,
            b_lanes,
            channels,
            shape.f,
            shape.h,
            shape.w,
            percent,
            step_ss.active_t_indices.as_deref(),
            step_ss.y_norm,
            step_ss.x_norm,
        )
    }
}

/// The controls that state an image for the video by joining channels to the latent every
/// token reads: the first frame, the first and last, or the frames to keep. A sequence
/// split runs with them, since they change nothing the ranks divide.
const IMAGE_CONDITIONING: &[&str] =
    &["structural_concat", "wan_structural_concat", "wan_i2v", "wan_flf2v", "wan_inpaint"];

pub struct UnifiedWanModel {
    backend: Arc<CudaBackend>,
    pub engine: WanEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
    control_slots: Vec<WanLoadedSlot>,
    /// The kind of an attached control that a sequence split does not run with.
    stops_sequence_split: Option<String>,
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
            stops_sequence_split: None,
            step_state: ActiveStepState::new(),
        }
    }

    /// The kind of control `spec` attaches to this model.
    fn control_kind(&self, spec: &ControlSlotSpec) -> Result<String> {
        let extra_ch = self.engine.in_dim().saturating_sub(self.engine.out_dim());
        Ok(if let Some(ref k) = spec.kind_override {
            k.to_ascii_lowercase()
        } else if let Some(ref p) = spec.ckpt_path {
            let st = SafetensorsFile::open(p)?;
            detect_control_archive_kind(&st)?.as_str().to_string()
        } else if self.engine.has_vace() && extra_ch == 0 {
            "wan_vace".to_string()
        } else {
            "structural_concat".to_string()
        })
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

impl UnifiedWanModel {
    const NO_ADAPTERS: &str = "Wan loads no static adapters through the unified engine";

    /// One prediction for the latent `x_f32` with its tokens divided among `ranks`: the
    /// same checkpoint on each device of `clique`, in rank order. Every rank embeds and
    /// runs its own tokens and holds its own copy of the text, so the ranks exchange
    /// nothing but self-attention. The first rank puts the result together.
    pub fn forward_sequence_f32(
        ranks: &mut [&mut UnifiedWanModel],
        clique: &dinkster_hal::multigpu::MultiGpuCommClique,
        config: dinkster_nn::Usp2dConfig,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
    ) -> Result<Vec<f32>> {
        if ranks.len() != config.world_size() || clique.world_size() != ranks.len() {
            bail!(
                "A sequence split among {} ranks was given {} models and {} devices",
                config.world_size(),
                ranks.len(),
                clique.world_size()
            );
        }
        if shape.b != 1 || cond.b_ctx > 1 {
            bail!("Wan sequence splitting runs one latent with one prompt at a time");
        }
        if let Some(kind) = ranks.iter().find_map(|rank| rank.stops_sequence_split.as_ref()) {
            bail!("Wan sequence splitting does not support the control {kind}");
        }
        if cond.vace_context_f32.is_some() {
            bail!("Wan sequence splitting does not support VACE");
        }
        let (f, h, w) = (shape.f, shape.h, shape.w);
        let tokens = ranks[0].engine.sequence_tokens(f, h, w);
        // An image for the video is channels joined to the latent, the same for every
        // rank. The first rank's controls state them for this step.
        let first = &*ranks[0];
        let percent = first.step_state.effective_percent(DiffusionFamilyKind::Wan, timesteps);
        let (mut joined, mut channels) = (None::<Vec<f32>>, shape.c);
        for slot in &first.control_slots {
            let WanLoadedSlot::StructuralConcat { runner, .. } = slot else { continue };
            if channels < first.engine.in_dim() {
                let x = joined.as_deref().unwrap_or(x_f32);
                let uncond = cond.is_uncond_lane;
                joined =
                    Some(joined_latent(runner, x, 1, channels, shape, percent, &first.step_state, uncond)?);
                channels += runner.extra_channels();
            }
        }
        let x_f32 = joined.as_deref().unwrap_or(x_f32);
        let blocks = ranks[0].engine.num_layers();
        let run_rank = |rank: dinkster_nn::SequenceRank<'_>, model: &mut UnifiedWanModel| {
            let x_dev = model.host_io.input(&model.backend, x_f32)?;
            let (text, key, _, clip, _) = model.cond_cache.ensure_cond(&model.backend, cond)?;
            unsafe {
                model.engine.forward_sequence_rank(
                    rank,
                    x_dev,
                    DType::F32,
                    timesteps,
                    text,
                    cond.s_txt,
                    key,
                    clip,
                    cond.s_clip,
                    f,
                    h,
                    w,
                )
            }
        };
        // Every block also attends from a rank's tokens over the text, and over the
        // image where the model reads one.
        let engine = &ranks[0].engine;
        let image = (engine.is_i2v() && cond.s_clip > 0)
            .then_some((dinkster_kernels::AttentionSite::ImageCross, cond.s_clip));
        let local: Vec<_> = std::iter::once((dinkster_kernels::AttentionSite::TextCross, cond.s_txt))
            .chain(image)
            .collect();
        let attention = dinkster_nn::SequenceAttention {
            heads: engine.num_heads(),
            key_heads: engine.num_heads(),
            head_dim: engine.head_dim(),
            local: &local,
        };
        let lanes = ranks.iter_mut().map(|rank| &mut **rank);
        let results = dinkster_nn::run_sequence_ranks(
            clique, config, tokens, blocks, attention, lanes, run_rank,
        )?;
        let rows = dinkster_nn::settle_rank_pass(clique, results, || ())?.concat();
        let first = &mut *ranks[0];
        first.backend.bind_thread();
        let out_elems = first.engine.out_dim() * f * h * w;
        let out_dev = first.host_io.output(&first.backend, out_elems)?;
        unsafe {
            first.engine.unpatchify_sequence_rows(&rows, out_dev, DType::F32, f, h, w)?;
        }
        first.host_io.finish(&first.backend, out_elems)
    }
}

impl ManagedResources for UnifiedWanModel {
    fn declaration() -> Declaration {
        Declaration {
            host_weights: Declared::Present(()),
            adapter_factors: Declared::Absent(Self::NO_ADAPTERS),
            idle_workspace: Declared::Present(()),
        }
    }

    fn host_weights(&self) -> Declared<Vec<Arc<dyn dinkster_hal::HostWeightOwner>>> {
        Declared::Present(self.engine.host_weight_owners())
    }
    fn adapter_factors(&self) -> Declared<Vec<Arc<dyn dinkster_hal::HostWeightOwner>>> {
        Declared::Absent(Self::NO_ADAPTERS)
    }
    fn leave_workspace_idle(&mut self) -> Declared<()> {
        self.engine.leave_workspace_idle();
        self.cond_cache.leave_idle();
        self.host_io.leave_idle();
        Declared::Present(())
    }
}

impl block_split::SpanVelocity for UnifiedWanModel {
    fn span_velocity(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        sigma: f32,
        cond: &DiffusionConditioning,
        span: dinkster_nn::BlockSpan<'_>,
    ) -> Result<Option<Vec<f32>>> {
        if cond.vace_context_f32.is_some() && self.engine.has_vace() {
            // VACE context adds to the hidden state from a buffer on one device.
            return Err(BlockSplitRefused::Controls.into());
        }
        let out_elems = shape.b * self.engine.out_dim() * shape.f * shape.h * shape.w;
        let last = span.is_last();
        let (x_ptr, out_ptr) = self.host_io.prepare(&self.backend, x_f32, out_elems)?;
        let (ctx_ptr, ctx_fp, _, clip_ptr, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let timesteps = vec![thousandfold_timestep(sigma); shape.b.max(1)];
        unsafe {
            self.engine.forward_span_device(
                x_ptr,
                DType::F32,
                &timesteps,
                ctx_ptr,
                cond.b_ctx.max(1),
                cond.s_txt,
                ctx_fp,
                clip_ptr,
                cond.s_clip,
                out_ptr,
                DType::F32,
                shape.b,
                shape.f,
                shape.h,
                shape.w,
                span,
            )?;
        }
        if !last {
            return Ok(None);
        }
        self.host_io.finish(&self.backend, out_elems).map(Some)
    }
}

impl BlockStage for UnifiedWanModel {
    fn block_split_refused(&self) -> Option<BlockSplitRefused> {
        // The camera, audio and face modules of a checkpoint that has them add to the
        // hidden state from buffers on one device, as controls do.
        (!self.control_slots.is_empty() || !self.engine.carries_only_hidden_state())
            .then_some(BlockSplitRefused::Controls)
    }
    fn block_device_bytes(&self) -> Vec<usize> {
        self.engine.block_device_bytes()
    }
    fn block_window(&self) -> Option<std::ops::Range<usize>> {
        self.engine.block_window()
    }
    fn set_block_window(&mut self, window: Option<std::ops::Range<usize>>) -> Result<()> {
        self.engine.set_block_window(window)
    }
    fn block_room_bytes(&self) -> usize {
        self.engine.block_room_bytes()
    }
}

impl DiffusionModel for UnifiedWanModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::Wan
    }

    fn sequence_heads(&self) -> Option<usize> {
        self.engine.sequence_heads()
    }

    fn sequence_split_takes(&self, control: &ControlSlotSpec) -> bool {
        self.control_kind(control).is_ok_and(|kind| IMAGE_CONDITIONING.contains(&kind.as_str()))
    }

    fn sequence_velocity<'a>(
        &'a mut self,
        peers: &'a mut [&mut dyn DiffusionModel],
        config: dinkster_nn::Usp2dConfig,
        shape: DiffusionTensorShape,
        _aud_t: usize,
        _conditions: &[&DiffusionConditioning],
    ) -> Result<Box<SequenceVelocity<'a>>> {
        let group = SequenceRanks::new(self, peers, config, |ranks, config| {
            let heads = ranks[0].engine.sequence_heads();
            let Some(heads) = heads.filter(|_| ranks.iter().all(|r| r.engine.sequence_heads() == heads))
            else {
                bail!("Wan sequence splitting requires matching models that have a sequence split");
            };
            let tokens = ranks[0].engine.sequence_tokens(shape.f, shape.h, shape.w);
            Ok(config.required_large_cap_bytes(shape.b, tokens, heads, heads, 128))
        })?;
        let SequenceRanks { mut models, clique, config, .. } = group;
        Ok(Box::new(move |video, _audio, sigma, cond| {
            // Wan reads how far a sample has come from the timestep, so the largest
            // sigma of the schedule is not needed here.
            let frames = Some(shape.f.max(1));
            models[0].update_control_step(sigma, 1.0, None, frames, None, (0., 1.), (0., 1.))?;
            // The timestep `eval_velocity_host_f32` gives a Wan model.
            let timestep = if sigma <= 1.0001 { sigma * 1000.0 } else { sigma };
            let out =
                Self::forward_sequence_f32(&mut models, &clique, config, video, shape, &[timestep], cond)?;
            Ok((out, Vec::new()))
        }))
    }
    fn block_stage(&mut self) -> Option<&mut dyn BlockStage> {
        Some(self)
    }
    fn block_ranks<'a>(
        &'a mut self,
        peers: &'a mut [&mut dyn DiffusionModel],
        shape: DiffusionTensorShape,
        _aud_t: usize,
    ) -> Result<Box<dyn BlockRanks + 'a>> {
        block_split::OneStreamRanks::boxed(self, peers, shape)
    }
    fn managed(&self) -> Option<&dyn ManagedResources> {
        Some(self)
    }
    fn managed_mut(&mut self) -> Option<&mut dyn ManagedResources> {
        Some(self)
    }
    fn replica_source(&self) -> Option<&crate::DiskSourceStamp> {
        if !self.control_slots.is_empty() {
            return None;
        }
        self.engine.replica_source()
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
    fn default_cache_shift_hint(&self) -> f64 {
        5.0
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
            let kind_str = self.control_kind(&spec)?;
            if !IMAGE_CONDITIONING.contains(&kind_str.as_str()) {
                self.stops_sequence_split.get_or_insert_with(|| kind_str.clone());
            }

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
                        bail!(
                            "WanUni3C hint expected 5D [B, C, F, H, W], got {:?}",
                            spec.hint_shape
                        );
                    }
                    let (b_c, c_r, f_l, h_l, w_l) = (
                        spec.hint_shape[0],
                        spec.hint_shape[1],
                        spec.hint_shape[2],
                        spec.hint_shape[3],
                        spec.hint_shape[4],
                    );
                    let mut render_lat = hint.to_vec();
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
                        bail!(
                            "WanVace hint expected 5D [B, C, T, H, W], got {:?}",
                            spec.hint_shape
                        );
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
                        ConditioningBuffer::shared(built)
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
                        (
                            spec.hint_shape[0],
                            spec.hint_shape[2],
                            spec.hint_shape[3],
                            spec.hint_shape[4],
                        )
                    } else if spec.inpaint_shape.len() == 5 {
                        (
                            spec.inpaint_shape[0],
                            spec.inpaint_shape[2],
                            spec.inpaint_shape[3],
                            spec.inpaint_shape[4],
                        )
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
                kind if IMAGE_CONDITIONING.contains(&kind) => {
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
                    // Auto-route single `lat_dim` control latent on Fun Control checkpoints (`extra_ch == 2*lat_dim` or `2*lat_dim + 4`)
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
                        let mask_pair: Option<(&[f32], usize)> = if let Some(ref mf) = spec.mask_f32
                        {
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
                "wan_camera" | "camera" => {
                    let rays = spec.hint_f32.as_ref().context(
                        "WanCamera slot requires 'hint' Plucker ray tensor [B, 6|24|1536, F, H, W]",
                    )?;
                    if spec.hint_shape.len() != 5 {
                        bail!(
                            "WanCamera hint expected 5D [B, C, F, H, W], got {:?}",
                            spec.hint_shape
                        );
                    }
                    self.control_slots.push(WanLoadedSlot::WanCamera {
                        rays_f32: Arc::clone(rays),
                        b_cam: spec.hint_shape[0],
                        c_cam: spec.hint_shape[1],
                        f_cam: spec.hint_shape[2],
                        h_px: spec.hint_shape[3],
                        w_px: spec.hint_shape[4],
                        envelope: spec.envelope,
                    });
                }
                "wan_s2v" | "wan_sound" | "s2v" => {
                    self.control_slots.push(WanLoadedSlot::WanS2v {
                        audio_f32: spec.hint_f32.clone(),
                        control_video_f32: spec.inpaint_f32.clone(),
                        envelope: spec.envelope,
                    });
                }
                "wan_animate" | "animate" => {
                    let pose = spec.hint_f32.as_ref().map(|h| {
                        let fp = if spec.hint_shape.len() == 5 {
                            spec.hint_shape[2]
                        } else {
                            1
                        };
                        (Arc::clone(h), fp)
                    });
                    let face = spec.inpaint_f32.as_ref().map(|f| {
                        let (t_px, feat_dim) = match spec.inpaint_shape.as_slice() {
                            &[_, t, d] => (t, d),
                            &[_, _, t, _, _] => (t, 3),
                            _ => (1, 512),
                        };
                        (Arc::clone(f), t_px, feat_dim)
                    });
                    self.control_slots.push(WanLoadedSlot::WanAnimate {
                        pose_latents_f32: pose,
                        face_f32: face,
                        envelope: spec.envelope,
                    });
                }
                "wan_move" | "move" => {
                    if extra_ch == 0 {
                        bail!("WanMove requires an I2V Wan checkpoint with extra concat channels");
                    }
                    let concat_lat = spec.hint_f32.as_ref().context(
                        "WanMove slot requires 'hint' 5D concat_latent_image [B, 16, F, H, W]",
                    )?;
                    if spec.hint_shape.len() != 5 {
                        bail!(
                            "WanMove hint expected 5D [B, C, F, H, W], got {:?}",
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
                    let warped = if let Some(ref tracks) = spec.inpaint_f32 {
                        let (n_tr, t_tr, cpp) = match spec.inpaint_shape.as_slice() {
                            &[n, t, c] => (n, t, c),
                            &[_, n, t, c] => (n, t, c),
                            _ => (1, t_l, 2),
                        };
                        warp_wan_move_latent_tracks_f32(
                            concat_lat,
                            b_c,
                            c_img,
                            t_l,
                            h_l,
                            w_l,
                            tracks,
                            n_tr,
                            t_tr,
                            cpp,
                            false,
                            spec.envelope.strength,
                        )
                    } else {
                        concat_lat.to_vec()
                    };
                    let synth_mask = build_wan_start_end_subframe_mask_f32(
                        t_l,
                        h_l,
                        w_l,
                        spec.start_pixel_frames.max(1),
                        spec.end_pixel_frames,
                        spec.i2v_whole_latent_frame_mask,
                    );
                    let mut env = spec.envelope;
                    env.strength = 1.0;
                    let runner = WanStructuralConcatRunner::new(
                        lat_dim,
                        extra_ch,
                        &warped,
                        spec.apply_process_in,
                        b_c,
                        c_img,
                        t_l,
                        h_l,
                        w_l,
                        Some((synth_mask.as_slice(), t_l * 4)),
                        0,
                        env,
                    )?;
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
        self.stops_sequence_split = None;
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
                        let cat_f32 = joined_latent(
                            runner,
                            &x_host,
                            b_lanes,
                            eff_c,
                            shape,
                            percent,
                            &step_ss,
                            cond.is_uncond_lane,
                        )?;
                        let cv =
                            concat_vmm.get_or_insert_with(|| ManagedWorkspace::new(&self.backend));
                        cv.fit((cat_f32.len() * 4).max(256))?;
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
                                packed[d_r..d_r + r_take * fhw].copy_from_slice(
                                    &render_latent_f32[r_off..r_off + r_take * fhw],
                                );
                            }
                        }
                        let cv =
                            ctrl_in_vmm.get_or_insert_with(|| ManagedWorkspace::new(&self.backend));
                        cv.fit((packed.len() * 4).max(256))?;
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
                WanLoadedSlot::WanCamera {
                    rays_f32,
                    b_cam,
                    c_cam,
                    f_cam,
                    h_px,
                    w_px,
                    envelope,
                } => {
                    if percent >= envelope.start_percent
                        && percent <= envelope.end_percent
                        && envelope.strength.abs() > 1e-8
                    {
                        self.engine.set_camera_plucker_rays(
                            rays_f32,
                            (*b_cam).min(b_lanes).max(1),
                            *c_cam,
                            *f_cam,
                            *h_px,
                            *w_px,
                            shape.f,
                        )?;
                    }
                }
                WanLoadedSlot::WanS2v {
                    audio_f32,
                    control_video_f32,
                    envelope,
                } => {
                    if percent >= envelope.start_percent
                        && percent <= envelope.end_percent
                        && envelope.strength.abs() > 1e-8
                    {
                        let aud = if cond.is_uncond_lane {
                            audio_f32
                                .as_ref()
                                .map(|a| ConditioningBuffer::shared(vec![0.0f32; a.len()]))
                        } else {
                            audio_f32.clone()
                        };
                        self.engine
                            .set_s2v_conditioning(aud, control_video_f32.clone());
                    }
                }
                WanLoadedSlot::WanAnimate {
                    pose_latents_f32,
                    face_f32,
                    envelope,
                } => {
                    if percent >= envelope.start_percent
                        && percent <= envelope.end_percent
                        && envelope.strength.abs() > 1e-8
                    {
                        let face = if cond.is_uncond_lane {
                            face_f32
                                .as_ref()
                                .map(|(f, t, d)| (Arc::new(vec![0.0f32; f.len()]), *t, *d))
                        } else {
                            face_f32.clone()
                        };
                        self.engine
                            .set_animate_conditioning(pose_latents_f32.clone(), face);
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
    Gligen {
        engine: GligenFuserEngine,
        envelope: ControlSlotEnvelope,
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
                ConvUnetLoadedSlot::Gligen { engine, .. } => {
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
                ConvUnetLoadedSlot::Gligen { engine, .. } => {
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
                ConvUnetLoadedSlot::UnetControlNet {
                    engine,
                    table,
                    hint_vmm,
                    ..
                } => {
                    tot += engine.mapped_vmm_bytes()
                        + table.mapped_vmm_bytes()
                        + hint_vmm.mapped_bytes();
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
                ConvUnetLoadedSlot::Gligen { engine, .. } => {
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
                    let (hint_nchw, n_h, _c_h, h_h, w_h) =
                        image_4d_to_nchw(hint, &spec.hint_shape)?;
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
                    let (cond_clip, uncond_clip_opt, b_prompt, s_in) = if let Some(ref vp) =
                        spec.vision_ckpt_path
                    {
                        let mut ve = VisionEncoderEngine::load(&self.backend, vp)?;
                        let (nhwc, b_i, h_i, w_i, c_i) = image_4d_to_nhwc(hint, &spec.hint_shape)?;
                        let vout = ve.encode_rgb_nhwc_f32(&nhwc, b_i, h_i, w_i, c_i, true)?;
                        if eng.is_plus() {
                            let uc = if let Some(ref uh) = spec.uncond_hint_f32 {
                                if spec.uncond_hint_shape.len() == 4 {
                                    let (u_nhwc, ub, uh_i, uw_i, uc_i) =
                                        image_4d_to_nhwc(uh, &spec.uncond_hint_shape)?;
                                    ve.encode_rgb_nhwc_f32(&u_nhwc, ub, uh_i, uw_i, uc_i, true)?
                                        .penultimate_hidden_states
                                } else {
                                    uh.to_vec()
                                }
                            } else {
                                // `IP-Adapter-Plus` uncond = black `[1, img_sz, img_sz, 3]` zero image through `CLIPVision`.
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
                            let uc = spec.uncond_hint_f32.as_ref().map(|u| u.to_vec());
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
                        let uc = spec.uncond_hint_f32.as_ref().map(|u| u.to_vec());
                        (hint.to_vec(), uc, bp, sin)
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
                    let hint = spec.hint_f32.as_ref().context(
                        "ReferenceOnly slot requires 'hint' reference latent [B, 4, H, W]",
                    )?;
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
                        ref_latent_f32: hint.to_vec(),
                        b_ref: spec.hint_shape[0],
                        h_ref: spec.hint_shape[2],
                        w_ref: spec.hint_shape[3],
                        apply_process_in: spec.apply_process_in,
                        explicit_noise_f32: spec.inpaint_f32.as_ref().map(|v| v.as_ref().clone()),
                        seed: spec.seed,
                    });
                }
                "gligen" => {
                    let ckpt = spec
                        .ckpt_path
                        .as_ref()
                        .context("GLIGEN slot requires 'ckpt_path'")?;
                    let mut eng = GligenFuserEngine::load(&self.backend, ckpt)?;
                    eng.bind_to_unet(&self.engine);
                    let boxes = if !spec.gligen_boxes.is_empty() {
                        spec.gligen_boxes.clone()
                    } else if let Some(ref h) = spec.hint_f32 {
                        // Allow packed `[N_boxes, 4 + key_dim]` tensor in `hint_f32` (`[x1, y1, x2, y2, emb...]`)
                        let kd = eng.key_dim();
                        let row_w = 4 + kd;
                        let n_b = h.len() / row_w.max(1);
                        let mut bs = Vec::with_capacity(n_b);
                        for bi in 0..n_b {
                            let r = &h[bi * row_w..(bi + 1) * row_w];
                            bs.push(GligenBoxPrompt {
                                box_xyxy_norm: [r[0], r[1], r[2], r[3]],
                                positive_embed_f32: r[4..].to_vec(),
                            });
                        }
                        bs
                    } else {
                        Vec::new()
                    };
                    let pos_only = spec.envelope.scope
                        == dinkster_nn::adapter_hooks::ConditioningScope::LaneBitmask(0b01);
                    eng.set_boxes(1, &boxes, spec.envelope.strength, pos_only)?;
                    self.control_slots.push(ConvUnetLoadedSlot::Gligen {
                        engine: eng,
                        envelope: spec.envelope,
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
                            // A failed resize can already have freed the previous residual buffers.
                            *cached_slots = None;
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
                            *prepared_hw = (0, 0);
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
                ConvUnetLoadedSlot::Gligen {
                    engine: gligen_eng,
                    envelope,
                } => {
                    if gligen_eng.is_parked() {
                        gligen_eng.resume_on_gpu(256 << 20)?;
                    }
                    let (lf, bw, active) = if b_lanes == 1 && cond.is_uncond_lane {
                        let (lf2, bw, _) =
                            envelope.evaluate_step_grid(percent, 2, 1, &[0], 1, None);
                        let sc = lf2[1] * bw[0];
                        (vec![sc], vec![1.0], sc.abs() > 1e-8)
                    } else {
                        envelope.evaluate_step_grid(percent, b_lanes, 1, &[0], 1, None)
                    };
                    if active {
                        gligen_eng.set_scale(lf[0] * bw[0]);
                        attn_hooks.push(gligen_eng as *mut dyn UnetAttentionHook);
                    }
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
    hint: Arc<ConditioningBuffer>,
    hint_shape: [usize; 4],
    prepared_window: Option<(Vec<usize>, [f32; 4], [usize; 3])>,
}

impl H3FunLoadedSlot {
    fn prepare_window(
        &mut self,
        step: &ActiveStepState,
        dims: [usize; 3],
        full_hw: Option<(usize, usize)>,
    ) -> Result<()> {
        let [c, t, h, w] = self.hint_shape;
        let indices = step.active_t_indices.as_deref().unwrap_or_default();
        let bounds = [step.y_norm.0, step.y_norm.1, step.x_norm.0, step.x_norm.1];
        if step.total_frames.unwrap_or(t) != t
            || full_hw.unwrap_or((h, w)) != (h, w)
            || indices.iter().any(|&i| i >= t)
        {
            bail!("MiniMax-H3 Fun hint must match the video frame count, height and width");
        }
        if self
            .prepared_window
            .as_ref()
            .is_some_and(|(ts, rect, size)| ts == indices && *rect == bounds && *size == dims)
        {
            return Ok(());
        }
        let crop;
        let (values, size) = if indices.is_empty() && bounds == [0., 1., 0., 1.] {
            (self.hint.as_slice(), [t, h, w])
        } else {
            crop = dinkster_nn::control_slots::slice_cond_volume_f32(
                &self.hint,
                1,
                c,
                t,
                h,
                w,
                step.active_t_indices.as_deref(),
                step.y_norm,
                step.x_norm,
            )?;
            (crop.0.as_slice(), [crop.1, crop.2, crop.3])
        };
        if size != dims {
            bail!("MiniMax-H3 Fun hint window {size:?} does not match video {dims:?}");
        }
        self.engine
            .prepare_control_latent_host_f32(values, c, dims[0], dims[1], dims[2])?;
        self.prepared_window = Some((indices.to_vec(), bounds, dims));
        Ok(())
    }
}

/// A prompt's refined text as a pass holds it: the caller's own, or what the model
/// refined and the prompt keeps, which stays counted for as long as the pass holds it.
enum RefinedText {
    Given(Arc<Vec<u8>>),
    Kept(Arc<DerivedBytes>),
}

impl std::ops::Deref for RefinedText {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Given(bytes) => bytes,
            Self::Kept(bytes) => bytes,
        }
    }
}

/// The conditioning of a prompt that carries none.
fn no_h3_conditioning() -> &'static H3Conditioning {
    static NONE: std::sync::OnceLock<H3Conditioning> = std::sync::OnceLock::new();
    NONE.get_or_init(H3Conditioning::default)
}

pub struct UnifiedMiniMaxH3Model {
    backend: Arc<CudaBackend>,
    engine: MiniMaxH3Model,
    step_state: ActiveStepState,
    window_layers: Vec<WindowPlanLayer>,
    fun_slots: Vec<Box<H3FunLoadedSlot>>,
    refiner_hooks: Vec<AdapterHookSpec>,
    /// Names this model, and the adapters its text refiner runs with, among everything
    /// that keeps refined text with a prompt.
    refiner: (u64, u64),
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
            refiner_hooks: Vec::new(),
            refiner: (next_derivation_id(), next_derivation_id()),
            host_io: ReusableHostIo::default(),
        }
    }

    pub fn inner_mut(&mut self) -> &mut MiniMaxH3Model {
        &mut self.engine
    }

    pub fn inner(&self) -> &MiniMaxH3Model {
        &self.engine
    }

    fn resolve_refined_text_and_tags<'c>(
        &mut self,
        cond: &'c DiffusionConditioning,
    ) -> Result<(RefinedText, Arc<Vec<i64>>, &'c H3Conditioning, AttentionConfig)> {
        let (ext_refined, ext_tags, h3_cond, attn) = if let Some(ref ext) = cond.h3_ext {
            (
                ext.refined_text_bf16.clone(),
                ext.token_tags.clone(),
                &ext.h3_cond,
                ext.attn.clone(),
            )
        } else {
            (
                None,
                None,
                no_h3_conditioning(),
                AttentionConfig::default(),
            )
        };

        // Text a caller did not refine is refined once for each prompt and kept with the
        // prompt, so it lasts exactly as long as the prompt does. It is this model's and
        // these adapters' alone: another model, or this one after its adapters changed,
        // refines the prompt again.
        let refined = if let Some(r) = ext_refined {
            RefinedText::Given(r)
        } else {
            let pre_refined = cond.txt_dim == 5376 && !cond.context_f32.is_empty();
            if !pre_refined && (cond.s_txt == 0 || cond.context_f32.is_empty()) {
                bail!("MiniMax-H3 requires non-empty Qwen3-VL text context ([s_txt, 5120]) or h3_ext.refined_text_bf16");
            }
            let (model, adapters) = self.refiner;
            let state = [adapters, cond.s_txt as u64, cond.txt_dim as u64];
            RefinedText::Kept(cond.context_f32.derived(model, state, || {
                if pre_refined {
                    // `[s_txt, 5376]` passed as F32 is only converted to BF16 bytes.
                    let bf: Vec<bf16> = cond.context_f32.iter().map(|&v| bf16::from_f32(v)).collect();
                    Ok(bytemuck::cast_slice(&bf).to_vec())
                } else if self.refiner_hooks.is_empty() {
                    self.engine.refine_text_embeds(&cond.context_f32, cond.s_txt)
                } else {
                    self.engine.refine_with_adapters(self.refiner_hooks.clone(), &cond.context_f32, cond.s_txt)
                }
            })?)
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
        shape: DiffusionTensorShape,
        full_hw: Option<(usize, usize)>,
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
                shape.f.max(1),
                &self.step_state,
                slot.engine.num_blocks().max(1),
                None,
            )?;
            if act {
                slot.prepare_window(&self.step_state, [shape.f, shape.h, shape.w], full_hw)?;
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

impl ManagedResources for UnifiedMiniMaxH3Model {
    fn declaration() -> Declaration {
        Declaration {
            host_weights: Declared::Present(()),
            adapter_factors: Declared::Present(()),
            idle_workspace: Declared::Present(()),
        }
    }

    fn host_weights(&self) -> Declared<Vec<Arc<dyn dinkster_hal::HostWeightOwner>>> {
        Declared::Present(self.engine.host_weight_owners())
    }

    fn adapter_factors(&self) -> Declared<Vec<Arc<dyn dinkster_hal::HostWeightOwner>>> {
        Declared::Present(self.engine.factor_owners())
    }

    fn leave_workspace_idle(&mut self) -> Declared<()> {
        self.engine.leave_workspace_idle();
        Declared::Present(())
    }
}

impl BlockStage for UnifiedMiniMaxH3Model {
    fn block_split_refused(&self) -> Option<BlockSplitRefused> {
        if !self.fun_slots.is_empty() {
            Some(BlockSplitRefused::Controls)
        } else if !self.window_layers.is_empty() {
            Some(BlockSplitRefused::Windows)
        } else if !self.refiner_hooks.is_empty() {
            // `load_static_loras` merges adapters into the weights as they arrive.
            Some(BlockSplitRefused::MergedAdapters)
        } else {
            None
        }
    }
    fn block_device_bytes(&self) -> Vec<usize> {
        self.engine.block_device_bytes()
    }
    fn block_window(&self) -> Option<std::ops::Range<usize>> {
        self.engine.block_window()
    }
    fn set_block_window(&mut self, window: Option<std::ops::Range<usize>>) -> Result<()> {
        self.engine.set_block_window(window)
    }
    fn block_room_bytes(&self) -> usize {
        self.engine.block_room_bytes()
    }
}

/// MiniMax-H3 ranks as the stages of a weights split. A stage's forward runs on a
/// context of its own, beside the scratch its model keeps for a whole forward.
struct H3BlockRanks<'a> {
    models: Vec<&'a mut UnifiedMiniMaxH3Model>,
    contexts: Vec<dinkster_nn::ExecutionContext>,
    shape: DiffusionTensorShape,
    aud_t: usize,
}

impl BlockRanks for H3BlockRanks<'_> {
    fn stages(&self) -> usize {
        self.models.len()
    }
    fn model(&mut self, stage: usize) -> &mut dyn DiffusionModel {
        &mut *self.models[stage]
    }
    fn forward(
        &mut self,
        stage: usize,
        video: &[f32],
        audio: &[f32],
        sigma: f32,
        cond: &DiffusionConditioning,
        span: dinkster_nn::BlockSpan<'_>,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        // Refined text is kept with the prompt for the first rank, as when it runs alone.
        self.models[0].backend.bind_thread();
        let (text, tags, h3, attn) = self.models[0].resolve_refined_text_and_tags(cond)?;
        let (shape, aud_t) = (self.shape, if audio.is_empty() { 0 } else { self.aud_t });
        let model = &mut *self.models[stage];
        model.backend.bind_thread();
        let ctx = &mut self.contexts[stage];
        model.engine.with_adapter_hooks_placed(|engine| {
            engine.forward_span_velocity_with_context(
                ctx,
                &text,
                &tags,
                video,
                if aud_t > 0 { audio } else { &[] },
                shape.f,
                shape.h,
                shape.w,
                aud_t,
                sigma,
                h3,
                &attn,
                span,
            )
        })
    }
    fn idle(&mut self, stage: usize) {
        self.contexts[stage].leave_workspace_idle();
    }
}

impl DiffusionModel for UnifiedMiniMaxH3Model {
    fn load_static_loras(&mut self, mut hooks: Vec<AdapterHookSpec>) -> Result<()> {
        self.engine.set_static_lora_merge(
            Some(dinkster_nn::static_lora::StaticLoraStorageMode::OnArrival), hooks.clone(),
        )?;
        self.engine.attach_unmerged_hooks(hooks.clone())?;
        // The short-lived refiner uses the same bypass math as the standalone H3 loader.
        for hook in &mut hooks {
            hook.force_bypass = true;
        }
        self.refiner_hooks = hooks;
        self.refiner.1 = next_derivation_id();
        Ok(())
    }

    fn managed(&self) -> Option<&dyn ManagedResources> {
        Some(self)
    }

    fn managed_mut(&mut self) -> Option<&mut dyn ManagedResources> {
        Some(self)
    }

    fn replica_source(&self) -> Option<&crate::DiskSourceStamp> {
        if !self.fun_slots.is_empty() || !self.window_layers.is_empty() {
            return None;
        }
        self.engine.replica_source()
    }

    fn sequence_heads(&self) -> Option<usize> {
        Some(crate::minimax_h3::NUM_HEADS)
    }

    fn block_stage(&mut self) -> Option<&mut dyn BlockStage> {
        Some(self)
    }

    fn block_ranks<'a>(
        &'a mut self,
        peers: &'a mut [&mut dyn DiffusionModel],
        shape: DiffusionTensorShape,
        aud_t: usize,
    ) -> Result<Box<dyn BlockRanks + 'a>> {
        if shape.b != 1 || shape.c != 24 {
            bail!("Invalid MiniMax-H3 input shape for a weights split");
        }
        let mut models = block_split::ranks_of_one_family(self, peers)?;
        let image = models[0].engine.is_image_model();
        if models.iter().any(|rank| rank.engine.is_image_model() != image) {
            bail!("The ranks of a MiniMax-H3 weights split must be the same model");
        }
        let mut contexts = Vec::with_capacity(models.len());
        for model in models.iter_mut() {
            model.backend.bind_thread();
            // No control runs under a block window: none stays set from an earlier sample.
            model.engine.clear_control_hooks();
            contexts.push(dinkster_nn::ExecutionContext::from_backend(&model.backend));
        }
        let aud_t = if image { 0 } else { aud_t };
        Ok(Box::new(H3BlockRanks { models, contexts, shape, aud_t }))
    }

    fn sequence_velocity<'a>(
        &'a mut self,
        peers: &'a mut [&mut dyn DiffusionModel],
        config: dinkster_nn::Usp2dConfig,
        shape: DiffusionTensorShape,
        aud_t: usize,
        conditions: &[&DiffusionConditioning],
    ) -> Result<Box<SequenceVelocity<'a>>> {
        if shape.b != 1 || shape.c != 24 || (aud_t > 0 && self.engine.is_image_model()) {
            bail!("Invalid MiniMax-H3 sequence input shape");
        }
        let mut group = SequenceRanks::new(self, peers, config, |ranks, cfg| {
            for rank in ranks.iter() {
                if rank.engine.is_image_model() != ranks[0].engine.is_image_model()
                    || !rank.fun_slots.is_empty()
                    || !rank.window_layers.is_empty()
                {
                    bail!("MiniMax-H3 sequence splitting requires matching models without controls or windows");
                }
            }
            let mut capacity = 0;
            for cond in conditions {
                let (_, tags, h3, _) = ranks[0].resolve_refined_text_and_tags(cond)?;
                capacity = capacity.max(ranks[0].engine.sequence_capacity(
                    cfg,
                    tags.len(),
                    [shape.f, shape.h, shape.w, aud_t],
                    h3,
                ));
            }
            Ok(capacity)
        })?;
        Ok(Box::new(move |video, audio, sigma, cond| {
            group.models[0].backend.bind_thread();
            let (text, tags, h3, attn) = group.models[0].resolve_refined_text_and_tags(cond)?;
            let mut lanes: Vec<_> = group
                .models
                .iter()
                .map(|r| &r.engine)
                .zip(&mut group.contexts)
                .collect();
            MiniMaxH3Model::forward_usp2d_velocity(
                &mut lanes,
                &group.clique,
                group.config,
                &text,
                &tags,
                video,
                audio,
                shape.f,
                shape.h,
                shape.w,
                aud_t,
                sigma,
                h3,
                &attn,
            )
        }))
    }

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

    fn set_active_sample_sigmas(&mut self, sigmas: &[f32], substeps: &[f32]) {
        self.engine.set_sample_sigmas(sigmas);
        let t_vals = MiniMaxH3Model::active_timesteps(sigmas, substeps);
        let _ = self.engine.prehoist_timesteps(&t_vals);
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
        self.window_layers = layers;
    }

    fn clear_window_plan(&mut self) {
        self.window_layers.clear();
    }

    fn attach_control_slots(&mut self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        self.clear_control_slots();
        // A failed load must not leave a subset of the controls active on retry.
        self.fun_slots = slots
            .into_iter()
            .map(|spec| {
                let ckpt = spec
                    .ckpt_path
                    .as_ref()
                    .context("MiniMax-H3 Fun ControlNet slot requires 'ckpt_path'")?;
                let hint = spec
                    .hint_f32
                    .context("MiniMax-H3 Fun ControlNet slot requires 'hint' latent tensor")?;
                let (c_in, t, h, w) = match spec.hint_shape.as_slice() {
                    &[c, t, h, w] | &[1, c, t, h, w] => (c, t, h, w),
                    other => bail!(
                        "MiniMax-H3 Fun ControlNet 'hint' expected [C, T, H, W] or [1, C, T, H, W], got {:?}",
                        other
                    ),
                };
                let hint_shape = [c_in, t, h, w];
                MiniMaxH3FunControlEngine::check_hint(hint.len(), hint_shape)?;
                let fc_eng = MiniMaxH3FunControlEngine::load(&self.backend, ckpt)?;
                let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                Ok(Box::new(H3FunLoadedSlot {
                    engine: fc_eng,
                    table,
                    envelope: spec.envelope,
                    hint,
                    hint_shape,
                    prepared_window: None,
                }))
            })
            .collect::<Result<_>>()?;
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
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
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
            self.step_state.percent = self
                .step_state
                .effective_percent(DiffusionFamilyKind::MiniMaxH3, timesteps);
        }
        let (refined, tags, h3_cond, attn) = self.resolve_refined_text_and_tags(cond)?;
        // The tile view and noise levels of this pass are set on a view of the prompt's
        // conditioning, which is read in place.
        let mut h3_cond = H3CondView::from(h3_cond);
        if let Some((fh, fw)) = full_spatial_hw {
            if fh > shape.h || fw > shape.w {
                h3_cond.spatial_tile_view = Some((
                    (
                        tile_yx_patch_offset.0.round().max(0.0) as usize,
                        tile_yx_patch_offset.1.round().max(0.0) as usize,
                    ),
                    (fh, fw),
                ));
            }
        }
        self.sync_fun_hooks_for_lane_and_shape(cond.is_uncond_lane, shape, full_spatial_hw)?;
        self.engine.forward_raw_velocity_device_view(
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
            h3_cond,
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
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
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
        let (refined, tags, h3_cond, attn) = self.resolve_refined_text_and_tags(cond)?;
        // The tile view and noise levels of this pass are set on a view of the prompt's
        // conditioning, which is read in place.
        let mut h3_cond = H3CondView::from(h3_cond);
        if let Some((fh, fw)) = full_spatial_hw {
            if fh > shape.h || fw > shape.w {
                h3_cond.spatial_tile_view = Some((
                    (
                        tile_yx_patch_offset.0.round().max(0.0) as usize,
                        tile_yx_patch_offset.1.round().max(0.0) as usize,
                    ),
                    (fh, fw),
                ));
            }
        }
        // Apply optional `Geiru` scheduled `context_noise_aug_range` from active temporal window layer:
        for wl in &self.window_layers {
            if let WindowPlanLayer::Temporal { warmup, .. } = wl {
                h3_cond.visual_cond_noise_aug = warmup
                    .eval_context_noise_aug(self.step_state.percent, h3_cond.visual_cond_noise_aug);
                h3_cond.audio_cond_noise_aug = warmup
                    .eval_context_noise_aug(self.step_state.percent, h3_cond.audio_cond_noise_aug);
            }
        }
        self.sync_fun_hooks_for_lane_and_shape(cond.is_uncond_lane, shape, full_spatial_hw)?;
        self.engine.forward_raw_velocity_view(
            &refined,
            &tags,
            x_primary_f32,
            if eff_aud_t > 0 { x_secondary_f32 } else { &[] },
            shape.f,
            shape.h,
            shape.w,
            eff_aud_t,
            sigma,
            h3_cond,
            &attn,
        )
    }

    fn eval_joint_windows_host_f32(
        &mut self,
        x_primary_f32: &[f32],
        x_secondary_f32: &[f32],
        full_shape: DiffusionTensorShape,
        aud_t: usize,
        sigma: f32,
        step_idx: usize,
        cond: &DiffusionConditioning,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        if full_shape.b != 1 || full_shape.c != 24 || !self.fun_slots.is_empty() {
            return Ok(None);
        }
        if self.window_layers.len() != 1 {
            return Ok(None);
        }
        let (cw_cfg, warmup) = match &self.window_layers[0] {
            WindowPlanLayer::Temporal {
                config,
                warmup,
                retain_indices,
            } if retain_indices.is_empty() => (config.clone(), warmup.clone()),
            _ => return Ok(None),
        };
        let eff_aud_t = if self.engine.is_image_model() || x_secondary_f32.is_empty() {
            0
        } else if aud_t > 0 {
            aud_t
        } else {
            x_secondary_f32.len() / 64
        };
        let (refined, tags, h3_cond, attn) = self.resolve_refined_text_and_tags(cond)?;
        let mut h3_cond = H3CondView::from(h3_cond);
        let pct = family_sigma_to_percent(
            DiffusionFamilyKind::MiniMaxH3,
            sigma,
            self.step_state.max_sigma.max(1.0),
        );
        h3_cond.visual_cond_noise_aug =
            warmup.eval_context_noise_aug(pct, h3_cond.visual_cond_noise_aug);
        h3_cond.audio_cond_noise_aug =
            warmup.eval_context_noise_aug(pct, h3_cond.audio_cond_noise_aug);
        let res = self.engine.forward_windowed_velocity_view(
            &refined,
            &tags,
            x_primary_f32,
            if eff_aud_t > 0 { x_secondary_f32 } else { &[] },
            full_shape.f,
            full_shape.h,
            full_shape.w,
            eff_aud_t,
            sigma,
            step_idx,
            h3_cond,
            &cw_cfg,
            &attn,
        )?;
        Ok(Some(res))
    }
}

pub struct UnifiedLtx2Model {
    backend: Arc<CudaBackend>,
    engine: Ltx2AvModel,
    window_layers: Vec<WindowPlanLayer>,
    active_win_t_off: usize,
    active_win_aud_off: usize,
    ctx_cache: Vec<(u64, usize, bool, Arc<Vec<u8>>, Arc<Vec<u8>>, usize)>,
}

unsafe impl Send for UnifiedLtx2Model {}

impl UnifiedLtx2Model {
    pub fn new(backend: Arc<CudaBackend>, engine: Ltx2AvModel) -> Self {
        Self {
            backend,
            engine,
            window_layers: Vec::new(),
            active_win_t_off: 0,
            active_win_aud_off: 0,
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
        let fp = cond.context_f32.fingerprint();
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

    fn set_active_sample_sigmas(&mut self, sigmas: &[f32], _: &[f32]) {
        self.engine.prehoist_sigmas(sigmas);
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
        self.active_win_t_off = 0;
        self.active_win_aud_off = 0;
    }

    fn clear_window_plan(&mut self) {
        self.window_layers.clear();
        self.active_win_t_off = 0;
        self.active_win_aud_off = 0;
    }

    fn set_active_window_temporal_offset(&mut self, t_off: usize, aud_off: usize) {
        self.active_win_t_off = t_off;
        self.active_win_aud_off = aud_off;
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
        tile_yx_patch_offset: (f32, f32),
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
        let win_offsets = (
            self.active_win_t_off,
            tile_yx_patch_offset.0.round().max(0.0) as usize,
            tile_yx_patch_offset.1.round().max(0.0) as usize,
            self.active_win_aud_off,
        );
        let (v_ctx, a_ctx, ctx_tok, fps, attn) = self.resolve_ltx2_ctx(cond)?;
        self.engine.forward_velocity_windowed(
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
            win_offsets,
            &attn,
        )
    }
}

// ============================================================================
// Unified Video & World DiT Models (`HunyuanVideo`, `Cosmos`, `Mochi-1`, `CogVideoX`)
// ============================================================================

pub struct UnifiedHunyuanVideoModel {
    backend: Arc<CudaBackend>,
    pub engine: HunyuanVideoEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
    active_sigmas: Vec<f32>,
    byt5_slot: Option<(Arc<ConditioningBuffer>, usize)>,
    framepack_slot: Option<HunyuanFramePackInput>,
}

impl UnifiedHunyuanVideoModel {
    pub fn new(backend: Arc<CudaBackend>, engine: HunyuanVideoEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
            active_sigmas: Vec::new(),
            byt5_slot: None,
            framepack_slot: None,
        }
    }
}

impl ParkableStage for UnifiedHunyuanVideoModel {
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

impl DiffusionModel for UnifiedHunyuanVideoModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::HunyuanVideo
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
        self.engine.in_channels()
    }
    fn out_channels(&self) -> usize {
        self.engine.out_channels()
    }
    fn context_dim(&self) -> usize {
        self.engine.context_in_dim()
    }
    fn patch_size(&self) -> usize {
        self.engine.patch_size().1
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
    fn default_cache_shift_hint(&self) -> f64 {
        7.0
    }
    fn set_active_sample_sigmas(&mut self, sigmas: &[f32], _: &[f32]) {
        self.active_sigmas = sigmas.to_vec();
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
        let mut count = 0usize;
        for spec in slots {
            let kind = spec
                .kind_override
                .as_deref()
                .unwrap_or("framepack")
                .to_ascii_lowercase();
            match kind.as_str() {
                "byt5" | "hyv_byt5" => {
                    let emb = spec
                        .hint_f32
                        .as_ref()
                        .context("HunyuanVideo byt5 slot requires 'hint' [B, S_byt5, 1472]")?;
                    let s_bt = if spec.hint_shape.len() >= 2 {
                        spec.hint_shape[spec.hint_shape.len() - 2]
                    } else {
                        1
                    };
                    self.byt5_slot = Some((Arc::clone(emb), s_bt));
                    count += 1;
                }
                "framepack" | "hyv_framepack" | "clean_latents" => {
                    let mut fp = self.framepack_slot.take().unwrap_or_default();
                    if let Some(ref c1) = spec.hint_f32 {
                        if spec.hint_shape.len() == 5 {
                            fp.clean_1x_f32 = Some(c1.to_vec());
                            fp.clean_1x_fhw =
                                (spec.hint_shape[2], spec.hint_shape[3], spec.hint_shape[4]);
                        }
                    }
                    if let Some(ref c2) = spec.inpaint_f32 {
                        if spec.inpaint_shape.len() == 5 {
                            fp.clean_2x_f32 = Some(c2.as_ref().clone());
                            fp.clean_2x_fhw = (
                                spec.inpaint_shape[2],
                                spec.inpaint_shape[3],
                                spec.inpaint_shape[4],
                            );
                        }
                    }
                    if let Some(ref c4) = spec.uncond_hint_f32 {
                        if spec.uncond_hint_shape.len() == 5 {
                            fp.clean_4x_f32 = Some(c4.to_vec());
                            fp.clean_4x_fhw = (
                                spec.uncond_hint_shape[2],
                                spec.uncond_hint_shape[3],
                                spec.uncond_hint_shape[4],
                            );
                        }
                    }
                    self.framepack_slot = Some(fp);
                    count += 1;
                }
                other => bail!("Unsupported control_slot kind '{other}' for HunyuanVideo family"),
            }
        }
        Ok(count)
    }
    fn clear_control_slots(&mut self) {
        self.byt5_slot = None;
        self.framepack_slot = None;
        self.engine.clear_extra_conditioning();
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
        self.engine.set_byt5_embeds(self.byt5_slot.clone());
        self.engine.set_framepack_input(self.framepack_slot.clone());
        if self.engine.has_meanflow_time_r() {
            let t0 = timesteps.first().copied().unwrap_or(1.0);
            let cur_sig = if t0 > 1.0001 { t0 / 1000.0 } else { t0 };
            let mut next_sig = 0.0f32;
            for w in self.active_sigmas.windows(2) {
                if (w[0] - cur_sig).abs() < 1e-3 {
                    next_sig = w[1];
                    break;
                }
            }
            self.engine.set_time_r_sigma(Some(next_sig));
        }
        let (ctx_ptr, _, pooled_ptr, clip_ptr, _) =
            self.cond_cache.ensure_cond(&self.backend, cond)?;
        self.engine.forward_device(
            x_dev,
            x_dtype,
            shape.c,
            timesteps,
            cond.guidance.unwrap_or(6.0),
            ctx_ptr,
            cond.b_ctx.max(1),
            cond.s_txt,
            pooled_ptr,
            clip_ptr,
            cond.s_clip,
            out_dev,
            out_dtype,
            shape.b,
            shape.f,
            shape.h,
            shape.w,
            tile_yx_patch_offset,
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
        let out_elems = shape.b * self.engine.out_channels() * shape.f * shape.h * shape.w;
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

pub struct UnifiedCosmosModel {
    backend: Arc<CudaBackend>,
    pub engine: CosmosEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
}

impl UnifiedCosmosModel {
    pub fn new(backend: Arc<CudaBackend>, engine: CosmosEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
        }
    }
}

impl ParkableStage for UnifiedCosmosModel {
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

impl DiffusionModel for UnifiedCosmosModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::Cosmos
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
        self.engine.out_channels()
    }
    fn out_channels(&self) -> usize {
        self.engine.out_channels()
    }
    fn context_dim(&self) -> usize {
        self.engine.context_dim()
    }
    fn patch_size(&self) -> usize {
        2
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
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        let (ctx_ptr, _, _, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        self.engine.forward_device(
            x_dev,
            x_dtype,
            shape.c,
            timesteps,
            24.0,
            ctx_ptr,
            cond.b_ctx.max(1),
            cond.s_txt,
            out_dev,
            out_dtype,
            shape.b,
            shape.f,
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
        let out_elems = shape.b * self.engine.out_channels() * shape.f * shape.h * shape.w;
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
    fn eval_velocity_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        sigma: f32,
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        if self.engine.is_predict2() {
            // `COSMOS_RFLOW`: `u = sigma / (sigma + 1)`, `c_in = 1 - u`, `c_noise = u`,
            // `denoised = x * (1 - u) - model_out * u` -> `velocity = (x + model_out) / (sigma + 1)`
            let denom = sigma + 1.0;
            let u = sigma / denom;
            let c_in = 1.0 - u;
            let x_scaled: Vec<f32> = x_f32.iter().map(|&v| v * c_in).collect();
            let ts = vec![u; shape.b.max(1)];
            let model_out = self.forward_raw_host_f32(
                &x_scaled,
                shape,
                &ts,
                cond,
                tile_yx_patch_offset,
                full_spatial_hw,
            )?;
            let inv_denom = 1.0 / denom;
            Ok(x_f32
                .iter()
                .zip(model_out.iter())
                .map(|(&xv, &mv)| (xv + mv) * inv_denom)
                .collect())
        } else {
            // `Cosmos 1.0` EDM (`sigma_data = 0.5`): `c_in = 1 / sqrt(sigma^2 + 0.25)`,
            // `c_noise = 0.25 * ln(sigma)`, `denoised = x * c_skip + model_out * c_out`
            let s2_sd2 = sigma * sigma + 0.25f32;
            let c_in = 1.0f32 / s2_sd2.sqrt();
            let c_noise = 0.25f32 * sigma.max(1e-6).ln();
            let x_scaled: Vec<f32> = x_f32.iter().map(|&v| v * c_in).collect();
            let ts = vec![c_noise; shape.b.max(1)];
            let model_out = self.forward_raw_host_f32(
                &x_scaled,
                shape,
                &ts,
                cond,
                tile_yx_patch_offset,
                full_spatial_hw,
            )?;
            let wx = sigma / s2_sd2;
            let wm = 0.5f32 * c_in;
            Ok(x_f32
                .iter()
                .zip(model_out.iter())
                .map(|(&xv, &mv)| xv * wx + mv * wm)
                .collect())
        }
    }
}

pub struct UnifiedMochi1Model {
    backend: Arc<CudaBackend>,
    pub engine: Mochi1Engine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
}

impl UnifiedMochi1Model {
    pub fn new(backend: Arc<CudaBackend>, engine: Mochi1Engine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
        }
    }
}

impl ParkableStage for UnifiedMochi1Model {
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

impl DiffusionModel for UnifiedMochi1Model {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::Mochi
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        FamilyMediaDescriptor::wan_video_dit()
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
    fn default_cache_shift_hint(&self) -> f64 {
        6.0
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
        let (ctx_ptr, _, _, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        self.engine.forward_device(
            x_dev,
            x_dtype,
            timesteps,
            ctx_ptr,
            cond.b_ctx.max(1),
            cond.s_txt,
            out_dev,
            out_dtype,
            shape.b,
            shape.f,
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
        let out_elems = shape.b * self.engine.out_channels() * shape.f * shape.h * shape.w;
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

pub struct UnifiedCogVideoXModel {
    backend: Arc<CudaBackend>,
    pub engine: CogVideoX15Engine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
}

impl UnifiedCogVideoXModel {
    pub fn new(backend: Arc<CudaBackend>, engine: CogVideoX15Engine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
        }
    }
}

impl ParkableStage for UnifiedCogVideoXModel {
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

impl DiffusionModel for UnifiedCogVideoXModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::CogVideoX
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        FamilyMediaDescriptor::wan_video_dit()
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
        self.engine.patch_size().1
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
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        let (ctx_ptr, _, _, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        self.engine.forward_device(
            x_dev,
            x_dtype,
            timesteps,
            ctx_ptr,
            cond.b_ctx.max(1),
            cond.s_txt,
            out_dev,
            out_dtype,
            shape.b,
            shape.f,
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
        let out_elems = shape.b * self.engine.out_channels() * shape.f * shape.h * shape.w;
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
    fn eval_velocity_host_f32(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        sigma: f32,
        cond: &DiffusionConditioning,
        tile_yx_patch_offset: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        // Discrete v-prediction (`c_in = 1 / sqrt(sigma^2 + 1)`, `denoised = x / (sigma^2 + 1) - v_pred * sigma / sqrt(sigma^2 + 1)`)
        let s2_1 = sigma * sigma + 1.0f32;
        let c_in = 1.0f32 / s2_1.sqrt();
        let x_scaled: Vec<f32> = x_f32.iter().map(|&v| v * c_in).collect();
        let t = discrete_eps_sigma_to_timestep(sigma);
        let ts = vec![t; shape.b.max(1)];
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
