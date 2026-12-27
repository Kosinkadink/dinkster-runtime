//! Unified Image MMDiT & NextDiT Family Adapters (`Flux.1`, `Flux.2`, `Chroma`, `NextDiT`, `Qwen-Image`).

use super::*;

struct LatentControlHint {
    data: ManagedWorkspace,
    bhw: [usize; 3],
}

impl LatentControlHint {
    fn upload(backend: &Arc<CudaBackend>, spec: &ControlSlotSpec, channels: usize) -> Result<Self> {
        let hint = spec
            .hint_f32
            .as_ref()
            .context("ControlNet requires a latent hint")?;
        let &[b, c, h, w] = spec.hint_shape.as_slice() else {
            bail!(
                "ControlNet expects a latent [B, {channels}, H, W], got {:?}",
                spec.hint_shape
            );
        };
        crate::controlnet::check_input("hint", hint.len(), &[b, channels, h, w])?;
        if c != channels {
            bail!("ControlNet expects {channels} latent channels, got {c}");
        }
        Self::from_values(backend, hint, [b, h, w])
    }

    fn from_values(backend: &Arc<CudaBackend>, hint: &[f32], bhw: [usize; 3]) -> Result<Self> {
        let bytes = bytemuck::cast_slice::<f32, u8>(hint);
        let data = ManagedWorkspace::with_bytes(backend, bytes.len())?;
        data.copy_from_host_async(0, bytes, backend.compute_stream())?;
        backend.sync_compute()?;
        Ok(Self { data, bhw })
    }

    fn for_step(&self, b: usize, h: usize, w: usize) -> Result<*const c_void> {
        if self.bhw != [b, h, w] {
            bail!(
                "ControlNet hint batch and spatial dimensions {:?} do not match [{b}, {h}, {w}]",
                self.bhw
            );
        }
        Ok(self.data.as_ptr())
    }
}

enum FluxLoadedSlot {
    FluxControlNet {
        engine: FluxControlNetEngine,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
        hint: LatentControlHint,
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
        concat_vmm: Option<ManagedWorkspace>,
    },
    KontextRef {
        ref_vmm: ManagedWorkspace,
        b_ref: usize,
        h_ref: usize,
        w_ref: usize,
        method: KontextRefMethod,
        envelope: ControlSlotEnvelope,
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

impl UnifiedFluxModel {
    const NO_ADAPTERS: &str = "Flux loads no static adapters through the unified engine";

    /// One prediction for the latent `x_f32` with its text and image tokens divided among
    /// `ranks`: the same checkpoint on each device of `clique`, in rank order. Every rank
    /// holds part of the text and part of the image, as many tokens as the others, and
    /// the ranks exchange attention alone. The first rank puts the result together.
    pub fn forward_sequence_f32(
        ranks: &mut [&mut UnifiedFluxModel],
        clique: &dinkster_hal::multigpu::MultiGpuCommClique,
        config: dinkster_nn::Usp2dConfig,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
    ) -> Result<Vec<f32>> {
        let count = ranks.len();
        if count != config.world_size() || clique.world_size() != count {
            bail!(
                "A sequence split among {} ranks was given {count} models and {} devices",
                config.world_size(),
                clique.world_size()
            );
        }
        if shape.b != 1 || shape.f != 1 || cond.b_ctx > 1 {
            bail!("Flux sequence splitting runs one image with one prompt at a time");
        }
        if ranks.iter().any(|rank| !rank.control_slots.is_empty()) {
            bail!("Flux sequence splitting does not support controls");
        }
        let (height, width) = (shape.h, shape.w);
        let tokens = cond.s_txt + ranks[0].image_tokens(height, width);
        let blocks = ranks[0].engine.total_blocks();
        let run_rank = |rank: dinkster_nn::SequenceRank<'_>, model: &mut UnifiedFluxModel| {
            let held = rank.stream_share(cond.s_txt)?;
            let x_dev = model.host_io.input(&model.backend, x_f32)?;
            let (text_dev, pooled_dev) =
                model.cond_cache.ensure_text_tokens(&model.backend, cond, held.first.clone())?;
            let guidance = cond.guidance.map(|guidance| [guidance]);
            model.engine.clear_control_residual_slots();
            model.engine.clear_uso_post_txt_prefix();
            model.engine.clear_kontext_refs();
            unsafe {
                model.engine.forward_sequence_rank(
                    rank,
                    held,
                    cond.s_txt,
                    x_dev,
                    DType::F32,
                    timesteps,
                    text_dev,
                    pooled_dev,
                    guidance.as_ref().map(|guidance| guidance.as_slice()),
                    height,
                    width,
                )
            }
        };
        let attention = dinkster_nn::SequenceAttention {
            heads: ranks[0].engine.num_heads(),
            key_heads: ranks[0].engine.num_heads(),
            head_dim: ranks[0].engine.head_dim(),
            local: &[],
        };
        let lanes = ranks.iter_mut().map(|rank| &mut **rank);
        let results = dinkster_nn::run_sequence_ranks(
            clique, config, tokens, blocks, attention, lanes, run_rank,
        )?;
        let rows = dinkster_nn::settle_rank_pass(clique, results, || ())?.concat();
        let first = &mut *ranks[0];
        first.backend.bind_thread();
        let out_elems = first.engine.out_channels() * height * width;
        let out_dev = first.host_io.output(&first.backend, out_elems)?;
        unsafe {
            first.engine.unpatchify_sequence_rows(&rows, out_dev, DType::F32, height, width)?;
        }
        first.host_io.finish(&first.backend, out_elems)
    }

    /// Image tokens of a latent of `height` by `width`.
    fn image_tokens(&self, height: usize, width: usize) -> usize {
        let patch = self.engine.patch_size();
        ((height + patch / 2) / patch) * ((width + patch / 2) / patch)
    }
}

impl ManagedResources for UnifiedFluxModel {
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

impl block_split::SpanVelocity for UnifiedFluxModel {
    fn span_velocity(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        sigma: f32,
        cond: &DiffusionConditioning,
        span: dinkster_nn::BlockSpan<'_>,
    ) -> Result<Option<Vec<f32>>> {
        let lanes = (shape.b * shape.f).max(1);
        let out_elems = lanes * self.engine.out_channels() * shape.h * shape.w;
        let last = span.is_last();
        let (x_ptr, out_ptr) = self.host_io.prepare(&self.backend, x_f32, out_elems)?;
        let (ctx_ptr, _, y_ptr, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let guidance = cond.guidance.map(|g| [g]);
        let timesteps = vec![sigma; shape.b.max(1)];
        unsafe {
            self.engine.forward_span_device(
                x_ptr,
                DType::F32,
                &timesteps,
                ctx_ptr,
                cond.s_txt,
                y_ptr,
                guidance.as_ref().map(|g| g.as_slice()),
                out_ptr,
                DType::F32,
                lanes,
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

impl BlockStage for UnifiedFluxModel {
    fn block_split_refused(&self) -> Option<BlockSplitRefused> {
        (!self.control_slots.is_empty()).then_some(BlockSplitRefused::Controls)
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

impl DiffusionModel for UnifiedFluxModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        self.kind
    }

    fn sequence_heads(&self) -> Option<usize> {
        Some(self.engine.num_heads())
    }

    fn sequence_velocity<'a>(
        &'a mut self,
        peers: &'a mut [&mut dyn DiffusionModel],
        config: dinkster_nn::Usp2dConfig,
        shape: DiffusionTensorShape,
        _aud_t: usize,
        conditions: &[&DiffusionConditioning],
    ) -> Result<Box<SequenceVelocity<'a>>> {
        let group = SequenceRanks::new(self, peers, config, |ranks, config| {
            let heads = ranks[0].engine.num_heads();
            if ranks.iter().any(|rank| rank.engine.num_heads() != heads) {
                bail!("Flux sequence splitting requires matching models");
            }
            let image = ranks[0].image_tokens(shape.h, shape.w);
            let text = conditions.iter().map(|cond| cond.s_txt).max().unwrap_or(0);
            Ok(config.required_large_cap_bytes(shape.b, text + image, heads, heads, 128))
        })?;
        let SequenceRanks { mut models, clique, config, .. } = group;
        Ok(Box::new(move |image, _audio, sigma, cond| {
            // The timestep `eval_velocity_host_f32` gives a Flux model.
            let out =
                Self::forward_sequence_f32(&mut models, &clique, config, image, shape, &[sigma], cond)?;
            Ok((out, Vec::new()))
        }))
    }
    fn block_stage(&mut self) -> Option<&mut dyn BlockStage> {
        // Flux.2 and Chroma have no forward over a span of blocks.
        match self.kind.splits_blocks() {
            true => Some(self),
            false => None,
        }
    }
    fn block_ranks<'a>(
        &'a mut self,
        peers: &'a mut [&mut dyn DiffusionModel],
        shape: DiffusionTensorShape,
        _aud_t: usize,
    ) -> Result<Box<dyn BlockRanks + 'a>> {
        block_split::OneStreamRanks::boxed(self, peers, shape)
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
    fn default_cache_shift_hint(&self) -> f64 {
        1.15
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
    fn mapped_vmm_bytes(&self) -> usize {
        let mut tot = self.engine.mapped_vmm_bytes();
        for slot in &self.control_slots {
            if let FluxLoadedSlot::FluxControlNet {
                engine,
                table,
                hint,
                ..
            } = slot
            {
                tot +=
                    engine.mapped_vmm_bytes() + table.mapped_vmm_bytes() + hint.data.mapped_bytes();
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
                    let eng = FluxControlNetEngine::load(&self.backend, ckpt)?;
                    let hint =
                        LatentControlHint::upload(&self.backend, &spec, eng.hint_channels())?;
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(FluxLoadedSlot::FluxControlNet {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                        hint,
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
                    let (siglip_f32, b_redux, s_redux) = if let Some(ref vp) = spec.vision_ckpt_path
                    {
                        let mut ve = VisionEncoderEngine::load(&self.backend, vp)?;
                        let (nhwc, b_i, h_i, w_i, c_i) = image_4d_to_nhwc(hint, &spec.hint_shape)?;
                        let vout = ve.encode_rgb_nhwc_f32(&nhwc, b_i, h_i, w_i, c_i, true)?;
                        (vout.last_hidden_state, vout.batch_size, vout.seq_len)
                    } else {
                        let (b_r, s_r) = match spec.hint_shape.as_slice() {
                            &[b, s, _] => (b, s),
                            &[s, _] => (1, s),
                            other => bail!(
                                "FluxRedux pre-encoded hint expected [B, S, D], got {:?}",
                                other
                            ),
                        };
                        (hint.to_vec(), b_r, s_r)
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
                        let layers = vout.uso_hidden_states.context(
                            "VisionEncoderEngine did not produce SigLIP USO hidden states",
                        )?;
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
                "kontext_ref" | "kontext" | "reference_latent" => {
                    let hint = spec.hint_f32.as_ref().context(
                        "Flux kontext_ref slot requires 'hint' latent [B, 16, H_r, W_r]",
                    )?;
                    if spec.hint_shape.len() != 4
                        || spec.hint_shape[1] != self.engine.out_channels()
                    {
                        bail!(
                            "Flux kontext_ref hint expected [B, {}, H_r, W_r], got {:?}",
                            self.engine.out_channels(),
                            spec.hint_shape
                        );
                    }
                    let (b_r, h_r, w_r) =
                        (spec.hint_shape[0], spec.hint_shape[2], spec.hint_shape[3]);
                    let mut ref_data = hint.to_vec();
                    if spec.apply_process_in {
                        if self.kind == DiffusionFamilyKind::Flux1 {
                            for v in &mut ref_data {
                                *v = (*v - 0.1159) * 0.3611;
                            }
                        }
                    }
                    let ref_vmm =
                        ManagedWorkspace::with_bytes(&self.backend, (ref_data.len() * 4).max(256))?;
                    ref_vmm.copy_from_host_async(
                        0,
                        bytemuck::cast_slice(&ref_data),
                        self.backend.compute_stream(),
                    )?;
                    self.backend.sync_compute()?;
                    let method = KontextRefMethod::from_name(spec.ref_mode.as_deref());
                    self.control_slots.push(FluxLoadedSlot::KontextRef {
                        ref_vmm,
                        b_ref: b_r,
                        h_ref: h_r,
                        w_ref: w_r,
                        method,
                        envelope: spec.envelope,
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
        self.engine.clear_kontext_refs();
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
            self.engine.resume_on_gpu(0)?;
        }
        let b_lanes = (shape.b * shape.f).max(1);
        let percent = self.step_state.effective_percent(self.kind, timesteps);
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
                        let (lf2, bw, _) =
                            envelope.evaluate_step_grid(percent, 2, 1, &[0], 1, None);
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
                            base_c.context_f32.to_vec()
                        } else {
                            let mut v = Vec::with_capacity(b_txt * base_c.s_txt * base_c.txt_dim);
                            for li in 0..b_txt {
                                let si = li % base_c.b_ctx.max(1);
                                let chunk = base_c.s_txt * base_c.txt_dim;
                                v.extend_from_slice(
                                    &base_c.context_f32[si * chunk..(si + 1) * chunk],
                                );
                            }
                            v
                        };
                        let mut scaled_redux = Vec::with_capacity(b_txt * (*s_redux) * (*txt_dim));
                        for li in 0..b_txt {
                            let ri = li % (*b_redux).max(1);
                            let sc = lf[li.min(lf.len() - 1)] * bw0;
                            let r_slice = &redux_tokens_f32
                                [ri * (*s_redux) * (*txt_dim)..(ri + 1) * (*s_redux) * (*txt_dim)];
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
                        next_c.context_f32 = ConditioningBuffer::shared(cat_ctx);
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
                    }
                }
                _ => {}
            }
        }

        let active_cond = eff_cond.as_ref().unwrap_or(cond);
        let (ctx_ptr, _, y_ptr, _, _) = self.cond_cache.ensure_cond(&self.backend, active_cond)?;
        let g_arr = active_cond.guidance.map(|g| [g]);

        // 2. Attach FluxControlNet residual ops, USO Style post-`txt_in` prefix, & Kontext reference latents
        self.engine.clear_control_residual_slots();
        self.engine.clear_uso_post_txt_prefix();
        self.engine.clear_kontext_refs();
        let n_double = self.engine.depth_double();
        let n_single = self.engine.depth_single();
        let tot_flux_blocks = (n_double + n_single).max(1);
        let mut kontext_slots = Vec::new();
        let mut kontext_method = KontextRefMethod::Auto;

        for slot in &mut self.control_slots {
            match slot {
                FluxLoadedSlot::FluxControlNet {
                    engine: cn,
                    table,
                    envelope,
                    hint,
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
                            hint.for_step(b_lanes, shape.h, shape.w)?,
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
                        let (d_ops, s_ops) = cn.modulated_ops(
                            n_double,
                            n_single,
                            table as *const ControlScheduleDeviceTable,
                        );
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
                        let (lf2, bw, _) =
                            envelope.evaluate_step_grid(percent, 2, 1, &[0], 1, None);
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
                FluxLoadedSlot::KontextRef {
                    ref_vmm,
                    b_ref,
                    h_ref,
                    w_ref,
                    method,
                    envelope,
                } => {
                    let (_, _, active) = if b_lanes == 1 && active_cond.is_uncond_lane {
                        let (lf2, bw, _) =
                            envelope.evaluate_step_grid(percent, 2, 1, &[0], 1, None);
                        let sc = lf2[1] * bw[0];
                        (vec![sc], vec![1.0], sc.abs() > 1e-8)
                    } else {
                        envelope.evaluate_step_grid(percent, b_lanes, 1, &[0], 1, None)
                    };
                    if active {
                        if *method != KontextRefMethod::Auto {
                            kontext_method = *method;
                        }
                        kontext_slots.push(KontextRefDeviceSlot {
                            dev_addr: ref_vmm.as_ptr() as usize,
                            dtype: DType::F32,
                            b: *b_ref,
                            h_orig: *h_ref,
                            w_orig: *w_ref,
                        });
                    }
                }
                _ => {}
            }
        }
        if !kontext_slots.is_empty() {
            self.engine.set_kontext_refs(kontext_slots, kontext_method);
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
        self.engine.clear_kontext_refs();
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
    fn default_cache_shift_hint(&self) -> f64 {
        3.0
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
            let (b_c, c_c, h_lat, w_lat) = if spec.hint_f32.is_some() {
                if spec.hint_shape.len() != 4 {
                    bail!(
                        "NextDiT Fun control 'hint' expected 4D [B, C, H, W], got {:?}",
                        spec.hint_shape
                    );
                }
                (
                    spec.hint_shape[0],
                    spec.hint_shape[1],
                    spec.hint_shape[2],
                    spec.hint_shape[3],
                )
            } else if !spec.inpaint_shape.is_empty() {
                if spec.inpaint_shape.len() != 4 {
                    bail!(
                        "NextDiT Fun control 'inpaint' expected 4D [B, C, H, W], got {:?}",
                        spec.inpaint_shape
                    );
                }
                (
                    spec.inpaint_shape[0],
                    0,
                    spec.inpaint_shape[2],
                    spec.inpaint_shape[3],
                )
            } else {
                bail!("NextDiT Fun control slot requires 'hint' or 'inpaint' latent tensor");
            };
            if spec.inpaint_f32.is_some() && spec.inpaint_shape != [b_c, 16, h_lat, w_lat] {
                bail!("Z-Image inpaint must match the hint batch and spatial dimensions with 16 channels");
            }
            check_control_mask_shape(&spec, h_lat, w_lat)?;
            let mut eng = NextDiTFunControlEngine::load(&self.backend, ckpt)?;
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
                x_dev, b, shape.c, shape.h, shape.w, x_dtype, timesteps, ctx_ptr, b_ctx,
                cond.s_txt, out_dev, out_dtype,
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

fn check_control_mask_shape(spec: &ControlSlotSpec, h: usize, w: usize) -> Result<()> {
    if let Some(mask) = &spec.mask_f32 {
        if !spec.mask_shape.is_empty() {
            crate::controlnet::check_input("mask", mask.len(), &spec.mask_shape)?;
            if !spec.mask_shape.ends_with(&[h, w]) {
                bail!("ControlNet mask must match the latent height and width");
            }
        }
    }
    Ok(())
}

fn pack_qwen_fun_hint(spec: &ControlSlotSpec) -> Result<(Vec<f32>, usize, [usize; 3])> {
    let norm_4d = |sh: &[usize]| -> Option<(usize, usize, usize, usize)> {
        match sh {
            &[b, c, h, w] => Some((b, c, h, w)),
            &[b, c, 1, h, w] => Some((b, c, h, w)),
            _ => None,
        }
    };
    let (b_h, hint_c_raw, h_lat, w_lat) = if let Some(hint) = &spec.hint_f32 {
        let dims =
            norm_4d(&spec.hint_shape).context("Expected a 4D or single-frame Qwen Fun hint")?;
        crate::controlnet::check_input("hint", hint.len(), &spec.hint_shape)?;
        if !matches!(dims.1, 16 | 33)
            || (dims.1 == 33 && (spec.inpaint_f32.is_some() || spec.mask_f32.is_some()))
        {
            bail!("Supply a 16-channel Qwen Fun hint with optional mask and inpaint, or a packed 33-channel hint alone");
        }
        dims
    } else {
        spec.inpaint_f32
            .as_ref()
            .context("Qwen Fun requires a hint or inpaint latent")?;
        let (b, _, h, w) = norm_4d(&spec.inpaint_shape)
            .context("Expected a 4D or single-frame Qwen Fun inpaint latent")?;
        (b, 0, h, w)
    };
    if let Some(inp) = &spec.inpaint_f32 {
        if norm_4d(&spec.inpaint_shape) != Some((b_h, 16, h_lat, w_lat)) {
            bail!("Qwen Fun inpaint must match the hint batch and spatial dimensions with 16 channels");
        }
        crate::controlnet::check_input("inpaint", inp.len(), &spec.inpaint_shape)?;
    }
    let hw = h_lat * w_lat;
    check_control_mask_shape(spec, h_lat, w_lat)?;
    if let Some(mask) = &spec.mask_f32 {
        if mask.len() != hw && mask.len() != b_h * hw {
            bail!("Qwen Fun requires one mask or one per batch item at latent resolution");
        }
    }
    let bhw = [b_h, h_lat, w_lat];
    let normalize = |values: &mut [f32]| -> Result<()> {
        if spec.apply_process_in {
            wan_process_latent_in_inplace(values, 1, 16, hw)?;
        }
        Ok(())
    };
    if let Some(hint) = &spec.hint_f32 {
        if spec.inpaint_f32.is_none() && spec.mask_f32.is_none() {
            let mut packed = hint.to_vec();
            for item in packed.chunks_exact_mut(hint_c_raw * hw) {
                normalize(&mut item[..16 * hw])?;
                if hint_c_raw == 33 {
                    normalize(&mut item[17 * hw..])?;
                }
            }
            return Ok((packed, hint_c_raw, bhw));
        }
    }
    let mut packed = vec![0.; b_h * 33 * hw];
    for (bi, item) in packed.chunks_exact_mut(33 * hw).enumerate() {
        let (control, rest) = item.split_at_mut(16 * hw);
        let (keep, inpaint) = rest.split_at_mut(hw);
        let range = bi * 16 * hw..(bi + 1) * 16 * hw;
        if let Some(hint) = &spec.hint_f32 {
            control.copy_from_slice(&hint[range.clone()]);
            normalize(control)?;
        }
        if let Some(mask) = &spec.mask_f32 {
            let start = if mask.len() == hw { 0 } else { bi * hw };
            keep.copy_from_slice(&mask[start..start + hw]);
            if spec.inpaint_mask_is_regen {
                for v in keep.iter_mut() {
                    *v = 1. - *v;
                }
            }
        } else {
            keep.fill(1.);
        }
        if let Some(inp) = &spec.inpaint_f32 {
            inpaint.copy_from_slice(&inp[range]);
            normalize(inpaint)?;
            for channel in inpaint.chunks_exact_mut(hw) {
                for (value, &mask) in channel.iter_mut().zip(keep.iter()) {
                    if mask <= 0.5 {
                        *value = 0.;
                    }
                }
            }
        }
    }
    Ok((packed, 33, bhw))
}

enum QwenLoadedSlot {
    InstantXControlNet {
        engine: QwenImageControlNetEngine,
        table: ControlScheduleDeviceTable,
        envelope: ControlSlotEnvelope,
        hint: LatentControlHint,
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
        hint: LatentControlHint,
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

impl UnifiedQwenImageModel {
    const NO_ADAPTERS: &str = "Qwen-Image loads no static adapters through the unified engine";

    /// One prediction for the latent `x_f32` with its text and image tokens divided among
    /// `ranks`: the same checkpoint on each device of `clique`, in rank order. Every rank
    /// holds part of the text and part of the image, as many tokens as the others, and
    /// the ranks exchange attention alone. The first rank puts the result together.
    pub fn forward_sequence_f32(
        ranks: &mut [&mut UnifiedQwenImageModel],
        clique: &dinkster_hal::multigpu::MultiGpuCommClique,
        config: dinkster_nn::Usp2dConfig,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        timesteps: &[f32],
        cond: &DiffusionConditioning,
    ) -> Result<Vec<f32>> {
        let count = ranks.len();
        if count != config.world_size() || clique.world_size() != count {
            bail!(
                "A sequence split among {} ranks was given {count} models and {} devices",
                config.world_size(),
                clique.world_size()
            );
        }
        if shape.b != 1 || shape.f != 1 || cond.b_ctx > 1 {
            bail!("Qwen-Image sequence splitting runs one image with one prompt at a time");
        }
        if ranks.iter().any(|rank| !rank.control_slots.is_empty()) {
            bail!("Qwen-Image sequence splitting does not support controls");
        }
        let (height, width) = (shape.h, shape.w);
        let tokens = cond.s_txt + ranks[0].image_tokens(height, width);
        let blocks = ranks[0].engine.num_layers();
        let run_rank = |rank: dinkster_nn::SequenceRank<'_>, model: &mut UnifiedQwenImageModel| {
            let held = rank.stream_share(cond.s_txt)?;
            let x_dev = model.host_io.input(&model.backend, x_f32)?;
            let (text_dev, _) =
                model.cond_cache.ensure_text_tokens(&model.backend, cond, held.first.clone())?;
            model.engine.clear_control_residual_slots();
            unsafe {
                model.engine.forward_sequence_rank(
                    rank,
                    held,
                    cond.s_txt,
                    x_dev,
                    DType::F32,
                    timesteps,
                    text_dev,
                    height,
                    width,
                )
            }
        };
        let attention = dinkster_nn::SequenceAttention {
            heads: ranks[0].engine.num_heads(),
            key_heads: ranks[0].engine.num_heads(),
            head_dim: ranks[0].engine.head_dim(),
            local: &[],
        };
        let lanes = ranks.iter_mut().map(|rank| &mut **rank);
        let results = dinkster_nn::run_sequence_ranks(
            clique, config, tokens, blocks, attention, lanes, run_rank,
        )?;
        let rows = dinkster_nn::settle_rank_pass(clique, results, || ())?.concat();
        let first = &mut *ranks[0];
        first.backend.bind_thread();
        let out_elems = first.engine.out_channels() * height * width;
        let out_dev = first.host_io.output(&first.backend, out_elems)?;
        unsafe {
            first.engine.unpatchify_sequence_rows(&rows, out_dev, DType::F32, height, width)?;
        }
        first.host_io.finish(&first.backend, out_elems)
    }

    /// Image tokens of a latent of `height` by `width`.
    fn image_tokens(&self, height: usize, width: usize) -> usize {
        let patch = self.engine.patch_size();
        ((height + patch / 2) / patch) * ((width + patch / 2) / patch)
    }
}

impl ManagedResources for UnifiedQwenImageModel {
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

impl block_split::SpanVelocity for UnifiedQwenImageModel {
    fn span_velocity(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        sigma: f32,
        cond: &DiffusionConditioning,
        span: dinkster_nn::BlockSpan<'_>,
    ) -> Result<Option<Vec<f32>>> {
        let lanes = (shape.b * shape.f).max(1);
        let out_elems = lanes * self.engine.out_channels() * shape.h * shape.w;
        let last = span.is_last();
        let (x_ptr, out_ptr) = self.host_io.prepare(&self.backend, x_f32, out_elems)?;
        let (ctx_ptr, _, _, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let timesteps = vec![sigma; shape.b.max(1)];
        unsafe {
            self.engine.forward_span_device(
                x_ptr,
                DType::F32,
                &timesteps,
                ctx_ptr,
                cond.s_txt,
                out_ptr,
                DType::F32,
                lanes,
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

impl BlockStage for UnifiedQwenImageModel {
    fn block_split_refused(&self) -> Option<BlockSplitRefused> {
        (!self.control_slots.is_empty()).then_some(BlockSplitRefused::Controls)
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

impl DiffusionModel for UnifiedQwenImageModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::QwenImage
    }

    fn sequence_heads(&self) -> Option<usize> {
        Some(self.engine.num_heads())
    }

    fn sequence_velocity<'a>(
        &'a mut self,
        peers: &'a mut [&mut dyn DiffusionModel],
        config: dinkster_nn::Usp2dConfig,
        shape: DiffusionTensorShape,
        _aud_t: usize,
        conditions: &[&DiffusionConditioning],
    ) -> Result<Box<SequenceVelocity<'a>>> {
        let group = SequenceRanks::new(self, peers, config, |ranks, config| {
            let (heads, head_dim) = (ranks[0].engine.num_heads(), ranks[0].engine.head_dim());
            if ranks.iter().any(|rank| rank.engine.num_heads() != heads) {
                bail!("Qwen-Image sequence splitting requires matching models");
            }
            let image = ranks[0].image_tokens(shape.h, shape.w);
            let text = conditions.iter().map(|cond| cond.s_txt).max().unwrap_or(0);
            Ok(config.required_large_cap_bytes(shape.b, text + image, heads, heads, head_dim))
        })?;
        let SequenceRanks { mut models, clique, config, .. } = group;
        Ok(Box::new(move |image, _audio, sigma, cond| {
            // The timestep `eval_velocity_host_f32` gives a Qwen-Image model.
            let out =
                Self::forward_sequence_f32(&mut models, &clique, config, image, shape, &[sigma], cond)?;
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
        FamilyMediaDescriptor::qwen_image_mmdit()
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
    fn default_cache_shift_hint(&self) -> f64 {
        3.0
    }
    fn mapped_vmm_bytes(&self) -> usize {
        let mut tot = self.engine.mapped_vmm_bytes();
        for slot in &self.control_slots {
            match slot {
                QwenLoadedSlot::InstantXControlNet {
                    engine,
                    table,
                    hint,
                    ..
                } => {
                    tot += engine.mapped_vmm_bytes()
                        + table.mapped_vmm_bytes()
                        + hint.data.mapped_bytes();
                }
                QwenLoadedSlot::DiffSynthBlockWise { engine, table, .. } => {
                    tot += engine.mapped_vmm_bytes() + table.mapped_vmm_bytes();
                }
                QwenLoadedSlot::FunControl {
                    engine,
                    table,
                    hint,
                    ..
                } => {
                    tot += engine.mapped_vmm_bytes()
                        + table.mapped_vmm_bytes()
                        + hint.data.mapped_bytes();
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
                    let eng = QwenImageControlNetEngine::from_archive(&self.backend, &st)?;
                    let hint =
                        LatentControlHint::upload(&self.backend, &spec, eng.hint_channels())?;
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(QwenLoadedSlot::InstantXControlNet {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                        hint,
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
                    check_control_mask_shape(&spec, h_lat, w_lat)?;
                    let mut eng =
                        QwenImageDiffSynthBlockWiseEngine::from_archive(&self.backend, &st)?;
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
                    let (packed_hint, hint_c, bhw) = pack_qwen_fun_hint(&spec)?;
                    let eng = QwenImageFunControlEngine::from_archive(&self.backend, &st)?;
                    let hint = LatentControlHint::from_values(&self.backend, &packed_hint, bhw)?;
                    let table = ControlScheduleDeviceTable::new(&self.backend, 64 << 10)?;
                    self.control_slots.push(QwenLoadedSlot::FunControl {
                        engine: eng,
                        table,
                        envelope: spec.envelope,
                        hint,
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
            self.engine.resume_on_gpu(0)?;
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
                    hint,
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
                            hint.for_step(b, shape.h, shape.w)?,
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
                        mod_ops_accum.extend(cn.modulated_ops(
                            main_layers,
                            table as *const ControlScheduleDeviceTable,
                        ));
                    }
                }
                QwenLoadedSlot::DiffSynthBlockWise {
                    engine: ds,
                    table,
                    envelope,
                } => {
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
                        ds.check_latent_size(shape.h, shape.w)?;
                        if ds.is_parked() {
                            ds.resume_on_gpu(512 << 20)?;
                        }
                        ds.set_schedule_table(table as *const ControlScheduleDeviceTable);
                        bw_hooks.push(ds as *mut dyn QwenBlockWiseControlHook);
                    }
                }
                QwenLoadedSlot::FunControl {
                    engine: fc,
                    table,
                    envelope,
                    hint,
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
                            hint.for_step(b, shape.h, shape.w)?,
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
                        mod_ops_accum.extend(fc.modulated_ops(
                            main_layers,
                            table as *const ControlScheduleDeviceTable,
                        ));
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
                x_dev, x_dtype, timesteps, ctx_ptr, cond.s_txt, out_dev, out_dtype, b, shape.h,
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

// ============================================================================
// Unified Image DiT Adapters (`SD3 / SD3.5`, `HiDream-I1/E1`, `AuraFlow`, `Sana`, `StableCascade`)
// ============================================================================

pub struct UnifiedSd3Model {
    backend: Arc<CudaBackend>,
    pub engine: Sd3MmditEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
}

impl UnifiedSd3Model {
    pub fn new(backend: Arc<CudaBackend>, engine: Sd3MmditEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
        }
    }
}

impl ParkableStage for UnifiedSd3Model {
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

impl DiffusionModel for UnifiedSd3Model {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::Sd3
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
    fn default_cache_shift_hint(&self) -> f64 {
        3.0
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
        let (ctx_ptr, _, y_ptr, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let b_lanes = (shape.b * shape.f).max(1);
        self.engine.forward_device(
            x_dev,
            x_dtype,
            timesteps,
            ctx_ptr,
            cond.s_txt,
            y_ptr,
            out_dev,
            out_dtype,
            b_lanes,
            shape.h,
            shape.w,
            tile_yx_patch_offset,
            full_spatial_hw,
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

pub struct UnifiedHiDreamModel {
    backend: Arc<CudaBackend>,
    pub engine: HiDreamEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
    edit_cond_vmm: Option<(VmmAllocation, usize, usize, usize, ControlSlotEnvelope)>,
    step_state: ActiveStepState,
}

impl UnifiedHiDreamModel {
    pub fn new(backend: Arc<CudaBackend>, engine: HiDreamEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
            edit_cond_vmm: None,
            step_state: ActiveStepState::new(),
        }
    }
}

impl ParkableStage for UnifiedHiDreamModel {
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

impl DiffusionModel for UnifiedHiDreamModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::HiDream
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
    fn default_cache_shift_hint(&self) -> f64 {
        3.0
    }
    fn mapped_vmm_bytes(&self) -> usize {
        self.engine.mapped_vmm_bytes()
            + self
                .edit_cond_vmm
                .as_ref()
                .map(|t| t.0.mapped_bytes())
                .unwrap_or(0)
    }
    fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.engine.attach_adapter_hooks(hooks)
    }
    fn clear_adapter_hooks(&mut self) {
        self.engine.clear_adapter_hooks();
    }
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

    fn attach_control_slots(&mut self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        self.clear_control_slots();
        for spec in slots {
            let kind = spec
                .kind_override
                .as_deref()
                .unwrap_or("edit_image_cond")
                .to_ascii_lowercase();
            match kind.as_str() {
                "edit_image_cond" | "image_cond" | "reference_latent" | "structural_concat" => {
                    let hint = spec.hint_f32.as_ref().context(
                        "HiDream-E1 edit_image_cond requires 'hint' latent [B, 16, H, W]",
                    )?;
                    if spec.hint_shape.len() != 4 || spec.hint_shape[1] != self.engine.in_channels()
                    {
                        bail!(
                            "HiDream-E1 edit_image_cond expected [B, {}, H, W], got {:?}",
                            self.engine.in_channels(),
                            spec.hint_shape
                        );
                    }
                    let (b_r, h_r, w_r) =
                        (spec.hint_shape[0], spec.hint_shape[2], spec.hint_shape[3]);
                    let mut data = hint.to_vec();
                    if spec.apply_process_in {
                        for v in &mut data {
                            *v = (*v - 0.1159) * 0.3611;
                        }
                    }
                    let vmm = VmmAllocation::alloc(&self.backend, (data.len() * 4).max(256))?;
                    vmm.copy_from_host_async(
                        0,
                        bytemuck::cast_slice(&data),
                        self.backend.compute_stream(),
                    )?;
                    self.backend.sync_compute()?;
                    self.edit_cond_vmm = Some((vmm, b_r, h_r, w_r, spec.envelope));
                }
                other => bail!("Unsupported control_slot kind '{other}' for HiDream family"),
            }
        }
        Ok(usize::from(self.edit_cond_vmm.is_some()))
    }

    fn clear_control_slots(&mut self) {
        self.edit_cond_vmm = None;
        self.engine.clear_edit_image_cond();
    }

    fn update_control_step(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        step_percent_override: Option<f32>,
        _total_frames: Option<usize>,
        _active_t_indices: Option<&[usize]>,
        _y_norm: (f32, f32),
        _x_norm: (f32, f32),
    ) -> Result<()> {
        self.step_state.sigma = curr_sigma;
        self.step_state.max_sigma = max_sigma;
        self.step_state.percent = step_percent_override.unwrap_or_else(|| {
            family_sigma_to_percent(DiffusionFamilyKind::HiDream, curr_sigma, max_sigma)
        });
        self.step_state.percent_explicit = step_percent_override.is_some();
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
        let (ctx_ptr, _, y_ptr, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let b_lanes = (shape.b * shape.f).max(1);
        self.engine.clear_edit_image_cond();
        if let Some((ref vmm, b_r, h_r, w_r, ref env)) = self.edit_cond_vmm {
            let pct = self
                .step_state
                .effective_percent(DiffusionFamilyKind::HiDream, timesteps);
            let (_, _, active) = if b_lanes == 1 && cond.is_uncond_lane {
                let (lf2, bw, _) = env.evaluate_step_grid(pct, 2, 1, &[0], 1, None);
                let sc = lf2[1] * bw[0];
                (vec![sc], vec![1.0], sc.abs() > 1e-8)
            } else {
                env.evaluate_step_grid(pct, b_lanes, 1, &[0], 1, None)
            };
            if active && h_r == shape.h && w_r == shape.w {
                self.engine
                    .set_edit_image_cond(vmm.as_ptr() as usize, DType::F32, b_r, h_r, w_r);
            }
        }
        let res = self.engine.forward_device(
            x_dev, x_dtype, timesteps, ctx_ptr, cond.s_txt, y_ptr, out_dev, out_dtype, b_lanes,
            shape.h, shape.w,
        );
        self.engine.clear_edit_image_cond();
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

pub struct UnifiedAuraFlowModel {
    backend: Arc<CudaBackend>,
    pub engine: AuraFlowEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
}

impl UnifiedAuraFlowModel {
    pub fn new(backend: Arc<CudaBackend>, engine: AuraFlowEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
        }
    }
}

impl ParkableStage for UnifiedAuraFlowModel {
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

impl DiffusionModel for UnifiedAuraFlowModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::AuraFlow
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
    fn default_cache_shift_hint(&self) -> f64 {
        1.73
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
    fn set_window_plan_layers(&mut self, _layers: Vec<WindowPlanLayer>) {}
    fn clear_window_plan(&mut self) {}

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
        let b_lanes = (shape.b * shape.f).max(1);
        self.engine.forward_device(
            x_dev, x_dtype, timesteps, ctx_ptr, cond.s_txt, out_dev, out_dtype, b_lanes, shape.h,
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

pub struct UnifiedSanaModel {
    backend: Arc<CudaBackend>,
    pub engine: SanaImageEngine,
    cond_cache: CondDeviceCache,
    host_io: ReusableHostIo,
}

impl UnifiedSanaModel {
    pub fn new(backend: Arc<CudaBackend>, engine: SanaImageEngine) -> Self {
        Self {
            backend,
            engine,
            cond_cache: CondDeviceCache::default(),
            host_io: ReusableHostIo::default(),
        }
    }
}

impl ParkableStage for UnifiedSanaModel {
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

impl DiffusionModel for UnifiedSanaModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::Sana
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
    fn default_cache_shift_hint(&self) -> f64 {
        3.0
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
        _tile_yx_patch_offset: (f32, f32),
        _full_spatial_hw: Option<(usize, usize)>,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        let (ctx_ptr, _, _, _, _) = self.cond_cache.ensure_cond(&self.backend, cond)?;
        let b_lanes = (shape.b * shape.f).max(1);
        self.engine.forward_device(
            x_dev, x_dtype, timesteps, ctx_ptr, cond.s_txt, out_dev, out_dtype, b_lanes, shape.h,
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

pub struct UnifiedStableCascadeModel {
    backend: Arc<CudaBackend>,
    pub engine: StableCascadeEngine,
}

impl UnifiedStableCascadeModel {
    pub fn new(backend: Arc<CudaBackend>, engine: StableCascadeEngine) -> Self {
        Self { backend, engine }
    }
}

impl ParkableStage for UnifiedStableCascadeModel {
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

impl DiffusionModel for UnifiedStableCascadeModel {
    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::StableCascade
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
        self.engine.context_in_dim()
    }
    fn patch_size(&self) -> usize {
        self.engine.patch_size()
    }
    fn num_resident_blocks(&self) -> usize {
        self.engine.total_blocks()
    }
    fn total_blocks(&self) -> usize {
        self.engine.total_blocks()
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

    fn attach_control_slots(&mut self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        self.clear_control_slots();
        for spec in slots {
            let hint = spec
                .hint_f32
                .as_ref()
                .context("StableCascade StageB effnet slot requires 'hint' [B, 16, H_p, W_p]")?;
            if spec.hint_shape.len() != 4 {
                bail!(
                    "StableCascade effnet expected 4D shape, got {:?}",
                    spec.hint_shape
                );
            }
            self.engine.set_stage_b_effnet(
                hint.to_vec(),
                [
                    spec.hint_shape[0],
                    spec.hint_shape[1],
                    spec.hint_shape[2],
                    spec.hint_shape[3],
                ],
            );
        }
        Ok(1)
    }

    fn clear_control_slots(&mut self) {
        self.engine.clear_stage_b_effnet();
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
        let b_lanes = (shape.b * shape.f).max(1);
        let x_f32 = download_device_tensor_to_f32(
            &self.backend,
            x_dev,
            x_dtype,
            b_lanes * shape.c * shape.h * shape.w,
        )?;
        let out_f32 = self.forward_raw_host_f32(
            &x_f32,
            shape,
            timesteps,
            cond,
            tile_yx_patch_offset,
            full_spatial_hw,
        )?;
        match out_dtype {
            DType::F32 => {
                self.backend
                    .h2d_copy_sync(out_dev, bytemuck::cast_slice(&out_f32))?;
            }
            DType::BF16 => {
                let bf: Vec<bf16> = out_f32.iter().map(|&v| bf16::from_f32(v)).collect();
                self.backend
                    .h2d_copy_sync(out_dev, bytemuck::cast_slice(&bf))?;
            }
            other => bail!("StableCascade unsupported out_dtype {:?}", other),
        }
        Ok(())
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
        let b_lanes = (shape.b * shape.f).max(1);
        self.engine.forward_host_f32(
            x_f32,
            b_lanes,
            shape.h,
            shape.w,
            timesteps,
            &cond.context_f32,
            cond.s_txt,
            cond.pooled_f32.as_deref().map(|v| v.as_slice()),
        )
    }
}
