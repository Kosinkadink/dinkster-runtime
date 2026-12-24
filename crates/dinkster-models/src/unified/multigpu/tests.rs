use super::*;
use dinkster_nn::runtime_ext::ContextFuseKind;

#[test]
fn sequence_preferences_respect_head_partitions_and_existing_conditioning() {
    use MultiGpuDiffusionMode::{Auto, Sequence};

    let split = |mode, count, windows, controls| {
        preferred_sequence_split(mode, count, crate::minimax_h3::NUM_HEADS, windows, controls, |_, _| true)
    };
    for (available, expected) in [
        (1, (Auto, 1)),
        (2, (Sequence, 2)),
        (3, (Sequence, 2)),
        (16, (Sequence, 8)),
    ] {
        assert_eq!(split(Sequence, available, false, false), expected);
    }
    assert_eq!(preferred_sequence_split(Sequence, 3, 24, false, false, |_, _| true), (Sequence, 3));
    assert_eq!(split(Sequence, 2, true, false), (Auto, 2));
    assert_eq!(split(Sequence, 2, false, true), (Auto, 2));
    assert_eq!(split(Auto, 2, false, false), (Auto, 2));
    let connected = direct_sequence_ranks(4, |a, b| (a, b) != (0, 3));
    assert_eq!(split(Sequence, connected, false, false), (Sequence, 2));
    for name in ["ring", "ring_fp8"] {
        let mode = MultiGpuDiffusionMode::parse(name).unwrap();
        assert_eq!(split(mode, connected, false, false), (mode, 3));
        let (fallback, available) = preferred_sequence_split(mode, 4, 24, false, false, |a, b| (a, b) != (1, 0));
        assert_eq!((fallback, available), (Auto, 4));
        assert_eq!(automatic_ranks(None, 4, 2.0, true, available).unwrap(), 2);
        assert_eq!(automatic_ranks(None, 4, 1.0, false, available).unwrap(), 1);
        assert_eq!(split(mode, 3, false, false), (mode, 3));
        assert_eq!(split(mode, 1, false, false), (Auto, 1));
        assert_eq!(split(mode, 2, true, false), (Auto, 2));
        assert_eq!(split(mode, 2, false, true), (Auto, 2));
    }
}

struct Rank {
    index: usize,
    controlled: bool,
    backend: Arc<CudaBackend>,
    calls: Vec<(usize, usize, bool, bool)>,
    preparations: usize,
    start: usize,
    active: bool,
    mesh: Option<(usize, usize, bool)>,
}

impl ParkableStage for Rank {
    fn stage_name(&self) -> &str {
        "window probe"
    }
    fn is_parked(&self) -> bool {
        false
    }
    fn park_to_host(&mut self) -> Result<usize> {
        unreachable!()
    }
    fn resume_on_gpu(&mut self, _: usize) -> Result<usize> {
        unreachable!()
    }
}

impl DiffusionModel for Rank {
    fn set_active_sample_sigmas(&mut self, _: &[f32], _: &[f32]) {
        assert!(!self.active, "previous sample still holds scratch");
        self.preparations += 1;
        self.active = true;
    }

    fn leave_workspace_idle(&mut self) {
        self.active = false;
    }

    fn sequence_velocity<'a>(
        &'a mut self,
        peers: &'a mut [&mut dyn DiffusionModel],
        config: dinkster_nn::Usp2dConfig,
        shape: DiffusionTensorShape,
        aud_t: usize,
        _: &[&DiffusionConditioning],
    ) -> Result<Box<SequenceVelocity<'a>>> {
        self.mesh = Some((config.ulysses_degree, config.ring_degree, config.p2p_fp8));
        let [peer] = peers else {
            bail!("expected two ranks")
        };
        Ok(Box::new(move |video, audio, sigma, cond| {
            let (v, _) = self.eval_dual_velocity_host_f32(
                video,
                audio,
                shape,
                aud_t,
                sigma,
                cond,
                (0., 0.),
                None,
            )?;
            let (_, a) = peer.eval_dual_velocity_host_f32(
                video,
                audio,
                shape,
                aud_t,
                sigma,
                cond,
                (0., 0.),
                None,
            )?;
            Ok((v, a))
        }))
    }

    fn family_kind(&self) -> DiffusionFamilyKind {
        DiffusionFamilyKind::MiniMaxH3
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        FamilyMediaDescriptor::minimax_h3_av()
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        2
    }
    fn out_channels(&self) -> usize {
        2
    }
    fn secondary_channels(&self) -> usize {
        2
    }
    fn secondary_spatial_per_t(&self) -> usize {
        1
    }
    fn secondary_stream_mapping(&self, aud_t: usize) -> SecondaryStreamMapping {
        if aud_t == 0 {
            return SecondaryStreamMapping::Identity;
        }
        SecondaryStreamMapping::ShiftedCarry {
            primary_shift: crate::minimax_h3::SHIFT_VIDEO,
            secondary_shift: crate::minimax_h3::SHIFT_AUDIO,
            latent_scale: crate::minimax_h3::AUDIO_SCALE,
        }
    }
    fn context_dim(&self) -> usize {
        1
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
        0
    }
    fn attach_adapter_hooks(&mut self, _: Vec<AdapterHookSpec>) -> Result<usize> {
        unreachable!()
    }
    fn clear_adapter_hooks(&mut self) {}
    fn attach_control_slots(&mut self, slots: Vec<ControlSlotSpec>) -> Result<usize> {
        if self.index == 1 {
            bail!("control does not fit on the second rank");
        }
        self.controlled = true;
        Ok(slots.len())
    }
    fn clear_control_slots(&mut self) {
        self.controlled = false;
    }
    fn update_hook_step_scales(
        &mut self,
        _: f32,
        _: f32,
        _: usize,
        _: Option<&[f32]>,
    ) -> Result<u64> {
        Ok(0)
    }
    fn set_window_plan_layers(&mut self, _: Vec<WindowPlanLayer>) {}
    fn clear_window_plan(&mut self) {}
    fn set_active_window_temporal_offset(&mut self, t: usize, _: usize) {
        self.start = t;
    }
    unsafe fn forward_raw_device(
        &mut self,
        _: *const c_void,
        _: DType,
        _: DiffusionTensorShape,
        _: &[f32],
        _: &DiffusionConditioning,
        _: (f32, f32),
        _: Option<(usize, usize)>,
        _: *mut c_void,
        _: DType,
    ) -> Result<()> {
        unreachable!()
    }
    fn forward_raw_host_f32(
        &mut self,
        x: &[f32],
        shape: DiffusionTensorShape,
        times: &[f32],
        cond: &DiffusionConditioning,
        tile: (f32, f32),
        _: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        assert_eq!(times, vec![0.75; shape.b]);
        let lane = if cond.is_uncond_lane { 1.0 } else { 3.0 };
        Ok(vec![times[0] + lane + tile.0 + tile.1; x.len()])
    }
    fn eval_dual_velocity_host_f32(
        &mut self,
        video: &[f32],
        audio: &[f32],
        shape: DiffusionTensorShape,
        _: usize,
        sigma: f32,
        cond: &DiffusionConditioning,
        tile: (f32, f32),
        _: Option<(usize, usize)>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.backend.check_cancelled()?;
        let carry = cond.h3_ext.as_ref().is_some_and(|ext| {
            let Some(mask) = &ext.h3_cond.denoise_mask else {
                return false;
            };
            assert_eq!(mask, &[1., 1., 1., 1., 1., 0., 0., 1., 1., 1., 1., 1.]);
            let audio_mask = ext.h3_cond.audio_denoise_mask.as_ref().unwrap();
            assert!(audio_mask.starts_with(&[0.]) && audio_mask.ends_with(&[1.]));
            true
        });
        // A window's conditioning is a copy of the prompt's, counted while the window has it.
        if let Some(ext) = cond.h3_ext.as_ref().filter(|_| carry || shape.f < 17) {
            let counted = ext.counted.as_ref().map(|counted| counted.counted_bytes());
            assert_eq!(counted, Some(ext.h3_cond.owned_host_bytes()));
            assert!(ext.h3_cond.owned_host_bytes() >= ext.h3_cond.refs.len() * 96 * size_of::<f32>());
        }
        self.calls.push((self.start, shape.f, cond.is_uncond_lane, carry));
        let offset =
            self.start as f32 + tile.0 + tile.1 + if cond.is_uncond_lane { -0.3 } else { 0.2 };
        let predict = |x: &f32| x * sigma + offset + if self.controlled { 1.0 } else { 0.0 };
        Ok((
            video.iter().map(predict).collect(),
            audio.iter().map(predict).collect(),
        ))
    }
}

fn engine(workers: usize) -> Result<UniversalMultiGpuEngine> {
    let workgroup = PersistentDiffusionWorkgroup::spawn(workers, |index| {
        let rank = Rank {
            index,
            controlled: false,
            backend: CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, usize::MAX)?,
            calls: Vec::new(),
            preparations: 0,
            start: 0,
            active: false,
            mesh: None,
        };
        Ok(UniversalDiffusionRank::new(Box::new(rank), 0.0))
    })?;
    Ok(UniversalMultiGpuEngine {
        workgroup,
        host_weights: Vec::new(),
        adapters: Vec::new(),
        family_kind: DiffusionFamilyKind::Flux1,
        media_desc: FamilyMediaDescriptor::flux_mmdit(),
        in_channels: 2,
        out_channels: 2,
        secondary_per_t: (0, 0),
        context_dim: 1,
        patch_size: 1,
    })
}

#[test]
fn guidance_preserves_both_streams_on_one_and_two_workers() -> Result<()> {
    let shape = DiffusionTensorShape::bcfhw(1, 2, 3, 2, 2);
    let cond = DiffusionConditioning::default();
    for workers in [1, 2] {
        let mut group = engine(workers)?;
        group.family_kind = DiffusionFamilyKind::MiniMaxH3;
        group.media_desc = FamilyMediaDescriptor::minimax_h3_av();
        group.secondary_per_t = (2, 1);
        let eval = |audio: &[f32]| {
            group.eval_dual_step_f32(
                MultiGpuDiffusionMode::Guidance,
                &[0.4; 24],
                audio,
                shape,
                16,
                0.5,
                StepInput::Sigma { max_sigma: 1.0 },
                0,
                &cond,
                Some(&cond),
                2.0,
                &[],
            )
        };
        assert!(eval(&[-0.2; 31]).is_err());
        let (video, audio) = eval(&[-0.2; 32])?;
        assert_eq!((video.len(), audio.len()), (24, 32));
        assert!(video.iter().all(|v| (v - 0.9).abs() < 1e-5));
        assert!(audio.iter().all(|v| (v - 0.6).abs() < 1e-5));
        if workers == 2 {
            assert!(group.attach_control_slots(vec![ControlSlotSpec::default()]).is_err());
            assert_eq!(eval(&[-0.2; 32])?, (video, audio));
        }
    }
    Ok(())
}

#[test]
fn forced_guidance_keeps_spatial_tiles() -> Result<()> {
    let shape = DiffusionTensorShape {
        b: 1,
        c: 2,
        f: 1,
        h: 8,
        w: 8,
    };
    let layers = [WindowPlanLayer::spatial_multidiffusion(
        5,
        5,
        2,
        2,
        ContextFuseKind::Pyramid,
    )];
    let cond = DiffusionConditioning::default();
    let eval = |engine: &UniversalMultiGpuEngine, mode, plan: &[WindowPlanLayer]| {
        engine.eval_step_f32(
            mode,
            &[0.4; 128],
            shape,
            0.5,
            StepInput::Sigma { max_sigma: 1.0 },
            0,
            &cond,
            Some(&cond),
            2.,
            plan,
        )
    };
    let one = engine(1)?;
    let two = engine(2)?;
    let reference = eval(&one, MultiGpuDiffusionMode::Window, &layers)?;
    assert!((reference[63] - 6.9).abs() < 1e-5);
    let untiled = eval(&two, MultiGpuDiffusionMode::Guidance, &[])?;
    assert!((untiled[63] - 0.9).abs() < 1e-5);
    for engine in [&one, &two] {
        let tiled = eval(engine, MultiGpuDiffusionMode::Guidance, &layers)?;
        assert!(
            tiled
                .iter()
                .zip(&reference)
                .all(|(a, b)| (a - b).abs() < 1e-5),
            "last pixel {}",
            tiled[63]
        );
    }
    assert!(eval(&two, MultiGpuDiffusionMode::Sequence, &layers).is_err());
    assert!(MultiGpuDiffusionMode::parse("typo").is_err());
    let raw = two.eval_step_f32(
        MultiGpuDiffusionMode::parse("cfg")?,
        &[0.4; 128],
        shape,
        0.75,
        StepInput::RawTimestep,
        0,
        &cond,
        Some(&cond),
        2.,
        &layers,
    )?;
    assert_eq!(raw[0], 5.75);
    assert_eq!(raw[63], 11.75);
    Ok(())
}

#[test]
fn sequence_ranks_share_substeps_and_independent_audio_guidance() -> Result<()> {
    let backend = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, usize::MAX)?;
    let rank = || Rank {
        index: 0,
        controlled: false,
        backend: backend.clone(),
        calls: Vec::new(),
        preparations: 0,
        start: 0,
        active: false,
        mesh: None,
    };
    let (mut reference, mut first, mut second) = (rank(), rank(), rank());
    let guider = CFGGuider {
        cfg_scale: 1.0,
        secondary_cfg_scale: Some(2.5),
        sampler: SamplerKind::Res3s,
        ..Default::default()
    };
    let cond = DiffusionConditioning::default();
    let run = |ranks: &mut [&mut dyn DiffusionModel], mode| {
        sample_diffusion_gang_borrowed_f32(
            ranks,
            mode,
            &guider,
            vec![0.4; 24],
            vec![-0.2; 32],
            DiffusionTensorShape::bcfhw(1, 2, 3, 2, 2),
            16,
            &[1., 0.7, 0.3, 0.],
            &cond,
            Some(&cond),
            &[],
        )
    };
    let expected = run(&mut [&mut reference], MultiGpuDiffusionMode::Auto)?;
    let result = run(
        &mut [&mut first, &mut second],
        MultiGpuDiffusionMode::Sequence,
    )?;
    assert!(reference.calls.iter().any(|call| call.2));
    assert!(!reference.active && !first.active && !second.active);
    assert_eq!(first.calls, reference.calls);
    assert_eq!(second.calls, reference.calls);
    assert_eq!(first.mesh, Some((2, 1, false)));
    for (name, fp8) in [("ring", false), ("ring_fp8", true)] {
        run(&mut [&mut first, &mut second], MultiGpuDiffusionMode::parse(name)?)?;
        assert_eq!(first.mesh, Some((1, 2, fp8)));
    }
    assert_eq!(result.final_video_latent, expected.final_video_latent);
    assert_eq!(result.final_audio_latent, expected.final_audio_latent);
    Ok(())
}

#[test]
fn cancelled_guidance_returns_resident_ranks_for_retry() -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut pool = engine(2)?;
    let cancel = AtomicBool::new(false);
    let stop = |_| {
        cancel.store(true, Ordering::Relaxed);
        Ok(())
    };
    let cond = DiffusionConditioning::default();
    let mut sample = |guider: &CFGGuider<'_>| {
        pool.sample_f32(
            2,
            MultiGpuDiffusionMode::Guidance,
            guider,
            vec![0.4; 24],
            vec![-0.2; 32],
            DiffusionTensorShape::bcfhw(1, 2, 3, 2, 2),
            16,
            &[1., 0.7, 0.3, 0.],
            &cond,
            Some(&cond),
            &[],
            &[],
            |count, split| {
                assert_eq!((count, split), (2, "guidance"));
                Ok(())
            },
        )
    };
    let mut guider = CFGGuider {
        cfg_scale: 2.0,
        sampler: SamplerKind::Res3s,
        cancel_flag: Some(&cancel),
        progress_cb: Some(&stop),
        ..Default::default()
    };
    let err = sample(&guider).err().expect("cancel after first step");
    assert!(err.is::<dinkster_hal::RequestCancelledError>());
    cancel.store(false, Ordering::Relaxed);
    guider.progress_cb = None;
    extern "C" fn cancelled() -> bool {
        true
    }
    let err = dinkster_hal::with_cancel_probe(Some(cancelled), || sample(&guider))
        .err()
        .expect("guidance ranks must observe host cancellation");
    assert!(err.is::<dinkster_hal::RequestCancelledError>());
    let result = sample(&guider)?;
    assert_eq!(result.final_video_latent.len(), 24);
    assert_eq!(result.final_audio_latent.len(), 32);
    Ok(())
}

#[test]
fn request_controls_use_only_granted_ranks_and_clear_on_partial_failure() -> Result<()> {
    let mut group = engine(2)?;
    group.family_kind = DiffusionFamilyKind::MiniMaxH3;
    group.media_desc = FamilyMediaDescriptor::minimax_h3_av();
    group.secondary_per_t = (2, 1);
    let cond = DiffusionConditioning::default();
    let mut sample = |cfg, controls: &[ControlSlotSpec]| {
        group.sample_f32(
            2,
            MultiGpuDiffusionMode::Auto,
            &CFGGuider { cfg_scale: cfg, sampler: SamplerKind::Euler, ..Default::default() },
            vec![0.4; 24],
            vec![-0.2; 32],
            DiffusionTensorShape::bcfhw(1, 2, 3, 2, 2),
            16,
            &[1., 0.],
            &cond,
            Some(&cond),
            &[],
            controls,
            |_, _| Ok(()),
        ).map(|out| out.final_video_latent)
    };
    let base = sample(1., &[])?;
    let slots = [ControlSlotSpec::default()];
    assert_ne!(sample(1., &slots)?, base);
    assert_eq!(sample(1., &[])?, base);
    assert!(sample(2., &slots).is_err());
    assert_eq!(sample(1., &[])?, base);
    Ok(())
}

#[test]
fn cached_av_peers_only_prepare_and_run_when_auto_has_parallel_work() -> Result<()> {
    let mut group = engine(4)?;
    group.family_kind = DiffusionFamilyKind::MiniMaxH3;
    group.media_desc = FamilyMediaDescriptor::minimax_h3_av();
    group.secondary_per_t = (2, 1);
    let cond = DiffusionConditioning::default();
    for (granted, length, warmup, cfg, peer) in [
        (4, 39, 1, 1.0, true),
        (4, 0, 0, 2.0, true),
        (2, 39, 1, 1.0, true),
        (1, 39, 1, 1.0, false),
        (2, 39, 3, 2.0, false),
        (2, 39, 4, 2.0, false),
        (2, 56, 0, 2.0, false),
        (2, 73, 0, 2.0, false),
        (2, 0, 0, 1.000002, true),
        (1, 0, 0, 1.000002, false),
        (2, 0, 0, 1.0000005, false),
        (2, 39, 2, 1.0, true),
    ] {
        let layers = (length > 0).then(|| {
            WindowPlanLayer::minimax_h3_real_frames(length, 22, ContextFuseKind::Pyramid, warmup, 5)
        });
        group.sample_f32(
            granted,
            MultiGpuDiffusionMode::Auto,
            &CFGGuider {
                cfg_scale: cfg,
                sampler: SamplerKind::ResMultistep,
                ..Default::default()
            },
            vec![0.4; 136],
            vec![-0.2; 184],
            DiffusionTensorShape::bcfhw(1, 2, 17, 2, 2),
            92,
            &[1., 0.7, 0.3, 0.],
            &cond,
            Some(&cond),
            layers.as_slice(),
            &[],
            |count, split| {
                assert_eq!(count, if peer { 2 } else { 1 });
                assert_eq!(split, if !peer { "single" } else if length > 0 { "window" } else { "guidance" });
                Ok(())
            },
        )?;
        group.workgroup.with_ranks(|ranks| {
            for (index, rank) in ranks.iter_mut().enumerate() {
                let probe = (rank.model.as_mut() as &mut dyn std::any::Any)
                    .downcast_mut::<Rank>()
                    .unwrap();
                let expected = index == 0 || (index == 1 && peer);
                assert_eq!(probe.preparations, usize::from(expected));
                assert_eq!(!probe.calls.is_empty(), expected);
                probe.preparations = 0;
                probe.calls.clear();
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn resident_and_borrowed_ranks_preserve_temporal_windows_and_carry() -> Result<()> {
    // Each window's conditioning is counted in the process's host pool, which other tests measure.
    let _device = dinkster_hal::device_test_guard();
    let mut resident = engine(2)?;
    resident.family_kind = DiffusionFamilyKind::MiniMaxH3;
    resident.media_desc = FamilyMediaDescriptor::minimax_h3_av();
    resident.secondary_per_t = (2, 1);
    let backend = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, usize::MAX)?;
    let rank = || Rank {
        index: 0,
        controlled: false,
        backend: backend.clone(),
        calls: Vec::new(),
        preparations: 0,
        start: 0,
        active: false,
        mesh: None,
    };
    let shape = DiffusionTensorShape {
        b: 1,
        c: 2,
        f: 17,
        h: 2,
        w: 2,
    };
    let guider = CFGGuider {
        cfg_scale: 2.0,
        sampler: SamplerKind::Res3s,
        ..Default::default()
    };
    // The prompt carries a reference image, which every window copies whole.
    let cond = DiffusionConditioning::default().with_h3_ext(H3UnifiedCondExt {
        h3_cond: H3Conditioning {
            refs: vec![crate::minimax_h3::H3RefBlock {
                video_latent: Some(vec![0.5; 96]),
                latent_h: 2,
                latent_w: 2,
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    });
    for (mode, warmup) in [
        (MultiGpuDiffusionMode::Guidance, 0),
        (MultiGpuDiffusionMode::Window, 1),
        (MultiGpuDiffusionMode::Auto, 1),
    ] {
        let layers = [WindowPlanLayer::minimax_h3_real_frames(
            39,
            22,
            ContextFuseKind::Pyramid,
            warmup,
            5,
        )];
        let run = |ranks: &mut [&mut dyn DiffusionModel]| {
            sample_diffusion_gang_borrowed_f32(
                ranks,
                mode,
                &guider,
                vec![0.4; 136],
                vec![-0.2; 184],
                shape,
                92,
                &[1., 0.7, 0.3, 0.],
                &cond,
                Some(&cond),
                &layers,
            )
        };
        let mut single = rank();
        let reference = run(&mut [&mut single])?;
        assert_eq!(single.calls.iter().any(|call| call.3), warmup > 0);
        let sampled = resident.sample_f32(
            2,
            mode,
            &guider,
            vec![0.4; 136],
            vec![-0.2; 184],
            shape,
            92,
            &[1., 0.7, 0.3, 0.],
            &cond,
            Some(&cond),
            &layers,
            &[],
            |_, _| Ok(()),
        )?;
        assert_eq!(sampled.final_video_latent, reference.final_video_latent);
        assert_eq!(sampled.final_audio_latent, reference.final_audio_latent);
        let (mut a, mut b) = (rank(), rank());
        let result = run(&mut [&mut a, &mut b])?;
        assert!(!single.active && !a.active && !b.active);
        assert!(!b.calls.is_empty());
        a.calls.extend(b.calls);
        a.calls.sort();
        single.calls.sort();
        assert!(
            a.calls == single.calls,
            "window dispatch changed in {mode:?}"
        );
        for (actual, expected) in [
            (result.final_video_latent, reference.final_video_latent),
            (result.final_audio_latent, reference.final_audio_latent),
        ] {
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| (a - b).abs() < 1e-5),
                "output changed in {mode:?}"
            );
        }
    }
    Ok(())
}
