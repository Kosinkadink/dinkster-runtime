use super::*;
use dinkster_nn::runtime_ext::ContextFuseKind;

const H3_HEADS: Option<usize> = Some(crate::minimax_h3::NUM_HEADS);

fn request(requested: &str, heads: Option<usize>, cfg: f32) -> RankRequest<'static> {
    RankRequest {
        requested: MultiGpuDiffusionMode::parse(requested).unwrap(),
        sequence_heads: heads,
        steps: 3,
        cfg,
        has_negative: true,
        windows: None,
        controlled: false,
    }
}

/// The split name, the rank count and the reason of a selection without budgets,
/// which takes the offered devices in their order.
fn chosen(
    request: &RankRequest<'_>,
    offered: usize,
    access: impl Fn(usize, usize) -> bool,
) -> (&'static str, usize, String) {
    let selection = select_ranks(request, offered, None, access).unwrap();
    assert!(selection.devices.iter().copied().eq(0..selection.ranks()));
    (selection.split(request.windows.is_some()), selection.ranks(), selection.reason())
}

/// The split name, the devices and the reason of a selection among devices that are
/// granted `budgets`, for a model that is 100 bytes whole.
fn placed(
    request: &RankRequest<'_>,
    budgets: &[usize],
    access: impl Fn(usize, usize) -> bool,
) -> (&'static str, Vec<usize>, String) {
    let granted = RankBudgets { granted: budgets, whole: 100 };
    let selection = select_ranks(request, budgets.len(), Some(granted), access).unwrap();
    (selection.split(request.windows.is_some()), selection.devices.clone(), selection.reason())
}

#[test]
fn a_sequence_split_runs_on_request_over_linked_ranks_that_share_the_heads() {
    let all = |_, _| true;
    let ulysses = request("sequence", H3_HEADS, 1.0);
    assert_eq!(chosen(&ulysses, 2, all), ("sequence", 2, String::new()));
    assert_eq!(
        chosen(&ulysses, 3, all),
        ("sequence", 2, "56 attention heads do not divide among 3 GPUs".into())
    );
    assert_eq!(chosen(&ulysses, 16, all), ("sequence", 8, "at most 8 GPUs work together".into()));
    assert_eq!(chosen(&request("sequence", Some(24), 1.0), 3, all).1, 3);
    // Ring partitions tokens, so it takes ranks that do not divide the heads.
    assert_eq!(chosen(&request("ring", H3_HEADS, 1.0), 3, all), ("ring", 3, String::new()));
    assert_eq!(chosen(&request("ring_fp8", H3_HEADS, 1.0), 3, all).0, "ring_fp8");
    assert_eq!(
        chosen(&request("sequence", Some(7), 1.0), 4, all),
        ("single", 1, "7 attention heads do not divide among 4 GPUs; each step needs one prediction".into())
    );

    // Device 3 cannot read device 0: the first three still form a group.
    let one_way = |a, b| (a, b) != (3, 0);
    assert_eq!(
        chosen(&request("ring", H3_HEADS, 1.0), 4, one_way),
        ("ring", 3, "GPU 3 has no usable direct link to the GPUs before it".into())
    );
    assert_eq!(chosen(&ulysses, 4, one_way).1, 2);
    // Device 0 cannot read device 1: no group forms, and CFG keeps its second GPU.
    let unlinked = |a, b| (a, b) != (0, 1);
    assert_eq!(
        chosen(&request("ring", H3_HEADS, 2.0), 4, unlinked),
        ("guidance", 2, "GPU 1 has no usable direct link to the GPUs before it; split CFG uses two GPUs".into())
    );
    assert_eq!(
        chosen(&ulysses, 2, unlinked),
        ("single", 1, "GPU 1 has no usable direct link to the GPUs before it; each step needs one prediction".into())
    );

    let controlled = RankRequest { controlled: true, ..request("ring", H3_HEADS, 2.0) };
    assert_eq!(
        chosen(&controlled, 2, all),
        ("guidance", 2, "sequence splitting does not support control latents".into())
    );
    assert_eq!(
        chosen(&request("ring", None, 3.5), 2, all),
        ("guidance", 2, "this model has no sequence split".into())
    );
    assert_eq!(
        chosen(&request("sequence", None, 1.0), 2, all),
        ("single", 1, "this model has no sequence split; each step needs one prediction".into())
    );
    assert_eq!(
        chosen(&request("ring", H3_HEADS, 2.0), 1, all),
        ("single", 1, "one GPU is available to this model".into())
    );
}

#[test]
fn automatic_selection_shares_windows_first_and_then_the_two_predictions_of_cfg() {
    let all = |_, _| true;
    for (offered, expected) in [
        (1, ("single", 1, "")),
        (2, ("guidance", 2, "")),
        (3, ("guidance", 2, "split CFG uses two GPUs")),
    ] {
        let (split, ranks, reason) = chosen(&request("auto", None, 2.0), offered, all);
        assert_eq!((split, ranks, reason.as_str()), expected);
    }
    assert_eq!(chosen(&request("auto", None, 1.0), 2, all), ("single", 1, "each step needs one prediction".into()));
    let unguided = RankRequest { has_negative: false, ..request("guidance", None, 2.0) };
    assert_eq!(chosen(&unguided, 2, all).1, 1);
    assert_eq!(
        chosen(&request("window", None, 2.0), 2, all),
        ("guidance", 2, "no context windows are set".into())
    );

    // 17 latent frames in windows of 39 real frames: two windows a step once the first
    // sequential step has run. A window of 56 or more real frames covers the clip.
    let plan = |length, sequential| {
        CompositeWindowPlan::compile(
            FamilyMediaDescriptor::minimax_h3_av(),
            DiffusionTensorShape::bcfhw(1, 2, 17, 2, 2).to_canonical_5d(DiffusionFamilyKind::MiniMaxH3),
            92,
            vec![WindowPlanLayer::minimax_h3_real_frames(length, 22, ContextFuseKind::Pyramid, sequential, 5)],
        )
        .unwrap()
    };
    let (two, sequential, whole) = (plan(39, 1), plan(39, 3), plan(56, 0));
    let windowed = |plan, requested, cfg| RankRequest { windows: Some(plan), ..request(requested, H3_HEADS, cfg) };
    assert_eq!(chosen(&windowed(&two, "auto", 1.0), 2, all), ("window", 2, String::new()));
    assert_eq!(
        chosen(&windowed(&two, "auto", 2.0), 4, all),
        ("window", 2, "no step has more than 2 context windows".into())
    );
    for plan in [&sequential, &whole] {
        assert_eq!(
            chosen(&windowed(plan, "auto", 2.0), 2, all),
            ("single", 1, "context windows run one at a time".into())
        );
    }
    for requested in ["guidance", "ring"] {
        assert_eq!(
            chosen(&windowed(&two, requested, 2.0), 2, all),
            ("window", 2, "context windows take precedence".into())
        );
    }

    // Sharing predictions or windows needs no link between the GPUs, with or without
    // a sequence split in the model.
    let apart = |_, _| false;
    for heads in [None, H3_HEADS] {
        assert_eq!(chosen(&request("auto", heads, 2.0), 2, apart), ("guidance", 2, String::new()));
    }
    assert_eq!(
        chosen(&request("ring", None, 2.0), 2, apart),
        ("guidance", 2, "this model has no sequence split".into())
    );
    assert_eq!(chosen(&windowed(&two, "auto", 1.0), 2, apart), ("window", 2, String::new()));
}

#[test]
fn the_devices_with_room_for_the_model_run_a_sample_whatever_order_they_are_offered_in() {
    let all = |_, _| true;
    // The whole model is 100 bytes on a device.
    let cfg = request("auto", H3_HEADS, 2.0);
    let ring = request("ring", H3_HEADS, 2.0);
    let ulysses = request("sequence", H3_HEADS, 2.0);
    let small = |device| format!("GPU {device}'s memory grant keeps too little of the model on it");
    for split in [&cfg, &ring] {
        let name = if split.requested.is_sequence() { "ring" } else { "guidance" };
        // Both hold the model, or neither does and they are granted alike.
        for budgets in [[400, 100], [100, 400], [50, 50]] {
            assert_eq!(placed(split, &budgets, all), (name, vec![0, 1], String::new()));
        }
        // One holds the model or is granted more: it runs alone, first or second.
        for (larger, less) in [(400, 99), (400, 50), (50, 49), (400, 0), (1, 0)] {
            assert_eq!(placed(split, &[larger, less], all), ("single", vec![0], small(1)));
            assert_eq!(placed(split, &[less, larger], all), ("single", vec![1], small(0)));
        }
        let nothing = RankBudgets { granted: &[0, 0], whole: 100 };
        let refused = select_ranks(split, 2, Some(nothing), all).unwrap_err().to_string();
        assert!(refused.contains("No offered device was granted memory"), "{refused}");
    }
    // A device between two with room is passed over, and the two still work together.
    assert_eq!(placed(&cfg, &[100, 50, 100], all), ("guidance", vec![0, 2], small(1)));
    assert_eq!(placed(&ring, &[100, 50, 100], all), ("ring", vec![0, 2], small(1)));
    assert_eq!(placed(&ring, &[100, 100, 50], all), ("ring", vec![0, 1], small(2)));
    assert_eq!(placed(&ring, &[50, 100, 100], all), ("ring", vec![1, 2], small(0)));
    // Ring needs a link between the devices it runs on, not with the one passed over.
    assert_eq!(placed(&ring, &[100, 50, 100], |a, b| a != 1 && b != 1).1, vec![0, 2]);
    assert_eq!(
        placed(&ring, &[100, 50, 100], |a, b| (a, b) != (2, 0)),
        (
            "guidance",
            vec![0, 2],
            format!("GPU 2 has no usable direct link to the GPUs before it; {}", small(1))
        )
    );
    // Work that would not use a device is not blamed on its budget, unless the budget
    // is why it runs on a later one.
    let one = request("auto", H3_HEADS, 1.0);
    assert_eq!(placed(&one, &[100, 5], all), ("single", vec![0], "each step needs one prediction".into()));
    assert_eq!(placed(&one, &[5, 100], all), ("single", vec![1], small(0)));
    assert_eq!(placed(&cfg, &[100, 100, 5], all), ("guidance", vec![0, 1], "split CFG uses two GPUs".into()));

    // Ulysses needs the whole model on every device it uses, and gives the second
    // GPU back to CFG without it.
    assert_eq!(placed(&ulysses, &[100, 400], all), ("sequence", vec![0, 1], String::new()));
    assert_eq!(placed(&ulysses, &[50, 50], all), ("guidance", vec![0, 1], small(0)));
    assert_eq!(placed(&ulysses, &[99, 400], all), ("single", vec![1], small(0)));
    assert_eq!(placed(&ulysses, &[400, 99], all), ("single", vec![0], small(1)));
    assert_eq!(placed(&ulysses, &[100, 99, 100], all), ("sequence", vec![0, 2], small(1)));
    assert_eq!(
        placed(&ulysses, &[100, 100, 99, 100], all),
        ("sequence", vec![0, 1], "56 attention heads do not divide among 3 GPUs".into())
    );

    // The same physical devices run the sample in every order they can be offered in.
    let grants = [[10usize, 40, 400], [400, 100, 99], [30, 30, 20], [0, 70, 100], [5, 0, 0]];
    let orders = [[0usize, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    // 33 latent frames in windows of 39 real frames are more windows a step than devices.
    let windows = CompositeWindowPlan::compile(
        FamilyMediaDescriptor::minimax_h3_av(),
        DiffusionTensorShape::bcfhw(1, 2, 33, 2, 2).to_canonical_5d(DiffusionFamilyKind::MiniMaxH3),
        92,
        vec![WindowPlanLayer::minimax_h3_real_frames(39, 22, ContextFuseKind::Pyramid, 0, 5)],
    )
    .unwrap();
    let windowed = RankRequest { windows: Some(&windows), ..request("auto", H3_HEADS, 1.0) };
    for split in [&windowed, &request("ring", H3_HEADS, 1.0)] {
        for physical in grants {
            let run_on = |order: [usize; 3]| {
                let offered = order.map(|device| physical[device]);
                let mut devices: Vec<_> =
                    placed(split, &offered, all).1.into_iter().map(|place| order[place]).collect();
                devices.sort_unstable();
                devices
            };
            let expected = run_on(orders[0]);
            assert!(orders.iter().all(|&order| run_on(order) == expected), "{physical:?}");
        }
    }
    assert_eq!(placed(&windowed, &[10, 40, 400], all).1, vec![2]);
    assert_eq!(placed(&windowed, &[400, 100, 99], all).1, vec![0, 1]);
    assert_eq!(placed(&windowed, &[30, 30, 20], all).1, vec![0, 1]);

    let short = RankBudgets { granted: &[100], whole: 100 };
    assert!(select_ranks(&cfg, 2, Some(short), all).is_err());
    assert!(select_ranks(&cfg, 0, None, all).is_err());
}

/// A reason names a device by its place in the offer, or by what the caller calls it.
#[test]
fn a_reason_names_the_device_as_its_caller_does() {
    let budgets = RankBudgets { granted: &[5, 100], whole: 100 };
    let selection = select_ranks(&request("auto", None, 2.0), 2, Some(budgets), |_, _| true).unwrap();
    assert_eq!(selection.reason(), "GPU 0's memory grant keeps too little of the model on it");
    let ordinals = [2, 3];
    assert_eq!(
        selection.reason_naming(|place| ordinals[place]),
        "GPU 2's memory grant keeps too little of the model on it"
    );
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
    backing: HostWeights,
    /// What the rank states of its host weights as a port. `None` states nothing.
    states: Option<fn(&Rank) -> Declared<HostWeights>>,
}

impl ManagedResources for Rank {
    fn declaration() -> Declaration {
        UnifiedMiniMaxH3Model::declaration()
    }
    fn host_weights(&self) -> Declared<HostWeights> {
        (self.states.unwrap())(self)
    }
    fn adapter_factors(&self) -> Declared<Option<Arc<dyn dinkster_hal::HostWeightOwner>>> {
        Declared::Present(None)
    }
    fn leave_workspace_idle(&mut self) -> Declared<()> {
        Declared::Present(())
    }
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
    fn managed(&self) -> Option<&dyn ManagedResources> {
        self.states.is_some().then_some(self as &dyn ManagedResources)
    }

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

    fn host_weight_owners(&self) -> HostWeights {
        self.backing.clone()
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
            backing: Vec::new(),
        states: None,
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

/// An admission counts a checkpoint's host weights through the owners the group names.
/// Ranks that share them are counted once. A rank that loaded with a copy of its own is
/// counted too, and is refused where the admission was made before the load.
#[test]
fn a_group_names_each_host_copy_its_ranks_hold_once_and_tells_a_second_copy_apart() -> Result<()> {
    let copy = || -> Arc<dyn dinkster_hal::HostWeightOwner> {
        dinkster_nn::shared_host::SharedHostWeights::new(&[64])
    };
    let (shared, own) = (copy(), copy());
    let named = |backing: [&HostWeights; 3]| -> Result<(usize, bool)> {
        let mut group = engine(3)?;
        group.workgroup.with_ranks(|ranks| {
            for (rank, owners) in ranks.iter_mut().zip(backing) {
                let model: &mut dyn std::any::Any = &mut *rank.model;
                model.downcast_mut::<Rank>().unwrap().backing = owners.clone();
            }
            Ok(())
        })?;
        let owners = group.workgroup.with_ranks(|ranks| Ok(distinct_backing(ranks)))?;
        Ok((owners.len(), group.ensure_one_backing().is_ok()))
    };
    let (one, two) = (vec![shared.clone()], vec![shared.clone(), own.clone()]);
    assert_eq!(named([&one, &one, &one])?, (1, true));
    assert_eq!(named([&two, &two, &two])?, (2, true));
    // The last rank holds a copy the others do not, beside or instead of the shared one.
    assert_eq!(named([&one, &one, &vec![own.clone()]])?, (2, false));
    assert_eq!(named([&one, &one, &two])?, (2, false));
    assert_eq!(named([&two, &two, &one])?, (2, false));
    // The same copies named in another order are the same backing.
    let reordered = vec![own.clone(), shared.clone()];
    assert_eq!(named([&two, &reordered, &two])?, (2, true));
    // A family that names no host weights has none to tell apart.
    assert_eq!(named([&vec![], &vec![], &vec![]])?, (0, true));

    assert!(same_backing(&two, &reordered) && same_backing(&reordered, &two));
    assert!(!same_backing(&two, &one) && !same_backing(&one, &two));
    assert!(!same_backing(&one, &vec![own]));
    Ok(())
}

/// A rank joins a managed group only if it holds what the family stated, as the ranks
/// the group was loaded with did. That it holds the group's host weights does not show
/// it: a rank can share them and state nothing, or state that it keeps none. A rank that
/// is refused is dropped and the group keeps the ranks it had.
#[test]
fn a_rank_joins_a_managed_group_only_if_it_holds_what_the_family_stated() -> Result<()> {
    let shared: HostWeights = vec![dinkster_nn::shared_host::SharedHostWeights::new(&[64])];
    let own: HostWeights = vec![dinkster_nn::shared_host::SharedHostWeights::new(&[64])];
    let mut group = engine(1)?;
    let mut join = |backing: &HostWeights, states: Option<fn(&Rank) -> Declared<HostWeights>>| {
        let backing = backing.clone();
        let holds_as_stated = crate::managed::holds_as_stated(DiffusionFamilyKind::MiniMaxH3)?;
        let joined = group.add_rank_sharing(shared.clone(), holds_as_stated, move || {
            Ok(Box::new(Rank {
                index: 1,
                controlled: false,
                backend: CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, usize::MAX)?,
                calls: Vec::new(),
                preparations: 0,
                start: 0,
                active: false,
                mesh: None,
                backing: backing.clone(),
                states,
            }))
        });
        anyhow::Ok((joined.map_err(|error| format!("{error:#}")), group.world_size()))
    };
    let holds: fn(&Rank) -> Declared<HostWeights> = |rank| Declared::Present(rank.backing.clone());
    let keeps_none: fn(&Rank) -> Declared<HostWeights> = |_| Declared::Absent("kept on the device");

    let (unstated, ranks) = join(&shared, None)?;
    assert!(unstated.unwrap_err().contains("its loaded model states nothing"));
    assert_eq!(ranks, 1);
    let (contradicted, ranks) = join(&shared, Some(keeps_none))?;
    assert!(contradicted.unwrap_err().contains("does not hold the host weights it declared"));
    assert_eq!(ranks, 1);
    let (copied, ranks) = join(&own, Some(holds))?;
    assert!(copied.unwrap_err().contains("did not reuse the admitted checkpoint backing"));
    assert_eq!(ranks, 1);

    let (joined, ranks) = join(&shared, Some(holds))?;
    joined.unwrap();
    assert_eq!(ranks, 2);

    // A family that states nothing is refused before a rank is built for it.
    let unported = crate::managed::holds_as_stated(DiffusionFamilyKind::Sd3).err().unwrap();
    assert!(unported.to_string().contains("has not been ported to managed execution"));
    Ok(())
}

/// What an admission counts and keeps for a group is what the group's owners hold. A
/// group runs under an admission made before its load only when that is every host byte
/// its ranks hold: a rank with a copy of its own is counted and kept through the group's
/// owners, and the group is refused where its admission counted the weights once.
#[test]
fn a_groups_owners_answer_for_every_host_byte_its_ranks_hold_and_a_group_with_more_is_refused(
) -> Result<()> {
    use std::sync::atomic::Ordering::Acquire;
    const MIB: usize = 1 << 20;
    // Host weights of a size each, so a sum says whose bytes are in it.
    let copy = |bytes: usize| -> Result<Arc<dyn dinkster_hal::HostWeightOwner>> {
        let weights = dinkster_nn::shared_host::SharedHostWeights::new(&[bytes]);
        let block = dinkster_hal::PinnedHostBuffer::alloc_huge_unpinned(bytes)?;
        weights.set_host_block(0, bytes, block);
        Ok(weights)
    };
    let (shared, own) = (copy(4 * MIB)?, copy(2 * MIB)?);
    let (shared_bytes, own_bytes) = (shared.held_host_bytes(), own.held_host_bytes());
    assert!(shared_bytes >= 4 * MIB && own_bytes >= 2 * MIB && shared_bytes > own_bytes);
    let (one, two) = (vec![shared.clone()], vec![shared.clone(), own.clone()]);
    let (alone, none) = (vec![own.clone()], HostWeights::new());

    // Each group, the bytes its ranks hold between them, and the first rank that holds
    // other host weights than rank zero.
    let both = shared_bytes + own_bytes;
    let groups: [(&str, [&HostWeights; 3], usize, Option<usize>); 7] = [
        ("every rank on the shared weights", [&one, &one, &one], shared_bytes, None),
        ("every rank on the same two owners", [&two, &two, &two], both, None),
        ("no rank with host weights", [&none, &none, &none], 0, None),
        ("the last rank on a copy of its own", [&one, &one, &alone], both, Some(2)),
        ("the last rank with a copy beside the shared weights", [&one, &one, &two], both, Some(2)),
        ("rank zero with a copy the others lack", [&two, &one, &one], both, Some(1)),
        ("rank zero alone on a copy of its own", [&alone, &one, &one], both, Some(1)),
    ];
    let mut wrong = Vec::new();
    for (what, backing, held, odd) in groups {
        let mut group = engine(3)?;
        group.workgroup.with_ranks(|ranks| {
            for (rank, owners) in ranks.iter_mut().zip(backing) {
                let model: &mut dyn std::any::Any = &mut *rank.model;
                model.downcast_mut::<Rank>().unwrap().backing = owners.clone();
            }
            Ok(())
        })?;
        // The list a group is given when its ranks have loaded.
        let owners = group.workgroup.with_ranks(|ranks| Ok(distinct_backing(ranks)))?;
        // An admission counts what it protects, each owner once, and keeps it while it
        // lives.
        let mut hold = dinkster_hal::HostWeightHold::default();
        let counted: usize = owners.iter().map(|owner| hold.protect(owner)).sum();
        let unkept = backing
            .iter()
            .flat_map(|rank| rank.iter())
            .filter(|owner| owner.admission_holds().load(Acquire) == 0)
            .count();
        drop(hold);
        if counted != held || unkept != 0 {
            wrong.push(format!(
                "{what}: its owners answer for {counted} of the {held} host bytes its ranks \
                 hold, and {unkept} of the ranks' owners are kept by no hold"
            ));
        }
        match (group.ensure_one_backing(), odd) {
            (Ok(()), None) => {}
            (Ok(()), Some(rank)) => wrong.push(format!(
                "{what}: runs under an admission that counted rank zero's host weights once, \
                 with other host weights on rank {rank}"
            )),
            (Err(refused), None) => wrong.push(format!("{what}: refused: {refused}")),
            (Err(refused), Some(rank)) => {
                if !refused.to_string().contains(&format!("Rank {rank} ")) {
                    wrong.push(format!("{what}: refused without naming rank {rank}: {refused}"));
                }
            }
        }
        // A refusal takes nothing from the weights the ranks hold.
        let after = shared.held_host_bytes() + own.held_host_bytes();
        if after != both {
            wrong.push(format!("{what}: left {after} of {both} host bytes"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    Ok(())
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
        backing: Vec::new(),
        states: None,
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
            &[0, 1],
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
            |count, split, reason| {
                assert_eq!((count, split, reason), (2, "guidance", ""));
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
            &[0, 1],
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
            |_, _, _| Ok(()),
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

/// The second rank of this group cannot take a control, which shows whether it ran.
#[test]
fn a_sample_runs_on_the_ranks_it_names_and_no_others() -> Result<()> {
    let mut group = engine(3)?;
    group.family_kind = DiffusionFamilyKind::MiniMaxH3;
    group.media_desc = FamilyMediaDescriptor::minimax_h3_av();
    group.secondary_per_t = (2, 1);
    let cond = DiffusionConditioning::default();
    let slots = [ControlSlotSpec::default()];
    let mut ran = |ranks: &[usize]| {
        let mut count = 0;
        group.sample_f32(
            ranks,
            MultiGpuDiffusionMode::Auto,
            &CFGGuider { cfg_scale: 2., sampler: SamplerKind::Euler, ..Default::default() },
            vec![0.4; 24],
            vec![-0.2; 32],
            DiffusionTensorShape::bcfhw(1, 2, 3, 2, 2),
            16,
            &[1., 0.],
            &cond,
            Some(&cond),
            &[],
            &slots,
            |ranks, _, _| {
                count = ranks;
                Ok(())
            },
        ).map(|_| count)
    };
    assert_eq!(ran(&[0, 2])?, 2);
    assert_eq!(ran(&[2, 0])?, 2);
    assert_eq!(ran(&[2])?, 1);
    for second in [&[0, 1][..], &[1], &[2, 1]] {
        let failed = ran(second).unwrap_err().to_string();
        assert!(failed.contains("control does not fit on the second rank"), "{failed}");
    }
    // Split CFG takes the first two of the ranks it is given.
    assert_eq!(ran(&[2, 0, 1])?, 2);
    for invalid in [&[][..], &[3], &[0, 0]] {
        assert!(ran(invalid).is_err());
    }
    Ok(())
}

#[test]
fn cached_av_peers_only_prepare_and_run_when_auto_has_parallel_work() -> Result<()> {
    // Each run's conditioning is counted in the process's host pool, which other tests measure.
    let _device = dinkster_hal::device_test_guard();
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
            &(0..granted).collect::<Vec<_>>(),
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
            |count, split, _| {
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
        backing: Vec::new(),
        states: None,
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
            &[0, 1],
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
            |_, _, _| Ok(()),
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
