use super::*;
use dinkster_nn::runtime_ext::ContextFuseKind;

const H3_HEADS: Option<usize> = Some(crate::minimax_h3::NUM_HEADS);

fn request(requested: &str, heads: Option<usize>, cfg: f32) -> RankRequest<'static> {
    RankRequest {
        requested: SamplingStrategy::parse(requested).unwrap(),
        sequence_heads: heads,
        share_rounding: None,
        steps: 3,
        cfg,
        has_negative: true,
        windows: None,
        controlled: false,
        splits_blocks: heads.is_some(),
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
fn required_splits_allow_streaming_but_never_substitute_another_method() {
    let forced = request("require:sequence", H3_HEADS, 3.0);
    let budgets = RankBudgets { granted: &[90, 70], whole: 100 };
    let linked = select_ranks(&forced, 2, Some(budgets), |_, _| true).unwrap();
    assert_eq!(linked.split(false), "sequence");
    assert_eq!(linked.devices, [0, 1]);
    let refused = select_ranks(&forced, 2, Some(budgets), |a, b| a < b).unwrap_err();
    assert!(refused.to_string().contains("direct link"));
    let zero = RankBudgets { granted: &[0, 100], whole: 100 };
    assert!(select_ranks(&forced, 2, Some(zero), |_, _| true).is_err());
    let three = request("exact:3:require:sequence", H3_HEADS, 3.0);
    let error = select_ranks(&three, 3, None, |_, _| true).unwrap_err();
    assert!(error.to_string().contains("56 attention heads"));
    let two = request("exact:2:require:ring", H3_HEADS, 3.0);
    assert_eq!(chosen(&two, 4, |_, _| true).1, 2);
    assert!(select_ranks(&two, 2, Some(zero), |_, _| true).is_err());
    assert_eq!(chosen(&request("exact:1:auto", None, 3.0), 2, |_, _| true).0, "single");
    for mode in ["require:guidance", "require:window", "require:ring_fp8"] {
        assert!(select_ranks(&request(mode, None, 1.0), 2, None, |_, _| true).is_err());
    }
}

/// `exact:N` fixes how many devices a sample runs on, not its split. A preferred split
/// that the grants rule out when the devices are chosen gives way to split CFG on that
/// many devices and says why, the selection fails when that many cannot run, and a
/// required split never gives way.
#[test]
fn an_exact_count_binds_the_devices_of_a_fallback_and_a_required_split_has_none() {
    let all = |_, _| true;
    let small = |device| format!("GPU {device}'s memory grant keeps too little of the model on it");
    let short = "the GPUs' memory grants together cannot hold the model's weights";
    let ran = |devices: &[usize], reason: &str| ("guidance", devices.to_vec(), reason.to_string());
    let refused = |strategy: &str, cfg, budgets: &[usize], linked: bool| {
        let granted = RankBudgets { granted: budgets, whole: 100 };
        let access = |_, _| linked;
        select_ranks(&request(strategy, H3_HEADS, cfg), budgets.len(), Some(granted), access)
            .map(|selection| selection.split(false))
            .unwrap_err()
            .to_string()
    };

    // Granted alike less than the model, a head split gives way as it does without a
    // count. Granted unequally, the count keeps the device a plain preference leaves out.
    assert_eq!(placed(&request("exact:2:sequence", H3_HEADS, 3.0), &[50, 50], all), ran(&[0, 1], &small(0)));
    // The lesser device gives the split up at either place.
    assert_eq!(placed(&request("exact:2:sequence", H3_HEADS, 3.0), &[50, 100], all), ran(&[0, 1], &small(0)));
    assert_eq!(placed(&request("exact:2:sequence", H3_HEADS, 3.0), &[100, 50], all), ran(&[0, 1], &small(1)));
    assert_eq!(
        placed(&request("sequence", H3_HEADS, 3.0), &[50, 100], all),
        ("single", vec![1], small(0))
    );
    for strategy in ["exact:2:weights", "exact:2:weights:2,1"] {
        let (split, devices, reason) = placed(&request(strategy, H3_HEADS, 3.0), &[40, 50], all);
        assert_eq!((split, devices), ("guidance", vec![0, 1]), "{strategy}");
        assert!(reason.starts_with(short), "{reason}");
    }

    // Of more devices than the count, the first that were granted memory run, in the
    // order offered, and a lesser one among them gives the head split up.
    let (split, devices, _) = placed(&request("exact:2:sequence", H3_HEADS, 3.0), &[100, 100, 50], all);
    assert_eq!((split, devices), ("sequence", vec![0, 1]));
    assert_eq!(
        placed(&request("exact:2:sequence", H3_HEADS, 3.0), &[100, 50, 100], all),
        ran(&[0, 1], &small(1))
    );

    // One prediction a step has nothing for a second device to run.
    for strategy in ["exact:2:sequence", "exact:2:weights"] {
        let alone = refused(strategy, 1.0, &[40, 50], true);
        assert!(alone.starts_with("Requested exactly 2 GPUs, but single uses 1"), "{alone}");
    }
    // A required split with a count fails with the reason, and runs when it can.
    let cut = refused("exact:2:require:weights", 3.0, &[40, 50], true);
    assert!(cut.starts_with("Cannot run required GPU strategy weights") && cut.contains(short), "{cut}");
    let unlinked = refused("exact:2:require:sequence", 3.0, &[50, 50], false);
    assert!(unlinked.starts_with("Cannot run required GPU strategy sequence"), "{unlinked}");
    assert_eq!(placed(&request("exact:2:require:sequence", H3_HEADS, 3.0), &[50, 50], all).0, "sequence");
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

    // A required Ring needs no link: every device with room takes part, and they all
    // exchange through host memory, which the reason says. A preference for Ring,
    // above, and a head split still need the link.
    let hosted = |place| {
        format!(
            "GPU {place} has no usable direct link to the GPUs before it, so every GPU of \
             Ring passes keys and values through host memory. Warning: this is slower than a \
             direct link and may be slower than one GPU"
        )
    };
    assert_eq!(chosen(&request("require:ring", H3_HEADS, 2.0), 4, unlinked), ("ring", 4, hosted(1)));
    assert_eq!(chosen(&request("require:ring_fp8", H3_HEADS, 1.0), 2, |_, _| false), ("ring_fp8", 2, hosted(1)));
    let partly = select_ranks(&request("require:ring", H3_HEADS, 1.0), 4, None, one_way).unwrap();
    assert_eq!((partly.devices.len(), partly.through_host), (4, Some(3)));
    assert_eq!(partly.mode, MultiGpuDiffusionMode::Ring { fp8: false, through_host: true });
    assert_eq!(chosen(&request("require:ring", H3_HEADS, 1.0), 4, all), ("ring", 4, String::new()));
    // Linked devices, and every preference, exchange over their links.
    for (strategy, access) in [("require:ring", true), ("ring", true), ("ring", false)] {
        let linked = select_ranks(&request(strategy, H3_HEADS, 1.0), 2, None, |_, _| access).unwrap();
        assert_ne!(linked.mode, MultiGpuDiffusionMode::Ring { fp8: false, through_host: true }, "{strategy}");
    }
    let granted = RankBudgets { granted: &[0, 40, 90], whole: 100 };
    let some = select_ranks(&request("require:ring", H3_HEADS, 1.0), 3, Some(granted), |_, _| false).unwrap();
    assert_eq!((some.devices.clone(), some.through_host), (vec![1, 2], Some(2)));
    assert_eq!(some.reason(), format!("GPU 0's memory grant keeps too little of the model on it; {}", hosted(2)));
    let refused = select_ranks(&request("require:sequence", H3_HEADS, 1.0), 2, None, unlinked).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "Cannot run required GPU strategy sequence: GPU 1 has no usable direct link to the GPUs before it"
    );

    // A checkpoint whose ranks would each round on a scale of their own gets no sequence
    // split, whatever the devices: a preference runs what the sample otherwise would and
    // says why, and a requirement fails. Its other splits are as any checkpoint's.
    let rounding = |kind, split, cfg| RankRequest {
        share_rounding: Some(kind),
        ..request(split, H3_HEADS, cfg)
    };
    let refused = |split, cfg| rounding(ShareRounding::Refused, split, cfg);
    let rounds = "this checkpoint's FP8 layers round activations by the tokens a GPU holds, \
                  which a sequence split would change";
    assert_eq!(
        chosen(&refused("sequence", 1.0), 2, all),
        ("single", 1, format!("{rounds}; each step needs one prediction"))
    );
    assert_eq!(
        chosen(&refused("ring", 2.0), 4, unlinked),
        ("guidance", 2, format!("{rounds}; split CFG uses two GPUs"))
    );
    let required = select_ranks(&refused("require:sequence", 1.0), 2, None, all).unwrap_err();
    assert_eq!(required.to_string(), format!("Cannot run required GPU strategy sequence: {rounds}"));
    assert_eq!(chosen(&refused("guidance", 2.0), 2, all), ("guidance", 2, String::new()));

    // A model whose head split is known from decoded samples runs it on request, preferred
    // or required, and says what the ranks do, beside whatever limits the devices. Ring
    // is refused it as above, and nothing is said of a split that is not a sequence split.
    let shown = |split, cfg| rounding(ShareRounding::HeadSplitReported, split, cfg);
    let notice = "each GPU scales this checkpoint's FP8 activations by the tokens it holds, \
                  so the output can differ from the one-GPU output, most at few steps";
    assert_eq!(chosen(&shown("sequence", 1.0), 2, all), ("sequence", 2, notice.into()));
    assert_eq!(chosen(&shown("require:sequence", 1.0), 2, all), ("sequence", 2, notice.into()));
    assert_eq!(
        chosen(&shown("sequence", 1.0), 3, all),
        ("sequence", 2, format!("56 attention heads do not divide among 3 GPUs; {notice}"))
    );
    assert_eq!(
        chosen(&shown("ring", 1.0), 2, all),
        ("single", 1, format!("{rounds}; each step needs one prediction"))
    );
    let required = select_ranks(&shown("require:ring", 1.0), 2, None, all).unwrap_err();
    assert_eq!(required.to_string(), format!("Cannot run required GPU strategy ring: {rounds}"));
    // Host memory is no way around the rounding: without links it is refused the same.
    let required = select_ranks(&shown("require:ring", 1.0), 2, None, unlinked).unwrap_err();
    assert_eq!(required.to_string(), format!("Cannot run required GPU strategy ring: {rounds}"));
    assert_eq!(
        chosen(&shown("sequence", 1.0), 2, unlinked),
        ("single", 1, "GPU 1 has no usable direct link to the GPUs before it; each step needs one prediction".into())
    );
    assert_eq!(chosen(&shown("guidance", 2.0), 2, all), ("guidance", 2, String::new()));
    assert_eq!(chosen(&shown("auto", 2.0), 2, all), ("guidance", 2, String::new()));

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
        let name = if split.requested.mode.is_sequence() { "ring" } else { "guidance" };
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
    // Without a link no grant lets it run, so the link is the reason when both stand in
    // the way, as it is for the sampler, which selects without budgets.
    let unlinked = "GPU 1 has no usable direct link to the GPUs before it";
    assert_eq!(placed(&ulysses, &[50, 50], |_, _| false), ("guidance", vec![0, 1], unlinked.into()));
    assert_eq!(chosen(&ulysses, 2, |_, _| false), ("guidance", 2, unlinked.into()));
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
    /// The head and ring degrees of its last sequence split, whether keys and values
    /// went as FP8, and whether through host memory.
    mesh: Option<(usize, usize, bool, bool)>,
    backing: HostWeights,
    /// What the rank states of its host weights as a port. `None` states nothing.
    states: Option<fn(&Rank) -> Declared<HostWeights>>,
    blocks: Option<Blocks>,
}

/// The blocks a rank splits with others: what they take on a device, what its device
/// has, and what a pass needs beside them, which a split learns only by running one.
struct Blocks {
    bytes: Vec<usize>,
    window: Option<std::ops::Range<usize>>,
    device: usize,
    pass: usize,
    /// What a pass of the unconditional prediction needs beside the blocks, when that is
    /// not what the conditional one needs.
    unconditional_pass: Option<usize>,
    parked: bool,
    /// The blocks of every pass the rank ran, and how often its window was set.
    ran: Vec<std::ops::Range<usize>>,
    windows_set: usize,
    hidden: Vec<f32>,
}

impl Blocks {
    fn on(device: usize, pass: usize) -> Self {
        Self {
            bytes: vec![10; 8],
            window: None,
            device,
            pass,
            unconditional_pass: None,
            parked: false,
            ran: Vec::new(),
            windows_set: 0,
            hidden: Vec::new(),
        }
    }

    fn embed(video: &[f32], audio: &[f32], sigma: f32, cond: &DiffusionConditioning) -> Vec<f32> {
        let lane = if cond.is_uncond_lane { -0.3 } else { 0.2 };
        video.iter().chain(audio).map(|x| x * sigma + lane).collect()
    }

    /// Blocks do not commute, so a pass that ran them out of order shows.
    fn run(hidden: &mut [f32], block: usize) {
        for value in hidden {
            *value = *value * 0.75 + block as f32 * 0.125;
        }
    }

    fn refused(
        &self,
        window: &std::ops::Range<usize>,
        cond: &DiffusionConditioning,
    ) -> Option<dinkster_nn::BlockWindowDoesNotFit> {
        let needed_bytes: usize = self.bytes[window.clone()].iter().sum();
        let pass = self.unconditional_pass.filter(|_| cond.is_uncond_lane).unwrap_or(self.pass);
        (needed_bytes + pass > self.device).then(|| dinkster_nn::BlockWindowDoesNotFit {
            start: window.start,
            end: window.end,
            needed_bytes,
            available_bytes: self.device - pass,
        })
    }
}

impl BlockStage for Rank {
    fn block_split_refused(&self) -> Option<BlockSplitRefused> {
        self.controlled.then_some(BlockSplitRefused::Controls)
    }
    fn block_device_bytes(&self) -> Vec<usize> {
        self.blocks.as_ref().unwrap().bytes.clone()
    }
    fn block_window(&self) -> Option<std::ops::Range<usize>> {
        self.blocks.as_ref().unwrap().window.clone()
    }
    fn set_block_window(&mut self, window: Option<std::ops::Range<usize>>) -> Result<()> {
        let blocks = self.blocks.as_mut().unwrap();
        blocks.windows_set += usize::from(blocks.window != window);
        blocks.window = window;
        Ok(())
    }
    fn block_room_bytes(&self) -> usize {
        self.blocks.as_ref().unwrap().device
    }
}

struct RankStages<'a>(Vec<&'a mut Rank>);

impl BlockRanks for RankStages<'_> {
    fn stages(&self) -> usize {
        self.0.len()
    }
    fn model(&mut self, stage: usize) -> &mut dyn DiffusionModel {
        &mut *self.0[stage]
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
        let rank = &mut *self.0[stage];
        let backend = rank.backend.clone();
        let blocks = rank.blocks.as_mut().unwrap();
        assert!(!blocks.parked, "a parked rank ran a pass");
        let window = blocks.window.clone().context("a stage ran without a window")?;
        if let Some(refused) = blocks.refused(&window, cond) {
            return Err(refused.into());
        }
        let dinkster_nn::BlockSpan { receive, hand_on } = span;
        assert_eq!(receive.is_none(), window.start == 0);
        assert_eq!(hand_on.is_none(), window.end == blocks.bytes.len());
        let bytes = (video.len() + audio.len()) * size_of::<f32>();
        match receive {
            None => blocks.hidden = Blocks::embed(video, audio, sigma, cond),
            Some(receive) => {
                blocks.hidden = vec![f32::NAN; video.len() + audio.len()];
                let into = dinkster_nn::CarriedBuf { ptr: blocks.hidden.as_mut_ptr().cast(), bytes };
                receive(&backend, &[into])?;
            }
        }
        for block in window.clone() {
            Blocks::run(&mut blocks.hidden, block);
        }
        blocks.ran.push(window);
        match hand_on {
            Some(hand_on) => {
                let from = dinkster_nn::CarriedBuf { ptr: blocks.hidden.as_mut_ptr().cast(), bytes };
                hand_on(&backend, &[from])?;
                Ok(None)
            }
            None => {
                let (video, audio) = blocks.hidden.split_at(video.len());
                Ok(Some((video.to_vec(), audio.to_vec())))
            }
        }
    }
    fn idle(&mut self, _: usize) {}
}

/// The kind of control the sequence split of a `Rank` runs with.
const JOINS_CHANNELS: &str = "joins channels";

impl ManagedResources for Rank {
    fn declaration() -> Declaration {
        UnifiedMiniMaxH3Model::declaration()
    }
    fn host_weights(&self) -> Declared<HostWeights> {
        (self.states.unwrap())(self)
    }
    fn adapter_factors(&self) -> Declared<Vec<Arc<dyn dinkster_hal::HostWeightOwner>>> {
        Declared::Present(Vec::new())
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
        self.blocks.as_ref().is_some_and(|blocks| blocks.parked)
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.blocks.as_mut().unwrap().parked = true;
        Ok(0)
    }
    fn resume_on_gpu(&mut self, _: usize) -> Result<usize> {
        let blocks = self.blocks.as_mut().unwrap();
        let all = 0..blocks.bytes.len();
        let conditional = DiffusionConditioning::default();
        if let Some(refused) = blocks.refused(&blocks.window.clone().unwrap_or(all), &conditional) {
            return Err(refused.into());
        }
        blocks.parked = false;
        Ok(0)
    }
}

impl DiffusionModel for Rank {
    fn managed(&self) -> Option<&dyn ManagedResources> {
        self.states.is_some().then_some(self as &dyn ManagedResources)
    }

    fn block_stage(&mut self) -> Option<&mut dyn BlockStage> {
        match self.blocks {
            Some(_) => Some(self),
            None => None,
        }
    }

    fn block_ranks<'a>(
        &'a mut self,
        peers: &'a mut [&mut dyn DiffusionModel],
        _: DiffusionTensorShape,
        _: usize,
    ) -> Result<Box<dyn BlockRanks + 'a>> {
        Ok(Box::new(RankStages(block_split::ranks_of_one_family(self, peers)?)))
    }

    fn set_active_sample_sigmas(&mut self, _: &[f32], _: &[f32]) {
        assert!(!self.active, "previous sample still holds scratch");
        self.preparations += 1;
        self.active = true;
    }

    fn leave_workspace_idle(&mut self) {
        self.active = false;
    }

    fn sequence_split_takes(&self, control: &ControlSlotSpec) -> bool {
        control.kind_override.as_deref() == Some(JOINS_CHANNELS)
    }

    fn sequence_velocity<'a>(
        &'a mut self,
        peers: &'a mut [&mut dyn DiffusionModel],
        config: dinkster_nn::Usp2dConfig,
        shape: DiffusionTensorShape,
        aud_t: usize,
        _: &[&DiffusionConditioning],
    ) -> Result<Box<SequenceVelocity<'a>>> {
        self.mesh = Some((config.ulysses_degree, config.ring_degree, config.p2p_fp8, config.through_host));
        let [peer] = peers else {
            bail!("expected two ranks")
        };
        let exchange = if config.ring_degree > 1 { "ring" } else { "ulysses" };
        Ok(Box::new(move |video, audio, sigma, cond| {
            // A model settles the attention of each pass before its ranks start.
            dinkster_nn::current_attention_step_context().for_exchange(1, video.len(), exchange, &[])?;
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
        if let Some(blocks) = &mut self.blocks {
            assert!(!blocks.parked && blocks.window.is_none(), "a whole pass ran under a block window");
            let mut hidden = Blocks::embed(video, audio, sigma, cond);
            for block in 0..blocks.bytes.len() {
                Blocks::run(&mut hidden, block);
            }
            blocks.ran.push(0..blocks.bytes.len());
            let (video, audio) = hidden.split_at(video.len());
            return Ok((video.to_vec(), audio.to_vec()));
        }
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
            blocks: None,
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
        sequence_heads: None,
        share_rounding: None,
        media_desc: FamilyMediaDescriptor::flux_mmdit(),
        in_channels: 2,
        out_channels: 2,
        secondary_per_t: (0, 0),
        context_dim: 1,
        patch_size: 1,
        block_cut: None,
        block_ranges: None,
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
            blocks: None,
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

#[test]
fn guidance_preserves_both_streams_on_one_and_two_workers() -> Result<()> {
    let shape = DiffusionTensorShape::bcfhw(1, 2, 3, 2, 2);
    let cond = DiffusionConditioning::default();
    for workers in [1, 2] {
        let mut group = engine(workers)?;
        group.family_kind = DiffusionFamilyKind::MiniMaxH3;
        group.sequence_heads = H3_HEADS;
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
            blocks: None,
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
    assert_eq!(first.mesh, Some((2, 1, false, false)));
    for (name, fp8) in [("ring", false), ("ring_fp8", true)] {
        run(&mut [&mut first, &mut second], MultiGpuDiffusionMode::parse(name)?)?;
        assert_eq!(first.mesh, Some((1, 2, fp8, false)));
    }
    // Borrowed models have no engine that gives them their other blocks back.
    let refused = run(&mut [&mut first, &mut second], MultiGpuDiffusionMode::Blocks).err();
    assert!(refused.is_some_and(|error| format!("{error:#}").contains("weights split")));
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
            None,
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
            |ranks, split, reason| {
                assert_eq!((ranks, split, reason), (&[0, 1][..], "guidance", ""));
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
    group.sequence_heads = H3_HEADS;
    group.media_desc = FamilyMediaDescriptor::minimax_h3_av();
    group.secondary_per_t = (2, 1);
    let cond = DiffusionConditioning::default();
    let mut sample = |cfg, controls: &[ControlSlotSpec]| {
        group.sample_f32(
            &[0, 1],
            None,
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

/// A control stops a requested sequence split unless the model's split runs with it. The
/// ranks of this group have no link between them, so no split runs here: the reason a
/// sample gives for running on one rank says which check stopped it.
#[test]
fn a_sequence_split_runs_with_the_controls_its_model_takes_and_no_others() -> Result<()> {
    let mut group = engine(2)?;
    group.family_kind = DiffusionFamilyKind::MiniMaxH3;
    group.sequence_heads = H3_HEADS;
    group.media_desc = FamilyMediaDescriptor::minimax_h3_av();
    group.secondary_per_t = (2, 1);
    let cond = DiffusionConditioning::default();
    let mut chosen = |controls: &[ControlSlotSpec]| {
        let mut chosen = None;
        let _ = group.sample_f32(
            &[0, 1],
            None,
            MultiGpuDiffusionMode::Sequence,
            &CFGGuider { cfg_scale: 1., sampler: SamplerKind::Euler, ..Default::default() },
            vec![0.4; 24],
            vec![-0.2; 32],
            DiffusionTensorShape::bcfhw(1, 2, 3, 2, 2),
            16,
            &[1., 0.],
            &cond,
            None,
            &[],
            controls,
            |ranks, split, reason| {
                chosen = Some((ranks.len(), split.to_string(), reason.to_string()));
                Ok(())
            },
        );
        chosen.expect("the sample was dispatched")
    };
    let joins = ControlSlotSpec { kind_override: Some(JOINS_CHANNELS.into()), ..Default::default() };
    let unlinked = "GPU 1 has no usable direct link to the GPUs before it";
    assert!(chosen(&[]).2.starts_with(unlinked));
    assert!(chosen(&[joins.clone()]).2.starts_with(unlinked));
    let (ranks, split, reason) = chosen(&[joins, ControlSlotSpec::default()]);
    assert_eq!((ranks, split.as_str()), (1, "single"));
    assert!(reason.starts_with("sequence splitting does not support control latents"), "{reason}");
    Ok(())
}

/// A call whose devices were chosen from budgets samples what that choice was, on the
/// ranks it chose. The ranks compute in host memory, which has no direct link: a head
/// split the budgets allow is tried and declined for the link, and one they do not allow
/// is declined for the budget and never tried.
#[test]
fn a_sample_under_budgets_runs_the_split_and_the_ranks_its_plan_chose() -> Result<()> {
    let group = |workers| -> Result<UniversalMultiGpuEngine> {
        let mut group = engine(workers)?;
        group.family_kind = DiffusionFamilyKind::MiniMaxH3;
        group.sequence_heads = H3_HEADS;
        group.media_desc = FamilyMediaDescriptor::minimax_h3_av();
        group.secondary_per_t = (2, 1);
        Ok(group)
    };
    let (mut pair, mut three) = (group(2)?, group(3)?);
    let cond = DiffusionConditioning::default();
    // What a sample reported, with the places of the ranks that run among those it was
    // handed, and how many predictions each rank ran, by its index.
    type Engine = UniversalMultiGpuEngine;
    let sample = |group: &mut Engine, ranks: &[usize], granted: Option<&[usize]>, strategy: &str| {
        let mut told = Vec::new();
        let result = group.sample_f32(
            ranks,
            granted.map(|granted| RankBudgets { granted, whole: 100 }),
            SamplingStrategy::parse(strategy)?,
            &CFGGuider { cfg_scale: 2., sampler: SamplerKind::Euler, ..Default::default() },
            vec![0.4; 24],
            vec![-0.2; 32],
            DiffusionTensorShape::bcfhw(1, 2, 3, 2, 2),
            16,
            &[1., 0.],
            &cond,
            Some(&cond),
            &[],
            &[],
            |ranks, split, reason| {
                told.push((ranks.to_vec(), split.to_string(), reason.to_string()));
                Ok(())
            },
        );
        let ran = group.workgroup.with_ranks(|ranks| {
            Ok(ranks
                .iter_mut()
                .map(|rank| {
                    let model: &mut dyn std::any::Any = &mut *rank.model;
                    std::mem::take(&mut model.downcast_mut::<Rank>().unwrap().calls).len()
                })
                .collect::<Vec<_>>())
        })?;
        result.map(|_| (told, ran))
    };
    let mut sampled = |ranks: &[usize], granted: Option<&[usize]>, strategy: &str| {
        sample(&mut pair, ranks, granted, strategy)
    };
    let small = |device| format!("GPU {device}'s memory grant keeps too little of the model on it");
    let unlinked = "GPU 1 has no usable direct link to the GPUs before it";
    let told = |ranks: &[usize], split: &str, reason: &str| vec![(ranks.to_vec(), split.to_string(), reason.to_string())];

    // Granted alike less than the model, a preferred head split gives way to split CFG
    // for the grants, as its plan said. Granted the whole model, it is tried.
    let (reported, ran) = sampled(&[0, 1], Some(&[50, 50]), "sequence")?;
    assert_eq!((reported, ran), (told(&[0, 1], "guidance", &small(0)), vec![1, 1]));
    let (reported, _) = sampled(&[0, 1], Some(&[100, 100]), "sequence")?;
    assert_eq!(reported, told(&[0, 1], "guidance", unlinked));
    // An exact count is a number of devices: the head split gives way the same, and the
    // device a preference without a count would leave out for its grant runs too.
    for (granted, less) in [([50, 50], 0), ([50, 100], 0), ([100, 50], 1)] {
        let (reported, ran) = sampled(&[0, 1], Some(&granted), "exact:2:sequence")?;
        assert_eq!((reported, ran), (told(&[0, 1], "guidance", &small(less)), vec![1, 1]), "{granted:?}");
    }
    let (reported, ran) = sampled(&[0, 1], Some(&[50, 100]), "sequence")?;
    assert_eq!((reported, ran), (told(&[1], "single", &small(0)), vec![0, 2]));
    // A required head split and a call with no budgets are tried whatever is granted.
    let refused = sampled(&[0, 1], Some(&[50, 50]), "require:sequence").unwrap_err().to_string();
    assert!(refused.contains(unlinked), "{refused}");
    let (reported, _) = sampled(&[0, 1], None, "sequence")?;
    assert_eq!(reported, told(&[0, 1], "guidance", unlinked));

    // The rank that is granted less is left out, whichever place it was named at, and
    // the other runs both predictions.
    for (ranks, granted, alone) in [([0, 1], [50, 100], 1), ([0, 1], [100, 50], 0), ([1, 0], [50, 100], 0)] {
        let (reported, ran) = sampled(&ranks, Some(&granted), "auto")?;
        let left_out = usize::from(granted[0] == 100);
        assert_eq!(reported, told(&[1 - left_out], "single", &small(left_out)), "{ranks:?} {granted:?}");
        let mut expected = vec![0, 0];
        expected[alone] = 2;
        assert_eq!(ran, expected, "{ranks:?} {granted:?}");
    }
    // Without budgets both run one each, as before.
    assert_eq!(sampled(&[0, 1], None, "auto")?, (told(&[0, 1], "guidance", ""), vec![1, 1]));

    // Of three ranks the two that are granted the model run one prediction each, also
    // when the one left out is named between them.
    let (reported, ran) = sample(&mut three, &[0, 1, 2], Some(&[50, 100, 100]), "auto")?;
    assert_eq!((reported, ran), (told(&[1, 2], "guidance", &small(0)), vec![0, 1, 1]));
    let (reported, ran) = sample(&mut three, &[2, 0, 1], Some(&[100, 50, 100]), "auto")?;
    assert_eq!((reported, ran), (told(&[0, 2], "guidance", &small(1)), vec![0, 1, 1]));
    Ok(())
}

/// A sample that names an attention method without a schedule is told, when its
/// sequence split has run, what the split's exchanges ran for the method. The ranks
/// compute in host memory, which has no direct link, so a required Ring runs them.
#[test]
fn a_sequence_split_tells_a_sample_what_it_ran_for_the_method_the_sample_names() -> Result<()> {
    use dinkster_nn::{AttentionOptions, AttentionPrecisionPolicy as Method};
    let mut group = engine(2)?;
    group.family_kind = DiffusionFamilyKind::MiniMaxH3;
    group.sequence_heads = H3_HEADS;
    group.media_desc = FamilyMediaDescriptor::minimax_h3_av();
    group.secondary_per_t = (2, 1);
    let cond = DiffusionConditioning::default();
    // What a sample that names `method`, for sequences of at least `least` tokens, reports.
    let mut told = |method: Method, least: u32| -> Result<Vec<String>> {
        let mut told = Vec::new();
        let options = AttentionOptions { min_tokens: least, ..AttentionOptions::from_policy(method) };
        let guider = CFGGuider {
            cfg_scale: 2.,
            sampler: SamplerKind::Euler,
            attention_policy: method,
            attention_options: Some(options),
            ..Default::default()
        };
        group.sample_f32(
            &[0, 1],
            None,
            SamplingStrategy::parse("require:ring")?,
            &guider,
            vec![0.4; 24],
            vec![-0.2; 32],
            DiffusionTensorShape::bcfhw(1, 2, 3, 2, 2),
            16,
            &[1., 0.5, 0.],
            &cond,
            Some(&cond),
            &[],
            &[],
            |ranks, split, reason| {
                told.push(format!("{} {split}: {reason}", ranks.len()));
                Ok(())
            },
        )?;
        Ok(told)
    };
    let ring = "2 ring: GPU 1 has no usable direct link to the GPUs before it, so every GPU of Ring \
                passes keys and values through host memory. Warning: this is slower than a direct \
                link and may be slower than one GPU";
    // Exact attention by request says nothing more.
    assert_eq!(told(Method::AutoExact, 0)?, [ring]);
    assert_eq!(told(Method::CkInt8, 0)?, [ring.to_string(), format!("{ring}; ck_int8 attention ran in ring")]);
    let short = "ck_int8 attention gave way to exact attention in ring: Sequence is below the \
                 quantized attention threshold";
    assert_eq!(told(Method::CkInt8, 1 << 20)?, [ring.to_string(), format!("{ring}; {short}")]);
    // The ranks were told to pass keys and values through host memory.
    let mesh = group.workgroup.with_ranks(|ranks| {
        let model: &mut dyn std::any::Any = &mut *ranks[0].model;
        Ok(model.downcast_mut::<Rank>().unwrap().mesh)
    })?;
    assert_eq!(mesh, Some((1, 2, false, true)));
    Ok(())
}

/// The second rank of this group cannot take a control, which shows whether it ran.
#[test]
fn a_sample_runs_on_the_ranks_it_names_and_no_others() -> Result<()> {
    let mut group = engine(3)?;
    group.family_kind = DiffusionFamilyKind::MiniMaxH3;
    group.sequence_heads = H3_HEADS;
    group.media_desc = FamilyMediaDescriptor::minimax_h3_av();
    group.secondary_per_t = (2, 1);
    let cond = DiffusionConditioning::default();
    let slots = [ControlSlotSpec::default()];
    let mut ran = |ranks: &[usize]| {
        let mut count = 0;
        group.sample_f32(
            ranks,
            None,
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
                count = ranks.len();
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
    group.sequence_heads = H3_HEADS;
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
            None,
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
                assert_eq!(count.len(), if peer { 2 } else { 1 });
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
    resident.sequence_heads = H3_HEADS;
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
            blocks: None,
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
            None,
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

/// A group whose ranks split eight blocks of ten bytes: rank `r` computes in host memory
/// that has `devices[r].0` bytes for it, of which a pass takes `devices[r].1` beside blocks.
fn block_group(devices: &[(usize, usize)]) -> Result<UniversalMultiGpuEngine> {
    let mut group = engine(devices.len())?;
    group.family_kind = DiffusionFamilyKind::MiniMaxH3;
    group.media_desc = FamilyMediaDescriptor::minimax_h3_av();
    group.secondary_per_t = (2, 1);
    group.workgroup.with_ranks(|ranks| {
        for (rank, &(device, pass)) in ranks.iter_mut().zip(devices) {
            let model: &mut dyn std::any::Any = &mut *rank.model;
            let rank = model.downcast_mut::<Rank>().unwrap();
            rank.blocks = Some(Blocks::on(device, pass));
        }
        Ok(())
    })?;
    Ok(group)
}

/// What a sample of a block group returned, what it reported, and the ranges it left.
type BlockSample = (Result<Vec<f32>>, Vec<(usize, String, String)>, Option<Vec<usize>>);

fn block_sample(group: &mut UniversalMultiGpuEngine, strategy: &str, controls: &[ControlSlotSpec]) -> BlockSample {
    let cond = DiffusionConditioning::default();
    let mut reported = Vec::new();
    let granted: Vec<usize> = (0..group.world_size()).collect();
    let sampled = group.sample_f32(
        &granted,
        None,
        SamplingStrategy::parse(strategy).unwrap(),
        &CFGGuider { cfg_scale: 2.0, sampler: SamplerKind::Euler, ..Default::default() },
        vec![0.4; 24],
        vec![-0.2; 32],
        DiffusionTensorShape::bcfhw(1, 2, 3, 2, 2),
        16,
        &[1., 0.6, 0.],
        &cond,
        Some(&cond),
        &[],
        controls,
        |ranks, split, reason| {
            reported.push((ranks.len(), split.to_string(), reason.to_string()));
            Ok(())
        },
    );
    let ranges = group.block_ranges().map(|ranges| {
        assert_eq!(ranges.ordinals, vec![0; ranges.bounds.len() - 1]);
        ranges.bounds.clone()
    });
    (sampled.map(|out| [out.final_video_latent, out.final_audio_latent].concat()), reported, ranges)
}

/// What each rank of a block group holds: its window, whether it left its device, the
/// passes it ran and how often its window changed.
fn block_ranks_of(
    group: &mut UniversalMultiGpuEngine,
) -> Vec<(Option<std::ops::Range<usize>>, bool, Vec<std::ops::Range<usize>>, usize)> {
    group
        .workgroup
        .with_ranks(|ranks| {
            Ok(ranks
                .iter_mut()
                .map(|rank| {
                    let model: &mut dyn std::any::Any = &mut *rank.model;
                    let blocks = model.downcast_mut::<Rank>().unwrap().blocks.as_mut().unwrap();
                    let ran = std::mem::take(&mut blocks.ran);
                    (blocks.window.clone(), blocks.parked, ran, blocks.windows_set)
                })
                .collect())
        })
        .unwrap()
}

fn reported(ranks: usize, split: &str, reason: &str) -> Vec<(usize, String, String)> {
    vec![(ranks, split.to_string(), reason.to_string())]
}

/// The reason a weights split gives when the devices' memory moved the cut its shares
/// ask for: the blocks each stage but the last ends at, as run and as asked.
fn moved(ran: &[usize], asked: &[usize]) -> String {
    format!("the GPUs' memory holds the weights cut at blocks {ran:?}, not at the {asked:?} the shares ask for")
}

#[test]
fn a_weights_request_names_its_shares_and_devices() {
    let parse = |value: &str| SamplingStrategy::parse(value).map_err(|error| error.to_string());
    let plain = parse("weights").unwrap();
    assert_eq!((plain.mode, plain.mode.as_str()), (MultiGpuDiffusionMode::Blocks, "weights"));
    assert!(!plain.required && plain.shares().is_none());
    assert_eq!(parse("weights:2,1").unwrap().shares(), Some(&[2, 1][..]));
    let all = parse("exact:3:require:weights:4, 1,3").unwrap();
    assert!(all.required);
    assert_eq!((all.exact, all.shares()), (Some(3), Some(&[4, 1, 3][..])));
    assert_eq!(parse("exact:2:weights").unwrap().exact, Some(2));

    // Shares are one positive share for each of two or more devices, of weights alone.
    for refused in [
        "weights:2,0",
        "weights:2,",
        "weights:2,-1",
        "weights:1.5,1",
        "weights:3",
        "weights:",
        "weights:1,1,1,1,1,1,1,1,1",
        "exact:3:weights:2,1",
        "exact:1:weights:2,1",
        "ring:2,1",
        "require:auto:1,1",
    ] {
        assert!(parse(refused).is_err(), "{refused}");
    }
}

#[test]
fn a_weights_split_takes_every_device_that_was_granted_memory() {
    let all = |_, _| true;
    let weights = |strategy: &str| request(strategy, H3_HEADS, 2.0);
    let select = |strategy: &str, granted: &[usize]| {
        let budgets = RankBudgets { granted, whole: 100 };
        select_ranks(&weights(strategy), granted.len(), Some(budgets), all)
            .map(|chosen| (chosen.split(false), chosen.devices.clone(), chosen.reason()))
            .map_err(|error| error.to_string())
    };
    let ran = |split, devices: &[usize], reason: &str| Ok((split, devices.to_vec(), reason.to_string()));
    // A small grant holds the blocks it can, which no other split lets it do.
    assert_eq!(select("weights", &[5, 100]), ran("weights", &[0, 1], ""));
    assert_eq!(select("weights", &[60, 5, 50]), ran("weights", &[0, 1, 2], ""));
    assert_eq!(select("auto", &[5, 100]).unwrap().0, "single");
    // A device that was granted nothing holds no block.
    assert_eq!(
        select("weights", &[60, 0, 50]),
        ran("weights", &[0, 2], "GPU 1's memory grant keeps too little of the model on it")
    );
    // Grants that together are less than the weights cannot hold them, whatever the cut.
    let short = "the GPUs' memory grants together cannot hold the model's weights";
    let declined = select("weights", &[40, 50]).unwrap();
    assert_eq!((declined.0, declined.1), ("single", vec![1]));
    assert!(declined.2.starts_with(short), "{}", declined.2);
    assert!(select("require:weights", &[40, 50]).unwrap_err().contains(short));
    // What a grant holds beside its blocks is not known here, so a split that may fit runs.
    assert_eq!(select("require:weights", &[50, 50]), ran("weights", &[0, 1], ""));

    // Shares name the devices of the split in the order they are offered.
    assert_eq!(select("weights:2,1", &[60, 50, 70]), ran("weights", &[0, 1], ""));
    assert_eq!(select("exact:2:weights", &[60, 50, 70]), ran("weights", &[0, 1], ""));
    assert!(select("weights:1,1,1", &[60, 0, 70]).unwrap_err().contains("name 3 GPUs, but 2 can take part"));
    assert!(select("weights:1,1,1", &[60, 70]).is_err());

    // Windows and controls stay on one device each, and a family without a forward
    // over a span has nothing to split. A preference falls back and says why.
    let controlled = RankRequest { controlled: true, ..weights("weights") };
    let declined = select_ranks(&controlled, 2, None, all).unwrap();
    assert_eq!(declined.split(false), "guidance");
    assert_eq!(declined.declined, Some(RankReason::Weights(BlockSplitRefused::Controls)));
    let required = RankRequest { controlled: true, ..weights("require:weights") };
    assert!(select_ranks(&required, 2, None, all).is_err());
    let whole = RankRequest { splits_blocks: false, ..weights("weights") };
    let declined = select_ranks(&whole, 2, None, all).unwrap();
    assert_eq!(declined.declined, Some(RankReason::Weights(BlockSplitRefused::Unsupported)));
    assert_eq!(select_ranks(&weights("weights"), 1, None, all).unwrap().declined, Some(RankReason::OneDevice));
    // An exact count binds a preference too: the fallback uses two devices or fails.
    let one = RankRequest { controlled: true, cfg: 1.0, ..weights("exact:2:weights") };
    assert!(select_ranks(&one, 2, None, all).is_err());
}

#[test]
fn a_weights_split_samples_what_one_rank_samples_and_says_which_blocks_ran_where() -> Result<()> {
    let (whole, told, ranges) = block_sample(&mut block_group(&[(1000, 0)])?, "auto", &[]);
    let whole = whole?;
    assert_eq!((told, ranges), (reported(1, "single", ""), None));

    // Two devices with room for half the blocks and a pass each.
    let mut group = block_group(&[(60, 10), (60, 10)])?;
    let (split, told, ranges) = block_sample(&mut group, "weights", &[]);
    assert_eq!(split?, whole);
    assert_eq!((told, ranges), (reported(2, "weights", ""), Some(vec![0, 4, 8])));
    let ranks = block_ranks_of(&mut group);
    assert_eq!((ranks[0].0.clone(), ranks[1].0.clone()), (Some(0..4), Some(4..8)));
    // Two predictions a step for two steps, every one over both stages in order.
    assert_eq!(ranks[0].2, vec![0..4; 4]);
    assert_eq!(ranks[1].2, vec![4..8; 4]);

    // The same request runs the cut the ranks hold: nothing is placed again.
    let (again, told, ranges) = block_sample(&mut group, "weights", &[]);
    assert_eq!(again?, whole);
    assert_eq!((told, ranges), (reported(2, "weights", ""), Some(vec![0, 4, 8])));
    assert_eq!(block_ranks_of(&mut group).iter().map(|rank| rank.3).collect::<Vec<_>>(), [1, 1]);

    // Shares move the cut, and the ranges say where it is. Three quarters of the bytes
    // end at block 6; the first device holds five blocks beside a pass, and a
    // preference says that its memory moved the cut.
    let (shared, told, ranges) = block_sample(&mut group, "weights:3,1", &[]);
    assert_eq!(shared?, whole);
    assert_eq!((told, ranges), (reported(2, "weights", &moved(&[5], &[6])), Some(vec![0, 5, 8])));
    let roomy = &mut block_group(&[(1000, 0), (1000, 0), (1000, 0)])?;
    let (three, told, ranges) = block_sample(roomy, "weights:1,2,1", &[]);
    assert_eq!(three?, whole);
    assert_eq!((told, ranges), (reported(3, "weights", ""), Some(vec![0, 2, 6, 8])));

    // Another split lifts the windows: both ranks hold the model whole again.
    let (guided, told, ranges) = block_sample(&mut group, "auto", &[]);
    assert_eq!(guided?, whole);
    assert_eq!((told, ranges), (reported(2, "guidance", ""), None));
    assert!(block_ranks_of(&mut group).iter().all(|rank| rank.0.is_none() && !rank.1));
    Ok(())
}

#[test]
fn required_shares_run_their_own_cut_or_fail() -> Result<()> {
    let whole = block_sample(&mut block_group(&[(1000, 0)])?, "auto", &[]).0?;
    let unheld = |stage| BlockSplitRefused::Shares { stage }.to_string();

    // Halves run as asked on devices whose room would cut the blocks at 5 and at 3.
    for devices in [[(100, 0), (50, 0)], [(50, 0), (100, 0)]] {
        let mut group = block_group(&devices)?;
        let (split, told, ranges) = block_sample(&mut group, "require:weights:1,1", &[]);
        assert_eq!(split?, whole);
        assert_eq!((told, ranges), (reported(2, "weights", ""), Some(vec![0, 4, 8])));
    }

    // Three quarters end at block 6. The first device holds five blocks beside a pass,
    // which its first pass shows: nothing is reported, no block moves to the other
    // device, and no prediction runs.
    for strategy in ["require:weights:3,1", "exact:2:require:weights:3,1"] {
        let mut group = block_group(&[(60, 10), (60, 10)])?;
        let (failed, told, ranges) = block_sample(&mut group, strategy, &[]);
        let error = format!("{:#}", failed.unwrap_err());
        assert!(error.starts_with("Cannot run required GPU strategy weights: "), "{error}");
        assert!(error.contains(&unheld(0)), "{error}");
        assert_eq!((told, ranges), (Vec::new(), None), "{strategy}");
        let ranks = block_ranks_of(&mut group);
        assert_eq!((ranks[0].0.clone(), ranks[1].0.clone()), (Some(0..6), Some(6..8)));
        assert!(ranks.iter().all(|rank| rank.2.is_empty()), "{strategy}");
    }

    // The later device is the one that cannot hold its share.
    let mut group = block_group(&[(60, 10), (60, 10)])?;
    let error = format!("{:#}", block_sample(&mut group, "require:weights:1,3", &[]).0.unwrap_err());
    assert!(error.contains(&unheld(1)), "{error}");

    // A preference for the same shares runs the cut the memory holds and says so, also
    // with an exact count. The required shares then do not run the cut it left.
    let mut group = block_group(&[(60, 10), (60, 10)])?;
    for strategy in ["weights:3,1", "exact:2:weights:3,1"] {
        let (split, told, ranges) = block_sample(&mut group, strategy, &[]);
        assert_eq!(split?, whole, "{strategy}");
        assert_eq!((told, ranges), (reported(2, "weights", &moved(&[5], &[6])), Some(vec![0, 5, 8])));
    }
    let (failed, told, ranges) = block_sample(&mut group, "require:weights:3,1", &[]);
    assert!(format!("{:#}", failed.unwrap_err()).contains(&unheld(0)));
    assert_eq!((told, ranges), (Vec::new(), None));

    // A required split without shares still cuts by room and moves its cut.
    let mut group = block_group(&[(80, 10), (60, 30)])?;
    let (split, told, ranges) = block_sample(&mut group, "require:weights", &[]);
    assert_eq!(split?, whole);
    assert_eq!((told, ranges), (reported(2, "weights", ""), Some(vec![0, 5, 8])));
    Ok(())
}

#[test]
fn a_weights_split_says_what_a_later_prediction_makes_of_it() -> Result<()> {
    let whole = block_sample(&mut block_group(&[(1000, 0)])?, "auto", &[]).0?;
    // The unconditional prediction needs 30 bytes on the first device beside its blocks
    // where the conditional one, which runs first, needs 10: halves fit the first
    // prediction and not the second, which leaves the first device three blocks.
    let group = |second: usize| -> Result<UniversalMultiGpuEngine> {
        let mut group = block_group(&[(60, 10), (second, 10)])?;
        group.workgroup.with_ranks(|ranks| {
            let model: &mut dyn std::any::Any = &mut *ranks[0].model;
            model.downcast_mut::<Rank>().unwrap().blocks.as_mut().unwrap().unconditional_pass = Some(30);
            Ok(())
        })?;
        Ok(group)
    };
    let halves = reported(2, "weights", "");

    // Shares whose cut moved are reported again with the cut that ran. A cut by room
    // that moved has nothing new to say.
    let (split, told, ranges) = block_sample(&mut group(60)?, "weights:1,1", &[]);
    assert_eq!(split?, whole);
    assert_eq!(told, [halves.clone(), reported(2, "weights", &moved(&[3], &[4]))].concat());
    assert_eq!(ranges, Some(vec![0, 3, 8]));
    let (split, told, ranges) = block_sample(&mut group(60)?, "weights", &[]);
    assert_eq!(split?, whole);
    assert_eq!((told, ranges), (halves.clone(), Some(vec![0, 3, 8])));

    // A second device that holds four blocks beside a pass cannot take a fifth: a
    // preference goes on on the first rank and says so, a required split and an exact
    // count fail.
    let refused = BlockSplitRefused::Memory { stage: Some(1) }.to_string();
    let (single, told, ranges) = block_sample(&mut group(50)?, "weights:1,1", &[]);
    assert_eq!(single?, whole);
    assert_eq!(told, [halves.clone(), reported(1, "single", &refused)].concat());
    assert_eq!(ranges, None);
    for strategy in ["require:weights", "exact:2:weights"] {
        let (failed, told, ranges) = block_sample(&mut group(50)?, strategy, &[]);
        assert!(format!("{:#}", failed.unwrap_err()).contains(&refused), "{strategy}");
        assert_eq!((told, ranges), (halves.clone(), None), "{strategy}");
    }
    Ok(())
}

#[test]
fn ranks_that_split_their_blocks_run_whole_in_the_step_calls_after() -> Result<()> {
    let mut group = block_group(&[(60, 10), (60, 10)])?;
    assert_eq!(block_sample(&mut group, "weights", &[]).2, Some(vec![0, 4, 8]));
    let cond = DiffusionConditioning::default();
    let step = |group: &UniversalMultiGpuEngine, mode| {
        group.eval_dual_step_f32(
            mode,
            &[0.4; 24],
            &[-0.2; 32],
            DiffusionTensorShape::bcfhw(1, 2, 3, 2, 2),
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
    // One step is no weights split. Each rank of a split CFG step runs every block.
    let refused = step(&group, MultiGpuDiffusionMode::Blocks).err();
    assert!(refused.is_some_and(|error| format!("{error:#}").contains("weights split")));
    step(&group, MultiGpuDiffusionMode::Guidance)?;
    let ranks = block_ranks_of(&mut group);
    assert!(ranks.iter().all(|rank| rank.0.is_none() && rank.2.last() == Some(&(0..8))));
    Ok(())
}

#[test]
fn a_weights_split_moves_its_cut_when_a_device_refuses_and_runs_on_one_when_none_fits() -> Result<()> {
    let whole = block_sample(&mut block_group(&[(1000, 0)])?, "auto", &[]).0?;

    // The second device needs 30 bytes for a pass, which only its first pass shows:
    // the cut by room gives it four blocks, and it holds three beside a pass.
    let mut group = block_group(&[(80, 10), (60, 30)])?;
    let (split, told, ranges) = block_sample(&mut group, "weights", &[]);
    assert_eq!(split?, whole);
    assert_eq!((told, ranges), (reported(2, "weights", ""), Some(vec![0, 5, 8])));
    let ranks = block_ranks_of(&mut group);
    // The pass that was refused counts for nothing: its first stage ran again.
    assert_eq!(ranks[0].2, [vec![0..4], vec![0..5; 4]].concat());
    assert_eq!(ranks[1].2, vec![5..8; 4]);

    // Ranks at rest come back with the blocks of the cut they are given, not of the one
    // they held: a later call gives the first device less than its four blocks need.
    let halves = moved(&[3], &[4]);
    for (strategy, cut, reason) in [("weights:1,1", vec![0, 3, 8], halves.as_str()), ("weights", vec![0, 1, 8], "")] {
        let mut group = block_group(&[(100, 10), (100, 10)])?;
        assert_eq!(block_sample(&mut group, "weights", &[]).2, Some(vec![0, 4, 8]));
        group.workgroup.with_ranks(|ranks| {
            for (rank, device) in ranks.iter_mut().zip([40, 100]) {
                let model: &mut dyn std::any::Any = &mut *rank.model;
                let blocks = model.downcast_mut::<Rank>().unwrap().blocks.as_mut().unwrap();
                (blocks.parked, blocks.device) = (true, device);
            }
            Ok(())
        })?;
        let (split, told, ranges) = block_sample(&mut group, strategy, &[]);
        assert_eq!(split?, whole, "{strategy}");
        assert_eq!((told, ranges), (reported(2, "weights", reason), Some(cut)), "{strategy}");
    }

    // No cut leaves both devices their blocks beside a pass. A preference runs on the
    // first rank and reports that; the other rank leaves its device.
    let mut tight = block_group(&[(1000, 0), (40, 35)])?;
    let (single, told, ranges) = block_sample(&mut tight, "weights", &[]);
    assert_eq!(single?, whole);
    let refused = BlockSplitRefused::Memory { stage: Some(1) }.to_string();
    assert_eq!((told, ranges), (reported(1, "single", &refused), None));
    let ranks = block_ranks_of(&mut tight);
    assert_eq!((ranks[0].0.clone(), ranks[0].1), (None, false));
    assert_eq!((ranks[1].0.clone(), ranks[1].1, ranks[1].2.len()), (None, true, 0));

    // Devices whose room together is less than the blocks are refused nothing: no cut is
    // tried, and the reason names no device.
    let mut short = block_group(&[(40, 0), (30, 0)])?;
    let (single, told, _) = block_sample(&mut short, "weights", &[]);
    assert_eq!(single?, whole);
    let unplaced = BlockSplitRefused::Memory { stage: None }.to_string();
    assert_eq!(told, reported(1, "single", &unplaced));

    // A required split and an exact count fail instead, and report nothing.
    for strategy in ["require:weights", "exact:2:weights", "weights:1,1"] {
        let mut tight = block_group(&[(1000, 0), (40, 35)])?;
        let (failed, told, ranges) = block_sample(&mut tight, strategy, &[]);
        let single = strategy == "weights:1,1";
        assert_eq!(failed.is_ok(), single, "{strategy}");
        assert_eq!((told.len(), ranges), (usize::from(single), None), "{strategy}");
        if let Err(error) = failed {
            assert!(format!("{error:#}").contains(&refused), "{error:#}");
        }
    }

    // A control is refused before anything is placed, and the sample that carries one
    // leaves no ranges of the split before it behind.
    let mut group = block_group(&[(60, 10), (60, 10)])?;
    assert_eq!(block_sample(&mut group, "weights", &[]).2, Some(vec![0, 4, 8]));
    let (_, told, ranges) = block_sample(&mut group, "weights", &[ControlSlotSpec::default()]);
    assert_eq!(told.first().map(|told| told.1.as_str()), Some("guidance"));
    assert_eq!(ranges, None);
    Ok(())
}
