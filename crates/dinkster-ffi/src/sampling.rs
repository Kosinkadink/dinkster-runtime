use crate::{
    assigned_backends, cstr_to_str, diffusion_handle, host_admission::ConditioningStream,
    managed::{conditioning_copied, ensure_declared_conditioning, hints_copied},
    parse_window_spec, set_err, window_layers, DkBackendHandle, DkDiffusionHandle,
};
use anyhow::{ensure, Context, Result};
use dinkster_models::{
    dit_control::MiniMaxH3FunControlEngine,
    host_demand::{H3ControlSpec, SamplingTraits, WeightSpec},
    managed::SampledLatent,
    minimax_h3::{latent_pixel_starts, simple_sample_schedule, H3Keyframe, H3RefBlock, H3RefKind, VISUAL_COND_TIMESTEP},
    unified::{
        ConditioningBuffer, ControlSlotSpec, DiffusionConditioning, DiffusionFamilyKind,
        DiffusionTensorShape, H3UnifiedCondExt, HostCopy, RankBudgets, RankRequest,
        RankSelection, SamplingStrategy, UniversalMultiGpuEngine,
    },
};
use dinkster_nn::window_plan::CompositeWindowPlan;
use dinkster_samplers::{
    torch_cpu_rng::{apply_freenoise, prepare_multistream_seed_noise_f32},
    CFGGuider, FixedPrefix, SamplerKind,
};
use std::ffi::c_char;
use std::sync::Arc;

impl DkDiffusionHandle {
    pub(crate) fn attention_scope(&self) -> dinkster_nn::AttentionStepGuard {
        dinkster_nn::AttentionStepContext {
            schedule: self.attention.clone(),
            ..Default::default()
        }.install()
    }
}

/// The caller holds the diffusion handle exclusively from setting the schedule
/// through taking the report, including on cancellation and failed samples.
#[no_mangle]
pub unsafe extern "C" fn dk_diffusion_set_attention(
    handle: *mut DkDiffusionHandle,
    json: *const c_char,
) -> i32 {
    crate::managed::status((|| {
        let handle = handle.as_mut().context("Null diffusion handle")?;
        handle.attention = None;
        let schedule = dinkster_kernels::AttentionSchedule::parse(cstr_to_str(json)?)?;
        handle.attention = Some(Arc::new(schedule));
        Ok(())
    })())
}

/// Clears the schedule before delivering the report. The JSON pointer is valid
/// only during the callback.
#[no_mangle]
pub unsafe extern "C" fn dk_diffusion_take_attention_report(
    handle: *mut DkDiffusionHandle,
    report: Option<extern "C" fn(*const c_char)>,
) -> i32 {
    crate::managed::status((|| {
        let handle = handle.as_mut().context("Null diffusion handle")?;
        if let (Some(plan), Some(report)) = (handle.attention.take(), report) {
            let json = std::ffi::CString::new(plan.report()?)?;
            report(json.as_ptr());
        }
        Ok(())
    })())
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_diffusion_engine_create_with_adapters(
    handles: *const *const DkBackendHandle,
    count: usize,
    checkpoint: *const c_char,
    adapters: *const c_char,
) -> *mut DkDiffusionHandle {
    diffusion_handle(
        assigned_backends(handles, count).and_then(|backends| {
            let files = serde_json::from_str(cstr_to_str(adapters)?)?;
            UniversalMultiGpuEngine::spawn_on_backends(backends, cstr_to_str(checkpoint)?)?
                .with_static_loras(files)
        }),
        DiffusionFamilyKind::MiniMaxH3,
    )
}

#[no_mangle]
pub unsafe extern "C" fn dk_diffusion_add_replica(
    handle: &mut DkDiffusionHandle,
    backend: &DkBackendHandle,
) -> i32 {
    // A managed handle is refused before the backend is claimed for loads without a grant.
    let added = handle.execution.run_ungranted().and_then(|engine| {
        engine.add_replica(crate::ungranted_backend(backend)?.clone())
    });
    match added {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[repr(C)]
pub struct DkH3Image {
    data: *const f32,
    len: usize,
    height: usize,
    width: usize,
    ticks: usize,
    prune_ratio: f32,
}

#[repr(C)]
pub struct DkH3Audio {
    data: *const f32,
    len: usize,
}

#[repr(C)]
pub struct DkH3Prompt {
    data: *const f32,
    len: usize,
    tags: *const u8,
    tag_count: usize,
    images: *const DkH3Image,
    image_count: usize,
    audio: *const DkH3Audio,
    audio_count: usize,
}

/// Host bytes `imported` holds in the host pool for a prompt with `text` values of text
/// rows, `tags` tagged rows, and reference and guide latents of `latents` values each:
/// its copy of the rows as `f32`, a 64-bit tag for each tagged row and its copy of every
/// latent. `None` when the figure does not fit a `usize`.
pub(crate) fn prompt_host_bytes(text: usize, tags: usize, latents: &[usize]) -> Option<usize> {
    let values = latents.iter().try_fold(text, |values, &latent| values.checked_add(latent))?;
    values
        .checked_mul(size_of::<f32>())?
        .checked_add(tags.checked_mul(size_of::<i64>())?)
}

/// What `imported` copies of `prompt` and the frame guides that go with it, from the
/// lengths the caller gives. Nothing of the prompt is read.
unsafe fn copied_of(prompt: &DkH3Prompt, guides: &[DkFrameGuide]) -> Result<ConditioningStream> {
    ensure!(
        (prompt.image_count == 0 || !prompt.images.is_null())
            && (prompt.audio_count == 0 || !prompt.audio.is_null()),
        "Missing MiniMax reference latents"
    );
    let mut latents: Vec<usize> = guides.iter().map(|guide| guide.len).collect();
    if prompt.image_count != 0 {
        let images = std::slice::from_raw_parts(prompt.images, prompt.image_count);
        latents.extend(images.iter().map(|image| image.len));
    }
    if prompt.audio_count != 0 {
        let clips = std::slice::from_raw_parts(prompt.audio, prompt.audio_count);
        latents.extend(clips.iter().map(|clip| clip.len));
    }
    Ok(ConditioningStream::new(prompt.len, prompt.tag_count, latents))
}

/// Whether a call copies its negative prompt. A call under a grant copies it when the
/// sampler runs it, which the grant's admission counted. A call without one copies any
/// negative it is given, and one it needs for its CFG.
fn copies_negative(managed: bool, given: bool, cfg: f32) -> bool {
    runs_negative(cfg) || (given && !managed)
}

/// One prompt of a call with the frame guides that go with it, as the sampler holds it:
/// the text rows in a host buffer, and the tags, reference latents and guides in vectors
/// of the conditioning's own that the host pool counts with it.
unsafe fn imported(
    prompt: &DkH3Prompt,
    guides: &[DkFrameGuide],
    dim: usize,
    seed: u64,
    [frames, height, width]: [usize; 3],
) -> Result<DiffusionConditioning> {
    let mut cond = conditioning(prompt, dim, seed)?;
    if !guides.is_empty() {
        let end = latent_pixel_starts(frames)[frames];
        let mut keyframes = Vec::with_capacity(guides.len());
        for guide in guides {
            ensure!(
                (guide.frame as f64) < end
                    && !guide.data.is_null()
                    && Some(guide.len) == 24usize.checked_mul(height).and_then(|n| n.checked_mul(width)),
                "Invalid MiniMax frame guide at frame {}",
                guide.frame
            );
            keyframes.push(H3Keyframe {
                resolved_frame_index: guide.frame as f64,
                video_latent: Some(std::slice::from_raw_parts(guide.data, guide.len).to_vec()),
                vt: 1,
                lat_h: height,
                lat_w: width,
                audio_latent: None,
                rt: 0,
            });
        }
        let ext = cond.h3_ext.get_or_insert_with(Default::default);
        let h3 = &mut std::sync::Arc::make_mut(ext).h3_cond;
        h3.keyframes = keyframes;
        h3.seed = seed;
    }
    cond.count_owned_copies();
    Ok(cond)
}

unsafe fn conditioning(prompt: &DkH3Prompt, width: usize, seed: u64) -> Result<DiffusionConditioning> {
    let DkH3Prompt {
        data: ptr,
        len,
        tags,
        tag_count,
        images,
        image_count,
        audio,
        audio_count,
    } = *prompt;
    ensure!(
        !ptr.is_null() && len > 0 && len % width == 0,
        "Expected nonempty text rows of width {width}"
    );
    let mut cond = DiffusionConditioning::new(
        std::slice::from_raw_parts(ptr, len).to_vec(),
        1,
        len / width,
        width,
    );
    if tag_count != 0 {
        ensure!(
            !tags.is_null() && tag_count == len / width,
            "Expected one tag per prompt row"
        );
        let tags = std::slice::from_raw_parts(tags, tag_count);
        ensure!(
            tags.iter().all(|&tag| tag <= 1),
            "Expected vision or text tags"
        );
        cond = cond.with_h3_ext(H3UnifiedCondExt {
            token_tags: Some(std::sync::Arc::new(
                tags.iter().copied().map(i64::from).collect(),
            )),
            ..Default::default()
        });
    }
    if image_count != 0 {
        ensure!(!images.is_null() && image_count <= 12, "Too many MiniMax visual references");
        let ext = cond.h3_ext.get_or_insert_with(Default::default);
        let h3 = &mut std::sync::Arc::make_mut(ext).h3_cond;
        h3.seed = seed;
        let images = std::slice::from_raw_parts(images, image_count);
        let videos = images.iter().filter(|image| image.ticks > 1).count();
        ensure!(videos <= 3 && image_count - videos <= 9, "Expected up to nine pictures and three videos");
        for image in images {
            ensure!(
                !image.data.is_null() && image.len > 0
                    && image.height.checked_mul(image.width).and_then(|n| n.checked_mul(image.ticks))
                        .and_then(|n| n.checked_mul(24)) == Some(image.len),
                "Invalid MiniMax visual reference latent"
            );
            ensure!((0.0..=0.95).contains(&image.prune_ratio) && (image.ticks > 1 || image.prune_ratio == 0.0),
                "Expected a video reference prune ratio between 0 and 0.95");
            h3.refs.push(H3RefBlock {
                kind: if image.ticks == 1 { H3RefKind::Image } else { H3RefKind::Video },
                latent_t: image.ticks,
                sparse_prune_ratio: (image.prune_ratio > 0.0).then_some(image.prune_ratio),
                video_latent: Some(std::slice::from_raw_parts(image.data, image.len).to_vec()),
                latent_h: image.height,
                latent_w: image.width,
                ..Default::default()
            });
        }
    }
    if audio_count != 0 {
        ensure!(!audio.is_null() && audio_count <= 3, "Expected up to three MiniMax audio references");
        let ext = cond.h3_ext.get_or_insert_with(Default::default);
        let h3 = &mut std::sync::Arc::make_mut(ext).h3_cond;
        h3.seed = seed;
        for clip in std::slice::from_raw_parts(audio, audio_count) {
            ensure!(
                !clip.data.is_null() && clip.len > 0 && clip.len % 64 == 0,
                "Invalid MiniMax stereo reference latent"
            );
            h3.refs.push(H3RefBlock {
                kind: H3RefKind::Audio,
                audio_latent: Some(std::slice::from_raw_parts(clip.data, clip.len).to_vec()),
                ref_audio_t: clip.len / 64,
                ..Default::default()
            });
        }
    }
    Ok(cond)
}

/// Whether a sampler runs the negative conditioning at `cfg`, and so copies it: it does
/// whenever CFG differs from one.
pub(crate) fn runs_negative(cfg: f32) -> bool {
    cfg != 1.0
}

/// Called with the ranks a sample runs on, its split, and why the requested split or
/// some offered ranks are not used (empty when they all are). The reason also says
/// when the ranks of a required Ring split pass keys and values through host memory for
/// want of a direct link. A sample calls it once, and again when a `weights` split it
/// reported runs another cut than its shares ask for or gives way to one rank. A
/// sequence split calls it again when the sample has run if the sample names an
/// attention method without an attention schedule and the split's exchange has a
/// kernel for it or is Ring. The reason is then the first report's and after it what
/// the passes ran, which the plan made before the sample cannot say: "ck_int8
/// attention ran in ring" when every exchange ran the method, "ck_int8 attention gave
/// way to exact attention in ring: " and why when none did, and otherwise in how many
/// of its attention calls the exchange ran it and why not in the others. Exact
/// attention by request adds nothing. Under a schedule the attention report says for
/// each block what ran.
pub type DkDispatch = extern "C" fn(usize, *const c_char, *const c_char) -> bool;

pub(crate) fn report_dispatch(
    dispatch: Option<DkDispatch>,
    ranks: usize,
    split: &str,
    reason: &str,
) -> Result<()> {
    if let Some(callback) = dispatch {
        let (split, reason) = (std::ffi::CString::new(split)?, std::ffi::CString::new(reason)?);
        ensure!(callback(ranks, split.as_ptr(), reason.as_ptr()), "Sampling dispatch callback failed");
    }
    Ok(())
}

thread_local! {
    /// The places a sample's latest dispatch report on this thread names.
    static DISPATCHED: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Reports a sample's dispatch: `places` are the places, among the ranks the sample was
/// handed, of the ranks that run, in rank order. The callback is told how many there
/// are and reads which with `dk_sampling_dispatched_ranks`.
pub(crate) fn report_sample_dispatch(
    dispatch: Option<DkDispatch>,
    places: &[usize],
    split: &str,
    reason: &str,
) -> Result<()> {
    DISPATCHED.with(|kept| kept.replace(places.to_vec()));
    report_dispatch(dispatch, places.len(), split, reason)
}

/// The ranks that the dispatch report being made on the calling thread names: their
/// places among the ranks the sample was handed, in rank order. `places` has room for
/// `capacity` entries, and at most that many are written. Returns how many ranks there
/// are. A sample that is handed a rank whose grant keeps too little of the model on it
/// runs on the others, which need not be the first it was handed. Outside a sample's
/// dispatch callback this gives the places of the last such report on the thread.
///
/// # Safety
///
/// `places` is null or has room for `capacity` entries.
#[no_mangle]
pub unsafe extern "C" fn dk_sampling_dispatched_ranks(places: *mut usize, capacity: usize) -> usize {
    DISPATCHED.with(|kept| {
        let kept = kept.borrow();
        if !places.is_null() {
            std::ptr::copy_nonoverlapping(kept.as_ptr(), places, kept.len().min(capacity));
        }
        kept.len()
    })
}

thread_local! {
    /// The handle and the block ranges of the weights split that this thread's last
    /// sampling call ran to its end, when it ran one.
    static WEIGHT_RANGES: std::cell::RefCell<Option<(usize, dinkster_models::unified::BlockRanges)>> =
        const { std::cell::RefCell::new(None) };
}

/// Starts a sampling call on this thread: what the call before it ran is forgotten.
pub(crate) fn forget_weight_ranges() {
    WEIGHT_RANGES.with(|kept| kept.borrow_mut().take());
}

/// Ends a sampling call on `handle` that returns its sample, with the blocks each
/// device ran when it ran a weights split.
pub(crate) fn keep_weight_ranges(
    handle: *const DkDiffusionHandle,
    ranges: Option<&dinkster_models::unified::BlockRanges>,
) {
    WEIGHT_RANGES.with(|kept| *kept.borrow_mut() = ranges.map(|ranges| (handle as usize, ranges.clone())));
}

/// The blocks each device ran in the calling thread's last sampling call, when that
/// call was on `handle`, returned its sample and ran a `weights` split to its end.
/// Device `ordinals[s]` ran blocks `starts[s]..ends[s]`, in stage order; each array has
/// room for `capacity` entries, and at most that many are written. Returns the number of
/// devices of the split, or `0` when the call ran another way, including when it gave a
/// `weights` split up for one device, failed, or was made on another handle or thread.
/// The handle is only compared, so this may be called while other threads use it.
#[no_mangle]
pub unsafe extern "C" fn dk_diffusion_weight_ranges(
    handle: *const DkDiffusionHandle,
    ordinals: *mut usize,
    starts: *mut usize,
    ends: *mut usize,
    capacity: usize,
) -> usize {
    WEIGHT_RANGES.with(|kept| {
        let kept = kept.borrow();
        let Some((_, ranges)) = kept.as_ref().filter(|(of, _)| *of == handle as usize) else {
            return 0;
        };
        let stages = ranges.ordinals.len();
        if !ordinals.is_null() && !starts.is_null() && !ends.is_null() {
            for s in 0..stages.min(capacity) {
                *ordinals.add(s) = ranges.ordinals[s];
                *starts.add(s) = ranges.bounds[s];
                *ends.add(s) = ranges.bounds[s + 1];
            }
        }
        stages
    })
}

fn auto() -> String {
    "auto".into()
}

#[derive(serde::Deserialize)]
struct RankSpec {
    /// The weights the call runs, as for `dk_host_admit`. One of them samples.
    weights: Vec<WeightSpec>,
    /// Latent stream shapes in the model's order, the sampled latent first.
    shapes: Vec<Vec<usize>>,
    steps: usize,
    cfg: f32,
    #[serde(default = "auto")]
    strategy: String,
    #[serde(default)]
    windows: crate::FfiWindowPlanSpec,
    /// Bytes each offered device may map, in the order they are offered.
    budgets: Vec<usize>,
    /// The device ordinal of each offered device, or empty when each is its place in
    /// `budgets`. Peer access is read between them and the reason names them.
    #[serde(default)]
    ordinals: Vec<usize>,
}

/// What choosing the ranks of a sample reads of it before a backend is opened.
struct PlannedSample<'a> {
    traits: SamplingTraits,
    shape: DiffusionTensorShape,
    /// Length of the secondary latent stream, or zero without one.
    secondary: usize,
    windows: crate::FfiWindowPlanSpec,
    strategy: &'a str,
    steps: usize,
    cfg: f32,
    offered: usize,
    budgets: Option<RankBudgets<'a>>,
    /// The device ordinal of each offered device, or empty when each is its place.
    ordinals: &'a [usize],
}

/// A planned sample's devices and split.
struct Planned {
    selection: RankSelection,
    split: &'static str,
    /// Why the requested split or some offered devices are not used, by ordinal.
    reason: String,
}

fn plan_ranks(sample: PlannedSample) -> Result<Planned> {
    let PlannedSample { traits, steps, cfg, ordinals, .. } = sample;
    ensure!((1..=1000).contains(&steps) && cfg.is_finite(), "Invalid steps or CFG");
    ensure!(
        ordinals.is_empty() || ordinals.len() == sample.offered,
        "Expected one ordinal for each offered device"
    );
    let ordinal = |place: usize| ordinals.get(place).copied().unwrap_or(place);
    let layers = crate::window_layers(sample.windows)?;
    let plan = (!layers.is_empty())
        .then(|| {
            let shape = sample.shape.to_canonical_5d(traits.family);
            CompositeWindowPlan::compile(traits.media, shape, sample.secondary, layers)
        })
        .transpose()?;
    let request = RankRequest {
        requested: SamplingStrategy::parse(sample.strategy)?,
        sequence_heads: traits.sequence_heads,
        rounds_by_share: traits.rounds_by_share,
        steps,
        cfg,
        has_negative: runs_negative(cfg),
        windows: plan.as_ref(),
        controlled: traits.controlled,
        splits_blocks: traits.family.splits_blocks(),
    };
    let selection = dinkster_models::unified::select_ranks(
        &request,
        sample.offered,
        sample.budgets,
        |a, b| dinkster_hal::CudaBackend::can_access_peer(ordinal(a), ordinal(b)),
    )?;
    let (split, reason) = (selection.split(plan.is_some()), selection.reason_naming(ordinal));
    Ok(Planned { selection, split, reason })
}

fn sampling_devices(spec: RankSpec) -> Result<Planned> {
    let (whole, mut sampled) = dinkster_models::host_demand::whole_on_device(&spec.weights)?;
    let (Some(traits), None) = (sampled.pop(), sampled.pop()) else {
        anyhow::bail!("Expected the weights of one diffusion model");
    };
    let positive = |shape: &&Vec<usize>| shape.iter().all(|&n| n > 0);
    let shape = match spec.shapes.first().filter(positive).map(Vec::as_slice) {
        Some(&[b, c, h, w]) => DiffusionTensorShape::bchw(b, c, h, w),
        Some(&[b, c, f, h, w]) => DiffusionTensorShape::bcfhw(b, c, f, h, w),
        _ => anyhow::bail!("Expected a sampled latent of four or five positive dimensions"),
    };
    let secondary = match spec.shapes.get(1) {
        Some(stream) => *stream.last().filter(|_| positive(&stream)).context("Invalid secondary latent shape")?,
        None => 0,
    };
    plan_ranks(PlannedSample {
        traits,
        shape,
        secondary,
        windows: spec.windows,
        strategy: &spec.strategy,
        steps: spec.steps,
        cfg: spec.cfg,
        offered: spec.budgets.len(),
        budgets: Some(RankBudgets { granted: &spec.budgets, whole }),
        ordinals: &spec.ordinals,
    })
}

/// Chooses the split and the devices for a sample before any backend is opened or
/// sample data is read. `spec` is JSON: `weights` as for `dk_host_admit`; `shapes`, the
/// latent stream shapes in the model's order; `steps`; `cfg`; `strategy`, the requested
/// split (prefix with `require:` to reject fallback and an outer `exact:N:` to
/// require N devices, e.g. `exact:2:require:ring`; a required `ring` or `ring_fp8` also
/// runs on devices without a direct link, through host memory, which the reason then
/// says; `weights` takes the relative share
/// of each device's blocks after a colon, e.g. `weights:2,1`: required shares run the
/// cut they name or the sample fails, and preferred shares may run a cut the devices'
/// memory moved, which the sample's dispatch reason then names); `windows`, the window
/// plan; `budgets`, the bytes each offered device may map;
/// and `ordinals`, the device ordinal of each when it is not its place in `budgets`.
///
/// The devices that run the sample are the same whatever order they are offered in. A
/// `weights` split runs its blocks over them in the order they are offered. A sample
/// under a grant makes this choice again from the limit its grant assigned each device
/// it is handed, so it runs the split and the devices chosen here from those limits.
/// Their places in `budgets` are written to `devices`, which has room for one place
/// for each budget, in rank order. Returns how many there are and reports the decision
/// to `dispatch`, or returns `0` with the error set.
#[no_mangle]
pub unsafe extern "C" fn dk_diffusion_sampling_devices(
    spec: *const c_char,
    devices: *mut usize,
    dispatch: Option<DkDispatch>,
) -> usize {
    let result = cstr_to_str(spec)
        .and_then(|json| Ok(serde_json::from_str::<RankSpec>(json)?))
        .and_then(sampling_devices)
        .and_then(|planned| {
            ensure!(!devices.is_null(), "Missing room for the chosen devices");
            let chosen = &planned.selection.devices;
            std::ptr::copy_nonoverlapping(chosen.as_ptr(), devices, chosen.len());
            report_dispatch(dispatch, chosen.len(), planned.split, &planned.reason)?;
            Ok(chosen.len())
        });
    result.unwrap_or_else(|e| {
        set_err(&e);
        0
    })
}

/// `dk_diffusion_sampling_devices` for MiniMax-H3 by its latent sizes and without budgets:
/// every one of the `available` devices is taken to hold the model, so the sample runs
/// on the first of them that the count returned names. The decision is not reported.
#[no_mangle]
pub unsafe extern "C" fn dk_h3_sampling_ranks_v2(
    available: usize,
    steps: usize,
    cfg: f32,
    strategy: *const c_char,
    controlled: bool,
    windows: *const c_char,
    frames: usize,
    height: usize,
    width: usize,
    audio_frames: usize,
) -> usize {
    let result = parse_window_spec(windows).and_then(|windows| {
        let family = DiffusionFamilyKind::MiniMaxH3;
        let media = dinkster_nn::window_plan::FamilyMediaDescriptor::minimax_h3_av();
        let sequence_heads = Some(dinkster_models::minimax_h3::NUM_HEADS);
        let planned = plan_ranks(PlannedSample {
            traits: SamplingTraits {
                family,
                media,
                sequence_heads,
                rounds_by_share: false,
                controlled,
            },
            shape: DiffusionTensorShape::bcfhw(1, 24, frames, height, width),
            secondary: audio_frames,
            windows,
            strategy: cstr_to_str(strategy)?,
            steps,
            cfg,
            offered: available,
            budgets: None,
            ordinals: &[],
        })?;
        Ok(planned.selection.ranks())
    });
    result.unwrap_or_else(|e| {
        set_err(&e);
        0
    })
}

/// Each guide points to one normalized [24, height, width] frame at the target resolution.
#[repr(C)]
pub struct DkFrameGuide {
    frame: usize,
    data: *const f32,
    len: usize,
}

#[repr(C)]
pub struct DkH3Control {
    checkpoint: *const c_char,
    data: *const f32,
    len: usize,
    channels: usize,
    strength: f32,
    start: f32,
    end: f32,
}

/// The controls a call applies, of the `count` at `controls`, each with its patch: those
/// whose strength is not zero. A control of zero strength changes nothing, so its hint is
/// not read. An applied hint has 24 or 49 channels for a video of `latent` frames, height
/// and width.
unsafe fn applied_controls<'c>(
    controls: *const DkH3Control,
    count: usize,
    latent: [usize; 3],
) -> Result<Vec<(&'c str, &'c DkH3Control)>> {
    let mut applied = Vec::new();
    if count != 0 {
        ensure!(!controls.is_null(), "Missing MiniMax control slots");
        for control in std::slice::from_raw_parts(controls, count) {
            ensure!(
                control.strength.is_finite() && (0.0..=1.0).contains(&control.end)
                    && (0.0..=control.end).contains(&control.start),
                "Invalid MiniMax control schedule"
            );
            if control.strength == 0.0 {
                continue;
            }
            let values = MiniMaxH3FunControlEngine::hint_values(control.channels, latent);
            ensure!(
                !control.data.is_null() && values.ok() == Some(control.len),
                "Invalid MiniMax control hint"
            );
            applied.push((cstr_to_str(control.checkpoint)?, control));
        }
    }
    Ok(applied)
}

/// The slot of each applied control, with the sampler's copy of its hint: one buffer in
/// the host pool that every rank reads.
unsafe fn control_slots(
    applied: &[(&str, &DkH3Control)],
    [frames, height, width]: [usize; 3],
) -> Vec<ControlSlotSpec> {
    let slot = |&(patch, control): &(&str, &DkH3Control)| {
        let mut slot = ControlSlotSpec {
            ckpt_path: Some(patch.into()),
            hint_shape: vec![control.channels, frames, height, width],
            hint_f32: Some(ConditioningBuffer::shared(
                std::slice::from_raw_parts(control.data, control.len).to_vec(),
            )),
            ..Default::default()
        };
        slot.envelope.strength = control.strength;
        slot.envelope.start_percent = control.start;
        slot.envelope.end_percent = control.end;
        slot
    };
    applied.iter().map(slot).collect()
}

/// The sampler's copies of the hints of `slots`, as an admission is told of them. What a
/// rank makes of a hint, its patch rows and window crops, is no copy of the sampler's
/// and stays counted with the rank.
fn hint_copies(slots: &[ControlSlotSpec]) -> Vec<Arc<dyn HostCopy>> {
    slots.iter().filter_map(|slot| slot.hint_f32.clone()).map(|hint| hint as Arc<dyn HostCopy>).collect()
}

/// The ranks a sample was granted: the `count` rank indices at `ranks`.
pub(crate) unsafe fn granted_ranks(ranks: *const usize, count: usize) -> Result<Vec<usize>> {
    ensure!(!ranks.is_null() && count > 0, "Expected the ranks the sample was granted");
    Ok(std::slice::from_raw_parts(ranks, count).to_vec())
}

unsafe fn av_schedule(steps: usize, sampler: SamplerKind, explicit: Option<(*const f32, usize)>) -> Result<Vec<f32>> {
    let Some((ptr, count)) = explicit else {
        return simple_sample_schedule(steps, sampler);
    };
    ensure!(sampler == SamplerKind::Euler, "Explicit MiniMax sigmas require Euler");
    ensure!((1..=1000).contains(&steps) && count == steps + 1 && !ptr.is_null(),
        "Expected one more MiniMax sigma than steps");
    let values = std::slice::from_raw_parts(ptr, count);
    ensure!(values[0] == 1.0 && values[steps] == 0.0 && values.windows(2).all(|pair| pair[0] > pair[1]),
        "MiniMax sigmas must strictly decrease from 1 to 0");
    Ok(values.to_vec())
}

#[allow(clippy::too_many_arguments)]
unsafe fn sample_conditioned_av(
    handle: *mut DkDiffusionHandle,
    granted: Result<Vec<usize>>,
    explicit: Option<(*const f32, usize)>,
    seed: u64,
    steps: usize,
    cfg: f32,
    sampler: *const c_char,
    attention: *const c_char,
    strategy: *const c_char,
    windows: *const c_char,
    positive: &DkH3Prompt,
    negative: *const DkH3Prompt,
    guides: *const DkFrameGuide,
    guide_count: usize,
    controls: *const DkH3Control,
    control_count: usize,
    video_prefix: *const f32,
    video_prefix_len: usize,
    audio_prefix: *const f32,
    audio_prefix_len: usize,
    frames: usize,
    height: usize,
    width: usize,
    audio_frames: usize,
    video: *mut f32,
    video_len: usize,
    audio: *mut f32,
    audio_len: usize,
    cancelled: Option<extern "C" fn() -> bool>,
    progress: Option<extern "C" fn(usize, usize) -> bool>,
    dispatch: impl FnMut(&[usize], &str, &str) -> Result<()>,
) -> i32 {
    let result = dinkster_hal::with_cancel_probe(cancelled, || -> Result<()> {
        forget_weight_ranges();
        let h = handle.as_mut().context("Null diffusion handle")?;
        let _attention = h.attention_scope();
        let granted = granted?;
        let name = cstr_to_str(sampler)?;
        let latent = SampledLatent::VideoAudio { video: [frames, height, width], audio_steps: audio_frames };
        let call = h.execution.run_sample(&granted, steps, name, latent)?;
        let running = call.running.as_ref();
        ensure!(
            call.engine.family_kind() == DiffusionFamilyKind::MiniMaxH3,
            "Expected MiniMax-H3"
        );
        ensure!(cfg.is_finite(), "Invalid CFG");
        let spec = parse_window_spec(windows)?;
        // Sequential windows continue from a carry instead of repeating initial noise.
        let freenoise = spec
            .temporal
            .as_ref()
            .filter(|tm| tm.freenoise && spec.sequential_steps == 0)
            .map(|tm| (tm.context_length, tm.context_overlap));
        let layers = window_layers(spec)?;
        ensure!(
            SamplerKind::default_sde_eta(name) == 0.0,
            "Stochastic samplers require SDE settings"
        );
        let report = |event: dinkster_samplers::SamplerProgressEvent| {
            if let Some(callback) = progress {
                ensure!(callback(event.step_idx, event.total_steps), "Sampling progress callback failed");
            }
            Ok(())
        };
        let mut guider = CFGGuider {
            progress_cb: Some(&report),
            cfg_scale: cfg,
            sampler: SamplerKind::from_name(name)?,
            ..Default::default()
        };
        if !attention.is_null() {
            guider.attention_policy =
                dinkster_nn::AttentionPrecisionPolicy::from_name(cstr_to_str(attention)?)?;
        }
        let sigmas = av_schedule(steps, guider.sampler, explicit)?;
        let video_shape = [1, 24, frames, height, width];
        let audio_shape = [1, 32, 2, audio_frames];
        for (shape, ptr, len) in [
            (video_shape.as_slice(), video, video_len),
            (audio_shape.as_slice(), audio, audio_len),
        ] {
            ensure!(
                !ptr.is_null()
                    && len > 0
                    && shape.iter().copied().try_fold(1usize, usize::checked_mul) == Some(len),
                "Invalid AV output buffer"
            );
        }
        let applied = applied_controls(controls, control_count, [frames, height, width])?;
        // The grant has to declare this way of sampling and every hint the call applies,
        // for this video, before a hint is copied.
        call.ensure_within(|path| WeightSpec::H3Diffusion {
            path,
            adapters: Vec::new(),
            controls: applied
                .iter()
                .map(|(patch, control)| H3ControlSpec {
                    path: patch.into(),
                    latent: [frames, height, width],
                    channels: Some(control.channels),
                })
                .collect(),
            windowed: !layers.is_empty(),
        })?;
        // The grant's admission counts the copy of each hint until it is made, and again
        // once this call lets it go.
        let slots = control_slots(&applied, [frames, height, width]);
        let _hints = hints_copied(running, &hint_copies(&slots));
        let dim = call.engine.context_dim();
        let guides = if guide_count == 0 {
            &[][..]
        } else {
            ensure!(!guides.is_null(), "Missing frame guides");
            std::slice::from_raw_parts(guides, guide_count)
        };
        // The prompts have to be the conditioning the grant declared, before one is copied.
        let with_negative = copies_negative(running.is_some(), !negative.is_null(), cfg);
        if running.is_some() {
            let mut handed = vec![copied_of(positive, guides)?];
            if with_negative {
                let negative = negative.as_ref().context("Missing negative prompt")?;
                handed.push(copied_of(negative, &[])?);
            }
            ensure_declared_conditioning(running, &handed)?;
        }
        // The grant's admission counts the copies of each prompt until they are made, and
        // again once this call lets them go.
        let latent = [frames, height, width];
        let mut pos = imported(positive, guides, dim, seed, latent)?;
        let _positive = conditioning_copied(running, &pos);
        let mut neg = if with_negative {
            let negative = negative.as_ref().context("Missing negative prompt")?;
            Some(imported(negative, &[], dim, seed, latent)?)
        } else {
            None
        };
        let _negative = neg.as_ref().and_then(|neg| conditioning_copied(running, neg));
        let mut noise = prepare_multistream_seed_noise_f32(
            &[&video_shape, &audio_shape],
            seed,
            guider.seed_mode,
            None,
        )?;
        if let Some((length, overlap)) = freenoise {
            for (stream, count, stride) in [(0, frames, height * width), (1, audio_frames, 1)] {
                apply_freenoise(&mut noise[stream], count, stride, frames, length, overlap, seed)?;
            }
        }
        let mut visual_input = Vec::new();
        if video_prefix_len != 0 || audio_prefix_len != 0 {
            let hw = height * width;
            ensure!(
                !video_prefix.is_null() && !audio_prefix.is_null()
                    && (1..video_len).contains(&video_prefix_len) && video_prefix_len % (24 * hw) == 0
                    && (1..audio_len).contains(&audio_prefix_len) && audio_prefix_len % 64 == 0,
                "Invalid AV prefix lengths"
            );
            let primary = std::slice::from_raw_parts(video_prefix, video_prefix_len);
            let secondary = std::slice::from_raw_parts(audio_prefix, audio_prefix_len);
            let video_steps = video_prefix_len / (24 * hw);
            let audio_steps = audio_prefix_len / 64;
            for cond in std::iter::once(&mut pos).chain(neg.iter_mut()) {
                let ext = cond.h3_ext.get_or_insert_with(Default::default);
                let h3 = &mut std::sync::Arc::make_mut(ext).h3_cond;
                h3.denoise_mask = Some((0..frames).map(|t| (t >= video_steps) as u8 as f32).collect());
                h3.denoise_mask_h = 1;
                h3.denoise_mask_w = 1;
                h3.audio_denoise_mask = Some((0..audio_frames).map(|t| (t >= audio_steps) as u8 as f32).collect());
            }
            // H3 pins video at its visual conditioning timestep. The shared sampler
            // injects audio after undoing the shifted carry, so it is already clean.
            visual_input.reserve_exact(video_prefix_len);
            for (clean, eps) in primary.chunks_exact(video_steps * hw).zip(noise[0].chunks_exact(frames * hw)) {
                visual_input.extend(clean.iter().zip(eps).map(|(x, n)| {
                    VISUAL_COND_TIMESTEP * x + (1.0 - VISUAL_COND_TIMESTEP) * n
                }));
            }
            guider.fixed_prefix = Some(FixedPrefix {
                primary_input: &visual_input,
                primary_clean: primary,
                secondary_clean: secondary,
                primary_lanes: 24,
                secondary_lanes: 64,
            });
        }
        let mode = SamplingStrategy::parse(cstr_to_str(strategy)?)?;
        let mut noise = noise.into_iter();
        let out = call.engine.sample_f32(
            &granted,
            crate::managed::GrantedBudgets::of(&call.budgets),
            mode,
            &guider,
            noise.next().unwrap(),
            noise.next().unwrap(),
            DiffusionTensorShape::bcfhw(1, 24, frames, height, width),
            audio_frames,
            &sigmas,
            &pos,
            neg.as_ref(),
            &layers,
            &slots,
            dispatch,
        )?;
        ensure!(
            out.final_video_latent.len() == video_len && out.final_audio_latent.len() == audio_len,
            "Unexpected sampled AV shape"
        );
        std::ptr::copy_nonoverlapping(out.final_video_latent.as_ptr(), video, video_len);
        std::ptr::copy_nonoverlapping(out.final_audio_latent.as_ptr(), audio, audio_len);
        keep_weight_ranges(handle, call.engine.block_ranges());
        Ok(())
    });
    match result {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[cfg(test)]
mod conditioning_tests {
    use super::*;

    /// The bytes counted for a prompt are the bytes the host pool holds once the prompt
    /// is imported: the text alone, and the text with tags, a picture, a video, an audio
    /// clip and two frame guides.
    #[test]
    fn a_prompt_is_counted_at_what_its_import_holds_in_the_host_pool() {
        let _turn = dinkster_hal::device_test_guard();
        let pool = dinkster_hal::HostRamPool::global();
        const WIDTH: usize = 8;
        // A latent of 5 frames, 2 high and 3 wide.
        let latent = [5, 2, 3];
        let (picture, video) = (vec![0.5f32; 24 * 2 * 3], vec![0.5f32; 24 * 4 * 2 * 3]);
        let image = |latent: &Vec<f32>, ticks| DkH3Image {
            data: latent.as_ptr(),
            len: latent.len(),
            height: 2,
            width: 3,
            ticks,
            prune_ratio: 0.0,
        };
        let images = [image(&picture, 1), image(&video, 4)];
        let clip = vec![0.5f32; 64 * 5];
        let audio = [DkH3Audio { data: clip.as_ptr(), len: clip.len() }];
        let guide = vec![0.5f32; 24 * 2 * 3];
        let guides = [0, 9].map(|frame| DkFrameGuide { frame, data: guide.as_ptr(), len: guide.len() });
        for (rows, with_references) in [(1, false), (3, false), (77, true)] {
            let (text, tags) = (vec![0.5f32; rows * WIDTH], vec![1u8; rows]);
            let mut prompt = DkH3Prompt {
                data: text.as_ptr(),
                len: text.len(),
                tags: std::ptr::null(),
                tag_count: 0,
                images: std::ptr::null(),
                image_count: 0,
                audio: std::ptr::null(),
                audio_count: 0,
            };
            let mut described: (usize, Vec<usize>, &[DkFrameGuide]) = (0, Vec::new(), &[]);
            if with_references {
                (prompt.tags, prompt.tag_count) = (tags.as_ptr(), rows);
                (prompt.images, prompt.image_count) = (images.as_ptr(), images.len());
                (prompt.audio, prompt.audio_count) = (audio.as_ptr(), audio.len());
                let latents = vec![picture.len(), video.len(), clip.len(), guide.len(), guide.len()];
                described = (rows, latents, &guides);
            }
            let (tagged, latents, guides) = described;
            let before = pool.held_bytes();
            let imported = unsafe { imported(&prompt, guides, WIDTH, 7, latent) }.unwrap();
            let held = pool.held_bytes() - before;
            assert_eq!(prompt_host_bytes(text.len(), tagged, &latents), Some(held), "{rows} rows");
            let values = text.len() + latents.iter().sum::<usize>();
            assert_eq!(held, 4 * values + 8 * tagged);
            // The copies the admission is told of are all of them.
            let told: usize = imported.host_copies().iter().map(|copy| copy.counted_bytes()).sum();
            assert_eq!(told, held);
            // A clone shares the copies and their count, and a prompt counted again is
            // counted once.
            let mut shared = imported.clone();
            assert_eq!(pool.held_bytes() - before, held);
            drop(imported);
            shared.count_owned_copies();
            assert_eq!(pool.held_bytes() - before, held);
            drop(shared);
            assert_eq!(pool.held_bytes(), before);
        }
        assert_eq!(prompt_host_bytes(usize::MAX / 4, 0, &[1]), None);
        assert_eq!(prompt_host_bytes(1, usize::MAX / 8 + 1, &[]), None);
    }

    /// A call under a grant copies its negative prompt only when the sampler runs it. A
    /// call without a grant copies any negative it is given, as it did before grants.
    #[test]
    fn a_managed_call_copies_no_negative_its_sampler_does_not_run() {
        for (managed, given, cfg, copied) in [
            (true, true, 1.0, false),
            (true, false, 1.0, false),
            (true, true, 3.5, true),
            // The import then fails for the missing prompt, as CFG requires one.
            (true, false, 3.5, true),
            (false, true, 1.0, true),
            (false, false, 1.0, false),
            (false, true, 3.5, true),
            (false, false, 3.5, true),
            (true, true, 0.0, true),
            (true, true, 1.000_001, true),
        ] {
            assert_eq!(copies_negative(managed, given, cfg), copied, "{managed} {given} {cfg}");
        }
    }

    /// The sampler makes one copy of the hint of each control it applies, at the hint's
    /// size, which every rank reads. A control of zero strength is skipped unread, and a
    /// hint of another channel count or length is refused before anything is copied.
    #[test]
    fn the_sampler_copies_one_hint_for_each_control_it_applies() {
        let _turn = dinkster_hal::device_test_guard();
        let pool = dinkster_hal::HostRamPool::global();
        // A latent of 2 frames, 3 high and 4 wide.
        let latent = [2, 3, 4];
        let control = |data: &[f32], channels: usize, strength: f32| DkH3Control {
            checkpoint: c"patch.safetensors".as_ptr(),
            data: data.as_ptr(),
            len: data.len(),
            channels,
            strength,
            start: 0.0,
            end: 1.0,
        };
        let (narrow, wide) = (vec![0.5f32; 24 * 24], vec![0.25f32; 49 * 24]);
        let unread = DkH3Control { data: std::ptr::null(), ..control(&[0.0; 5], 7, 0.0) };
        let controls = [control(&narrow, 24, 0.8), control(&wide, 49, 0.0), unread, control(&wide, 49, 1.0)];
        unsafe {
            let applied = applied_controls(controls.as_ptr(), controls.len(), latent).unwrap();
            let channels: Vec<usize> = applied.iter().map(|(_, control)| control.channels).collect();
            assert_eq!(channels, [24, 49]);

            let before = pool.held_bytes();
            let slots = control_slots(&applied, latent);
            let copies = hint_copies(&slots);
            let sizes: Vec<usize> = copies.iter().map(|copy| copy.counted_bytes()).collect();
            assert_eq!(sizes, [4 * 24 * 24, 4 * 49 * 24]);
            assert_eq!(pool.held_bytes() - before, 4 * (24 + 49) * 24);
            // A second rank is handed the slots and reads the same two buffers.
            let second_rank = slots.clone();
            let address = |copy: &Arc<dyn HostCopy>| Arc::as_ptr(copy) as *const ();
            let named: Vec<_> = hint_copies(&second_rank).iter().map(address).collect();
            assert_eq!(named, copies.iter().map(address).collect::<Vec<_>>());
            assert_eq!(pool.held_bytes() - before, 4 * (24 + 49) * 24);
            drop((slots, second_rank, copies));
            assert_eq!(pool.held_bytes(), before);

            for (channels, values) in [(25, 25 * 24), (1, 24), (48, 48 * 24), (24, 24 * 24 - 1), (49, 24 * 24)] {
                let hint = vec![0.0f32; values];
                let refused = applied_controls(&control(&hint, channels, 1.0), 1, latent);
                assert!(refused.is_err(), "{channels} channels in {values} values");
            }
            assert_eq!(pool.held_bytes(), before);
        }
    }

    static HELD_WHILE_SAMPLING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REQUIRED_WHILE_SAMPLING: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(usize::MAX);

    extern "C" fn note_held(_step: usize, _steps: usize) -> bool {
        let pool = dinkster_hal::HostRamPool::global();
        HELD_WHILE_SAMPLING.fetch_max(pool.held_bytes(), std::sync::atomic::Ordering::Relaxed);
        REQUIRED_WHILE_SAMPLING.fetch_min(pool.required_bytes(), std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// One two-step sample of a small clip. Returns the video and audio latents, the most
    /// the host pool held when a step was reported, and the least it then counted as
    /// admitted and not yet allocated.
    unsafe fn sample(
        handle: *mut DkDiffusionHandle,
        cfg: f32,
        positive: &[f32],
        negative: Option<&[f32]>,
        controls: &[DkH3Control],
    ) -> std::result::Result<(Vec<f32>, Vec<f32>, usize, usize), String> {
        let [frames, height, width, audio_frames] = [2, 4, 4, 4];
        let prompt = |text: &[f32]| DkH3Prompt {
            data: text.as_ptr(),
            len: text.len(),
            tags: std::ptr::null(),
            tag_count: 0,
            images: std::ptr::null(),
            image_count: 0,
            audio: std::ptr::null(),
            audio_count: 0,
        };
        let negative = negative.map(prompt);
        let mut video = vec![0f32; 24 * frames * height * width];
        let mut audio = vec![0f32; 32 * 2 * audio_frames];
        HELD_WHILE_SAMPLING.store(0, std::sync::atomic::Ordering::Relaxed);
        REQUIRED_WHILE_SAMPLING.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
        let rc = dk_sample_conditioned_av_f32_with_events_v10(
            handle,
            1,
            2374,
            2,
            cfg,
            c"euler".as_ptr(),
            std::ptr::null(),
            c"auto".as_ptr(),
            c"{}".as_ptr(),
            &prompt(positive),
            negative.as_ref().map_or(std::ptr::null(), |negative| negative),
            std::ptr::null(),
            0,
            controls.as_ptr(),
            controls.len(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            frames,
            height,
            width,
            audio_frames,
            video.as_mut_ptr(),
            video.len(),
            audio.as_mut_ptr(),
            audio.len(),
            None,
            Some(note_held),
            None,
        );
        if rc != 0 {
            return Err(std::ffi::CStr::from_ptr(crate::dk_last_error_message()).to_string_lossy().into_owned());
        }
        Ok((
            video,
            audio,
            HELD_WHILE_SAMPLING.load(std::sync::atomic::Ordering::Relaxed),
            REQUIRED_WHILE_SAMPLING.load(std::sync::atomic::Ordering::Relaxed),
        ))
    }

    /// With a real checkpoint, through the exports a worker calls. At a CFG of one a call
    /// under a grant gives the same latents with a negative prompt as without one and
    /// holds no copy of it, while a call without a grant still copies the negative it is
    /// given and gives those latents too. At any other CFG the negative is copied and
    /// changes the result, under a grant as without one, and a call that has none fails.
    #[test]
    #[ignore = "needs a GPU and DINKSTER_H3_DIFFUSION, a MiniMax H3 diffusion checkpoint"]
    fn a_negative_the_sampler_does_not_run_changes_no_latent() {
        check_sample(None);
    }

    #[test]
    #[ignore = "needs a GPU, a pruned DINKSTER_H3_DIFFUSION and its DINKSTER_H3_CONTROL patch"]
    fn a_control_hint_is_counted_once_even_when_both_prompts_run() {
        check_sample(Some(std::env::var("DINKSTER_H3_CONTROL").expect("DINKSTER_H3_CONTROL")));
    }

    fn check_sample(patch: Option<String>) {
        let _turn = dinkster_hal::device_test_guard();
        let declared = patch.as_ref().map(|path| {
            serde_json::json!({"path": path, "latent": [2, 4, 4], "channels": 49})
        });
        let controls_json = serde_json::to_string(declared.as_slice()).unwrap();
        let patch = patch.map(|path| std::ffi::CString::new(path).unwrap());
        let hint = [0.25f32; 49 * 2 * 4 * 4];
        let control = patch.as_ref().map(|path| DkH3Control {
            checkpoint: path.as_ptr(), data: hint.as_ptr(), len: hint.len(), channels: 49,
            strength: 0.75, start: 0.0, end: 1.0,
        });
        let hint_bytes = if control.is_some() { std::mem::size_of_val(&hint) } else { 0 };
        let path = std::env::var("DINKSTER_H3_DIFFUSION").expect("DINKSTER_H3_DIFFUSION");
        let checkpoint = std::ffi::CString::new(path.as_str()).unwrap();
        let said = || unsafe { std::ffi::CStr::from_ptr(crate::dk_last_error_message()) }.to_string_lossy().into_owned();
        // The device budget of each backend, in MiB.
        let budget = std::env::var("DINKSTER_H3_DEVICE_MIB").map_or(12 << 10, |mib| mib.parse::<usize>().unwrap()) << 20;
        unsafe {
            // Without a grant.
            let backend = crate::dk_backend_create(budget);
            assert!(!backend.is_null(), "{}", said());
            let direct = dk_mgpu_diffusion_engine_create_with_adapters(
                &backend.cast_const(), 1, checkpoint.as_ptr(), c"[]".as_ptr(),
            );
            assert!(!direct.is_null(), "{}", said());
            let dim = (*direct).execution.run_ungranted().unwrap().context_dim();
            let text = |rows: usize, scale: f32| -> Vec<f32> {
                (0..rows * dim).map(|i| scale * ((i % 97) as f32 / 97.0 - 0.5)).collect()
            };
            let (positive, negative) = (text(3, 1.0), text(5, -0.7));
            let copy = 4 * negative.len();
            let sample = |handle, cfg, positive: &[f32], negative: Option<&[f32]>| {
                sample(handle, cfg, positive, negative, control.as_slice())
            };
            // The first sample leaves the rows it computed behind for the others.
            sample(direct, 1.0, &positive, None).unwrap();
            let alone = sample(direct, 1.0, &positive, None).unwrap();
            let beside = sample(direct, 1.0, &positive, Some(&negative)).unwrap();
            assert_eq!((&alone.0, &alone.1), (&beside.0, &beside.1));
            assert_eq!(beside.2 - alone.2, copy, "a call without a grant copies the negative it is given");
            let guided = sample(direct, 3.5, &positive, Some(&negative)).unwrap();
            assert_ne!(guided.0, alone.0);
            assert!(sample(direct, 3.5, &positive, None).unwrap_err().contains("Missing negative prompt"));
            crate::dk_mgpu_diffusion_engine_destroy(direct);
            crate::dk_backend_destroy(backend);

            // Under a grant that declared the clip `sample` draws, and counted the negative
            // for a CFG of 3.5 and not for one.
            let backend = crate::dk_backend_create(budget);
            let open = |cfg: f32| {
                let spec = format!(
                    r#"{{"weights": [{{"kind": "minimax_h3.diffusion", "path": {path:?}, "controls": {controls_json}}}],
                        "schedule": {{"steps": 2, "sampler": "euler"}},
                        "latent": {{"video": [1, 24, 2, 4, 4], "audio": [1, 32, 2, 4]}},
                        "conditioning": {{"cfg": {cfg:?}, "positive": {{"shape": [3, {dim}]}},
                            "negative": {{"shape": [5, {dim}]}}}}}}"#
                );
                let spec = std::ffi::CString::new(spec).unwrap();
                let none = std::ptr::null();
                let grant = crate::managed::dk_managed_grant_open(spec.as_ptr(), none, 0, none, 0, &mut [0; 2]);
                assert_ne!(grant, 0, "{}", said());
                let limit = crate::managed::dk_managed_grant_assign_device(grant, backend, budget);
                assert!(limit != 0 && limit != usize::MAX, "{}", said());
                grant
            };
            let unguided = open(1.0);
            let managed = crate::managed::dk_managed_h3_sampler_create(
                unguided, &backend.cast_const(), 1, checkpoint.as_ptr(), c"[]".as_ptr(),
            );
            assert!(!managed.is_null(), "{}", said());
            // Each sample is a call that binds its grant first.
            let sample_under = |grant: u64, cfg: f32, negative: Option<&[f32]>| {
                assert_eq!(crate::managed::dk_managed_diffusion_bind(grant, managed), 0, "{}", said());
                sample(managed, cfg, &positive, negative)
            };
            sample_under(unguided, 1.0, None).unwrap();
            // What the grant's admission still counts as yet to be allocated, between samples.
            let pool = dinkster_hal::HostRamPool::global();
            let idle = pool.required_bytes();
            let refined = |rows: usize| {
                dinkster_models::minimax_h3::refined_text_host_bytes(rows * dim).unwrap()
            };
            let managed_alone = sample_under(unguided, 1.0, None).unwrap();
            let managed_beside = sample_under(unguided, 1.0, Some(&negative)).unwrap();
            assert_eq!((&managed_alone.0, &managed_alone.1), (&alone.0, &alone.1));
            assert_eq!((&managed_beside.0, &managed_beside.1), (&alone.0, &alone.1));
            assert_eq!(managed_beside.2, managed_alone.2, "a call under a grant copies no negative it does not run");
            // While a sample runs, its copy of the text and the text its model refined from
            // it are allocated and counted as that alone. They count as yet to come again
            // when the sample returns.
            assert_eq!(idle - managed_alone.3, 4 * positive.len() + refined(3) + hint_bytes);
            assert_eq!(managed_beside.3, managed_alone.3);
            assert_eq!(pool.required_bytes(), idle);
            crate::managed::dk_managed_grant_close(unguided);

            let grant = open(3.5);
            let idle = pool.required_bytes();
            let managed_guided = sample_under(grant, 3.5, Some(&negative)).unwrap();
            assert_eq!((&managed_guided.0, &managed_guided.1), (&guided.0, &guided.1));
            assert_eq!(
                idle - managed_guided.3,
                4 * (positive.len() + negative.len()) + refined(3) + refined(5) + hint_bytes
            );
            assert!(sample_under(grant, 3.5, None).unwrap_err().contains("Missing negative prompt"));
            assert_eq!(pool.required_bytes(), idle);
            crate::managed::dk_managed_grant_close(grant);
            crate::dk_mgpu_diffusion_engine_destroy(managed);
            crate::dk_backend_destroy(backend);
        }
    }
}

/// Full denoise with optional clean channel-major prefixes. Lengths are in f32 elements.
/// The sample runs on the `rank_count` ranks of the handle that `ranks` names, the
/// first of them as its rank zero, or on the first of those that its split uses.
/// Under a grant those are the ranks the grant's limits choose,
/// which `dk_sampling_dispatched_ranks` names to the dispatch callback.
/// The cancellation probe may run on any sampling rank until the call returns.
#[no_mangle]
pub unsafe extern "C" fn dk_sample_conditioned_av_f32_with_events_v11(
    handle: *mut DkDiffusionHandle,
    ranks: *const usize,
    rank_count: usize,
    seed: u64,
    steps: usize,
    cfg: f32,
    sampler: *const c_char,
    attention: *const c_char,
    strategy: *const c_char,
    windows: *const c_char,
    positive: &DkH3Prompt,
    negative: *const DkH3Prompt,
    guides: *const DkFrameGuide,
    guide_count: usize,
    controls: *const DkH3Control,
    control_count: usize,
    video_prefix: *const f32,
    video_prefix_len: usize,
    audio_prefix: *const f32,
    audio_prefix_len: usize,
    frames: usize,
    height: usize,
    width: usize,
    audio_frames: usize,
    video: *mut f32,
    video_len: usize,
    audio: *mut f32,
    audio_len: usize,
    cancelled: Option<extern "C" fn() -> bool>,
    progress: Option<extern "C" fn(usize, usize) -> bool>,
    dispatch: Option<DkDispatch>,
) -> i32 {
    sample_conditioned_av(
        handle,
        granted_ranks(ranks, rank_count),
        None,
        seed,
        steps,
        cfg,
        sampler,
        attention,
        strategy,
        windows,
        positive,
        negative,
        guides,
        guide_count,
        controls,
        control_count,
        video_prefix,
        video_prefix_len,
        audio_prefix,
        audio_prefix_len,
        frames,
        height,
        width,
        audio_frames,
        video,
        video_len,
        audio,
        audio_len,
        cancelled,
        progress,
        |ranks, split, reason| report_sample_dispatch(dispatch, ranks, split, reason),
    )
}

/// Like v11, with an explicit full Euler schedule. `sigmas` must point to
/// `sigma_count` readable floats that remain valid until the call returns.
#[no_mangle]
pub unsafe extern "C" fn dk_sample_conditioned_av_f32_with_events_v12(
    handle: *mut DkDiffusionHandle,
    ranks: *const usize,
    rank_count: usize,
    seed: u64,
    steps: usize,
    cfg: f32,
    sampler: *const c_char,
    attention: *const c_char,
    strategy: *const c_char,
    windows: *const c_char,
    positive: &DkH3Prompt,
    negative: *const DkH3Prompt,
    guides: *const DkFrameGuide,
    guide_count: usize,
    controls: *const DkH3Control,
    control_count: usize,
    video_prefix: *const f32,
    video_prefix_len: usize,
    audio_prefix: *const f32,
    audio_prefix_len: usize,
    frames: usize,
    height: usize,
    width: usize,
    audio_frames: usize,
    video: *mut f32,
    video_len: usize,
    audio: *mut f32,
    audio_len: usize,
    cancelled: Option<extern "C" fn() -> bool>,
    progress: Option<extern "C" fn(usize, usize) -> bool>,
    dispatch: Option<DkDispatch>,
    sigmas: *const f32,
    sigma_count: usize,
) -> i32 {
    sample_conditioned_av(
        handle, granted_ranks(ranks, rank_count), Some((sigmas, sigma_count)), seed, steps,
        cfg, sampler, attention, strategy, windows, positive, negative, guides, guide_count,
        controls, control_count, video_prefix, video_prefix_len, audio_prefix, audio_prefix_len,
        frames, height, width, audio_frames, video, video_len, audio, audio_len, cancelled, progress,
        |ranks, split, reason| report_sample_dispatch(dispatch, ranks, split, reason),
    )
}

/// `dk_sample_conditioned_av_f32_with_events_v11` on the handle's first `granted` ranks,
/// for a caller whose `dispatch` takes the ranks and the split without the reason.
#[no_mangle]
pub unsafe extern "C" fn dk_sample_conditioned_av_f32_with_events_v10(
    handle: *mut DkDiffusionHandle,
    granted: usize,
    seed: u64,
    steps: usize,
    cfg: f32,
    sampler: *const c_char,
    attention: *const c_char,
    strategy: *const c_char,
    windows: *const c_char,
    positive: &DkH3Prompt,
    negative: *const DkH3Prompt,
    guides: *const DkFrameGuide,
    guide_count: usize,
    controls: *const DkH3Control,
    control_count: usize,
    video_prefix: *const f32,
    video_prefix_len: usize,
    audio_prefix: *const f32,
    audio_prefix_len: usize,
    frames: usize,
    height: usize,
    width: usize,
    audio_frames: usize,
    video: *mut f32,
    video_len: usize,
    audio: *mut f32,
    audio_len: usize,
    cancelled: Option<extern "C" fn() -> bool>,
    progress: Option<extern "C" fn(usize, usize) -> bool>,
    dispatch: Option<extern "C" fn(usize, *const c_char) -> bool>,
) -> i32 {
    let mut told: Option<(usize, String)> = None;
    sample_conditioned_av(
        handle,
        Ok((0..granted).collect()),
        None,
        seed,
        steps,
        cfg,
        sampler,
        attention,
        strategy,
        windows,
        positive,
        negative,
        guides,
        guide_count,
        controls,
        control_count,
        video_prefix,
        video_prefix_len,
        audio_prefix,
        audio_prefix_len,
        frames,
        height,
        width,
        audio_frames,
        video,
        video_len,
        audio,
        audio_len,
        cancelled,
        progress,
        |ranks, split, _| {
            // This callback takes no reason, so a report that differs only in its
            // reason would repeat the one before it.
            DISPATCHED.with(|kept| kept.replace(ranks.to_vec()));
            let ranks = ranks.len();
            if told == Some((ranks, split.to_owned())) {
                return Ok(());
            }
            if let Some(callback) = dispatch {
                let name = std::ffi::CString::new(split)?;
                ensure!(callback(ranks, name.as_ptr()), "Sampling dispatch callback failed");
            }
            told = Some((ranks, split.to_owned()));
            Ok(())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn explicit_euler_preserves_full_steps_only() {
        let schedule = |values: &[f32]| unsafe {
            av_schedule(2, SamplerKind::Euler, Some((values.as_ptr(), values.len())))
        };
        let full = [1.0, 0.71, 0.0];
        assert_eq!(schedule(&full).unwrap(), full);
        for invalid in [[0.9, 0.7, 0.0], [1.0, 0.7, 0.1], [1.0, 1.0, 0.0], [1.0, f32::NAN, 0.0]] {
            assert!(schedule(&invalid).is_err());
        }
        assert!(schedule(&[1.0, 0.0]).is_err());
        unsafe {
            assert!(av_schedule(2, SamplerKind::Heun, Some((full.as_ptr(), 3))).is_err());
            assert_eq!(av_schedule(2, SamplerKind::Heun, None).unwrap(), simple_sample_schedule(2, SamplerKind::Heun).unwrap());
        }
    }

    /// The count `dk_h3_sampling_ranks_v2` returns for a 33-frame clip.
    fn h3_ranks(available: usize, steps: usize, cfg: f32, strategy: &str, controlled: bool, windows: &str) -> usize {
        let (strategy, windows) = (CString::new(strategy).unwrap(), CString::new(windows).unwrap());
        unsafe {
            dk_h3_sampling_ranks_v2(
                available, steps, cfg, strategy.as_ptr(), controlled, windows.as_ptr(), 33, 8, 8, 40,
            )
        }
    }

    /// The export that plans MiniMax-H3 from its latent sizes chooses as the shared
    /// selection does when every offered device holds the model.
    #[test]
    fn the_h3_planning_export_without_budgets_follows_the_shared_selection() {
        assert_eq!(h3_ranks(1, 20, 4.0, "auto", false, ""), 1);
        assert_eq!(h3_ranks(2, 20, 4.0, "auto", false, ""), 2);
        assert_eq!(h3_ranks(4, 20, 4.0, "auto", false, ""), 2, "CFG has two predictions");
        assert_eq!(h3_ranks(4, 20, 1.0, "auto", false, ""), 1, "one prediction needs one device");
        // A sequence split does not run with controls, and CFG keeps the second device.
        assert_eq!(h3_ranks(4, 20, 4.0, "sequence", true, ""), 2);
        assert_eq!(h3_ranks(4, 20, 1.0, "ring", true, ""), 1);
        assert_eq!(h3_ranks(4, 20, 4.0, "require:sequence", true, ""), 0);
        assert_eq!(h3_ranks(4, 20, 4.0, "require:guidance", true, ""), 2);

        // 33 frames in windows of 9 that overlap by 3 are five windows a step.
        let windows = r#"{"temporal": {"schedule": "standard_static", "fuse_method": "pyramid",
            "context_length": 9, "context_overlap": 3}}"#;
        assert_eq!(h3_ranks(8, 20, 1.0, "auto", false, windows), 5);
        assert_eq!(h3_ranks(3, 20, 4.0, "auto", false, windows), 3);
        assert_eq!(h3_ranks(3, 20, 4.0, "guidance", false, windows), 3, "windows come first");

        for (available, steps, cfg, strategy) in
            [(0, 20, 4.0, "auto"), (2, 0, 4.0, "auto"), (2, 20, f32::NAN, "auto"), (2, 20, 4.0, "rows")]
        {
            assert_eq!(h3_ranks(available, steps, cfg, strategy, false, ""), 0);
        }
    }
}
