//! Sampling with a model's blocks split over devices in order (the `weights` strategy).
//!
//! Every device is an ordinary rank of the model over the one host copy of its weights.
//! Its block window names the blocks it holds whole and runs, and a prediction is one
//! pass of `dinkster_nn::run_block_pipeline` over the ranks in stage order. A family
//! takes part by giving its ranks as `BlockRanks`; choosing the cut, placing it, moving
//! it when a device refuses memory and giving the split up are the same for all.

use super::*;
use dinkster_hal::multigpu::MultiGpuCommClique;
use dinkster_hal::DeviceMemoryRefused;
use dinkster_nn::{plan_block_cut, run_block_pipeline, BlockSpan, BlockWindowDoesNotFit, StageLink};
use std::cell::{Cell, RefCell};
use std::ops::Range;

/// Why a model's blocks are not split over the devices of a sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockSplitRefused {
    /// The family has no forward over a span of blocks.
    Unsupported,
    OneDevice,
    /// Control residuals and reference tokens are buffers on one device.
    Controls,
    Windows,
    /// Adapters merged into the weights are tracked for every block of one device.
    MergedAdapters,
    GuidancePerturbations,
    /// The blocks are not in a weight arena over one host copy.
    Backing,
    /// No cut leaves every device its blocks whole beside what a pass needs. `stage` is
    /// the device, by its place among the stages, that was last refused memory, if one
    /// was: none is when the devices' room together is less than the blocks.
    Memory { stage: Option<usize> },
    /// A required split names shares, and the device at place `stage` among the stages
    /// was refused memory for the blocks its share gives it. The cut is not moved.
    Shares { stage: usize },
}

impl std::fmt::Display for BlockSplitRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Unsupported => write!(f, "this model does not split its weights over GPUs"),
            Self::OneDevice => write!(f, "one GPU is available to this model"),
            Self::Controls => {
                write!(f, "a weights split does not carry controls or reference latents between GPUs")
            }
            Self::Windows => write!(f, "a weights split does not support context windows"),
            Self::MergedAdapters => {
                write!(f, "a weights split does not support adapters merged into the weights")
            }
            Self::GuidancePerturbations => {
                write!(f, "a weights split does not support guidance perturbations")
            }
            Self::Backing => write!(f, "the model's weights are not held for a weights split"),
            Self::Memory { stage: None } => {
                write!(f, "the GPUs' memory cannot hold the model's weights split among them")
            }
            Self::Memory { stage: Some(stage) } => write!(
                f,
                "the GPUs' memory cannot hold the model's weights split among them (GPU at place {stage} was refused)"
            ),
            Self::Shares { stage } => write!(
                f,
                "the GPU at place {stage} cannot hold the blocks its required share of the weights gives it"
            ),
        }
    }
}

impl std::error::Error for BlockSplitRefused {}

/// A model as one stage of a block split: the blocks its device holds.
pub trait BlockStage {
    /// Why the model as it is set up cannot be a stage, if it cannot.
    fn block_split_refused(&self) -> Option<BlockSplitRefused>;
    /// Device memory each block takes when it is resident whole. Empty for blocks that
    /// are not in a weight arena.
    fn block_device_bytes(&self) -> Vec<usize>;
    fn block_window(&self) -> Option<Range<usize>>;
    /// See `dinkster_nn::BlockStreamer::set_block_window`.
    fn set_block_window(&mut self, window: Option<Range<usize>>) -> Result<()>;
    /// See `dinkster_nn::BlockStreamer::block_room_bytes`.
    fn block_room_bytes(&self) -> usize;
}

/// The ranks of one family as the stages of a block split, in stage order.
pub trait BlockRanks {
    fn stages(&self) -> usize;
    fn model(&mut self, stage: usize) -> &mut dyn DiffusionModel;
    /// Stage `stage`'s part of one prediction: the model's own forward over its block
    /// window, given `span` as it is. The last stage returns the prediction.
    fn forward(
        &mut self,
        stage: usize,
        primary: &[f32],
        secondary: &[f32],
        sigma: f32,
        cond: &DiffusionConditioning,
        span: BlockSpan<'_>,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>>;
    /// Lets the pool take the scratch of the stage's forward. Nothing else releases it.
    fn idle(&mut self, stage: usize);
}

/// A model that predicts one stream, as a stage of a block split.
pub(super) trait SpanVelocity: DiffusionModel {
    /// This stage's part of a prediction: `forward_raw_host_f32` without controls, over
    /// the model's block window and given `span` as it is. The last stage returns the
    /// prediction.
    fn span_velocity(
        &mut self,
        x_f32: &[f32],
        shape: DiffusionTensorShape,
        sigma: f32,
        cond: &DiffusionConditioning,
        span: BlockSpan<'_>,
    ) -> Result<Option<Vec<f32>>>;
}

/// The ranks of a family that predicts one stream, as the stages of a block split.
pub(super) struct OneStreamRanks<'a, M> {
    models: Vec<&'a mut M>,
    shape: DiffusionTensorShape,
}

impl<'a, M: SpanVelocity> OneStreamRanks<'a, M> {
    pub(super) fn boxed(
        first: &'a mut M,
        peers: &'a mut [&mut dyn DiffusionModel],
        shape: DiffusionTensorShape,
    ) -> Result<Box<dyn BlockRanks + 'a>> {
        Ok(Box::new(Self { models: ranks_of_one_family(first, peers)?, shape }))
    }
}

impl<M: SpanVelocity> BlockRanks for OneStreamRanks<'_, M> {
    fn stages(&self) -> usize {
        self.models.len()
    }
    fn model(&mut self, stage: usize) -> &mut dyn DiffusionModel {
        &mut *self.models[stage]
    }
    fn forward(
        &mut self,
        stage: usize,
        primary: &[f32],
        _secondary: &[f32],
        sigma: f32,
        cond: &DiffusionConditioning,
        span: BlockSpan<'_>,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        let out = self.models[stage].span_velocity(primary, self.shape, sigma, cond, span)?;
        Ok(out.map(|prediction| (prediction, Vec::new())))
    }
    fn idle(&mut self, stage: usize) {
        DiffusionModel::leave_workspace_idle(&mut *self.models[stage]);
    }
}

/// The ranks of a block split as models of one family.
pub(super) fn ranks_of_one_family<'a, M: DiffusionModel>(
    first: &'a mut M,
    peers: &'a mut [&mut dyn DiffusionModel],
) -> Result<Vec<&'a mut M>> {
    let mut models = vec![first];
    for peer in peers {
        models.push(
            (&mut **peer as &mut dyn std::any::Any)
                .downcast_mut::<M>()
                .context("The ranks of a weights split must use the same model family")?,
        );
    }
    Ok(models)
}

/// Why `ranks` as they are set up cannot run a block split under `guider`, if they
/// cannot. Nothing is placed or moved to find out.
pub(super) fn block_split_refused(
    ranks: &mut [&mut dyn DiffusionModel],
    guider: &CFGGuider<'_>,
) -> Option<BlockSplitRefused> {
    use BlockSplitRefused as Refused;
    if ranks.len() < 2 {
        return Some(Refused::OneDevice);
    }
    if guider.slg.is_some() || guider.pag_or_stg.is_some() || guider.modality_guidance.is_some() {
        return Some(Refused::GuidancePerturbations);
    }
    let mut blocks: Option<Vec<usize>> = None;
    for rank in ranks.iter_mut() {
        let Some(stage) = rank.block_stage() else {
            return Some(Refused::Unsupported);
        };
        if let Some(refused) = stage.block_split_refused() {
            return Some(refused);
        }
        let bytes = stage.block_device_bytes();
        if bytes.is_empty() || blocks.as_ref().is_some_and(|first| *first != bytes) {
            return Some(Refused::Backing);
        }
        blocks = Some(bytes);
    }
    // Two stages on one device hold between them what one rank holds alone there.
    // Stages that compute in host memory have no device to share.
    let device = |rank: &&mut dyn DiffusionModel| {
        let backend = rank.backend();
        (!backend.computes_in_host_memory()).then(|| (backend.kind(), backend.device_ordinal()))
    };
    let devices: Vec<_> = ranks.iter().filter_map(device).collect();
    let distinct = (1..devices.len()).all(|s| !devices[..s].contains(&devices[s]));
    (!distinct).then_some(Refused::OneDevice)
}

/// Lifts the block window of every rank that has one, so that the ranks run the model
/// whole again. `stay` ranks keep running and place their other blocks; the others leave
/// their devices first, so that nothing is read for a rank that does not run.
pub(super) fn lift_block_windows(ranks: &mut [&mut dyn DiffusionModel], stay: usize) -> Result<()> {
    for (place, rank) in ranks.iter_mut().enumerate() {
        if rank.block_stage().is_none_or(|stage| stage.block_window().is_none()) {
            continue;
        }
        rank.backend().bind_thread();
        if place >= stay && !rank.is_parked() {
            rank.park_to_host()?;
        }
        if let Some(stage) = rank.block_stage() {
            stage.set_block_window(None)?;
        }
    }
    Ok(())
}

/// Whether `error` says a device or its budget has no room: for a stage's blocks whole,
/// or for what its pass needs beside them.
fn refuses_memory(error: &anyhow::Error) -> bool {
    error.is::<DeviceMemoryRefused>() || error.is::<BlockWindowDoesNotFit>()
}

/// `refused` with the device error that led to it, when it is a refusal of the split.
fn because(refused: anyhow::Error, cause: anyhow::Error) -> anyhow::Error {
    match refused.downcast_ref::<BlockSplitRefused>() {
        Some(&refusal) => cause.context(refusal),
        None => refused,
    }
}

/// Under `DK_ARENA_TRACE=1`, prints a line for each cut a split places and each refusal
/// that moves one.
fn trace(line: impl FnOnce() -> String) {
    if std::env::var("DK_ARENA_TRACE").as_deref() == Ok("1") {
        eprintln!("[weights] {}", line());
    }
}

/// `stop`, which ends a sample for a refusal of its split, followed by what the device
/// said when `refused` reports it.
fn with_device_error(stop: anyhow::Error, refused: &anyhow::Error) -> anyhow::Error {
    let device: Vec<String> = refused.chain().skip(1).map(ToString::to_string).collect();
    match device.is_empty() {
        true => stop,
        false => anyhow::Error::msg(device.join(": ")).context(format!("{stop:#}")),
    }
}

/// What a block split is asked to run and whom it tells what ran.
pub(super) struct BlockRun<'a> {
    /// Relative shares of the block bytes for the stages in order, or none to share
    /// them by the room each device has.
    pub shares: Option<Vec<u32>>,
    /// Run the shares' own cut or none: a device that is refused memory for the blocks
    /// its share gives it ends the split instead of giving blocks to the others.
    pub exact: bool,
    /// Run the cut the stages hold, when they hold one: the request is the one that cut
    /// last ran for.
    pub keep: bool,
    /// Told what runs: a cut once a prediction has run over it, again when a later cut
    /// replaces it, or why the split does not run. An error from it ends the sample;
    /// after a refusal it accepts, the sample runs on the first rank.
    #[allow(clippy::type_complexity)]
    pub settled: Box<dyn FnMut(std::result::Result<BlockCut<'_>, BlockSplitRefused>) -> Result<()> + 'a>,
}

/// The cut a prediction ran over.
pub(super) struct BlockCut<'a> {
    pub bounds: &'a [usize],
    /// The cut the requested shares name, when the devices' memory moved it.
    pub asked: Option<&'a [usize]>,
}

/// One sample's block split: its stages, the cut they hold and the link between them.
pub(super) struct BlockSplit<'a> {
    ranks: Box<dyn BlockRanks + 'a>,
    backends: Vec<Arc<CudaBackend>>,
    link: StageLink,
    block_bytes: Vec<usize>,
    shares: Option<Vec<u32>>,
    /// The cut the shares name: each stage ends at the block nearest its share.
    asked: Option<Vec<usize>>,
    exact: bool,
    /// The most each stage's blocks may take: lowered when the stage is refused memory.
    cap: Vec<usize>,
    /// The most a stage held on its device beside its blocks after its part of a pass.
    /// A pass's working memory is not known before one has run.
    beside: usize,
    /// The stage that was last refused memory.
    refused: Option<usize>,
    bounds: Vec<usize>,
}

impl<'a> BlockSplit<'a> {
    /// The split of `ranks`, which `block_split_refused` has passed, with no cut yet.
    /// `exact` runs the shares' own cut or fails with `BlockSplitRefused::Shares`.
    pub(super) fn new(
        mut ranks: Box<dyn BlockRanks + 'a>,
        shares: Option<Vec<u32>>,
        exact: bool,
    ) -> Result<Self> {
        let stages = ranks.stages();
        let mut backends = Vec::with_capacity(stages);
        let mut block_bytes = Vec::new();
        for s in 0..stages {
            let model = ranks.model(s);
            let backend = model.backend().clone();
            backend.bind_thread();
            // Scratch of an earlier sample is not this one's to count on.
            model.leave_workspace_idle();
            let stage = model.block_stage().context("A rank of a weights split has no blocks to split")?;
            block_bytes = stage.block_device_bytes();
            backends.push(backend);
        }
        // Peer copies need a direct link between every pair of CUDA devices; the host
        // carries the hidden state between the rest.
        let cuda = backends.iter().all(|backend| backend.kind() == dinkster_hal::BackendKind::Cuda);
        let link = match cuda.then(|| MultiGpuCommClique::new(backends.clone(), 1024, 1 << 20)) {
            Some(Ok(clique)) if clique.has_direct_p2p() => StageLink::Clique(clique),
            _ => StageLink::Host,
        };
        let shares_named = shares.is_some();
        let unbounded = vec![usize::MAX; stages];
        let asked = shares.as_deref().and_then(|shares| plan_block_cut(&block_bytes, &unbounded, Some(shares), None));
        Ok(Self {
            ranks,
            backends,
            link,
            block_bytes,
            shares,
            asked,
            exact: exact && shares_named,
            cap: vec![usize::MAX; stages],
            beside: 0,
            refused: None,
            bounds: Vec::new(),
        })
    }

    /// Places a cut: the one the stages hold when `keep` and they hold one, which has
    /// run before and is not measured again, or one chosen for what the devices have.
    /// Fails with `BlockSplitRefused::Memory` in the error when no cut can be placed.
    pub(super) fn start(&mut self, keep: bool) -> Result<()> {
        if self.exact {
            // The cut the stages hold may be one their memory moved for a preference.
            let asked = self.asked.clone().ok_or(BlockSplitRefused::Memory { stage: None })?;
            self.bounds = asked;
            trace(|| format!("cut {:?} for required shares {:?}", self.bounds, self.shares));
            return self.place().map_err(|(stage, error)| self.unheld(stage, error));
        }
        let mut held = keep.then(|| vec![0]);
        for s in 0..self.backends.len() {
            let window = self.ranks.model(s).block_stage().and_then(|stage| stage.block_window());
            held = held.zip(window).and_then(|(mut bounds, window)| {
                (bounds.last() == Some(&window.start)).then(|| {
                    bounds.push(window.end);
                    bounds
                })
            });
        }
        let Some(bounds) = held.filter(|bounds| bounds.last() == Some(&self.block_bytes.len())) else {
            return self.cut();
        };
        self.bounds = bounds;
        match self.place() {
            Ok(()) => Ok(()),
            Err((stage, error)) => {
                let error = self.lower(stage, error)?;
                self.cut().map_err(|refused| because(refused, error))
            }
        }
    }

    /// The cut the stages hold, and the cut the shares name when it is another.
    pub(super) fn ran(&self) -> BlockCut<'_> {
        let asked = self.asked.as_deref().filter(|asked| *asked != self.bounds);
        BlockCut { bounds: &self.bounds, asked }
    }

    /// `error` from `stage` of a split that runs its shares' own cut: a refusal of
    /// memory ends the split.
    fn unheld(&self, stage: usize, error: anyhow::Error) -> anyhow::Error {
        if !refuses_memory(&error) {
            return error;
        }
        trace(|| format!("stage {stage} was refused memory for its required share: {error:#}"));
        error.context(BlockSplitRefused::Shares { stage })
    }

    /// Tells the stages after the first, which the sample has not prepared, its
    /// schedule, once they are on their devices.
    fn begin_sample(&mut self, sigmas: &[f32], substeps: &[f32]) {
        for s in 1..self.backends.len() {
            self.backends[s].bind_thread();
            self.ranks.model(s).set_active_sample_sigmas(sigmas, substeps);
        }
    }

    fn window_bytes(&self, stage: usize) -> usize {
        self.block_bytes[self.bounds[stage]..self.bounds[stage + 1]].iter().sum()
    }

    /// Takes from `stage` the memory `error` refused it and hands the error back, or
    /// fails with it when it says nothing about room.
    fn lower(&mut self, stage: usize, error: anyhow::Error) -> Result<anyhow::Error> {
        if !refuses_memory(&error) {
            return Err(error);
        }
        let fits = error.downcast_ref::<BlockWindowDoesNotFit>().map(|e| e.available_bytes);
        // At least one block leaves the stage, whatever the device says it has.
        let less = self.window_bytes(stage).saturating_sub(1);
        self.cap[stage] = self.cap[stage].min(less).min(fits.unwrap_or(usize::MAX));
        self.refused = Some(stage);
        trace(|| {
            let (cap, beside) = (self.cap[stage] >> 20, self.beside >> 20);
            format!("stage {stage} was refused memory for blocks {:?} and may hold {cap} MiB of blocks, with {beside} MiB held beside blocks: {error:#}", self.bounds[stage]..self.bounds[stage + 1])
        });
        Ok(error)
    }

    /// Chooses a cut within what each device has for its blocks and places it, moving
    /// it for as long as a device refuses the blocks it was given.
    fn cut(&mut self) -> Result<()> {
        let stages = self.backends.len();
        loop {
            let mut room = Vec::with_capacity(stages);
            for s in 0..stages {
                self.backends[s].bind_thread();
                let model = self.ranks.model(s);
                let parked = model.is_parked();
                let stage = model.block_stage().context("A rank of a weights split lost its blocks")?;
                if parked {
                    // A parked model places every block of its window when it returns:
                    // all of them without one, or those of an earlier cut. One block
                    // stands in until this cut is known, so that the device shows what
                    // the model holds beside its blocks.
                    stage.set_block_window(Some(s..s + 1))?;
                }
                if parked {
                    // Not even the weights every stage holds and one block fit.
                    model.resume_on_gpu(0).map_err(|error| match refuses_memory(&error) {
                        true => error.context(BlockSplitRefused::Memory { stage: Some(s) }),
                        false => error,
                    })?;
                }
                let backend = &self.backends[s];
                let reach = backend.allocated_vram_bytes() + backend.free_device_bytes();
                let stage = self.ranks.model(s).block_stage().unwrap();
                room.push(
                    stage
                        .block_room_bytes()
                        .min(reach.saturating_sub(self.beside))
                        .min(self.cap[s]),
                );
            }
            let previous = (!self.bounds.is_empty()).then_some(&self.bounds[..]);
            let Some(bounds) =
                plan_block_cut(&self.block_bytes, &room, self.shares.as_deref(), previous)
            else {
                trace(|| {
                    let room: Vec<usize> = room.iter().map(|bytes| bytes >> 20).collect();
                    format!("no cut for room of {room:?} MiB and shares {:?}", self.shares)
                });
                return Err(BlockSplitRefused::Memory { stage: self.refused }.into());
            };
            self.bounds = bounds;
            trace(|| {
                let room: Vec<usize> = room.iter().map(|bytes| bytes >> 20).collect();
                format!("cut {:?} for room of {room:?} MiB and shares {:?}", self.bounds, self.shares)
            });
            match self.place() {
                Ok(()) => return Ok(()),
                Err((stage, error)) => {
                    self.lower(stage, error)?;
                }
            }
        }
    }

    /// Gives every stage the blocks of `bounds`. Blocks leave a device before others
    /// join it, so no device holds both sets.
    fn place(&mut self) -> std::result::Result<(), (usize, anyhow::Error)> {
        let stages = self.backends.len();
        for grows in [false, true] {
            for s in 0..stages {
                self.backends[s].bind_thread();
                let window = self.bounds[s]..self.bounds[s + 1];
                let model = self.ranks.model(s);
                let stage = model.block_stage().expect("checked when the split opened");
                let shrinks = stage
                    .block_window()
                    .is_none_or(|now| window.start >= now.start && window.end <= now.end);
                if grows || shrinks {
                    stage.set_block_window(Some(window)).map_err(|error| (s, error))?;
                }
                if grows && model.is_parked() {
                    model.resume_on_gpu(0).map_err(|error| (s, error))?;
                }
            }
        }
        Ok(())
    }

    /// One pass over the cut. A stage's error comes back with the stage.
    fn pass(
        &mut self,
        primary: &[f32],
        secondary: &[f32],
        sigma: f32,
        cond: &DiffusionConditioning,
        begin: &dyn Fn(&mut dyn DiffusionModel) -> Result<()>,
    ) -> std::result::Result<(Vec<f32>, Vec<f32>), (usize, anyhow::Error)> {
        let at = Cell::new(0);
        let beside = Cell::new(self.beside);
        let ranks = RefCell::new(&mut self.ranks);
        // SAFETY: `backends[s]` is the backend of the model `ranks.model(s)`, and
        // `BlockRanks::forward` gives the span as it is to that model's own forward over
        // its block window, whose buffers are the model's scratch. Only
        // `BlockRanks::idle` releases that scratch, and it is called from `stage_idle`
        // alone; nothing else runs on the ranks while they are lent to this sample.
        let out = unsafe {
            run_block_pipeline(
                &self.backends,
                &self.link,
                |s, span| {
                    at.set(s);
                    let mut ranks = ranks.borrow_mut();
                    begin(ranks.model(s))?;
                    let out = ranks.forward(s, primary, secondary, sigma, cond, span)?;
                    let model = ranks.model(s);
                    let held = model.mapped_vmm_bytes();
                    let other = model.backend().allocated_vram_bytes().saturating_sub(held);
                    beside.set(beside.get().max(other));
                    Ok(out)
                },
                |s| ranks.borrow_mut().idle(s),
            )
        };
        self.beside = beside.get();
        out.map_err(|error| (at.get(), error))
    }

    /// One prediction. A stage that is refused memory gives blocks to the others and the
    /// pass starts again from its inputs; the passes before it count for nothing. Fails
    /// with `BlockSplitRefused::Memory` in the error when no cut is left, or with
    /// `BlockSplitRefused::Shares` at the first refusal of a split that runs its shares'
    /// own cut.
    pub(super) fn predict(
        &mut self,
        primary: &[f32],
        secondary: &[f32],
        sigma: f32,
        cond: &DiffusionConditioning,
        begin: &dyn Fn(&mut dyn DiffusionModel) -> Result<()>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        loop {
            match self.pass(primary, secondary, sigma, cond, begin) {
                Ok(out) => return Ok(out),
                Err((stage, error)) if self.exact => return Err(self.unheld(stage, error)),
                Err((stage, error)) => {
                    let error = self.lower(stage, error)?;
                    self.cut().map_err(|refused| because(refused, error))?;
                }
            }
        }
    }

    /// Gives the split up: the first rank holds the model whole again and the others
    /// leave their devices.
    pub(super) fn abandon(mut self) -> Result<Box<dyn BlockRanks + 'a>> {
        for s in (0..self.backends.len()).rev() {
            self.backends[s].bind_thread();
            let model = self.ranks.model(s);
            if s > 0 && !model.is_parked() {
                model.park_to_host()?;
            }
            if let Some(stage) = model.block_stage() {
                stage.set_block_window(None)?;
            }
        }
        Ok(self.ranks)
    }
}

/// One prediction of `model` alone, holding or streaming the whole model.
#[allow(clippy::too_many_arguments)]
pub(super) fn predict_on_one_rank(
    model: &mut dyn DiffusionModel,
    primary: &[f32],
    secondary: &[f32],
    sigma: f32,
    max_sigma: f32,
    shape: DiffusionTensorShape,
    aud_t: usize,
    cond: &DiffusionConditioning,
) -> Result<(Vec<f32>, Vec<f32>)> {
    begin_prediction(model, sigma, max_sigma, shape, cond)?;
    model.update_control_step(sigma, max_sigma, None, Some(shape.f.max(1)), None, (0., 1.), (0., 1.))?;
    model.eval_dual_velocity_host_f32(primary, secondary, shape, aud_t, sigma, cond, (0., 0.), None)
}

/// Sets a rank's adapter hooks for one prediction of `cond` at `sigma`.
fn begin_prediction(
    model: &mut dyn DiffusionModel,
    sigma: f32,
    max_sigma: f32,
    shape: DiffusionTensorShape,
    cond: &DiffusionConditioning,
) -> Result<()> {
    if shape.b == 1 && cond.is_uncond_lane {
        model.update_hook_step_scales(sigma, max_sigma, 2, Some(&[0., 1.]))?;
    } else {
        model.update_hook_step_scales(sigma, max_sigma, shape.b.max(1), None)?;
    }
    Ok(())
}

/// The predictions of a sample that asked for a block split over `model` and `peers`,
/// in stage order: over the cut `run` asks for, or on `model` alone once the split is
/// refused and `run.settled` accepts that.
#[allow(clippy::too_many_arguments)]
pub(super) fn block_velocity<'a>(
    model: &'a mut dyn DiffusionModel,
    peers: &'a mut [&mut dyn DiffusionModel],
    run: BlockRun<'a>,
    guider: &CFGGuider<'_>,
    windowed: bool,
    shape: DiffusionTensorShape,
    aud_t: usize,
    sigmas: &[f32],
    substeps: &[f32],
) -> Result<Box<SequenceVelocity<'a>>> {
    let BlockRun { shares, exact, keep, mut settled } = run;
    let max_sigma = sigmas[0];
    let refused = {
        let mut ranks: Vec<&mut dyn DiffusionModel> =
            std::iter::once(&mut *model).chain(peers.iter_mut().map(|peer| &mut **peer)).collect();
        let refused = match windowed {
            true => Some(BlockSplitRefused::Windows),
            false => block_split_refused(&mut ranks, guider),
        };
        if refused.is_some() {
            lift_block_windows(&mut ranks, 1)?;
        }
        refused
    };
    if let Some(refused) = refused {
        settled(Err(refused))?;
        model.backend().bind_thread();
        return Ok(Box::new(move |primary, secondary, sigma, cond| {
            predict_on_one_rank(model, primary, secondary, sigma, max_sigma, shape, aud_t, cond)
        }));
    }
    enum Runs<'a> {
        Split(BlockSplit<'a>),
        Whole(Box<dyn BlockRanks + 'a>),
        Stopped,
    }
    let mut split = BlockSplit::new(model.block_ranks(peers, shape, aud_t)?, shares, exact)?;
    let mut runs = match split.start(keep) {
        Ok(()) => {
            split.begin_sample(sigmas, substeps);
            Runs::Split(split)
        }
        Err(error) => {
            let Some(&refused) = error.downcast_ref::<BlockSplitRefused>() else {
                return Err(error);
            };
            settled(Err(refused)).map_err(|stop| with_device_error(stop, &error))?;
            Runs::Whole(split.abandon()?)
        }
    };
    // The cut the caller was last told of.
    let mut told: Vec<usize> = Vec::new();
    Ok(Box::new(move |primary, secondary, sigma, cond| {
        if let Runs::Split(split) = &mut runs {
            let begin = |model: &mut dyn DiffusionModel| begin_prediction(model, sigma, max_sigma, shape, cond);
            match split.predict(primary, secondary, sigma, cond, &begin) {
                Ok(out) => {
                    let ran = split.ran();
                    if told != ran.bounds {
                        told = ran.bounds.to_vec();
                        settled(Ok(ran))?;
                    }
                    return Ok(out);
                }
                Err(error) => {
                    let Some(&refused) = error.downcast_ref::<BlockSplitRefused>() else {
                        return Err(error);
                    };
                    settled(Err(refused)).map_err(|stop| with_device_error(stop, &error))?;
                    let Runs::Split(split) = std::mem::replace(&mut runs, Runs::Stopped) else {
                        unreachable!()
                    };
                    runs = Runs::Whole(split.abandon()?);
                }
            }
        }
        let Runs::Whole(ranks) = &mut runs else {
            bail!("The weights split of this sample was stopped by an earlier error");
        };
        let model = ranks.model(0);
        model.backend().bind_thread();
        predict_on_one_rank(model, primary, secondary, sigma, max_sigma, shape, aud_t, cond)
    }))
}
