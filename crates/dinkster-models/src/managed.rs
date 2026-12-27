//! Managed execution: what one call was granted, and what a model family declares before
//! it may run under a grant.
//!
//! A worker that manages memory admits each call before it runs. The admission names the
//! weights the call runs (`WeightSpec`) and the number of devices, and the worker then
//! assigns the devices it was given. A `ManagedGrant` keeps those three together for the
//! life of the call, and every load made for the call is checked against it before a
//! weight is read: the checkpoint has to be one the call declared, on devices the call
//! was assigned, while the grant is live.
//!
//! Managed execution covers the process and every backend it creates. From the moment a
//! grant is opened until it has closed, no load starts without a grant anywhere in the
//! process: not on a backend the call was given, not on another, and not on one the load
//! would open for itself. Between calls, code that has not been ported loads as before on
//! backends that were never given to a grant.
//!
//! A live grant on a device is not what authorizes a call: several grants can be live on
//! one device, and a model loaded for one of them must not run on another's. Each call
//! therefore starts from its own grant (`ManagedGrant::run`) and holds it until it
//! returns, and a grant closes only once the calls running under it have returned.
//!
//! A declaration also says how much a call hands its weights: the latent a decoder
//! turns into pixels, the steps of audio, the hints of control patches. The admission
//! counted memory for exactly that, so each call is checked against the declaration of
//! the grant it runs under before anything is copied or allocated for it
//! (`ManagedGrant::authorize_use`), and one that hands over more is refused.
//!
//! A call that samples also declares the sample it draws: its steps and sampler, which
//! the admission reserved timestep rows for, and the latent it starts from, which its
//! devices were chosen for. A sampling call under the grant draws that sample and no
//! other (`ManagedGrant::authorize_sample`), and one whose call declared none is refused.
//!
//! A model loaded under a grant is kept where only a managed call reaches it
//! (`Managed`). Its holder can drop it, park it and read what it holds; to run it, the
//! holder hands over the call it runs for, and the model is lent only to a call whose
//! grant declared its checkpoints on devices it was assigned. No reference to the model
//! outlives that call, so a model does not run after its grant has closed, for a call
//! that did not declare it, or for a caller that goes around the managed entry.
//!
//! A diffusion family takes part by naming its admitted kind in `diffusion_family`,
//! stating what it holds in `family_declaration` and implementing `ManagedResources` on
//! its unified model. A family that has done none of these cannot be named in a grant,
//! and one that is named but states nothing is refused before a weight is read.

use crate::autoencoder_kl::AutoencoderKlEngine;
use crate::dit_control::{MiniMaxH3FunControlEngine, H3_CONTROL_CHANNELS};
use crate::host_demand::{H3ControlSpec, HostDemand, WeightSpec};
use crate::llm::Qwen3LlmWorkgroup;
use crate::minimax_audio_vae::MiniMaxAudioVaeDecoder;
use crate::qwen_image_text::QwenImageTextEncoder;
use crate::unified::{
    detect_diffusion_family, DiffusionFamilyKind, DiffusionModel, UnifiedFluxModel,
    UnifiedMiniMaxH3Model, UnifiedQwenImageModel, UnifiedWanModel, UniversalMultiGpuEngine,
};
use crate::wan_vae::WanVaeEngine;
use anyhow::{ensure, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, HostWeightOwner, ManagedCall};
use dinkster_nn::orchestrator::ParkableStage;
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::SamplerKind;
use serde::Deserialize;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, ThreadId};

/// What a managed port states about one class of resource: what it holds, or why it
/// holds none. An inherited default cannot stand in for either.
pub enum Declared<T> {
    Present(T),
    Absent(&'static str),
}

impl<T> Declared<T> {
    /// The same statement without what is held.
    fn stated(&self) -> Declared<()> {
        match self {
            Declared::Present(_) => Declared::Present(()),
            Declared::Absent(reason) => Declared::Absent(reason),
        }
    }
}

/// What a family states it holds under managed execution, without a model. A load is
/// checked against it before a weight is read, and the loaded model against it after.
pub struct Declaration {
    pub host_weights: Declared<()>,
    pub adapter_factors: Declared<()>,
    pub idle_workspace: Declared<()>,
}

/// The resources a diffusion family accounts for under managed execution. Every method
/// is required, so a port cannot leave one unstated.
pub trait ManagedResources {
    /// What the family holds, stated for `family_declaration`.
    fn declaration() -> Declaration
    where
        Self: Sized;

    /// Host copies of the checkpoint's weights. Ranks of one checkpoint share them, and
    /// an admission counts and holds them through these owners.
    fn host_weights(&self) -> Declared<Vec<Arc<dyn HostWeightOwner>>>;

    /// This rank can own both merged and paged bypass factors.
    fn adapter_factors(&self) -> Declared<Vec<Arc<dyn HostWeightOwner>>>;

    /// Returns the scratch the model keeps between calls to the device pool, once every
    /// sampling rank has joined.
    fn leave_workspace_idle(&mut self) -> Declared<()>;
}

/// The diffusion family a declared kind samples with. This is where a family is
/// registered for managed execution: a kind that maps to no family cannot be loaded as a
/// diffusion model under a grant.
pub fn diffusion_family(weights: &WeightSpec) -> Option<DiffusionFamilyKind> {
    match weights {
        WeightSpec::H3Diffusion { .. } => Some(DiffusionFamilyKind::MiniMaxH3),
        WeightSpec::Flux1Diffusion { .. } => Some(DiffusionFamilyKind::Flux1),
        WeightSpec::QwenImageDiffusion { .. } => Some(DiffusionFamilyKind::QwenImage),
        WeightSpec::WanDiffusion { .. } => Some(DiffusionFamilyKind::Wan),
        WeightSpec::WanVideoDecoder { .. }
        | WeightSpec::H3FrameEncoder { .. }
        | WeightSpec::H3VideoDecoder { .. }
        | WeightSpec::H3AudioDecoder { .. }
        | WeightSpec::Qwen3VlText { .. }
        | WeightSpec::Qwen3VlVision { .. }
        | WeightSpec::ClipText { .. }
        | WeightSpec::T5Text { .. }
        | WeightSpec::Qwen25VlText { .. }
        | WeightSpec::Qwen3LlmGeneration { .. }
        | WeightSpec::AutoencoderKlDecoder { .. } => None,
    }
}

/// What a family registered in `diffusion_family` states it holds. A family that states
/// nothing has not been ported and cannot load under a grant.
pub fn family_declaration(family: DiffusionFamilyKind) -> Option<Declaration> {
    match family {
        DiffusionFamilyKind::MiniMaxH3 => Some(UnifiedMiniMaxH3Model::declaration()),
        DiffusionFamilyKind::Flux1 => Some(UnifiedFluxModel::declaration()),
        DiffusionFamilyKind::QwenImage => Some(UnifiedQwenImageModel::declaration()),
        DiffusionFamilyKind::Wan => Some(UnifiedWanModel::declaration()),
        _ => None,
    }
}

fn checkpoint(weights: &WeightSpec) -> &Path {
    match weights {
        WeightSpec::H3Diffusion { path, .. }
        | WeightSpec::H3FrameEncoder { path }
        | WeightSpec::H3VideoDecoder { path, .. }
        | WeightSpec::H3AudioDecoder { path, .. }
        | WeightSpec::Qwen3VlText { path, .. }
        | WeightSpec::Qwen3VlVision { path }
        | WeightSpec::ClipText { path }
        | WeightSpec::T5Text { path }
        | WeightSpec::Qwen25VlText { path, .. }
        | WeightSpec::Qwen3LlmGeneration { path, .. }
        | WeightSpec::AutoencoderKlDecoder { path, .. }
        | WeightSpec::Flux1Diffusion { path }
        | WeightSpec::QwenImageDiffusion { path }
        | WeightSpec::WanDiffusion { path }
        | WeightSpec::WanVideoDecoder { path, .. } => path,
    }
}

/// Whether two paths name one file. A path that cannot be resolved names only itself.
fn same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// The steps and sampler of a sampling call, as its caller names them.
#[derive(Clone, Debug, Deserialize)]
pub struct DeclaredSchedule {
    pub steps: usize,
    pub sampler: String,
}

/// The latent a sampling call starts from, as its caller describes it: the shape of its
/// one tensor, or the shape of each of its streams by role.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum DeclaredLatent {
    Tensor(Vec<usize>),
    Streams(BTreeMap<String, Vec<usize>>),
}

/// What a call declared of the sample it draws. A call that samples nothing declares
/// neither part.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct DeclaredSample {
    pub schedule: Option<DeclaredSchedule>,
    pub latent: Option<DeclaredLatent>,
}

/// The latent a sampling call hands its sampler, in the terms its family samples in.
#[derive(Clone, Copy, Debug)]
pub enum SampledLatent {
    /// One image latent of this height and width. The sampler replaces every value of
    /// it, so its channel count is the model's and no part of what the call hands over.
    Image { height: usize, width: usize },
    /// MiniMax H3 video of `[frames, height, width]` with this many steps of audio.
    VideoAudio { video: [usize; 3], audio_steps: usize },
    /// One video latent of this many frames, height and width. The sampler replaces
    /// every value of it, so its channel count is the model's and no part of what the
    /// call hands over.
    Video { frames: usize, height: usize, width: usize },
}

impl DeclaredLatent {
    /// Whether this describes the latent a call hands its sampler.
    fn is(&self, sampled: SampledLatent) -> bool {
        match (self, sampled) {
            (Self::Tensor(shape), SampledLatent::Image { height, width }) => {
                matches!(shape[..], [1, _, h, w] if (h, w) == (height, width))
            }
            (Self::Tensor(shape), SampledLatent::Video { frames, height, width }) => {
                matches!(shape[..], [1, _, f, h, w] if (f, h, w) == (frames, height, width))
            }
            (Self::Streams(streams), SampledLatent::VideoAudio { video: [frames, height, width], audio_steps }) => {
                streams.len() == 2
                    && streams.get("video").is_some_and(|video| video[..] == [1, 24, frames, height, width])
                    && streams.get("audio").is_some_and(|audio| audio[..] == [1, 32, 2, audio_steps])
            }
            _ => false,
        }
    }
}

/// What one call was admitted with: the weights it declared, the sample it declared, the
/// number of devices it was admitted for and the devices it has been assigned since.
pub struct ManagedGrant {
    weights: Vec<WeightSpec>,
    sample: DeclaredSample,
    ranks: usize,
    state: Mutex<State>,
    /// Signalled when a call running under the grant returns.
    returned: Condvar,
}

struct State {
    live: bool,
    /// Calls running under the grant now.
    running: usize,
    devices: Vec<Arc<CudaBackend>>,
    /// What each of `devices` may map for the call, once whoever assigned it has set it.
    limits: Vec<Option<usize>>,
    /// Keeps loads without a grant out of the whole process until the grant has ended.
    call: Option<ManagedCall>,
    /// The grant was closed, every call under it has returned and its devices take no
    /// model memory for it.
    ended: bool,
}

impl State {
    /// Ends a closed grant once no call runs under it.
    fn end_if_idle(&mut self) {
        if self.live || self.running > 0 || self.ended {
            return;
        }
        for backend in self.devices.drain(..) {
            backend.close_managed_grant();
        }
        self.limits.clear();
        self.call = None;
        self.ended = true;
    }
}

/// How many managed calls each thread has started that have not returned, under any
/// grant. A thread listed here is inside a call when it runs anything else.
fn calls_started() -> &'static Mutex<HashMap<ThreadId, usize>> {
    static STARTED: OnceLock<Mutex<HashMap<ThreadId, usize>>> = OnceLock::new();
    STARTED.get_or_init(Default::default)
}

/// Whether the calling thread acts from inside a managed call: in a callback of a call
/// it started, or in the cancellation check a rank of a call asks on its own thread.
/// Whoever waits for such a thread may itself be waited for by it, so it waits for no
/// call.
fn inside_a_call() -> bool {
    dinkster_hal::in_cancel_probe()
        || calls_started().lock().unwrap().contains_key(&thread::current().id())
}

/// One call running under a grant. The grant stays open, with its devices, until every
/// call running under it has returned.
pub struct Running {
    grant: Arc<ManagedGrant>,
    started_on: ThreadId,
}

impl Deref for Running {
    type Target = ManagedGrant;

    fn deref(&self) -> &ManagedGrant {
        &self.grant
    }
}

impl Running {
    /// The grant the call runs under.
    pub fn grant(&self) -> &Arc<ManagedGrant> {
        &self.grant
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        {
            let mut started = calls_started().lock().unwrap();
            if let Entry::Occupied(mut calls) = started.entry(self.started_on) {
                *calls.get_mut() -= 1;
                if *calls.get() == 0 {
                    calls.remove();
                }
            }
        }
        let mut state = self.grant.state.lock().unwrap();
        state.running -= 1;
        // A grant closed while this call ran ends here, with the last of its calls.
        state.end_if_idle();
        drop(state);
        self.grant.returned.notify_all();
    }
}

impl ManagedGrant {
    /// A grant for a call admitted to run `weights` on `ranks` devices.
    pub fn new(weights: Vec<WeightSpec>, ranks: usize) -> Self {
        Self {
            weights,
            sample: DeclaredSample::default(),
            ranks,
            state: Mutex::new(State {
                live: true,
                running: 0,
                devices: Vec::new(),
                limits: Vec::new(),
                call: Some(ManagedCall::open()),
                ended: false,
            }),
            returned: Condvar::new(),
        }
    }

    /// The bytes a rank maps to keep the weights the call declared whole on its device,
    /// as the plan that chose the call's devices counted them.
    pub fn whole_on_device(&self) -> Result<usize> {
        Ok(crate::host_demand::whole_on_device(&self.weights)?.0)
    }

    /// The grant for a call that also declared `sample`.
    pub fn sampling(mut self, sample: DeclaredSample) -> Self {
        self.sample = sample;
        self
    }

    pub fn is_live(&self) -> bool {
        self.state.lock().unwrap().live
    }

    fn ensure_live(&self) -> Result<()> {
        ensure!(self.is_live(), "The managed grant has been closed");
        Ok(())
    }

    /// Starts a call under the grant, which a closed grant refuses. The call holds the
    /// result until it returns.
    pub fn run(self: &Arc<Self>) -> Result<Running> {
        let mut state = self.state.lock().unwrap();
        ensure!(state.live, "The managed grant has been closed");
        state.running += 1;
        drop(state);
        let started_on = thread::current().id();
        *calls_started().lock().unwrap().entry(started_on).or_default() += 1;
        Ok(Running { grant: Arc::clone(self), started_on })
    }

    /// Whether the grant was closed, every call under it has returned and its devices
    /// have stopped taking model memory for it.
    pub fn has_ended(&self) -> bool {
        self.state.lock().unwrap().ended
    }

    /// Gives the call `backend`, which takes model memory from then until the grant
    /// closes. A call is given at most the devices it was admitted for, each once, and
    /// never a backend that has loaded a model without a grant.
    ///
    /// A close does not wait for this. Whoever goes on to set the device up for the
    /// call, such as its memory limit, does both as a call under the grant (`run`), so
    /// that a close in between waits and the device is still the grant's when it is set.
    pub fn assign_device(&self, backend: &Arc<CudaBackend>) -> Result<()> {
        // Checked under the lock `close` takes, so a closed grant never opens a device.
        let mut state = self.state.lock().unwrap();
        ensure!(state.live, "The managed grant has been closed");
        if state.devices.iter().any(|held| held.shares_grants_with(backend)) {
            return Ok(());
        }
        ensure!(
            state.devices.len() < self.ranks,
            "The call was admitted for {} device(s) and has them all",
            self.ranks
        );
        ensure!(
            state.devices.iter().all(|held| {
                held.kind() != backend.kind() || held.device_ordinal() != backend.device_ordinal()
            }),
            "Device {} is already assigned to this call through another backend",
            backend.device_ordinal()
        );
        ensure!(
            backend.open_managed_grant(),
            "Device {} has models loaded without a grant on this backend, which cannot be \
             given to managed execution",
            backend.device_ordinal()
        );
        state.devices.push(Arc::clone(backend));
        state.limits.push(None);
        Ok(())
    }

    /// Records `limit` as what the call may map on `backend`, a device of the call.
    /// Whoever assigned the device calls this with the limit it set. A limit is the
    /// device's: every live grant that is assigned the device sets it again, so a call
    /// reads its own with `device_limit`, not from the device.
    pub fn keep_device_limit(&self, backend: &Arc<CudaBackend>, limit: usize) {
        let mut state = self.state.lock().unwrap();
        let held = state.devices.iter().position(|held| held.shares_grants_with(backend));
        if let Some(place) = held {
            state.limits[place] = Some(limit);
        }
    }

    /// What the call's split is chosen from on `backend`: the limit kept for it, and
    /// never more than the device honors now, which is all a device without a kept
    /// limit has. A limit raised on the device without assigning it again is not the
    /// call's. This bounds the choice only: what a device takes is bounded by the
    /// device's own limit, which all the grants that hold it share.
    pub fn device_limit(&self, backend: &Arc<CudaBackend>) -> usize {
        let state = self.state.lock().unwrap();
        let held = state.devices.iter().position(|held| held.shares_grants_with(backend));
        let honored = backend.vram_budget_bytes();
        held.and_then(|place| state.limits[place]).map_or(honored, |kept| kept.min(honored))
    }

    /// Closes the grant. Nothing is authorized by it from now on. Calls already running
    /// under it finish first: the grant ends, and its devices stop taking model memory
    /// for it, when the last of them has returned. This waits until the grant has ended,
    /// also when the grant was closed before, by whoever.
    ///
    /// A close made from inside a managed call does not wait: in a callback of a call
    /// the thread started, under this grant or another, or in the cancellation check a
    /// rank asks on its own thread. The call it is made in could never return to it,
    /// and two calls that each close the other's grant would wait for each other. The
    /// grant then ends when its last call returns, and `has_ended` says whether it has.
    pub fn close(&self) {
        let waits = !inside_a_call();
        let mut state = self.state.lock().unwrap();
        state.live = false;
        state.end_if_idle();
        while waits && !state.ended {
            state = self.returned.wait(state).unwrap();
        }
    }

    /// Checks that every one of `backends` is a device the call was assigned.
    pub fn ensure_assigned(&self, backends: &[Arc<CudaBackend>]) -> Result<()> {
        ensure!(!backends.is_empty(), "A managed load needs at least one device");
        let state = self.state.lock().unwrap();
        for backend in backends {
            ensure!(
                state.devices.iter().any(|held| held.shares_grants_with(backend)),
                "Device {} was not assigned to this call",
                backend.device_ordinal()
            );
        }
        Ok(())
    }

    /// Checks that the live grant declared `path` as weights of the kind `is_kind`
    /// accepts, and that `backends` are devices it was assigned. Returns the declaration.
    /// `role` names the kind in the error a caller reads.
    pub fn authorize(
        &self,
        role: &str,
        path: &Path,
        backends: &[Arc<CudaBackend>],
        is_kind: impl Fn(&WeightSpec) -> bool,
    ) -> Result<&WeightSpec> {
        self.ensure_live()?;
        let declared = self.declared(role, path, is_kind)?;
        self.ensure_assigned(backends)?;
        Ok(declared)
    }

    /// The call's declaration of `path` as weights of the kind `is_kind` accepts.
    fn declared(
        &self,
        role: &str,
        path: &Path,
        is_kind: impl Fn(&WeightSpec) -> bool,
    ) -> Result<&WeightSpec> {
        self.weights
            .iter()
            .find(|weights| is_kind(weights) && same_file(checkpoint(weights), path))
            .with_context(|| format!("The call did not declare {} as {role}", path.display()))
    }

    /// Checks that the live grant declared what a call is about to use. `used` is the
    /// weights as the call would have had to declare them to use what it now hands them:
    /// the checkpoint the handle was loaded from with the latent, the steps or the
    /// control hints of this call. The grant has to hold a declaration of that kind and
    /// file that the use stays within (`ensure_within`), so the check reads no more than
    /// checkpoint headers and comes before anything is copied or allocated for the call.
    /// `role` names the kind in the error a caller reads.
    pub fn authorize_use(&self, role: &str, used: &WeightSpec) -> Result<()> {
        self.ensure_live()?;
        let path = checkpoint(used);
        let mut refusal = None;
        for declared in &self.weights {
            let same = std::mem::discriminant(declared) == std::mem::discriminant(used);
            if same && same_file(checkpoint(declared), path) {
                match ensure_within(declared, used) {
                    Ok(()) => return Ok(()),
                    Err(error) => refusal = refusal.or(Some(error)),
                }
            }
        }
        Err(refusal.unwrap_or_else(|| {
            anyhow::anyhow!("The call did not declare {} as {role}", path.display())
        }))
    }

    /// Checks that the live grant declared the sample a call is about to draw: `steps`
    /// steps of a sampler of the kind of `sampler`, from `latent`. The admission
    /// reserved the timestep rows of the declared schedule and the call's devices were
    /// chosen for the declared latent, so another sample is refused here, before
    /// anything is copied or allocated for it. So is any sample under a grant whose call
    /// declared no schedule or no latent.
    pub fn authorize_sample(&self, steps: usize, sampler: &str, latent: SampledLatent) -> Result<()> {
        self.ensure_live()?;
        let schedule = self.sample.schedule.as_ref().context(
            "The call declared no sampling schedule, so no sample is drawn under its grant",
        )?;
        // Samplers of one kind ask for the same rows, whichever name they are called by.
        let same_kind = SamplerKind::from_name(&schedule.sampler)? == SamplerKind::from_name(sampler)?;
        ensure!(
            schedule.steps == steps && same_kind,
            "The call declared {} steps of {} and samples {steps} steps of {sampler}",
            schedule.steps,
            schedule.sampler
        );
        let declared = self.sample.latent.as_ref().context(
            "The call declared no latent to sample from, so no sample is drawn under its grant",
        )?;
        ensure!(
            declared.is(latent),
            "The call declared a sample from {declared:?} and samples from {latent:?}"
        );
        Ok(())
    }

    /// `authorize` for diffusion weights whose checkpoint header says they are `found`.
    /// The header has to be the family the declared kind is registered for.
    pub fn authorize_diffusion(
        &self,
        path: &Path,
        found: DiffusionFamilyKind,
        backends: &[Arc<CudaBackend>],
    ) -> Result<&WeightSpec> {
        let declared = self.authorize("diffusion weights", path, backends, |weights| {
            diffusion_family(weights).is_some()
        })?;
        ensure!(
            diffusion_family(declared) == Some(found),
            "{} holds {} weights, which is not the family the call declared",
            path.display(),
            found.as_str()
        );
        verify_declaration(found.as_str(), family_declaration(found).as_ref())?;
        Ok(declared)
    }
}

impl Drop for ManagedGrant {
    fn drop(&mut self) {
        self.close();
    }
}

/// Checks that a call stays within `declared`, where `used` is weights of the same kind
/// and file as the call would have had to declare them for what it hands them now.
///
/// What a call declared it may use. It may also use less, when no dimension is larger
/// than declared and the host layout the checkpoint gives for the smaller use fits in
/// the layout the admission counted. The refusal names what was declared.
fn ensure_within(declared: &WeightSpec, used: &WeightSpec) -> Result<()> {
    let sized = |what: &str, stated: &[usize], handed: &[usize]| -> Result<()> {
        let fits = stated == handed
            || (handed.iter().zip(stated).all(|(handed, stated)| handed <= stated)
                && layout_fits(&used.demand(None)?, &declared.demand(None)?));
        ensure!(
            fits,
            "The call declared {} for {what} of {stated:?} and was handed {handed:?}",
            checkpoint(declared).display()
        );
        Ok(())
    };
    match (declared, used) {
        (
            WeightSpec::AutoencoderKlDecoder { latent: stated, .. },
            WeightSpec::AutoencoderKlDecoder { latent, .. },
        ) => sized("[count, height, width] latents", stated, latent),
        (
            WeightSpec::H3VideoDecoder { latent: stated, .. },
            WeightSpec::H3VideoDecoder { latent, .. },
        ) => sized("a [frames, height, width] latent", stated, latent),
        (
            WeightSpec::WanVideoDecoder { latent: stated, .. },
            WeightSpec::WanVideoDecoder { latent, .. },
        ) => sized("a [frames, height, width] latent", stated, latent),
        (
            WeightSpec::H3AudioDecoder { steps: stated, .. },
            WeightSpec::H3AudioDecoder { steps, .. },
        ) => sized("audio steps", &[*stated], &[*steps]),
        (
            WeightSpec::H3Diffusion { adapters: stated_adapters, controls: stated, windowed: stated_windowed, .. },
            WeightSpec::H3Diffusion { adapters, controls, windowed, .. },
        ) => {
            ensure!(
                *stated_windowed || !*windowed,
                "The call declared {} sampled whole and this call samples in context windows",
                checkpoint(declared).display()
            );
            adapters_within(stated_adapters, adapters)?;
            controls_within((stated, *stated_windowed), (controls, *windowed))
        }
        // The other kinds declare a checkpoint and nothing a call hands them.
        _ => Ok(()),
    }
}

/// Whether the host layout of a use fits in the layout that was declared, in every part
/// an admission counts.
fn layout_fits(used: &HostDemand, declared: &HostDemand) -> bool {
    used.total <= declared.total
        && used.total - used.streamed <= declared.total - declared.streamed
        && used.largest <= declared.largest
        && used.per_rank <= declared.per_rank
        && used.factors <= declared.factors
        && used.transient <= declared.transient
        && used.hints <= declared.hints
}

/// Checks that each adapter a load attaches is one the call listed, as often as listed.
fn adapters_within(declared: &[PathBuf], used: &[PathBuf]) -> Result<()> {
    let mut free: Vec<&PathBuf> = declared.iter().collect();
    for file in used {
        let listed = free.iter().position(|listed| same_file(listed, file)).with_context(|| {
            format!("The call did not declare {} as an adapter of its weights", file.display())
        })?;
        free.remove(listed);
    }
    Ok(())
}

/// Gives `hint` a declaration that covers it and that no other hint keeps: a free one,
/// or one whose hint can move to another declaration that covers that hint. `keeps` is
/// the hint each declaration covers now, and `tried` the declarations this search has
/// asked. With every hint placed this way, in any order, as many are covered as any
/// assignment of hints to declarations covers.
fn cover(hint: usize, covers: &[Vec<bool>], keeps: &mut [Option<usize>], tried: &mut [bool]) -> bool {
    for stated in 0..keeps.len() {
        if !covers[hint][stated] || std::mem::replace(&mut tried[stated], true) {
            continue;
        }
        let is_free = match keeps[stated] {
            Some(other) => cover(other, covers, keeps, tried),
            None => true,
        };
        if is_free {
            keeps[stated] = Some(hint);
            return true;
        }
    }
    false
}

/// Checks that each control hint a sampling call hands over has a declaration of its own
/// that it stays within: one for the same patch and the same channels, with at least
/// its video's frames, height and width, whose layout the hint's fits in. A hint of 24
/// channels and one of 49 are different inputs of the patch, not sizes of one, so
/// neither takes the other's declaration. A declaration covers one hint, so a patch
/// applied twice has to be declared twice. Hints handed exactly as declared take their
/// declarations first, which reads no layout. The others are then given declarations so
/// that every hint has one whenever some assignment gives every hint one, in whatever
/// order the hints and the declarations come. A call that declared context windows and
/// samples whole keeps no crop of a hint, which is less than it declared.
fn controls_within(
    (declared, declared_windowed): (&[H3ControlSpec], bool),
    (used, windowed): (&[H3ControlSpec], bool),
) -> Result<()> {
    let channels = |control: &H3ControlSpec| control.channels.unwrap_or(H3_CONTROL_CHANNELS);
    let layout = |control: &H3ControlSpec, windowed| {
        MiniMaxH3FunControlEngine::host_demand(&control.path, control.latent, control.channels, windowed)
    };
    let mut free: Vec<&H3ControlSpec> = declared.iter().collect();
    let mut smaller = Vec::new();
    for hint in used {
        let exact = free.iter().position(|stated| {
            windowed == declared_windowed
                && same_file(&stated.path, &hint.path)
                && stated.latent == hint.latent
                && channels(stated) == channels(hint)
        });
        match exact {
            Some(stated) => {
                free.remove(stated);
            }
            None => smaller.push(hint),
        }
    }
    // Which of the declarations left covers which of the hints left.
    let mut covers = vec![vec![false; free.len()]; smaller.len()];
    for (hint, covered) in smaller.iter().zip(&mut covers) {
        for (stated, covered) in free.iter().zip(covered) {
            let within = same_file(&stated.path, &hint.path)
                && channels(hint) == channels(stated)
                && hint.latent.iter().zip(stated.latent).all(|(handed, stated)| *handed <= stated);
            if within {
                let ((used, scratch), (counted, room)) =
                    (layout(hint, windowed)?, layout(stated, declared_windowed)?);
                *covered = layout_fits(&used, &counted) && scratch <= room;
            }
        }
    }
    let mut keeps = vec![None; free.len()];
    for (index, hint) in smaller.iter().enumerate() {
        if cover(index, &covers, &mut keeps, &mut vec![false; free.len()]) {
            continue;
        }
        let sampled = |windowed| if windowed { " sampled in context windows" } else { "" };
        let stated: Vec<String> = declared
            .iter()
            .filter(|stated| same_file(&stated.path, &hint.path))
            .map(|stated| {
                format!("a hint of {} channels for a {:?} video", channels(stated), stated.latent)
            })
            .collect();
        ensure!(
            !stated.is_empty(),
            "The call did not declare {} as a control patch of its weights",
            hint.path.display()
        );
        anyhow::bail!(
            "The call declared {} for {}{}, none of which is left to cover this call's \
             hint of {} channels for a {:?} video{}",
            hint.path.display(),
            stated.join(" and "),
            sampled(declared_windowed),
            channels(hint),
            hint.latent,
            sampled(windowed),
        );
    }
    Ok(())
}

/// Refuses a family that does not state what it holds under managed execution. This
/// reads no model, so a load is refused before a weight is read.
pub fn verify_declaration(family: &str, declaration: Option<&Declaration>) -> Result<()> {
    let declaration = declaration
        .with_context(|| format!("{family} has not been ported to managed execution"))?;
    for (resource, stated) in [
        ("host weights", &declaration.host_weights),
        ("adapter factors", &declaration.adapter_factors),
        ("idle workspace", &declaration.idle_workspace),
    ] {
        if let Declared::Absent(reason) = stated {
            ensure!(
                !reason.trim().is_empty(),
                "{family} declares no {resource} without saying why"
            );
        }
    }
    Ok(())
}

/// `verify_declaration` for weights whose checkpoint gives the host layout `layout`.
/// Also refuses a statement the layout contradicts: that the family keeps no weights on
/// the host when the layout keeps some there, or no adapter factors when it counts the
/// factors of adapters the call attaches. Memory stated absent has no owner to answer
/// for it. The layout is read from checkpoint headers, so this too reads no model and
/// refuses a load before a weight is read.
pub fn verify_declaration_for(
    family: &str,
    declaration: Option<&Declaration>,
    layout: &HostDemand,
) -> Result<()> {
    verify_declaration(family, declaration)?;
    let Some(declaration) = declaration else { return Ok(()) };
    for (resource, stated, bytes) in [
        ("weights on the host", &declaration.host_weights, layout.total),
        ("adapter factors", &declaration.adapter_factors, layout.factors),
    ] {
        if let Declared::Absent(reason) = stated {
            ensure!(
                bytes == 0,
                "{family} states that it keeps no {resource} ({reason}) and the layout of its \
                 checkpoint keeps {bytes} bytes of them"
            );
        }
    }
    Ok(())
}

/// Refuses a loaded model that does not hold what its family stated in `declaration`:
/// it has to state its resources, name an owner for the host weights the family holds,
/// and hold nothing the family said it does not. The family's statement was required
/// before the model was built (`verify_declaration`), so every refusal here is of a
/// model that contradicts it, and says so in other words than a family that states
/// nothing is refused with. The caller drops the model.
pub fn verify_declarations(model: &dyn DiffusionModel, declaration: &Declaration) -> Result<()> {
    let family = model.family_name();
    let resources = model.managed().with_context(|| {
        format!("{family} stated what it holds and its loaded model states nothing")
    })?;
    let host_weights = resources.host_weights();
    if let Declared::Present(owners) = &host_weights {
        ensure!(!owners.is_empty(), "{family} declares host weights and names no owner");
    }
    for (resource, stated, held) in [
        ("host weights", &declaration.host_weights, host_weights.stated()),
        ("adapter factors", &declaration.adapter_factors, resources.adapter_factors().stated()),
    ] {
        ensure!(
            matches!(stated, Declared::Present(())) == matches!(held, Declared::Present(())),
            "{family} does not hold the {resource} it declared"
        );
    }
    Ok(())
}

/// `verify_declarations` against what `family` states, for each rank of a managed engine
/// of that family. A family that states nothing is refused here, before a rank is built.
pub(crate) fn holds_as_stated(
    family: DiffusionFamilyKind,
) -> Result<impl Fn(&dyn DiffusionModel) -> Result<()> + Send + Sync + 'static> {
    let declaration = family_declaration(family);
    verify_declaration(family.as_str(), declaration.as_ref())?;
    let declaration = declaration.context("The family states what it holds")?;
    Ok(move |model: &dyn DiffusionModel| verify_declarations(model, &declaration))
}

/// One checkpoint a managed model was loaded from: the file, and the kind of weights its
/// call declared the file as. `role` names the kind in the error a caller reads.
pub struct LoadedFrom {
    pub role: &'static str,
    pub path: PathBuf,
    pub kind: Box<dyn Fn(&WeightSpec) -> bool + Send + Sync>,
}

impl LoadedFrom {
    pub fn new(
        role: &'static str,
        path: impl Into<PathBuf>,
        kind: impl Fn(&WeightSpec) -> bool + Send + Sync + 'static,
    ) -> Self {
        Self { role, path: path.into(), kind: Box::new(kind) }
    }
}

/// A model loaded for a managed call, kept where only a managed call reaches it.
///
/// The model is private to this type, and `run` is the only way to it: it lends the
/// model to one call, named by the `Running` the call holds, whose grant declared every
/// checkpoint the model was loaded from on the devices it runs on. A call names itself
/// each time, so two calls that share a model on one thread each run under their own
/// grant, in whatever order they take turns. A holder with no such call can drop the
/// model, read what it was loaded from, and measure and park it (`AtRest`), and
/// nothing else.
pub struct Managed<T> {
    model: T,
    from: Vec<LoadedFrom>,
    backends: Vec<Arc<CudaBackend>>,
}

/// A load a managed call was authorized to make and has not made yet: the checkpoints its
/// grant declared, on devices the grant was assigned. The model read from them is kept
/// under the grant by handing it over (`hold`).
pub struct GrantedLoad {
    from: Vec<LoadedFrom>,
    backends: Vec<Arc<CudaBackend>>,
}

impl GrantedLoad {
    /// Authorizes the call running as `call` to load every checkpoint in `from` on
    /// `backends`. Nothing has been read when this refuses.
    pub fn authorize(
        call: &Running,
        from: Vec<LoadedFrom>,
        backends: Vec<Arc<CudaBackend>>,
    ) -> Result<Self> {
        call.ensure_live()?;
        call.ensure_assigned(&backends)?;
        for loaded in &from {
            call.authorize(loaded.role, &loaded.path, &backends, &loaded.kind)?;
        }
        Ok(Self { from, backends })
    }

    /// Keeps `model`, which the load read, where only a managed call reaches it.
    pub fn hold<T>(self, model: T) -> Managed<T> {
        Managed { model, from: self.from, backends: self.backends }
    }
}

/// What the holder of a model does with it between calls, under no grant: it reads what
/// the model holds and gives device memory back. Nothing here starts work on the model
/// or takes memory for it.
pub trait AtRest {
    /// Device bytes the model holds now.
    fn mapped_bytes(&self) -> usize;

    /// `mapped_bytes` for each device the model is loaded on, in their order.
    fn mapped_bytes_by_part(&self) -> Vec<usize> {
        vec![self.mapped_bytes()]
    }

    /// The host copies of the weights every call on the model uses.
    fn host_weight_owners(&self) -> Vec<Arc<dyn HostWeightOwner>>;

    /// The host copies of the weights of a part only some calls use, once it has loaded.
    fn part_weight_owners(&self) -> Option<Vec<Arc<dyn HostWeightOwner>>> {
        None
    }

    /// Host bytes the model computes in, beside the host copies of its weights, on a
    /// backend that computes in host memory.
    fn host_workspace_bytes(&self) -> usize {
        0
    }

    /// Whether every part of the model that has loaded is parked.
    fn is_parked(&self) -> bool;

    /// Moves the model's weights off its device. Returns the device bytes freed.
    fn park(&mut self) -> Result<usize>;
}

impl AtRest for AutoencoderKlEngine {
    fn mapped_bytes(&self) -> usize {
        self.mapped_vmm_bytes()
    }

    fn host_weight_owners(&self) -> Vec<Arc<dyn HostWeightOwner>> {
        self.host_weight_owners()
    }

    fn is_parked(&self) -> bool {
        ParkableStage::is_parked(self)
    }

    fn park(&mut self) -> Result<usize> {
        self.park_to_host()
    }
}

impl AtRest for WanVaeEngine {
    fn mapped_bytes(&self) -> usize {
        self.mapped_vmm_bytes()
    }

    fn host_weight_owners(&self) -> Vec<Arc<dyn HostWeightOwner>> {
        self.host_weight_owners()
    }

    fn is_parked(&self) -> bool {
        ParkableStage::is_parked(self)
    }

    fn park(&mut self) -> Result<usize> {
        self.park_to_host()
    }
}

impl AtRest for MiniMaxAudioVaeDecoder {
    fn mapped_bytes(&self) -> usize {
        self.mapped_vmm_bytes()
    }

    fn host_weight_owners(&self) -> Vec<Arc<dyn HostWeightOwner>> {
        self.host_weight_owners()
    }

    fn is_parked(&self) -> bool {
        self.is_parked()
    }

    fn park(&mut self) -> Result<usize> {
        self.park_to_host()
    }
}

impl AtRest for Qwen3LlmWorkgroup {
    fn mapped_bytes(&self) -> usize {
        self.mapped_bytes_by_part().into_iter().sum()
    }

    fn mapped_bytes_by_part(&self) -> Vec<usize> {
        self.mapped_bytes_by_part()
    }

    fn host_weight_owners(&self) -> Vec<Arc<dyn HostWeightOwner>> {
        self.host_weight_owners()
    }

    fn host_workspace_bytes(&self) -> usize {
        self.host_workspace_bytes()
    }

    fn is_parked(&self) -> bool {
        self.is_parked()
    }

    fn park(&mut self) -> Result<usize> {
        self.park_to_host()
    }
}

impl AtRest for QwenImageTextEncoder {
    fn mapped_bytes(&self) -> usize {
        self.mapped_vmm_bytes()
    }

    fn mapped_bytes_by_part(&self) -> Vec<usize> {
        self.mapped_bytes_by_part()
    }

    fn host_weight_owners(&self) -> Vec<Arc<dyn HostWeightOwner>> {
        self.host_weight_owners()
    }

    fn is_parked(&self) -> bool {
        self.is_parked()
    }

    fn park(&mut self) -> Result<usize> {
        self.park_to_host()
    }
}

impl<T> Managed<T> {
    /// Loads a model on `backends` for the call running as `call`. `load` runs only once
    /// the call's grant has authorized every checkpoint in `from` there, so nothing is
    /// read for a load the grant refuses.
    pub fn load(
        call: &Running,
        from: Vec<LoadedFrom>,
        backends: Vec<Arc<CudaBackend>>,
        load: impl FnOnce() -> Result<T>,
    ) -> Result<Self> {
        let granted = GrantedLoad::authorize(call, from, backends)?;
        Ok(granted.hold(load()?))
    }

    /// The checkpoints the model was loaded from.
    pub fn loaded_from(&self) -> &[LoadedFrom] {
        &self.from
    }

    /// The devices the model is loaded on, in the order of its ranks.
    pub fn backends(&self) -> &[Arc<CudaBackend>] {
        &self.backends
    }

    fn ensure_declared_by(&self, grant: &ManagedGrant) -> Result<()> {
        for loaded in &self.from {
            grant.declared(loaded.role, &loaded.path, &loaded.kind)?;
        }
        Ok(())
    }

    /// Checks that `grant` could run the model for a call: it declared every checkpoint
    /// the model was loaded from and was assigned one of its devices. Which devices a
    /// call may use is checked when the call runs.
    pub fn ensure_covered_by(&self, grant: &ManagedGrant) -> Result<()> {
        self.ensure_declared_by(grant)?;
        let is_assigned = |backend: &&Arc<CudaBackend>| {
            grant.ensure_assigned(std::slice::from_ref(*backend)).is_ok()
        };
        let device = self.backends.iter().find(is_assigned).unwrap_or(&self.backends[0]);
        grant.ensure_assigned(std::slice::from_ref(device))
    }

    /// Lends the model to the call running as `call`, whose grant has to have declared
    /// every checkpoint the model was loaded from and been assigned every device it is
    /// loaded on. The call was authorized when it started and stays so until it
    /// returns, also while its grant is closing.
    pub fn run(&mut self, call: &Running) -> Result<&mut T> {
        self.share(call)?;
        Ok(&mut self.model)
    }

    /// `run` for a call that shares the model with other calls running at the same time.
    pub fn share(&self, call: &Running) -> Result<&T> {
        self.ensure_declared_by(call)?;
        call.ensure_assigned(&self.backends)?;
        Ok(&self.model)
    }

    /// `run` for a call that uses the model on `ranks` of its devices alone: the call's
    /// grant has to be assigned the device of each of them, whichever the others are.
    pub fn run_on_ranks(&mut self, call: &Running, ranks: &[usize]) -> Result<&mut T> {
        self.ensure_declared_by(call)?;
        let devices: Vec<_> = ranks
            .iter()
            .map(|&rank| self.backends.get(rank).cloned())
            .collect::<Option<_>>()
            .context("The call samples on a rank the model is not loaded on")?;
        call.ensure_assigned(&devices)?;
        Ok(&mut self.model)
    }
}

impl<T: AtRest> Managed<T> {
    /// The model between calls.
    pub fn at_rest(&self) -> &dyn AtRest {
        &self.model
    }

    /// The model between calls, to give its device memory back.
    pub fn at_rest_mut(&mut self) -> &mut dyn AtRest {
        &mut self.model
    }
}

impl Managed<UniversalMultiGpuEngine> {
    /// `UniversalMultiGpuEngine::add_replica` for the call running as `call`, whose
    /// grant has to have declared the engine's checkpoint and been assigned `backend`.
    /// The replica joins only if, with the engine's adapters loaded, it holds what the
    /// family stated, as each rank did when `spawn_diffusion` loaded the engine.
    pub fn add_replica(&mut self, call: &Running, backend: Arc<CudaBackend>) -> Result<()> {
        self.ensure_declared_by(call)?;
        call.ensure_assigned(std::slice::from_ref(&backend))?;
        let holds_as_stated = holds_as_stated(self.model.family_kind())?;
        self.model.add_replica_checked(Arc::clone(&backend), holds_as_stated)?;
        self.backends.push(backend);
        Ok(())
    }

    /// The engine between calls.
    pub fn resting(&mut self) -> Resting<'_> {
        Resting(&mut self.model)
    }
}

/// A diffusion engine between calls: what its holder does with it under no grant. It
/// says what the engine is and holds and gives device memory back, and starts no work.
pub struct Resting<'a>(&'a mut UniversalMultiGpuEngine);

impl<'a> Resting<'a> {
    /// An engine the ungranted API loaded, which its holder also runs.
    pub fn of(engine: &'a mut UniversalMultiGpuEngine) -> Self {
        Self(engine)
    }

    pub fn family_kind(&self) -> DiffusionFamilyKind {
        self.0.family_kind()
    }

    pub fn world_size(&self) -> usize {
        self.0.world_size()
    }

    pub fn host_weight_owners(&self) -> &[Arc<dyn HostWeightOwner>] {
        self.0.host_weight_owners()
    }

    pub fn factor_owners(&mut self, rank: usize) -> Result<Vec<Arc<dyn HostWeightOwner>>> {
        self.0.factor_owners(rank)
    }

    pub fn mapped_bytes_by_rank(&mut self, bytes: &mut [usize]) -> Result<()> {
        self.0.mapped_bytes_by_rank(bytes)
    }

    pub fn park_rank(&mut self, rank: usize) -> Result<usize> {
        self.0.park_rank(rank)
    }
}

/// Loads the diffusion checkpoint the call running as `grant` declared onto devices it
/// was assigned, with the adapters it declared. Nothing is read beyond the checkpoint's
/// header before the grant has authorized the load and the family has stated what it
/// holds, in keeping with the layout those headers give. A model that does not hold
/// what its family stated is dropped, and so is one whose ranks do not all hold the same
/// host weights. The engine is returned as `Managed` keeps it: a later call runs it by
/// naming itself, under a grant that declared the checkpoint as this family's weights.
pub fn spawn_diffusion(
    grant: &Running,
    backends: Vec<Arc<CudaBackend>>,
    path: &Path,
    adapters: Vec<(PathBuf, f32)>,
) -> Result<Managed<UniversalMultiGpuEngine>> {
    let found = {
        let header = SafetensorsFile::open(path)
            .with_context(|| format!("Failed to inspect {}", path.display()))?;
        detect_diffusion_family(&header)?
    };
    let declared = grant.authorize_diffusion(path, found, &backends)?;
    let attached: Vec<PathBuf> = adapters.iter().map(|(file, _)| file.clone()).collect();
    match declared {
        WeightSpec::H3Diffusion { adapters, .. } => adapters_within(adapters, &attached)?,
        _ => adapters_within(&[], &attached)?,
    }
    // The layout the admission counted, from the same headers: what the family states
    // absent has to be absent from it.
    let stated = family_declaration(found);
    verify_declaration_for(found.as_str(), stated.as_ref(), &declared.demand(None)?)?;
    let holds_as_stated = holds_as_stated(found)?;
    let mut engine = UniversalMultiGpuEngine::spawn_on_backends(backends.clone(), path)?
        .with_static_loras(adapters)?;
    engine.check_models(holds_as_stated)?;
    // The grant's admission counted the checkpoint's host weights once.
    engine.ensure_one_backing()?;
    let from = LoadedFrom::new("diffusion weights", path, move |weights| {
        diffusion_family(weights) == Some(found)
    });
    Ok(Managed { model: engine, from: vec![from], backends })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model on two devices is lent to a call for the ranks whose devices the call was
    /// assigned, whichever the others are, and whole only to a call that was assigned
    /// every device. A call that was assigned one of them can be bound to it. No grant
    /// holds two backends of one device, so the model is put together here, not loaded.
    #[test]
    fn a_model_on_two_devices_is_lent_for_the_ranks_a_call_was_assigned() {
        let _device = dinkster_hal::device_test_guard();
        let budget = 2 << 30;
        let (first, second) = (CudaBackend::new(budget).unwrap(), CudaBackend::new(budget).unwrap());
        let flux = || WeightSpec::Flux1Diffusion { path: "flux.safetensors".into() };
        let is_flux = |weights: &WeightSpec| matches!(weights, WeightSpec::Flux1Diffusion { .. });
        let mut model = Managed {
            model: (),
            from: vec![LoadedFrom::new("diffusion weights", "flux.safetensors", is_flux)],
            backends: vec![Arc::clone(&first), Arc::clone(&second)],
        };
        let assigned = |device: &Arc<CudaBackend>| {
            let grant = Arc::new(ManagedGrant::new(vec![flux()], 1));
            grant.assign_device(device).unwrap();
            grant
        };
        let (on_first, on_second) = (assigned(&first), assigned(&second));
        let mut lent = |grant: &Arc<ManagedGrant>, ranks: &[usize]| {
            let call = grant.run().unwrap();
            model.run_on_ranks(&call, ranks).map(drop).map_err(|error| error.to_string())
        };

        lent(&on_first, &[0]).unwrap();
        lent(&on_second, &[1]).unwrap();
        for (grant, ranks) in [
            (&on_first, &[1][..]),
            (&on_first, &[0, 1]),
            (&on_first, &[1, 0]),
            (&on_second, &[0]),
            (&on_second, &[1, 0]),
        ] {
            let unassigned = lent(grant, ranks).unwrap_err();
            assert!(unassigned.contains("was not assigned to this call"), "{unassigned}");
        }
        let beyond = lent(&on_first, &[0, 2]).unwrap_err();
        assert!(beyond.contains("a rank the model is not loaded on"), "{beyond}");

        assert!(model.run(&on_first.run().unwrap()).is_err());
        assert!(model.share(&on_second.run().unwrap()).is_err());
        model.ensure_covered_by(&on_first).unwrap();
        model.ensure_covered_by(&on_second).unwrap();
        let elsewhere = ManagedGrant::new(vec![flux()], 1);
        assert!(model.ensure_covered_by(&elsewhere).is_err());
    }
}
