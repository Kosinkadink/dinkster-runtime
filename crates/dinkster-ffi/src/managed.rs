//! Managed execution across the C ABI: a call's grant, and the loads that carry it.
//!
//! A worker that manages memory opens a grant for each call with the weights the call
//! runs (`dk_managed_grant_open`), assigns the call's devices to it with their budgets
//! (`dk_managed_grant_assign_device`) and closes it when the call ends. The exports here
//! that load a model take the grant and refuse, before a weight is read, a checkpoint the
//! call did not declare, a device it was not assigned and a grant that is closed or was
//! never opened. A handle loaded this way belongs to managed execution: each call on it
//! needs a live grant that the calling thread bound to the handle for that call
//! (`dk_managed_*_bind`).
//!
//! A call is authorized by the grant its own thread bound for it, never by another
//! grant that happens to be live on the device, that another thread bound for its own
//! call, or that the same thread bound for an earlier call. A binding names one call:
//! the call takes it, a load leaves none, and the next call on the handle needs its
//! own. So calls that share a handle and take turns on one thread each run under their
//! own grant, in whatever order they bind and call. The call holds its grant from the
//! moment it is checked until it returns, and `dk_managed_grant_close` waits for the
//! calls running under the grant, so a grant cannot close under a call or be replaced
//! under one. A close made from inside a managed call, in a callback or a cancellation
//! probe, waits for nothing: the grant refuses new work at once and ends when its last
//! call returns, and a close made from outside waits for that. Destroying, parking and
//! reading the sizes of a model need no grant.
//!
//! Every handle a managed load returns keeps its model where only a call the handle
//! has started reaches it (`Execution`, over `dinkster_models::managed::Managed`), so an
//! export that starts no call on a managed handle has no model to run. Between calls
//! its holder reads what the model holds and parks it (`AtRest`), and what a loaded
//! model says of itself, such as its channels, the handle read once when it loaded.
//!
//! Managed execution covers the process and every backend it creates: from the moment
//! a grant is opened until it has closed, the exports that load without a grant refuse,
//! on any backend and on the ones they would open for themselves, and so does a call
//! that starts on a model they loaded earlier. A call that was already running goes on.
//! Between calls they load and run as before on backends that were never given to a
//! grant.
//!
//! A grant is named by a number that is never used again, so a number kept past its
//! grant is refused and reaches no memory.

use crate::flux::{load_text_encoder, DkFluxTextEncoderHandle};
use crate::qwen_image::{load_qwen_image_text_encoder, DkQwenImageTextEncoderHandle};
use crate::host_admission::{
    admit, live_owners, AdmissionSpec, ConditioningStream, CopiedInputs, DkHostAdmission,
};
use crate::wan::{load_wan_text_encoder, DkWanTextEncoderHandle, TEXT_ALONE};
use crate::wan_vae::{load_wan_video_vae, DkWanVideoVaeHandle};
use crate::{
    cstr_to_str, into_handle, llm_handle, llm_options, load_audio_vae, load_qwen3vl, load_vae,
    load_video_vae, resize_budget, set_err, DkBackendHandle, DkDiffusionHandle,
    DkLlmEngineHandle, DkMiniMaxAudioVaeHandle, DkMiniMaxVideoVaeHandle,
    DkQwen3VlEncoderHandle, DkVaeEngineHandle, DkWeightOwners,
};
use anyhow::{bail, ensure, Context, Result};
use dinkster_hal::CudaBackend;
use dinkster_models::flux::is_guidance_distilled_flux1;
use dinkster_models::host_demand::WeightSpec;
use dinkster_models::llm::Qwen3LlmWorkgroup;
use dinkster_models::text_encoder_group::EncoderMethod;
use dinkster_models::managed::{
    spawn_diffusion, AtRest, DeclaredLatent, DeclaredSample, GrantedLoad, LoadedFrom, Managed,
    ManagedGrant, Resting, Running, SampledLatent,
};
use dinkster_models::unified::{
    DiffusionConditioning, DiffusionFamilyKind, RankBudgets, UniversalMultiGpuEngine,
};
use dinkster_models::unified::HostCopy;
use dinkster_models::wan::samples_from_text_alone;
use dinkster_nn::BlockStreamer;
use std::collections::HashMap;
use std::ffi::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::thread::{self, ThreadId};

/// A live grant: what the call declared and was assigned, and its host admission.
struct Grant {
    core: Arc<ManagedGrant>,
    admission: DkHostAdmission,
    /// The conditioning streams the admission counted, in the order a sampler copies
    /// them.
    streams: Vec<ConditioningStream>,
}

fn grants() -> &'static Mutex<HashMap<u64, Arc<Grant>>> {
    static GRANTS: OnceLock<Mutex<HashMap<u64, Arc<Grant>>>> = OnceLock::new();
    GRANTS.get_or_init(Default::default)
}

/// The grant numbered `grant`, which has to be live. Its admission stays in the registry
/// and is reached only by a call running under the grant (`granted`), so nothing holds it
/// when the grant has ended and a close releases it.
fn live(grant: u64) -> Result<Arc<ManagedGrant>> {
    let core = grants().lock().unwrap().get(&grant).map(|held| Arc::clone(&held.core));
    core.filter(|core| core.is_live()).with_context(|| {
        format!("Managed grant {grant} is not live: it was closed or never opened")
    })
}

/// Takes a grant that has ended out of the registry, which releases its admission: the
/// calls that ran under it found the admission here until they returned. The grant is
/// let go with the registry held, so whoever asks next finds the admission released.
fn release_ended(core: &Arc<ManagedGrant>) {
    let mut grants = grants().lock().unwrap();
    if core.has_ended() {
        grants.retain(|_, grant| !Arc::ptr_eq(&grant.core, core));
    }
}

/// A call running under a grant of the registry. A grant that was closed while the call
/// ran ends when its last call returns, and leaves the registry then.
pub(crate) struct Call(Option<Running>);

impl std::ops::Deref for Call {
    type Target = Running;

    fn deref(&self) -> &Running {
        self.0.as_ref().expect("a call runs until it is dropped")
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        if let Some(running) = self.0.take() {
            let core = Arc::clone(running.grant());
            drop(running);
            release_ended(&core);
        }
    }
}

/// Starts a call under the grant numbered `grant`, which has to be live. The grant stays
/// open, with its admission and devices, until the call returns.
fn run(grant: u64) -> Result<Call> {
    let running = live(grant)?.run().with_context(|| {
        format!("Managed grant {grant} is not live: it was closed or never opened")
    })?;
    Ok(Call(Some(running)))
}

pub(crate) const NO_GRANT_FOR_A_CALL_IN_A_MANAGED_CALL: &str =
    "This process is under managed execution while a managed call is open: this call carries no grant";

/// The kind of weights a managed load expects its grant to have declared.
type Kind = fn(&WeightSpec) -> bool;

/// A handle's model, and how the handle came to hold it: through the ungranted API, or
/// under a grant, which its calls then require. The model is reached only here: lent to
/// a call the handle has started (`run`, `run_shared` and the calls built on them), or at
/// rest between calls (`at_rest`), where nothing runs it.
pub struct Execution<T>(Kept<T>);

/// How a load keeps the model it reads: for the ungranted API, or under the grant that
/// authorized the load.
pub(crate) enum Keep {
    Ungranted,
    Managed(GrantedLoad),
}

impl Keep {
    /// Keeps `model`, which the load read, in the handle the load returns.
    pub(crate) fn hold<T>(self, model: T) -> Execution<T> {
        match self {
            Keep::Ungranted => Execution::ungranted(model),
            Keep::Managed(granted) => Execution::managed(granted.hold(model)),
        }
    }
}

/// A call a handle has started: the grant it runs under, which a handle the ungranted
/// API loaded has none of, and the handle's model for as long as the call runs.
pub(crate) type Lent<M> = (Option<Call>, M);

enum Kept<T> {
    Ungranted(T),
    Managed(Bound<T>),
}

struct Bound<T> {
    held: Managed<T>,
    /// The grant each thread bound for the call it makes next. A call takes what its
    /// own thread left here, so the binding names one call and no later one: a thread
    /// that bound a grant earlier and binds none for this call is refused, whatever is
    /// live.
    bound: Mutex<HashMap<ThreadId, Weak<ManagedGrant>>>,
}

/// A sampling call on a handle that keeps its engine in `Execution`: the engine for as
/// long as the call runs, and the grant the call runs under.
pub(crate) struct Sampling<'a, T> {
    pub(crate) running: Option<Call>,
    pub(crate) engine: &'a mut T,
    weights: Option<(&'static str, PathBuf)>,
    /// The budgets the sampler chooses its split and ranks from, as the plan of the
    /// call's devices did. A call under no grant has none: it samples what it is asked.
    pub(crate) budgets: Option<GrantedBudgets>,
}

/// What the device of each rank a call samples on may map under the call's grant, in
/// the order the call names the ranks, and the bytes a rank maps to keep the declared
/// weights whole.
pub(crate) struct GrantedBudgets {
    limits: Vec<usize>,
    whole: usize,
}

impl GrantedBudgets {
    pub(crate) fn of(budgets: &Option<Self>) -> Option<RankBudgets<'_>> {
        budgets.as_ref().map(|held| RankBudgets { granted: &held.limits, whole: held.whole })
    }
}

impl<T> Sampling<'_, T> {
    /// Checks that the grant the call runs under declared what the call hands the
    /// handle's weights, as `Execution::run_within` checks it.
    pub(crate) fn ensure_within(&self, used: impl FnOnce(PathBuf) -> WeightSpec) -> Result<()> {
        within(&self.running, self.weights.clone(), used)
    }
}

/// Checks that the grant `running` runs under declared what its call hands weights that
/// were declared as `declared`: their role and checkpoint. A call under no grant has no
/// declaration to stay within.
fn within(
    running: &Option<Call>,
    declared: Option<(&'static str, PathBuf)>,
    used: impl FnOnce(PathBuf) -> WeightSpec,
) -> Result<()> {
    if let (Some(running), Some((role, path))) = (running, declared) {
        running.authorize_use(role, &used(path))?;
    }
    Ok(())
}

impl<T> Bound<T> {
    /// Starts the call the calling thread bound a grant for, under that grant. The call
    /// takes the binding and holds the grant until it returns: the next call needs a
    /// binding of its own. It is refused when its thread bound none and when the grant
    /// it bound has closed, whatever other grants are live on the device or bound by
    /// other threads.
    fn begin(&self) -> Result<Call> {
        let grant = self.bound.lock().unwrap().remove(&thread::current().id()).context(
            "This model runs under managed execution: no grant was bound to it for a call on \
             this thread",
        )?;
        let running = grant.upgrade().and_then(|grant| grant.run().ok()).context(
            "This model runs under managed execution and the grant bound to it has closed",
        )?;
        Ok(Call(Some(running)))
    }
}

impl<T> Execution<T> {
    /// A handle on a model the ungranted API loaded.
    pub(crate) fn ungranted(model: T) -> Self {
        Self(Kept::Ungranted(model))
    }

    fn managed(held: Managed<T>) -> Self {
        Self(Kept::Managed(Bound { held, bound: Mutex::default() }))
    }

    /// Starts a call on the handle and lends it the handle's model. A managed handle
    /// runs the call under the grant the calling thread bound for it (`Bound::begin`),
    /// which has to cover every device the model is loaded on. A handle the ungranted
    /// API loaded runs it under none: its backend was never given to managed execution,
    /// and its call starts only while no managed call is open (`direct`).
    pub(crate) fn run(&mut self) -> Result<Lent<&mut T>> {
        match &mut self.0 {
            Kept::Ungranted(model) => {
                Self::direct()?;
                Ok((None, model))
            }
            Kept::Managed(bound) => {
                let running = bound.begin()?;
                let model = bound.held.run(&running)?;
                Ok((Some(running), model))
            }
        }
    }

    /// `run` for a call that shares the model with other calls running at the same
    /// time.
    pub(crate) fn run_shared(&self) -> Result<Lent<&T>> {
        match &self.0 {
            Kept::Ungranted(model) => {
                Self::direct()?;
                Ok((None, model))
            }
            Kept::Managed(bound) => {
                let running = bound.begin()?;
                let model = bound.held.share(&running)?;
                Ok((Some(running), model))
            }
        }
    }

    /// Starts a call on a handle the ungranted API loaded. It is refused while a managed
    /// call is open in the process, as a load without a grant is: what it took would be
    /// taken beside that call's memory and under no grant. A call that has started is
    /// not stopped by a managed call that opens after it, and a model is destroyed,
    /// parked and measured at any time.
    fn direct() -> Result<()> {
        crate::ensure_no_managed_call(crate::Ungranted::Call)
    }

    /// Starts a call that carries no grant and lends it the model, which only a handle
    /// the ungranted API loaded does (`direct`). A managed handle refuses with
    /// `refusal`: its model runs only for a call that bound a grant, and no declaration
    /// covers this use.
    pub(crate) fn run_ungranted_for(&mut self, refusal: &str) -> Result<&mut T> {
        match &mut self.0 {
            Kept::Ungranted(model) => {
                Self::direct()?;
                Ok(model)
            }
            Kept::Managed(_) => bail!("{refusal}"),
        }
    }

    /// What a call has to stay within on a managed handle: the declaration of the
    /// handle's weights, by the grant the call runs under. Read before the call starts,
    /// because the call then holds the model.
    fn declared_as(&self) -> Option<(&'static str, PathBuf)> {
        let Kept::Managed(bound) = &self.0 else { return None };
        let loaded = bound.held.loaded_from().first()?;
        Some((loaded.role, loaded.path.clone()))
    }

    /// `run` for a call that hands the handle's weights something its grant declared a
    /// size for: the grant has to have declared what the call hands over, which is
    /// checked before anything is copied or allocated for it. `used` is given the
    /// checkpoint the handle was loaded from and returns its weights as the call would
    /// have had to declare them for this use. A call on a handle the ungranted API
    /// loaded has no declaration to stay within.
    pub(crate) fn run_within(
        &mut self,
        used: impl FnOnce(PathBuf) -> WeightSpec,
    ) -> Result<Lent<&mut T>> {
        let declared = self.declared_as();
        let lent = self.run()?;
        within(&lent.0, declared, used)?;
        Ok(lent)
    }

    /// `run_within` for a call that shares the model with other calls running at the
    /// same time.
    pub(crate) fn run_shared_within(
        &self,
        used: impl FnOnce(PathBuf) -> WeightSpec,
    ) -> Result<Lent<&T>> {
        let lent = self.run_shared()?;
        within(&lent.0, self.declared_as(), used)?;
        Ok(lent)
    }

    /// Starts a call that draws a sample of `steps` steps of `sampler` from `latent` on
    /// the `ranks` of the handle's model, and lends it the model. On a managed handle the
    /// bound grant has to be assigned the device of each of those ranks, whichever the
    /// others are, and to have declared the sample (`ManagedGrant::authorize_sample`).
    /// Both are checked before a hint or a prompt is copied for the call. A handle the
    /// ungranted API loaded samples what it is asked.
    pub(crate) fn run_sample(
        &mut self,
        ranks: &[usize],
        steps: usize,
        sampler: &str,
        latent: SampledLatent,
    ) -> Result<Sampling<'_, T>> {
        match &mut self.0 {
            Kept::Ungranted(engine) => {
                Self::direct()?;
                Ok(Sampling { running: None, engine, weights: None, budgets: None })
            }
            Kept::Managed(bound) => {
                let running = bound.begin()?;
                let loaded = bound.held.loaded_from().first();
                let weights = loaded.map(|loaded| (loaded.role, loaded.path.clone()));
                // A device's limit is the one the call's own grant assigned it with.
                let limit = |&rank: &usize| {
                    let device = bound.held.backends().get(rank).context("The call samples on a rank the model is not loaded on")?;
                    Ok(running.device_limit(device))
                };
                let limits = ranks.iter().map(limit).collect::<Result<Vec<usize>>>()?;
                let engine = bound.held.run_on_ranks(&running, ranks)?;
                running.authorize_sample(steps, sampler, latent)?;
                let budgets = Some(GrantedBudgets { limits, whole: running.whole_on_device()? });
                Ok(Sampling { running: Some(running), engine, weights, budgets })
            }
        }
    }

    /// Binds a call's grant for the call the binding thread makes next on the handle.
    /// The grant has to be live, declare every checkpoint the handle was created from
    /// and be assigned one of its devices. A call may sample on some of the devices the
    /// model is loaded on, whichever they are, so each is checked when it samples. A
    /// call already running on the handle keeps the grant it started under.
    fn bind(&self, grant: &Arc<ManagedGrant>) -> Result<()> {
        // A binding that is refused leaves the thread none: its next call does not run
        // under a grant it bound before and has since asked to replace.
        self.unbind();
        let Kept::Managed(bound) = &self.0 else {
            bail!("This model was loaded without a grant and cannot run under one");
        };
        ensure!(grant.is_live(), "The managed grant has been closed");
        bound.held.ensure_covered_by(grant)?;
        let mut named = bound.bound.lock().unwrap();
        named.retain(|_, held| held.upgrade().is_some_and(|held| held.is_live()));
        named.insert(thread::current().id(), Arc::downgrade(grant));
        Ok(())
    }

    /// Takes back the grant the calling thread bound for the call it makes next on the
    /// handle, if it bound one.
    fn unbind(&self) {
        if let Kept::Managed(bound) = &self.0 {
            bound.bound.lock().unwrap().remove(&thread::current().id());
        }
    }

    /// `run` for a call that uses a part of a managed handle only some calls use, and
    /// that loads with the first of them. The bound grant has to declare the part; a
    /// grant that leaves it out can still be bound for the calls that do not use it.
    fn run_part(
        &mut self,
        role: &'static str,
        path: &str,
        backend: &Arc<CudaBackend>,
        kind: Kind,
    ) -> Result<Lent<&mut T>> {
        let lent = self.run()?;
        if let Some(running) = &lent.0 {
            running.authorize(role, path.as_ref(), std::slice::from_ref(backend), kind)?;
        }
        Ok(lent)
    }

    pub(crate) fn run_vision_tower(
        &mut self,
        path: &str,
        backend: &Arc<CudaBackend>,
    ) -> Result<Lent<&mut T>> {
        self.run_part("a Qwen3-VL vision tower", path, backend, is_qwen3vl_vision)
    }

    pub(crate) fn run_frame_encoder(
        &mut self,
        path: &str,
        backend: &Arc<CudaBackend>,
    ) -> Result<Lent<&mut T>> {
        self.run_part("a MiniMax H3 frame encoder", path, backend, is_h3_frame_encoder)
    }
}

impl<T: AtRest> Execution<T> {
    /// The model between calls, for what needs no grant: what it holds and whether it
    /// is parked.
    pub(crate) fn at_rest(&self) -> &dyn AtRest {
        match &self.0 {
            Kept::Ungranted(model) => model,
            Kept::Managed(bound) => bound.held.at_rest(),
        }
    }

    /// The model between calls, to give its device memory back.
    pub(crate) fn at_rest_mut(&mut self) -> &mut dyn AtRest {
        match &mut self.0 {
            Kept::Ungranted(model) => model,
            Kept::Managed(bound) => bound.held.at_rest_mut(),
        }
    }
}

impl Execution<UniversalMultiGpuEngine> {
    /// Starts a call that carries no grant and lends it the engine, which only a handle
    /// the ungranted API loaded does. A managed handle refuses: its engine runs only for
    /// a call that bound a grant.
    pub(crate) fn run_ungranted(&mut self) -> Result<&mut UniversalMultiGpuEngine> {
        self.run_ungranted_for("This model runs under managed execution: the call carries no grant")
    }

    /// The engine between calls, for what needs no grant.
    pub(crate) fn resting(&mut self) -> Resting<'_> {
        match &mut self.0 {
            Kept::Ungranted(engine) => Resting::of(engine),
            Kept::Managed(bound) => bound.held.resting(),
        }
    }
}

fn is_flux1_diffusion(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::Flux1Diffusion { .. })
}
fn is_qwen_image_diffusion(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::QwenImageDiffusion { .. })
}
fn is_h3_diffusion(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::H3Diffusion { .. })
}
fn is_clip_text(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::ClipText { .. })
}
fn is_t5_text(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::T5Text { .. })
}
fn is_qwen25vl_text(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::Qwen25VlText { .. })
}
fn is_kl_decoder(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::AutoencoderKlDecoder { .. })
}
fn is_qwen3vl_text(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::Qwen3VlText { .. })
}
fn is_qwen3_llm(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::Qwen3LlmGeneration { .. })
}
fn is_qwen3vl_vision(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::Qwen3VlVision { .. })
}
fn is_h3_frame_encoder(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::H3FrameEncoder { .. })
}
fn is_h3_video_decoder(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::H3VideoDecoder { .. })
}
fn is_h3_audio_decoder(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::H3AudioDecoder { .. })
}
fn is_wan_diffusion(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::WanDiffusion { .. })
}
fn is_wan_video_decoder(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::WanVideoDecoder { .. })
}

/// A managed call's spec, read once: everything its admission reads, and the latent the
/// call starts its sample from, which only its grant reads.
#[derive(serde::Deserialize)]
struct GrantSpec {
    #[serde(flatten)]
    admission: AdmissionSpec,
    latent: Option<DeclaredLatent>,
}

/// Opens a grant for a call and returns its number, or `0` with the error set. `spec`,
/// `owners` and `factors` are read as `dk_host_admit` reads them, and `out` receives the
/// same `[required, persistent]` figures: the grant holds that admission until it is
/// closed, together with the weights `spec` names and its rank count.
///
/// A call that samples also names in `spec` the sample it draws, and its grant lets it
/// draw no other: its `schedule`, which the admission reads as well, and `latent`, the
/// shape of the latent it starts from. That is the shape of the tensor for an image
/// (`[1, channels, height, width]`) or the shape of each stream by role for MiniMax H3
/// (`{"video": [1, 24, frames, height, width], "audio": [1, 32, 2, steps]}`). The
/// prompts it hands its sampler have to be the `conditioning` the admission counted:
/// the values of each stream's text, the rows it passes a tag for and the values of each
/// latent passed with it, for the positive and, when the CFG is not one, the negative.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_grant_open(
    spec: *const c_char,
    owners: *const *const DkWeightOwners,
    count: usize,
    factors: *const *const DkWeightOwners,
    factor_count: usize,
    out: &mut [usize; 2],
) -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let opened = (|| -> Result<(u64, [usize; 2])> {
        let GrantSpec { admission: spec, latent } = serde_json::from_str(cstr_to_str(spec)?)?;
        // The schedule the admission reserves rows for is also what the call may sample.
        let sample = DeclaredSample { schedule: spec.schedule.clone(), latent };
        let streams = spec.declared_streams()?;
        let (admission, sizes) =
            admit(&spec, live_owners(owners, count), live_owners(factors, factor_count))?;
        let core = Arc::new(ManagedGrant::new(spec.weights, spec.ranks).sampling(sample));
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        grants().lock().unwrap().insert(number, Arc::new(Grant { core, admission, streams }));
        Ok((number, sizes))
    })();
    match opened {
        Ok((number, sizes)) => {
            *out = sizes;
            number
        }
        Err(error) => {
            set_err(&error);
            0
        }
    }
}

/// `dk_host_admission_loaded` for a grant's admission. Returns the bytes the admission
/// still counts, or `usize::MAX` with the error set when the grant is not live. The
/// admission is told as a call under the grant, so a close that arrives meanwhile waits
/// for it and finds the admission held by nothing else.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_grant_loaded(
    grant: u64,
    owners: *const *const DkWeightOwners,
    count: usize,
) -> usize {
    let counted = (|| -> Result<usize> {
        let call = run(grant)?;
        let grant = granted(&call).context("The call's grant has no admission")?;
        Ok(grant.admission.loaded(&live_owners(owners, count)))
    })();
    counted.unwrap_or_else(|error| {
        set_err(&error);
        usize::MAX
    })
}

/// Gives the call numbered `grant` the device behind `backend`, then sets the device's
/// limit with `resize`. Both are done as one call under the grant: a close that arrives
/// in between waits for the limit to be set, so it is never set on a device the grant
/// has let go, which another call may hold by then with a limit of its own. The grant
/// keeps the limit `resize` set, which is the one its sampling calls choose their split
/// from, also when another live grant raises the device's limit later. A limit that
/// was refused leaves the grant the one it kept before.
fn assign_device(
    grant: u64,
    backend: Result<&Arc<CudaBackend>>,
    budget_bytes: usize,
    resize: impl FnOnce(&CudaBackend, usize) -> usize,
) -> Result<usize> {
    let call = run(grant)?;
    let backend = backend?;
    ensure!(budget_bytes > 0, "Expected a positive device budget");
    // The device is the call's before its budget is touched, so a backend the call
    // is refused keeps its budget and its memory.
    call.assign_device(backend)?;
    let limit = resize(backend, budget_bytes);
    if limit > 0 {
        call.keep_device_limit(backend, limit);
    }
    Ok(limit)
}

/// Gives the call the device behind `backend` with a total byte limit of `budget_bytes`,
/// set as `dk_backend_resize_budget` sets it. The backend is under managed execution
/// from then on. Returns the limit, or `0` when the device's live allocations do not fit
/// in it, which leaves the call the device at the limit it had. Returns `usize::MAX`
/// with the error set, and leaves the backend as it was, when the grant is not live or
/// cannot be given the backend.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_grant_assign_device(
    grant: u64,
    backend: *const DkBackendHandle,
    budget_bytes: usize,
) -> usize {
    let backend = backend.as_ref().map(|handle| &handle.backend).context("Null DkBackendHandle");
    assign_device(grant, backend, budget_bytes, resize_budget).unwrap_or_else(|error| {
        set_err(&error);
        usize::MAX
    })
}

/// Closes a grant: its number is refused from then on, and once the calls running under
/// it have returned its devices take no model memory for it and its admission is
/// released. This waits for that, also when the grant was closed before and calls are
/// still running under it. Closing a number that is not registered does nothing.
///
/// A close made from inside a managed call does not wait: in a callback of a call the
/// calling thread started, such as a progress callback, or in a cancellation probe,
/// which a rank asks on its own thread. Such a close could be waiting for the call it
/// is made in, or for a call that waits for it. The number is refused from that moment,
/// and the devices and the admission are released when the last call under the grant
/// returns.
#[no_mangle]
pub extern "C" fn dk_managed_grant_close(grant: u64) {
    let core = grants().lock().unwrap().get(&grant).map(|held| Arc::clone(&held.core));
    if let Some(core) = core {
        core.close();
        release_ended(&core);
    }
}

/// Says that the sampler of a call holds its copy of `stream`, a conditioning input the
/// call's admission counted. The admission stops counting the copy's bytes as ones the
/// call has yet to allocate until the result is dropped, as
/// `DkHostAdmission::conditioning_copied` has it: only this copy is taken off, and the
/// next sample under the grant finds the room for its own. A call on a handle the
/// ungranted API loaded has no admission to tell and gets `None`.
pub(crate) fn conditioning_copied(
    running: Option<&Call>,
    stream: &DiffusionConditioning,
) -> Option<CopiedInputs> {
    let grant = granted(running?)?;
    let held = grant.admission.conditioning_copied(&stream.host_copies());
    // What a model makes of the stream on its first pass is held from the moment it is made.
    stream.report_host_copies_to(held.listener());
    Some(held)
}

/// Says that the sampler of a call holds `hints`: its one copy of each control hint the
/// call handed over and the sampler applies, whatever number of ranks read it. The
/// admission stops counting those bytes as ones the call has yet to allocate until the
/// result is dropped, as `DkHostAdmission::hints_copied` has it. A call on a handle the
/// ungranted API loaded has no admission to tell and gets `None`.
pub(crate) fn hints_copied(
    running: Option<&Call>,
    hints: &[Arc<dyn HostCopy>],
) -> Option<CopiedInputs> {
    Some(granted(running?)?.admission.hints_copied(hints))
}

/// The grant a call runs under, with its admission. It is found for as long as the call
/// runs, also while the grant is being closed.
fn granted(running: &Call) -> Option<Arc<Grant>> {
    let grants = grants().lock().unwrap();
    grants.values().find(|grant| Arc::ptr_eq(&grant.core, running.grant())).cloned()
}

/// Checks that the prompts a sampling call hands its sampler are the conditioning its
/// grant declared: `handed` is what the sampler would copy of the positive, then of the
/// negative when it runs one. The grant's admission counted the declared streams and
/// nothing else, so a prompt with more or less text, other tags or other latents is
/// refused here, before any of it is copied, and so is any prompt under a grant whose
/// call declared no conditioning. A call on a handle the ungranted API loaded has no
/// declaration to keep to.
pub(crate) fn ensure_declared_conditioning(
    running: Option<&Call>,
    handed: &[ConditioningStream],
) -> Result<()> {
    let Some(running) = running else { return Ok(()) };
    let grant = granted(running).context("The call's grant has no admission")?;
    ensure!(
        grant.streams == handed,
        "The call declared conditioning of {:?} and hands its sampler {handed:?}",
        grant.streams
    );
    Ok(())
}

unsafe fn granted_backends(
    handles: *const *const DkBackendHandle,
    count: usize,
) -> Result<Vec<Arc<CudaBackend>>> {
    unsafe fn any(handle: *const DkBackendHandle) -> Result<&'static Arc<CudaBackend>> {
        Ok(&handle.as_ref().context("Null DkBackendHandle")?.backend)
    }
    crate::backends_of(handles, count, any)
}

/// Refuses a managed load on a device that could hold the model's weights only outside
/// a weight arena (`ManagedBackingUnavailable`), once the grant has been checked and
/// before anything of the model is read or allocated. The device stays the call's.
fn ensure_backing(backends: &[Arc<CudaBackend>]) -> Result<()> {
    backends.iter().try_for_each(BlockStreamer::ensure_managed_backing)
}

#[allow(clippy::too_many_arguments)]
fn diffusion(
    grant: u64,
    backends: Result<Vec<Arc<CudaBackend>>>,
    checkpoint: Result<&str>,
    adapters: Vec<(PathBuf, f32)>,
    family: DiffusionFamilyKind,
    role: &'static str,
    kind: Kind,
    accepts: impl FnOnce(&Path) -> Result<()>,
) -> Result<DkDiffusionHandle> {
    let running = run(grant)?;
    let (backends, path) = (backends?, Path::new(checkpoint?));
    // The kind is checked here, and the header's family and what that family states it
    // holds in `spawn_diffusion`, all before a weight is read.
    running.authorize(role, path, &backends, kind)?;
    ensure_backing(&backends)?;
    accepts(path)?;
    let mut engine = spawn_diffusion(&running, backends, path, adapters)?;
    ensure!(engine.resting().family_kind() == family, "Expected a {family:?} checkpoint");
    Ok(DkDiffusionHandle { window_layers: Vec::new(), attention: None, execution: Execution::managed(engine) })
}

/// `dk_flux_sampler_create` under a grant that declared `checkpoint` as
/// `flux1.diffusion`, on devices assigned to it.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_flux_sampler_create(
    grant: u64,
    handles: *const *const DkBackendHandle,
    count: usize,
    checkpoint: *const c_char,
) -> *mut DkDiffusionHandle {
    into_handle(diffusion(
        grant,
        granted_backends(handles, count),
        cstr_to_str(checkpoint),
        Vec::new(),
        DiffusionFamilyKind::Flux1,
        "Flux.1 diffusion weights",
        is_flux1_diffusion,
        |path| {
            ensure!(
                is_guidance_distilled_flux1(path)?,
                "Expected a guidance-distilled Flux.1 checkpoint"
            );
            Ok(())
        },
    ))
}

/// Opens a Qwen-Image checkpoint under a grant that declared `checkpoint` as
/// `qwen_image.diffusion`, on devices assigned to it. The handle is a diffusion handle:
/// the `dk_diffusion_*` and `dk_mgpu_diffusion_engine_destroy` exports apply.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_qwen_image_sampler_create(
    grant: u64,
    handles: *const *const DkBackendHandle,
    count: usize,
    checkpoint: *const c_char,
) -> *mut DkDiffusionHandle {
    into_handle(diffusion(
        grant,
        granted_backends(handles, count),
        cstr_to_str(checkpoint),
        Vec::new(),
        DiffusionFamilyKind::QwenImage,
        "Qwen-Image diffusion weights",
        is_qwen_image_diffusion,
        |_| Ok(()),
    ))
}

/// `dk_wan_sampler_create` under a grant that declared `checkpoint` as `wan.diffusion`,
/// on devices assigned to it.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_wan_sampler_create(
    grant: u64,
    handles: *const *const DkBackendHandle,
    count: usize,
    checkpoint: *const c_char,
) -> *mut DkDiffusionHandle {
    into_handle(diffusion(
        grant,
        granted_backends(handles, count),
        cstr_to_str(checkpoint),
        Vec::new(),
        DiffusionFamilyKind::Wan,
        "Wan diffusion weights",
        is_wan_diffusion,
        |path| {
            ensure!(samples_from_text_alone(path)?, TEXT_ALONE);
            Ok(())
        },
    ))
}

/// `dk_mgpu_diffusion_engine_create_with_adapters` under a grant that declared
/// `checkpoint` as `minimax_h3.diffusion` with every file in `adapters`, on devices
/// assigned to it.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_h3_sampler_create(
    grant: u64,
    handles: *const *const DkBackendHandle,
    count: usize,
    checkpoint: *const c_char,
    adapters: *const c_char,
) -> *mut DkDiffusionHandle {
    let loaded = cstr_to_str(adapters)
        .and_then(|files| Ok(serde_json::from_str(files)?))
        .and_then(|files| {
            diffusion(
                grant,
                granted_backends(handles, count),
                cstr_to_str(checkpoint),
                files,
                DiffusionFamilyKind::MiniMaxH3,
                "MiniMax H3 diffusion weights",
                is_h3_diffusion,
                |_| Ok(()),
            )
        });
    into_handle(loaded)
}

/// `dk_diffusion_add_replica` for a managed handle, on a device assigned to `grant`.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_diffusion_add_replica(
    grant: u64,
    handle: *mut DkDiffusionHandle,
    backend: *const DkBackendHandle,
) -> i32 {
    status((|| {
        let running = run(grant)?;
        let handle = handle.as_mut().context("Null diffusion handle")?;
        let backend = &backend.as_ref().context("Null DkBackendHandle")?.backend;
        let Execution(Kept::Managed(bound)) = &mut handle.execution else {
            bail!("This model was loaded without a grant and cannot run under one");
        };
        running.ensure_assigned(std::slice::from_ref(backend))?;
        ensure_backing(std::slice::from_ref(backend))?;
        bound.held.add_replica(&running, Arc::clone(backend))
    })())
}

pub(crate) fn status(result: Result<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(error) => {
            set_err(&error);
            -1
        }
    }
}

/// One stage on one device: checks the grant, then loads. The handle `load` returns
/// keeps the model it read under the grant (`Keep::Managed`).
unsafe fn stage<T>(
    grant: u64,
    backend: *const DkBackendHandle,
    loaded: Vec<(&'static str, *const c_char, Kind)>,
    load: impl FnOnce(&Arc<CudaBackend>, &[&str], Keep) -> Result<T>,
) -> *mut T {
    into_handle((|| {
        let running = run(grant)?;
        let backend = &backend.as_ref().context("Null DkBackendHandle")?.backend;
        let mut paths = Vec::with_capacity(loaded.len());
        let mut from = Vec::with_capacity(loaded.len());
        for (role, path, kind) in loaded {
            let path = cstr_to_str(path)?;
            paths.push(path);
            from.push(LoadedFrom::new(role, path, kind));
        }
        let granted = GrantedLoad::authorize(&running, from, vec![Arc::clone(backend)])?;
        ensure_backing(std::slice::from_ref(backend))?;
        load(backend, &paths, Keep::Managed(granted))
    })())
}

/// `dk_flux_text_encoder_create` under a grant that declared the two checkpoints as
/// `clip.text` and `t5.text`.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_flux_text_encoder_create(
    grant: u64,
    backend: *const DkBackendHandle,
    clip_checkpoint: *const c_char,
    t5_checkpoint: *const c_char,
) -> *mut DkFluxTextEncoderHandle {
    stage(
        grant,
        backend,
        vec![
            ("a CLIP text encoder", clip_checkpoint, is_clip_text as Kind),
            ("a T5 text encoder", t5_checkpoint, is_t5_text),
        ],
        |backend, paths, keep| load_text_encoder(backend, paths[0], paths[1], keep),
    )
}

/// A Qwen language model, which encodes text or generates it, on the devices a managed
/// call gives it by the method the call names: checks the grant, then loads. The handle
/// `load` returns keeps the model it read under the grant (`Keep::Managed`).
///
/// The call's grant has to have declared `checkpoint` as the layout the method loads:
/// with `tp_ranks` of the number of devices for tensor parallel ranks, which each pack
/// their own share of every layer, and without it for the whole model and for a
/// pipeline, whose stages keep each layer once between them. The devices are the
/// call's, which holds one backend of each. Every later call on the handle is held to
/// the same declaration by the grant it runs under.
unsafe fn language_model<T>(
    grant: u64,
    backends: Result<Vec<Arc<CudaBackend>>>,
    method: Result<EncoderMethod>,
    (role, checkpoint, kind): (&'static str, *const c_char, Kind),
    load: impl FnOnce(&[Arc<CudaBackend>], EncoderMethod, &str, Keep) -> Result<T>,
) -> *mut T {
    into_handle((|| {
        let running = run(grant)?;
        let (backends, method, path) = (backends?, method?, cstr_to_str(checkpoint)?);
        let declared = running.authorize(role, path.as_ref(), &backends, kind)?.tp_ranks();
        let loads = (method == EncoderMethod::TensorParallel).then_some(backends.len());
        ensure_declared_layout(path, declared, loads)?;
        let layout = move |weights: &WeightSpec| kind(weights) && weights.tp_ranks() == loads;
        let from = vec![LoadedFrom::new(role, path, layout)];
        let granted = GrantedLoad::authorize(&running, from, backends.clone())?;
        ensure_backing(&backends)?;
        load(&backends, method, path, Keep::Managed(granted))
    })())
}

/// Checks that a language model loads as the layout its call declared: `declared` and
/// `loads` are the tensor parallel ranks of each, or `None` for a model that keeps each
/// layer once.
fn ensure_declared_layout(path: &str, declared: Option<usize>, loads: Option<usize>) -> Result<()> {
    match (declared, loads) {
        (None, Some(ranks)) => bail!(
            "The call declared {path} as a model that keeps each layer once and loads \
             it as {ranks} tensor parallel ranks. Declare it with tp_ranks of {ranks}"
        ),
        (Some(declared), Some(ranks)) if declared != ranks => bail!(
            "The call declared {path} for {declared} tensor parallel ranks and loads it as \
             {ranks}"
        ),
        (Some(declared), None) => bail!(
            "The call declared {path} for {declared} tensor parallel ranks and loads it \
             whole or as a pipeline. Declare it without tp_ranks"
        ),
        _ => Ok(()),
    }
}

/// Opens the Qwen2.5-VL language model a Qwen-Image prompt is encoded with, under a
/// grant that declared `checkpoint` as `qwen25_vl.text`.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_qwen_image_text_encoder_create(
    grant: u64,
    backend: *const DkBackendHandle,
    checkpoint: *const c_char,
) -> *mut DkQwenImageTextEncoderHandle {
    dk_managed_qwen_image_text_encoder_create_on_backends(grant, &backend, 1, c"single".as_ptr(), checkpoint)
}

/// `dk_managed_qwen_image_text_encoder_create` on the `count` devices of `handles` by
/// `method`: `single` for the whole model on one device, `pp` for a pipeline with a
/// stage on each, in their order, or `tp` for a tensor parallel rank on each, under a
/// grant that declared `checkpoint` with `tp_ranks` of `count`
/// (`dk_text_encoder_devices` chooses the method and the devices). A model that cannot
/// be loaded this way is refused and nothing stands in for it.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_qwen_image_text_encoder_create_on_backends(
    grant: u64,
    handles: *const *const DkBackendHandle,
    count: usize,
    method: *const c_char,
    checkpoint: *const c_char,
) -> *mut DkQwenImageTextEncoderHandle {
    language_model(
        grant,
        granted_backends(handles, count),
        cstr_to_str(method).and_then(EncoderMethod::parse),
        ("a Qwen2.5-VL text encoder", checkpoint, is_qwen25vl_text),
        load_qwen_image_text_encoder,
    )
}

/// `dk_vae_engine_create` under a grant that declared `checkpoint` as
/// `autoencoder_kl.decoder`.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_vae_engine_create(
    grant: u64,
    backend: *const DkBackendHandle,
    checkpoint: *const c_char,
) -> *mut DkVaeEngineHandle {
    stage(
        grant,
        backend,
        vec![("an AutoencoderKL decoder", checkpoint, is_kl_decoder as Kind)],
        |backend, paths, keep| load_vae(backend, paths[0], keep),
    )
}

/// `dk_qwen3vl_encoder_create` under a grant that declared `checkpoint` as
/// `qwen3_vl.text`. Its vision tower loads with the first prompt that has images, under
/// a grant that declared the checkpoint as `qwen3_vl.vision` too.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_qwen3vl_encoder_create(
    grant: u64,
    backend: *const DkBackendHandle,
    checkpoint: *const c_char,
) -> *mut DkQwen3VlEncoderHandle {
    dk_managed_qwen3vl_encoder_create_on_backends(grant, &backend, 1, c"single".as_ptr(), checkpoint)
}

/// `dk_qwen3vl_encoder_create_on_backends` under a grant that declared `checkpoint` as
/// `qwen3_vl.text`, with `tp_ranks` of `count` for the method `tp` and without it for
/// `single` and `pp`, on devices assigned to the grant.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_qwen3vl_encoder_create_on_backends(
    grant: u64,
    handles: *const *const DkBackendHandle,
    count: usize,
    method: *const c_char,
    checkpoint: *const c_char,
) -> *mut DkQwen3VlEncoderHandle {
    language_model(
        grant,
        granted_backends(handles, count),
        cstr_to_str(method).and_then(EncoderMethod::parse),
        ("a Qwen3-VL text encoder", checkpoint, is_qwen3vl_text),
        load_qwen3vl,
    )
}

/// `dk_llm_engine_create` under a grant that declared `checkpoint` as
/// `qwen3_llm.generation`. Every generation on the handle then runs under the grant its
/// thread bound for it (`dk_managed_llm_engine_bind`).
#[no_mangle]
pub unsafe extern "C" fn dk_managed_llm_engine_create(
    grant: u64,
    backend: *const DkBackendHandle,
    checkpoint: *const c_char,
    max_seq_len: usize,
    max_prefill_len: usize,
    rope_theta_override: f32,
) -> *mut DkLlmEngineHandle {
    dk_managed_llm_engine_create_on_backends(
        grant,
        &backend,
        1,
        c"single".as_ptr(),
        checkpoint,
        max_seq_len,
        max_prefill_len,
        rope_theta_override,
    )
}

/// `dk_managed_llm_engine_create` on the `count` devices of `handles` by `method`:
/// `single` for the whole model on one device, `pp` for a pipeline with a stage on each,
/// in their order, or `tp` for a tensor parallel rank on each GPU, under a grant that
/// declared `checkpoint` with `tp_ranks` of `count` (`dk_text_encoder_devices` chooses
/// the method and the devices). A pipeline's stages may be on devices of different
/// kinds. A model that cannot be loaded this way is refused and nothing stands in for
/// it.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_managed_llm_engine_create_on_backends(
    grant: u64,
    handles: *const *const DkBackendHandle,
    count: usize,
    method: *const c_char,
    checkpoint: *const c_char,
    max_seq_len: usize,
    max_prefill_len: usize,
    rope_theta_override: f32,
) -> *mut DkLlmEngineHandle {
    let options = llm_options(max_seq_len, max_prefill_len, rope_theta_override);
    language_model(
        grant,
        granted_backends(handles, count),
        cstr_to_str(method).and_then(EncoderMethod::parse),
        ("a Qwen3 language model", checkpoint, is_qwen3_llm),
        |backends, method, path, keep| {
            let engine = Qwen3LlmWorkgroup::load_as(backends, method, path.as_ref(), &options)?;
            llm_handle(engine, keep)
        },
    )
}

/// `dk_h3_frame_encoder_create` under a grant that declared `checkpoint` as
/// `minimax_h3.frame_encoder`.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_h3_frame_encoder_create(
    grant: u64,
    backend: *const DkBackendHandle,
    checkpoint: *const c_char,
) -> *mut DkMiniMaxVideoVaeHandle {
    stage(
        grant,
        backend,
        vec![("a MiniMax H3 frame encoder", checkpoint, is_h3_frame_encoder as Kind)],
        |backend, paths, keep| load_video_vae(backend, paths[0], true, keep),
    )
}

/// `dk_minimax_video_vae_create` under a grant that declared `checkpoint` as
/// `minimax_h3.video_decoder`.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_minimax_video_vae_create(
    grant: u64,
    backend: *const DkBackendHandle,
    checkpoint: *const c_char,
) -> *mut DkMiniMaxVideoVaeHandle {
    stage(
        grant,
        backend,
        vec![("a MiniMax H3 video decoder", checkpoint, is_h3_video_decoder as Kind)],
        |backend, paths, keep| load_video_vae(backend, paths[0], false, keep),
    )
}

/// `dk_minimax_audio_vae_create` under a grant that declared `checkpoint` as
/// `minimax_h3.audio_decoder`.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_minimax_audio_vae_create(
    grant: u64,
    backend: *const DkBackendHandle,
    checkpoint: *const c_char,
) -> *mut DkMiniMaxAudioVaeHandle {
    stage(
        grant,
        backend,
        vec![("a MiniMax H3 audio decoder", checkpoint, is_h3_audio_decoder as Kind)],
        |backend, paths, keep| load_audio_vae(backend, paths[0], keep),
    )
}

/// `dk_wan_text_encoder_create` under a grant that declared `checkpoint` as `t5.text`.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_wan_text_encoder_create(
    grant: u64,
    backend: *const DkBackendHandle,
    checkpoint: *const c_char,
) -> *mut DkWanTextEncoderHandle {
    stage(
        grant,
        backend,
        vec![("a UMT5 text encoder", checkpoint, is_t5_text as Kind)],
        |backend, paths, keep| load_wan_text_encoder(backend, paths[0], keep),
    )
}

/// `dk_wan_video_vae_create` under a grant that declared `checkpoint` as
/// `wan.video_decoder`.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_wan_video_vae_create(
    grant: u64,
    backend: *const DkBackendHandle,
    checkpoint: *const c_char,
) -> *mut DkWanVideoVaeHandle {
    stage(
        grant,
        backend,
        vec![("a Wan video decoder", checkpoint, is_wan_video_decoder as Kind)],
        |backend, paths, keep| load_wan_video_vae(backend, paths[0], keep),
    )
}

unsafe fn bind<T>(grant: u64, execution: Option<&Execution<T>>) -> i32 {
    status((|| {
        let execution = execution.context("Null model handle")?;
        // A number that is not live binds nothing and replaces what the thread bound.
        let grant = live(grant).inspect_err(|_| execution.unbind())?;
        execution.bind(&grant)
    })())
}

/// Binds `grant` to a managed handle for the call the calling thread makes next on it.
/// That call takes the binding, so every call on a managed handle is preceded by a
/// binding of its own, and a binding left unused is replaced by the thread's next. The
/// grant has to be live, declare the handle's checkpoints and be assigned one of its
/// devices. A binding that is refused also takes the place of the one before it: the
/// thread's next call on the handle is refused, and runs under no grant bound earlier.
/// A call already running on the handle keeps the grant it started under, and calls
/// made from other threads take the bindings those threads made. Each handle type has
/// its own export.
///
/// A binding names the thread's next call on the handle and cannot tell one call from
/// another. A thread that binds and then makes no call leaves its binding in place: the
/// next call that thread makes on the handle takes it, while the grant is live, even if
/// the caller meant that call for other work. A caller that gives up a call it bound
/// for therefore binds again before its next call on the handle, or closes the grant,
/// which ends the binding.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_diffusion_bind(grant: u64, handle: *mut DkDiffusionHandle) -> i32 {
    bind(grant, handle.as_ref().map(|handle| &handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_flux_text_encoder_bind(
    grant: u64,
    handle: *mut DkFluxTextEncoderHandle,
) -> i32 {
    bind(grant, handle.as_ref().map(|handle| &handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_qwen_image_text_encoder_bind(
    grant: u64,
    handle: *mut DkQwenImageTextEncoderHandle,
) -> i32 {
    bind(grant, handle.as_ref().map(|handle| &handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_vae_engine_bind(grant: u64, handle: *mut DkVaeEngineHandle) -> i32 {
    bind(grant, handle.as_ref().map(|handle| &handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_qwen3vl_encoder_bind(
    grant: u64,
    handle: *mut DkQwen3VlEncoderHandle,
) -> i32 {
    bind(grant, handle.as_ref().map(|handle| &handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_llm_engine_bind(grant: u64, handle: *mut DkLlmEngineHandle) -> i32 {
    bind(grant, handle.as_ref().map(|handle| &handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_minimax_video_vae_bind(
    grant: u64,
    handle: *mut DkMiniMaxVideoVaeHandle,
) -> i32 {
    bind(grant, handle.as_ref().map(|handle| &handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_wan_text_encoder_bind(
    grant: u64,
    handle: *mut DkWanTextEncoderHandle,
) -> i32 {
    bind(grant, handle.as_ref().map(|handle| &handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_wan_video_vae_bind(
    grant: u64,
    handle: *mut DkWanVideoVaeHandle,
) -> i32 {
    bind(grant, handle.as_ref().map(|handle| &handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_minimax_audio_vae_bind(
    grant: u64,
    handle: *mut DkMiniMaxAudioVaeHandle,
) -> i32 {
    bind(grant, handle.as_ref().map(|handle| &handle.execution))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_admission::admit_demand;
    use dinkster_hal::ComputeBackend;
    use dinkster_models::host_demand::HostDemand;
    use std::sync::mpsc;
    use std::time::Duration;

    /// Room for a device's own context, so the tests also open a CUDA device.
    const BUDGET: usize = 2 << 30;

    fn declared_flux(path: &str) -> Arc<ManagedGrant> {
        Arc::new(ManagedGrant::new(vec![WeightSpec::Flux1Diffusion { path: path.into() }], 1))
    }

    fn flux_weights() -> LoadedFrom {
        LoadedFrom::new("Flux.1 diffusion weights", "flux.safetensors", is_flux1_diffusion)
    }

    /// A handle on a stage the call running under `grant` loaded from `from` on
    /// `backends`, for the tests that need no model in it.
    fn stage(
        grant: &Arc<ManagedGrant>,
        backends: Vec<Arc<CudaBackend>>,
        from: Vec<LoadedFrom>,
    ) -> Execution<()> {
        Execution::managed(Managed::load(&grant.run().unwrap(), from, backends, || Ok(())).unwrap())
    }

    /// The grant a call was started under, without the model it was lent.
    fn started<M>(lent: Result<Lent<M>>) -> Result<Option<Call>> {
        lent.map(|(running, _)| running)
    }

    /// Binds `grant` and starts the call it was bound for.
    fn run_under(handle: &Execution<()>, grant: &Arc<ManagedGrant>) -> Result<Option<Call>> {
        handle.bind(grant)?;
        started(handle.run_shared())
    }

    fn refusal(run: Result<Option<Call>>) -> String {
        run.map(drop).unwrap_err().to_string()
    }

    /// A model loaded under a grant runs a call only under the grant that was bound for
    /// that call: one binding starts one call, the load binds none, and a grant bound
    /// earlier on the thread starts nothing later. A grant that has closed starts
    /// nothing and cannot be bound, and the grant of a later call can be bound once it
    /// declares the checkpoint and is assigned the device.
    #[test]
    fn a_managed_handle_runs_one_call_for_each_grant_bound_to_it() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let first = declared_flux("flux.safetensors");
        first.assign_device(&backend).unwrap();
        let handle = stage(&first, vec![backend.clone()], vec![flux_weights()]);
        let unbound = refusal(started(handle.run_shared()));
        assert!(unbound.contains("no grant was bound to it for a call on this thread"), "{unbound}");

        assert!(run_under(&handle, &first).unwrap().is_some());
        // The call took its binding: the grant is live, and the thread bound it, yet
        // the next call starts only with a binding of its own.
        let spent = refusal(started(handle.run_shared()));
        assert!(spent.contains("no grant was bound to it for a call on this thread"), "{spent}");

        handle.bind(&first).unwrap();
        first.close();
        let stale = refusal(started(handle.run_shared()));
        assert!(stale.contains("the grant bound to it has closed"), "{stale}");
        assert!(handle.bind(&first).is_err());

        // A later call for another checkpoint does not cover this model.
        let unrelated = declared_flux("other.safetensors");
        unrelated.assign_device(&backend).unwrap();
        assert!(handle.bind(&unrelated).is_err());
        assert!(started(handle.run_shared()).is_err());
        unrelated.close();

        // Nor does a call that declares it and was assigned no device yet.
        let next = declared_flux("flux.safetensors");
        assert!(handle.bind(&next).is_err());
        next.assign_device(&backend).unwrap();
        assert!(Arc::ptr_eq(run_under(&handle, &next).unwrap().unwrap().grant(), &next));

        // A handle the ungranted API loaded cannot take a grant. No call starts on it
        // while a managed call is open, and between calls it needs no grant.
        let mut ungranted = Execution::ungranted(());
        assert!(ungranted.bind(&next).is_err());
        let open = refusal(started(ungranted.run_shared()));
        assert!(open.contains("while a managed call is open"), "{open}");
        let open = ungranted.run_ungranted_for("refused").unwrap_err().to_string();
        assert!(open.contains("while a managed call is open"), "{open}");
        next.close();
        assert!(started(ungranted.run_shared()).unwrap().is_none());
        ungranted.run_ungranted_for("refused").unwrap();
    }

    /// A model that counts the calls it ran and holds device bytes until it is parked.
    struct Counted {
        ran: usize,
        mapped: usize,
    }

    impl AtRest for Counted {
        fn mapped_bytes(&self) -> usize {
            self.mapped
        }

        fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
            Vec::new()
        }

        fn is_parked(&self) -> bool {
            self.mapped == 0
        }

        fn park(&mut self) -> Result<usize> {
            Ok(std::mem::take(&mut self.mapped))
        }
    }

    /// A handle keeps its model where a call reaches it only by starting: under a grant
    /// its thread bound, on a managed handle, whether the call has the model to itself,
    /// shares it, or is a use no declaration covers. Parking the model and reading what
    /// it holds need no grant, before and after its grant has closed. A handle the
    /// ungranted API loaded lends its model to every call between managed calls.
    #[test]
    fn a_handle_lends_its_model_to_a_started_call_and_parks_it_under_no_grant() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let grant = declared_flux("flux.safetensors");
        grant.assign_device(&backend).unwrap();
        let granted =
            GrantedLoad::authorize(&grant.run().unwrap(), vec![flux_weights()], vec![backend])
                .unwrap();
        let mut handle = Keep::Managed(granted).hold(Counted { ran: 0, mapped: 64 });

        let unbound = "no grant was bound to it for a call on this thread";
        assert!(refusal(started(handle.run())).contains(unbound));
        assert!(refusal(started(handle.run_shared())).contains(unbound));
        let uncovered = handle.run_ungranted_for("refused").map(drop).unwrap_err().to_string();
        assert_eq!(uncovered, "refused");

        handle.bind(&grant).unwrap();
        let (running, model) = handle.run().unwrap();
        assert!(Arc::ptr_eq(running.unwrap().grant(), &grant));
        model.ran += 1;
        handle.bind(&grant).unwrap();
        let (running, model) = handle.run_shared().unwrap();
        assert!(running.is_some());
        assert_eq!(model.ran, 1);
        drop(running);

        // Between calls the model is measured and parked under no grant, also once the
        // grant it was loaded under has closed, and nothing then runs it.
        assert_eq!(handle.at_rest().mapped_bytes(), 64);
        grant.close();
        assert!(!handle.at_rest().is_parked());
        assert_eq!(handle.at_rest_mut().park().unwrap(), 64);
        assert!(handle.at_rest().is_parked());
        assert!(handle.bind(&grant).is_err());
        assert!(refusal(started(handle.run())).contains(unbound));

        let mut direct = Keep::Ungranted.hold(Counted { ran: 0, mapped: 0 });
        let (running, model) = direct.run().unwrap();
        assert!(running.is_none());
        model.ran += 1;
        direct.run_ungranted_for("refused").unwrap().ran += 1;
        assert_eq!(direct.run_shared().unwrap().1.ran, 2);
    }

    /// Two calls share a model and take turns on one thread. Each call runs under the
    /// grant bound for it, in whatever order the two bind and call: the thread they
    /// share says nothing of which call is asking.
    #[test]
    fn calls_that_take_turns_on_one_thread_each_run_under_their_own_grant() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let (a, b) = (declared_flux("flux.safetensors"), declared_flux("flux.safetensors"));
        a.assign_device(&backend).unwrap();
        b.assign_device(&backend).unwrap();
        let handle = stage(&a, vec![backend.clone()], vec![flux_weights()]);

        for turn in [&a, &b, &b, &a, &b, &a, &a] {
            let running = run_under(&handle, turn).unwrap().unwrap();
            assert!(Arc::ptr_eq(running.grant(), turn));
        }
        // A call that binds while another's call is still running takes nothing from it.
        let first = run_under(&handle, &a).unwrap().unwrap();
        let nested = run_under(&handle, &b).unwrap().unwrap();
        assert!(Arc::ptr_eq(first.grant(), &a) && Arc::ptr_eq(nested.grant(), &b));
        drop((first, nested));
        // Both grants are live and both were bound on this thread. Neither starts a call
        // that bound nothing.
        assert!(started(handle.run_shared()).is_err());

        // One call's grant closes while the other's stays live on the device. The model
        // goes on running for the other, and for the other alone.
        a.close();
        assert!(handle.bind(&a).is_err());
        assert!(Arc::ptr_eq(run_under(&handle, &b).unwrap().unwrap().grant(), &b));
        b.close();
    }

    /// Registers `core` under `number` with an admission that counts 299 bytes.
    fn register_grant(number: u64, core: Arc<ManagedGrant>) {
        let demand = HostDemand { hints: 292, ..Default::default() };
        let (admission, _) = admit_demand(&demand, 1, 7, Vec::new(), Vec::new()).unwrap();
        let grant = Grant { core, admission, streams: Vec::new() };
        grants().lock().unwrap().insert(number, Arc::new(grant));
    }

    /// Runs `scenario` on a thread of its own and fails if it has not returned in time,
    /// so a call that waits for itself fails its test and does not hang the run.
    fn returns(scenario: impl FnOnce() + Send + 'static) {
        let (done, finished) = mpsc::channel();
        let run = std::thread::spawn(move || {
            scenario();
            done.send(()).unwrap();
        });
        finished.recv_timeout(Duration::from_secs(30)).expect("the scenario waits for itself");
        run.join().unwrap();
    }

    /// A call makes its callbacks on the thread it runs on, and a callback may start a
    /// call on the same model. That call needs a binding of its own, as any call does:
    /// the call it is nested in holds a live grant that this thread bound, and it takes
    /// nothing from it. A callback may also end an invocation. Closing the grant of a
    /// call that has returned waits for nothing. Closing the grant of the call the
    /// callback runs in cannot wait for that call: the grant refuses new work at once,
    /// goes on covering the call that is running and ends, with its device, when the
    /// call returns.
    #[test]
    fn a_callback_of_a_running_call_starts_calls_under_their_own_grants_and_can_close_a_grant() {
        let _device = dinkster_hal::device_test_guard();
        returns(|| {
            let backend = CudaBackend::new(BUDGET).unwrap();
            let (a, b) = (declared_flux("flux.safetensors"), declared_flux("flux.safetensors"));
            a.assign_device(&backend).unwrap();
            b.assign_device(&backend).unwrap();
            let handle = stage(&a, vec![backend.clone()], vec![flux_weights()]);
            let outer = run_under(&handle, &a).unwrap().unwrap();

            // From here on, the thread is in a callback of the call running under A.
            let unbound = refusal(started(handle.run_shared()));
            assert!(unbound.contains("no grant was bound to it for a call on this thread"), "{unbound}");
            let nested = run_under(&handle, &b).unwrap().unwrap();
            assert!(Arc::ptr_eq(nested.grant(), &b) && Arc::ptr_eq(outer.grant(), &a));
            drop(nested);
            // The nested invocation ends inside the callback, and takes nothing from A.
            b.close();
            assert!(handle.bind(&b).is_err());
            assert!(refusal(started(handle.run_shared())).contains("no grant was bound to it"));
            // The callback runs the model again for the invocation it belongs to.
            let again = run_under(&handle, &a).unwrap().unwrap();
            assert!(Arc::ptr_eq(again.grant(), &a));

            // It closes that invocation's grant with two of its calls still running.
            a.close();
            assert!(!a.is_live());
            assert!(handle.bind(&a).is_err() && a.run().is_err());
            assert!(a.assign_device(&backend).is_err());
            outer.ensure_assigned(std::slice::from_ref(&backend)).unwrap();
            assert!(backend.has_live_grant(), "the device was taken from a running call");
            drop(again);
            assert!(backend.has_live_grant(), "the grant ended before its first call returned");
            drop(outer);
            assert!(!backend.has_live_grant());
            assert!(started(handle.run_shared()).is_err());
        });
    }

    /// The same through `dk_managed_grant_close`, on grants put in the registry with an
    /// admission of 299 bytes and a device. A grant closed from inside its own call is
    /// refused by number at once and keeps its device and its admission, which the call
    /// still finds. Another thread that closes the number then waits: it returns when
    /// the call has, with the device released, the admission released and the number
    /// out of the registry. A cancellation probe that a rank asks on its own thread
    /// closes the grant of the call it works for without waiting for that call, which
    /// is waiting for the rank.
    #[test]
    fn a_grant_closed_by_number_from_inside_its_call_is_released_when_the_call_returns() {
        static PROBED: AtomicU64 = AtomicU64::new(0);
        extern "C" fn close_probed() -> bool {
            dk_managed_grant_close(PROBED.load(Ordering::Relaxed));
            true
        }
        let _device = dinkster_hal::device_test_guard();
        returns(|| {
            let pool = dinkster_hal::HostRamPool::global();
            let before = pool.required_bytes();
            let backend = CudaBackend::new(BUDGET).unwrap();
            let registered = |number| grants().lock().unwrap().contains_key(&number);
            // Whether the number is registered, the bytes its admission still counts and
            // whether the device is still a grant's.
            let held = {
                let backend = backend.clone();
                move |number| (registered(number), pool.required_bytes() - before, backend.has_live_grant())
            };
            let register = |number: u64| {
                let core = Arc::new(ManagedGrant::new(Vec::new(), 1));
                core.assign_device(&backend).unwrap();
                register_grant(number, core);
            };
            let refused = |number| run(number).map(drop).unwrap_err().to_string();

            let number = u64::MAX - 23_740;
            register(number);
            let call = run(number).unwrap();
            dk_managed_grant_close(number);
            assert!(refused(number).contains("is not live"));
            assert!(granted(&call).is_some());
            assert_eq!(held(number), (true, 299, true));
            // A close from outside the call waits for it, although the grant is closed.
            let (closed, close_returned) = mpsc::channel();
            let outside = {
                let held = held.clone();
                std::thread::spawn(move || {
                    dk_managed_grant_close(number);
                    closed.send(held(number)).unwrap();
                })
            };
            assert!(
                close_returned.recv_timeout(Duration::from_millis(200)).is_err(),
                "a close from outside returned while a call of the grant was running"
            );
            assert_eq!(held(number), (true, 299, true));
            drop(call);
            let after = close_returned.recv_timeout(Duration::from_secs(20));
            assert_eq!(after, Ok((false, 0, false)), "what the close from outside found when it returned");
            outside.join().unwrap();

            // A rank of a call asks the call's cancellation probe, which closes the grant.
            let number = number + 1;
            register(number);
            PROBED.store(number, Ordering::Relaxed);
            let call = run(number).unwrap();
            let (asked, rank_returned) = mpsc::channel();
            let rank = {
                let backend = backend.clone();
                std::thread::spawn(move || {
                    let cancelled = dinkster_hal::with_cancel_probe(Some(close_probed), || {
                        backend.check_cancelled().is_err()
                    });
                    asked.send(cancelled).unwrap();
                })
            };
            // The call waits for its rank, as a sample does.
            let cancelled = rank_returned.recv_timeout(Duration::from_secs(20));
            assert_eq!(cancelled, Ok(true), "the probe's close waited for the call that waits for it");
            rank.join().unwrap();
            assert!(refused(number).contains("is not live"));
            assert_eq!(held(number), (true, 299, true));
            drop(call);
            assert_eq!(held(number), (false, 0, false));

            // A grant no call runs under is released by the close itself.
            register(number + 1);
            dk_managed_grant_close(number + 1);
            assert_eq!(held(number + 1), (false, 0, false));
        });
    }

    /// A close that arrives while a device is being given to its grant, after the device
    /// became the grant's and before its limit is set, waits until the limit is set. The
    /// limit is never set on a device the grant has let go, which another call may have
    /// been given since with a limit of its own.
    #[test]
    fn a_close_waits_for_a_device_its_grant_is_being_given() {
        let _device = dinkster_hal::device_test_guard();
        returns(|| {
            let pool = dinkster_hal::HostRamPool::global();
            let before = pool.required_bytes();
            let backend = CudaBackend::new(BUDGET).unwrap();
            let number = u64::MAX - 23_750;
            register_grant(number, Arc::new(ManagedGrant::new(Vec::new(), 1)));
            let (closed, close_returned) = mpsc::channel();
            let mut closing = None;
            let limit = assign_device(number, Ok(&backend), BUDGET / 2, |device, bytes| {
                assert!(device.has_live_grant(), "the device is the grant's before its limit is set");
                closing = Some(std::thread::spawn(move || {
                    dk_managed_grant_close(number);
                    closed.send(()).unwrap();
                }));
                assert!(
                    close_returned.recv_timeout(Duration::from_millis(200)).is_err(),
                    "a close returned between a device's assignment and the setting of its limit"
                );
                assert!(device.has_live_grant(), "the limit is set on a device the grant has let go");
                bytes
            });
            assert_eq!(limit.unwrap(), BUDGET / 2);
            close_returned.recv_timeout(Duration::from_secs(20)).expect("the close never returned");
            closing.unwrap().join().unwrap();
            let listed = grants().lock().unwrap().contains_key(&number);
            assert_eq!((listed, pool.required_bytes() - before, backend.has_live_grant()), (false, 0, false));
            // The number is refused a device from then on, and the device keeps its limit.
            let late = assign_device(number, Ok(&backend), BUDGET / 4, |_, _| unreachable!("a closed grant set a limit"));
            assert!(late.unwrap_err().to_string().contains("is not live"));
        });
    }

    /// A weight owner that stops the first time it is asked what it holds, says so and
    /// goes on when it is told to.
    struct AskedOnce {
        pause: Mutex<Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>>,
        holds: std::sync::atomic::AtomicUsize,
    }

    impl dinkster_hal::HostRamReclaimer for AskedOnce {
        fn host_holder_id(&self) -> usize {
            self as *const Self as usize
        }
        fn last_used_tick(&self) -> u64 {
            0
        }
        fn is_active_in_dma(&self) -> bool {
            false
        }
        fn can_evict_to_disk(&self) -> bool {
            false
        }
        fn held_host_bytes(&self) -> usize {
            if let Some((asked, go_on)) = self.pause.lock().unwrap().take() {
                // A test that has failed is no longer listening.
                let _ = asked.send(());
                let _ = go_on.recv();
            }
            0
        }
        fn registered_pinned_bytes(&self) -> usize {
            0
        }
        fn unregister_pinned_bytes(&self, _: usize) -> usize {
            0
        }
        fn evict_host_to_disk(&self, _: usize) -> usize {
            0
        }
    }

    impl dinkster_hal::HostWeightOwner for AskedOnce {
        fn admission_holds(&self) -> &std::sync::atomic::AtomicUsize {
            &self.holds
        }
    }

    /// A close that arrives while its grant's admission is being told of a load waits
    /// for that to finish, so the admission is released when the close returns: nothing
    /// that was telling it keeps it counted afterwards.
    #[test]
    fn a_close_waits_for_a_load_its_grants_admission_is_being_told_of() {
        let _device = dinkster_hal::device_test_guard();
        returns(|| {
            let pool = dinkster_hal::HostRamPool::global();
            let before = pool.required_bytes();
            let number = u64::MAX - 23_755;
            register_grant(number, Arc::new(ManagedGrant::new(Vec::new(), 1)));
            let (asked, was_asked) = mpsc::channel();
            let (go_on, told) = mpsc::channel();
            let owner: Arc<dyn dinkster_hal::HostWeightOwner> =
                Arc::new(AskedOnce { pause: Mutex::new(Some((asked, told))), holds: Default::default() });
            let owners = DkWeightOwners(vec![Arc::downgrade(&owner)]);
            let telling = std::thread::spawn(move || {
                let group: *const DkWeightOwners = &owners;
                unsafe { dk_managed_grant_loaded(number, &group, 1) }
            });
            was_asked.recv_timeout(Duration::from_secs(20)).expect("the load's owner was never asked");

            let (closed, close_returned) = mpsc::channel();
            let closing = std::thread::spawn(move || {
                dk_managed_grant_close(number);
                closed.send(pool.required_bytes() - before).unwrap();
            });
            if let Ok(counted) = close_returned.recv_timeout(Duration::from_millis(200)) {
                panic!("a close returned while its admission was told of a load, with {counted} bytes still counted");
            }
            go_on.send(()).unwrap();
            let counted = close_returned.recv_timeout(Duration::from_secs(20));
            assert_eq!(counted, Ok(0), "what the admission still counted when the close returned");
            assert_ne!(telling.join().unwrap(), usize::MAX, "the load was told to a live grant");
            closing.join().unwrap();
        });
    }

    /// A binding that is refused leaves its thread no binding on the handle. The call
    /// the thread makes next is refused, and does not run under a grant the thread bound
    /// before: whoever asked for a grant that could not be bound gets no other.
    #[test]
    fn a_refused_binding_leaves_its_thread_none_for_the_call_it_makes_next() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let grant = declared_flux("flux.safetensors");
        grant.assign_device(&backend).unwrap();
        let handle = stage(&grant, vec![backend.clone()], vec![flux_weights()]);
        let number = u64::MAX - 23_760;
        register_grant(number, Arc::clone(&grant));
        let bind_number = |number| unsafe { bind(number, Some(&handle)) };
        let unbound = |refused: String| {
            assert!(refused.contains("no grant was bound to it for a call on this thread"), "{refused}");
        };

        assert_eq!(bind_number(number), 0);
        assert!(Arc::ptr_eq(started(handle.run_shared()).unwrap().unwrap().grant(), &grant));

        // A number that was never opened.
        assert_eq!(bind_number(number), 0);
        assert_eq!(bind_number(number + 1), -1);
        unbound(refusal(started(handle.run_shared())));

        // A live grant the handle refuses: its call declared other weights.
        let other = declared_flux("other.safetensors");
        other.assign_device(&backend).unwrap();
        register_grant(number + 2, Arc::clone(&other));
        assert_eq!(bind_number(number), 0);
        assert_eq!(bind_number(number + 2), -1);
        unbound(refusal(started(handle.run_shared())));

        // A grant that has closed.
        assert_eq!(bind_number(number), 0);
        dk_managed_grant_close(number + 2);
        assert_eq!(bind_number(number + 2), -1);
        unbound(refusal(started(handle.run_shared())));

        // The thread's next binding runs its call as before.
        assert_eq!(bind_number(number), 0);
        assert!(started(handle.run_shared()).unwrap().is_some());
        dk_managed_grant_close(number);
    }

    /// Two calls hold grants on one device. The model one of them loaded stops running
    /// when that call's grant closes, although the device still has the other's live
    /// grant, and the other call's grant runs it only once it is bound, which needs it
    /// to have declared the model.
    #[test]
    fn a_closed_grant_borrows_nothing_from_a_live_one_on_the_same_device() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let (first, other) = (declared_flux("flux.safetensors"), declared_flux("other.safetensors"));
        first.assign_device(&backend).unwrap();
        other.assign_device(&backend).unwrap();
        let handle = stage(&first, vec![backend.clone()], vec![flux_weights()]);

        handle.bind(&first).unwrap();
        first.close();
        assert!(backend.has_live_grant(), "the other call's grant is still live");
        let stale = refusal(started(handle.run_shared()));
        assert!(stale.contains("the grant bound to it has closed"), "{stale}");
        // The live grant did not declare the model, so it cannot be bound to it either.
        let undeclared = handle.bind(&other).unwrap_err().to_string();
        assert!(undeclared.contains("did not declare flux.safetensors"), "{undeclared}");
        assert!(started(handle.run_shared()).is_err());

        // A call that did declare it runs it, under its own grant.
        let same = declared_flux("flux.safetensors");
        same.assign_device(&backend).unwrap();
        assert!(Arc::ptr_eq(run_under(&handle, &same).unwrap().unwrap().grant(), &same));

        // A binding is its thread's. A caller on another thread that bound nothing does
        // not run the model on it, and leaves it for the call it was made for.
        handle.bind(&same).unwrap();
        let unbound = thread::scope(|scope| scope.spawn(|| refusal(started(handle.run_shared()))).join().unwrap());
        assert!(unbound.contains("no grant was bound to it for a call on this thread"), "{unbound}");
        assert!(Arc::ptr_eq(started(handle.run_shared()).unwrap().unwrap().grant(), &same));
    }

    /// A managed sampler draws the sample its call named when its grant was opened:
    /// the schedule its admission reads and the latent it starts from. Another sample is
    /// refused before the call starts, and so is any sample for a call that named none.
    /// A handle the ungranted API loaded samples what it is asked.
    #[test]
    fn a_managed_sampler_draws_only_the_sample_its_call_named() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let sampler = |sample: &str| {
            let spec = format!(r#"{{"weights": [], "ranks": 1{sample}}}"#);
            let spec = std::ffi::CString::new(spec).unwrap();
            let none = std::ptr::null();
            let number = unsafe { dk_managed_grant_open(spec.as_ptr(), none, 0, none, 0, &mut [0; 2]) };
            assert_ne!(number, 0);
            let grant = live(number).unwrap();
            grant.assign_device(&backend).unwrap();
            (number, (Arc::clone(&grant), stage(&grant, vec![backend.clone()], Vec::new())))
        };
        let image = |height, width| SampledLatent::Image { height, width };
        // Each sample is a call of its own, with its grant bound for it.
        let draw = |(grant, handle): &mut (Arc<ManagedGrant>, Execution<()>), steps, sampler, latent| {
            handle.bind(grant)?;
            handle.run_sample(&[0], steps, sampler, latent).map(|call| call.running)
        };

        let (number, mut flux) =
            sampler(r#", "schedule": {"steps": 20, "sampler": "euler"}, "latent": [1, 16, 96, 128]"#);
        assert!(draw(&mut flux, 20, "euler", image(96, 128)).unwrap().is_some());
        let longer = refusal(draw(&mut flux, 30, "euler", image(96, 128)));
        assert!(longer.contains("declared 20 steps of euler and samples 30 steps of euler"), "{longer}");
        let turned = refusal(draw(&mut flux, 20, "euler", image(128, 96)));
        assert!(turned.contains("declared a sample from Tensor([1, 16, 96, 128])"), "{turned}");
        dk_managed_grant_close(number);

        let av = SampledLatent::VideoAudio { video: [7, 30, 52], audio_steps: 11 };
        let (number, mut h3) = sampler(
            r#", "schedule": {"steps": 8, "sampler": "heun"},
                "latent": {"video": [1, 24, 7, 30, 52], "audio": [1, 32, 2, 11]}"#,
        );
        assert!(draw(&mut h3, 8, "heun", av).unwrap().is_some());
        assert!(draw(&mut h3, 8, "heun", image(30, 52)).is_err());
        dk_managed_grant_close(number);

        // A call that named no sample draws none, whatever it is asked for.
        let (number, mut silent) = sampler("");
        let unnamed = refusal(draw(&mut silent, 20, "euler", image(96, 128)));
        assert!(unnamed.contains("declared no sampling schedule"), "{unnamed}");
        let (grant, handle) = &silent;
        assert!(run_under(handle, grant).unwrap().is_some(), "the grant still runs what is no sample");
        dk_managed_grant_close(number);

        let mut ungranted = Execution::ungranted(());
        assert!(ungranted.run_sample(&[0], 30, "heun", image(1, 1)).unwrap().running.is_none());
    }

    /// A sampling call chooses its split from the limit its own grant assigned each
    /// device with. Two live grants can hold one device, and the one assigned last sets
    /// the device's limit, so the device's limit is not the other call's. A call is
    /// never told more than the device honors now either.
    #[test]
    fn a_sampling_call_selects_with_the_limit_its_own_grant_assigned_a_shared_device() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let assigned = |bytes: usize| {
            let spec = r#"{"weights": [], "ranks": 1, "schedule": {"steps": 20, "sampler": "euler"},
                "latent": [1, 16, 96, 128]}"#;
            let spec = std::ffi::CString::new(spec).unwrap();
            let none = std::ptr::null();
            let number = unsafe { dk_managed_grant_open(spec.as_ptr(), none, 0, none, 0, &mut [0; 2]) };
            assert_ne!(number, 0);
            let limit = assign_device(number, Ok(&backend), bytes, resize_budget).unwrap();
            assert!(0 < limit && limit <= bytes, "{limit} of {bytes}");
            let grant = live(number).unwrap();
            let handle = stage(&grant, vec![backend.clone()], Vec::new());
            (number, limit, grant, handle)
        };
        type Held = (u64, usize, Arc<ManagedGrant>, Execution<()>);
        let limits = |(_, _, grant, handle): &mut Held| {
            handle.bind(grant).unwrap();
            let image = SampledLatent::Image { height: 96, width: 128 };
            handle.run_sample(&[0], 20, "euler", image).unwrap().budgets.unwrap().limits
        };

        let mut low = assigned(BUDGET / 2);
        let mut high = assigned(BUDGET);
        assert!(low.1 < high.1 && backend.vram_budget_bytes() == high.1);
        assert_eq!((limits(&mut low), limits(&mut high)), (vec![low.1], vec![high.1]));
        // A limit the device's allocations do not fit leaves the device as it was, at
        // the other grant's limit, and the call at the limit it kept.
        assert_eq!(assign_device(low.0, Ok(&backend), BUDGET / 4, |_, _| 0).unwrap(), 0);
        assert_eq!((limits(&mut low), limits(&mut high)), (vec![low.1], vec![high.1]));
        // Lowered under both since, the device honors neither limit.
        let less = low.1 / 2;
        backend.set_budget_bytes(less);
        assert_eq!(backend.vram_budget_bytes(), less);
        assert_eq!((limits(&mut low), limits(&mut high)), (vec![less], vec![less]));
        dk_managed_grant_close(low.0);
        dk_managed_grant_close(high.0);
    }

    /// Two callers share a model, each with its own grant. Whichever binds last, each
    /// caller's call runs under the grant it bound itself, and stops with that grant.
    #[test]
    fn concurrent_callers_of_one_model_each_run_under_their_own_grant() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let (mine, theirs) = (declared_flux("flux.safetensors"), declared_flux("flux.safetensors"));
        mine.assign_device(&backend).unwrap();
        theirs.assign_device(&backend).unwrap();
        let handle = stage(&mine, vec![backend.clone()], vec![flux_weights()]);

        handle.bind(&mine).unwrap();
        thread::scope(|scope| {
            let other = scope.spawn(|| {
                handle.bind(&theirs).unwrap();
                assert!(Arc::ptr_eq(started(handle.run_shared()).unwrap().unwrap().grant(), &theirs));
            });
            other.join().unwrap();
        });
        assert!(Arc::ptr_eq(started(handle.run_shared()).unwrap().unwrap().grant(), &mine));

        handle.bind(&mine).unwrap();
        mine.close();
        assert!(backend.has_live_grant());
        let stale = refusal(started(handle.run_shared()));
        assert!(stale.contains("the grant bound to it has closed"), "{stale}");
    }

    /// A call keeps the grant it started under: binding the handle to a later call's
    /// grant does not move it, and closing its grant waits for it to return. Once the
    /// grant has closed, the handle runs under the later call's grant alone.
    #[test]
    fn a_running_call_keeps_its_grant_across_a_rebind_and_a_close() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let (first, next) = (declared_flux("flux.safetensors"), declared_flux("flux.safetensors"));
        first.assign_device(&backend).unwrap();
        next.assign_device(&backend).unwrap();
        let handle = stage(&first, vec![backend.clone()], vec![flux_weights()]);

        let running = run_under(&handle, &first).unwrap().unwrap();
        handle.bind(&next).unwrap();
        assert!(Arc::ptr_eq(running.grant(), &first));

        let (closed, waiting) = mpsc::channel();
        let closing = {
            let first = Arc::clone(&first);
            std::thread::spawn(move || {
                first.close();
                closed.send(()).unwrap();
            })
        };
        assert!(
            waiting.recv_timeout(Duration::from_millis(200)).is_err(),
            "the grant closed under a running call"
        );
        // The grant authorizes nothing new while it waits, and still covers its call.
        while first.is_live() {
            std::thread::yield_now();
        }
        assert!(first.run().is_err());
        running.ensure_assigned(std::slice::from_ref(&backend)).unwrap();

        drop(running);
        waiting.recv_timeout(Duration::from_secs(10)).expect("the grant closes once its call returned");
        closing.join().unwrap();
        assert!(Arc::ptr_eq(started(handle.run_shared()).unwrap().unwrap().grant(), &next));
        handle.bind(&next).unwrap();
        next.close();
        assert!(started(handle.run_shared()).is_err());
        assert!(!backend.has_live_grant());
    }

    /// A sampling call under a grant takes its copy of each control hint off the grant's
    /// admission while it holds it, and the grant has its room again for the next sample.
    /// A call on a handle the ungranted API loaded has no admission to tell.
    #[test]
    fn a_managed_sampling_call_takes_its_hint_copies_off_the_grants_admission() {
        let _turn = dinkster_hal::device_test_guard();
        let pool = dinkster_hal::HostRamPool::global();
        let before = (pool.held_bytes(), pool.required_bytes());
        let counted = || (pool.held_bytes() - before.0, pool.required_bytes() - before.1);
        // A grant whose weights take a hint of 96 bytes and one of 196, beside 7 bytes
        // of the caller's own.
        let demand = HostDemand { hints: 96 + 196, ..Default::default() };
        let (admission, _) = admit_demand(&demand, 1, 7, Vec::new(), Vec::new()).unwrap();
        let core = Arc::new(ManagedGrant::new(Vec::new(), 1));
        let number = u64::MAX - 2374;
        let grant = Grant { core, admission, streams: Vec::new() };
        grants().lock().unwrap().insert(number, Arc::new(grant));
        assert_eq!(counted(), (0, 7 + 292));
        let hint = |values: usize| -> Arc<dyn HostCopy> {
            dinkster_models::unified::ConditioningBuffer::shared(vec![0.0; values])
        };

        let call = run(number).unwrap();
        let (narrow, wide) = (hint(24), hint(49));
        assert_eq!(counted(), (292, 7 + 292), "the copies are counted twice until the admission is told");
        let held = hints_copied(Some(&call), &[narrow.clone(), wide.clone()]).expect("the grant has an admission");
        assert_eq!(counted(), (292, 7));
        assert!(hints_copied(None, &[narrow.clone()]).is_none());
        drop((held, narrow, wide, call));
        assert_eq!(counted(), (0, 7 + 292));

        // The next sample applies one control and skips the other.
        let call = run(number).unwrap();
        let narrow = hint(24);
        let held = hints_copied(Some(&call), std::slice::from_ref(&narrow));
        assert_eq!(counted(), (96, 7 + 196));
        drop((held, narrow, call));
        dk_managed_grant_close(number);
        assert_eq!(counted(), (0, 0));
    }

    /// A sampling call under a grant takes each text copy off the grant's admission as
    /// its sampler makes it, so the pool and the admission never count one copy twice.
    /// A call that fails after the first copy leaves the admission as it was, a call
    /// that copies again while the count is taken takes nothing more off, and the grant
    /// has its room again for the next sample. The admission is found for a call for as
    /// long as it runs, also while its grant is being closed.
    #[test]
    fn a_managed_sampling_call_takes_its_text_copies_off_the_grants_admission() {
        let _turn = dinkster_hal::device_test_guard();
        let pool = dinkster_hal::HostRamPool::global();
        let before = (pool.held_bytes(), pool.required_bytes());
        let counted = || (pool.held_bytes() - before.0, pool.required_bytes() - before.1);
        // 7 bytes of the caller's own beside a positive of 6 values and a negative of 21.
        let open = |cfg: f32| {
            let spec = format!(
                r#"{{"weights": [], "extra": 7, "conditioning": {{"cfg": {cfg:?},
                    "positive": {{"shape": [1, 6]}}, "negative": {{"shape": [1, 21]}}}}}}"#
            );
            let spec = std::ffi::CString::new(spec).unwrap();
            let none = std::ptr::null();
            let number = unsafe { dk_managed_grant_open(spec.as_ptr(), none, 0, none, 0, &mut [0; 2]) };
            assert_ne!(number, 0);
            number
        };
        let stream = |values: usize| DiffusionConditioning::new(vec![0.0; values], 1, 1, values);

        let guided = open(3.5);
        assert_eq!(counted(), (0, 7 + 24 + 84));
        // The positive is copied and the negative fails: the call returns with nothing
        // taken off.
        let call = run(guided).unwrap();
        let positive = stream(6);
        assert_eq!(counted(), (24, 115), "the copy is counted twice until the admission is told");
        let held = conditioning_copied(Some(&call), &positive).expect("the call's grant has an admission");
        assert_eq!(counted(), (24, 115 - 24));
        drop((held, positive, call));
        assert_eq!(counted(), (0, 115));

        // A stream's pooled vector is a copy the sampler holds as well, and comes off
        // with its text as far as the admission counted them.
        let call = run(guided).unwrap();
        let pooled = stream(6).with_pooled(vec![0.0; 3]);
        assert_eq!(counted(), (36, 115));
        let held = conditioning_copied(Some(&call), &pooled);
        assert_eq!(counted(), (36, 115 - 36));
        drop((held, pooled, call));
        assert_eq!(counted(), (0, 115));

        // So are the vectors an import counted for the stream's tags and latents.
        let call = run(guided).unwrap();
        let mut tagged = stream(6).with_h3_ext(dinkster_models::unified::H3UnifiedCondExt {
            token_tags: Some(Arc::new(vec![1; 2])),
            ..Default::default()
        });
        assert_eq!(counted(), (24, 115), "vectors of its own are not counted until the import says so");
        tagged.count_owned_copies();
        assert_eq!(counted(), (24 + 16, 115));
        let held = conditioning_copied(Some(&call), &tagged);
        assert_eq!(counted(), (40, 115 - 40));
        drop((held, tagged, call));
        assert_eq!(counted(), (0, 115));

        // The call is made again and copies both. What stays counted is the caller's own.
        let call = run(guided).unwrap();
        let (positive, negative) = (stream(6), stream(21));
        let held = (conditioning_copied(Some(&call), &positive), conditioning_copied(Some(&call), &negative));
        assert_eq!(counted(), (24 + 84, 7));
        // A second call under the grant makes copies of its own meanwhile. The admission
        // counted one call's copies, so nothing more comes off.
        let beside = run(guided).unwrap();
        let again = stream(6);
        let held_beside = conditioning_copied(Some(&beside), &again);
        assert_eq!(counted(), (24 + 84 + 24, 7));
        drop((held_beside, again, beside));
        // The sample returns and the grant has the room for its next.
        drop((held, positive, negative, call));
        assert_eq!(counted(), (0, 115));

        // The grant is closed under a running call, which still finds its admission.
        let call = run(guided).unwrap();
        let closing = std::thread::spawn(move || dk_managed_grant_close(guided));
        while live(guided).is_ok() {
            std::thread::yield_now();
        }
        let positive = stream(6);
        let held = conditioning_copied(Some(&call), &positive);
        assert_eq!(counted(), (24, 115 - 24));
        drop((held, positive, call));
        closing.join().unwrap();
        assert_eq!(counted(), (0, 0));
        assert!(run(guided).is_err());

        // At a CFG of one the admission counted the positive alone.
        let unguided = open(1.0);
        assert_eq!(counted(), (0, 7 + 24));
        let call = run(unguided).unwrap();
        let positive = stream(6);
        let held = conditioning_copied(Some(&call), &positive);
        assert_eq!(counted(), (24, 7));
        // A call on a handle the ungranted API loaded has no admission to tell.
        assert!(conditioning_copied(None, &positive).is_none());
        assert_eq!(counted(), (24, 7));
        drop((held, positive, call));
        dk_managed_grant_close(unguided);
        assert_eq!(counted(), (0, 0));
    }

    /// A managed sampling call hands its sampler the conditioning its call declared:
    /// the same text, tags and latents for the positive, and for the negative when the
    /// CFG runs one. More and less of any of them are refused, as are a negative the
    /// call did not declare, a missing one it did, and any prompt for a call that
    /// declared no conditioning. A call on a handle the ungranted API loaded hands over
    /// what it likes.
    #[test]
    fn a_managed_sampling_call_hands_over_the_conditioning_its_call_declared() {
        let _turn = dinkster_hal::device_test_guard();
        let open = |conditioning: &str| {
            let spec = format!(r#"{{"weights": []{conditioning}}}"#);
            let spec = std::ffi::CString::new(spec).unwrap();
            let none = std::ptr::null();
            let number = unsafe { dk_managed_grant_open(spec.as_ptr(), none, 0, none, 0, &mut [0; 2]) };
            assert_ne!(number, 0);
            number
        };
        let stream = |text, tags, latents: &[usize]| ConditioningStream::new(text, tags, latents.to_vec());
        let handed = |grant: u64, streams: &[ConditioningStream]| {
            let call = run(grant).unwrap();
            ensure_declared_conditioning(Some(&call), streams).map_err(|error| error.to_string())
        };
        let (positive, negative) = (stream(6, 2, &[8, 4]), stream(21, 0, &[]));

        let guided = open(
            r#", "conditioning": {"cfg": 3.5,
                "positive": {"shape": [2, 3], "tags": 2, "latents": [8, 4]},
                "negative": {"shape": [1, 21]}}"#,
        );
        handed(guided, &[positive.clone(), negative.clone()]).unwrap();
        // The latents are the same ones in whatever order the prompt carries them.
        handed(guided, &[stream(6, 2, &[4, 8]), negative.clone()]).unwrap();
        for other in [
            stream(9, 2, &[8, 4]),
            stream(3, 2, &[8, 4]),
            stream(6, 0, &[8, 4]),
            stream(6, 2, &[8]),
            stream(6, 2, &[8, 4, 4]),
            stream(6, 2, &[8, 5]),
        ] {
            let said = handed(guided, &[other.clone(), negative.clone()]).unwrap_err();
            assert!(
                said.contains(&format!("{positive:?}")) && said.contains(&format!("{other:?}")),
                "{said}"
            );
        }
        assert!(handed(guided, &[positive.clone(), stream(22, 0, &[])]).is_err());
        assert!(handed(guided, std::slice::from_ref(&positive)).is_err());
        assert!(handed(guided, &[negative.clone(), positive.clone()]).is_err());
        dk_managed_grant_close(guided);

        // At a CFG of one the call declared the positive alone.
        let unguided = open(
            r#", "conditioning": {"cfg": 1.0,
                "positive": {"shape": [2, 3], "tags": 2, "latents": [8, 4]},
                "negative": {"shape": [1, 21]}}"#,
        );
        handed(unguided, std::slice::from_ref(&positive)).unwrap();
        assert!(handed(unguided, &[positive.clone(), negative.clone()]).is_err());
        dk_managed_grant_close(unguided);

        let silent = open("");
        let undeclared = handed(silent, std::slice::from_ref(&positive)).unwrap_err();
        assert!(undeclared.contains("declared conditioning of []"), "{undeclared}");
        dk_managed_grant_close(silent);

        ensure_declared_conditioning(None, &[stream(1, 1, &[1])]).unwrap();
    }

    /// An encoder's vision tower is a part only prompts with images use. A call that
    /// declared the text weights alone binds the encoder and is refused the tower, even
    /// after an earlier call loaded it; a call that declared both gets both.
    #[test]
    fn a_part_only_some_calls_use_needs_a_grant_that_declares_it() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let text = || WeightSpec::Qwen3VlText { path: "qwen.safetensors".into(), tp_ranks: None };
        let grant = |weights| {
            let grant = Arc::new(ManagedGrant::new(weights, 1));
            grant.assign_device(&backend).unwrap();
            grant
        };
        let with_images =
            grant(vec![text(), WeightSpec::Qwen3VlVision { path: "qwen.safetensors".into() }]);
        let encoder =
            LoadedFrom::new("a Qwen3-VL text encoder", "qwen.safetensors", is_qwen3vl_text);
        let mut handle = stage(&with_images, vec![backend.clone()], vec![encoder]);
        handle.bind(&with_images).unwrap();
        assert!(handle.run_vision_tower("qwen.safetensors", &backend).unwrap().0.is_some());

        let text_only = grant(vec![text()]);
        assert!(run_under(&handle, &text_only).unwrap().is_some());
        handle.bind(&text_only).unwrap();
        let refused = refusal(started(handle.run_vision_tower("qwen.safetensors", &backend)));
        assert!(refused.contains("vision tower"), "{refused}");

        // The ungranted API keeps loading the tower on first use, between calls.
        with_images.close();
        text_only.close();
        let mut ungranted = Execution::ungranted(());
        assert!(ungranted.run_vision_tower("qwen.safetensors", &backend).unwrap().0.is_none());
    }
}
