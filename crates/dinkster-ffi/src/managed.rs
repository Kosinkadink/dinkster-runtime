//! Managed execution across the C ABI: a call's grant, and the loads that carry it.
//!
//! A worker that manages memory opens a grant for each call with the weights the call
//! runs (`dk_managed_grant_open`), assigns the call's devices to it with their budgets
//! (`dk_managed_grant_assign_device`) and closes it when the call ends. The exports here
//! that load a model take the grant and refuse, before a weight is read, a checkpoint the
//! call did not declare, a device it was not assigned and a grant that is closed or was
//! never opened. A handle loaded this way belongs to managed execution: each call on it
//! needs a live grant that the calling thread bound to the handle (`dk_managed_*_bind`).
//!
//! A call is authorized by the grant its own thread bound to its handle, never by
//! another grant that happens to be live on the device or that another thread bound for
//! its own call. The call holds that grant from the moment it is checked until it
//! returns, and `dk_managed_grant_close` waits for the calls running under the grant, so
//! a grant cannot close under a call or be replaced under one. Destroying, parking and
//! reading the sizes of a model need no grant.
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
use crate::host_admission::{admit, live_owners, AdmissionSpec, CopiedInputs, DkHostAdmission};
use crate::{
    cstr_to_str, into_handle, load_audio_vae, load_qwen3vl, load_vae, load_video_vae,
    resize_budget, set_err, DkBackendHandle, DkDiffusionHandle, DkMiniMaxAudioVaeHandle,
    DkMiniMaxVideoVaeHandle, DkQwen3VlEncoderHandle, DkVaeEngineHandle, DkWeightOwners,
};
use anyhow::{bail, ensure, Context, Result};
use dinkster_hal::CudaBackend;
use dinkster_models::flux::is_guidance_distilled_flux1;
use dinkster_models::host_demand::WeightSpec;
use dinkster_models::managed::{
    add_replica, spawn_diffusion, DeclaredLatent, DeclaredSample, ManagedGrant, Running,
    SampledLatent,
};
use dinkster_models::unified::{DiffusionConditioning, DiffusionFamilyKind, HostCopy};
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
}

fn grants() -> &'static Mutex<HashMap<u64, Arc<Grant>>> {
    static GRANTS: OnceLock<Mutex<HashMap<u64, Arc<Grant>>>> = OnceLock::new();
    GRANTS.get_or_init(Default::default)
}

fn live(grant: u64) -> Result<Arc<Grant>> {
    let held = grants().lock().unwrap().get(&grant).cloned();
    held.filter(|held| held.core.is_live()).with_context(|| {
        format!("Managed grant {grant} is not live: it was closed or never opened")
    })
}

/// Starts a call under the grant numbered `grant`, which has to be live. The grant stays
/// open, with its admission and devices, until the call returns.
fn run(grant: u64) -> Result<Running> {
    live(grant)?.core.run().with_context(|| {
        format!("Managed grant {grant} is not live: it was closed or never opened")
    })
}

const NO_GRANT_FOR_A_CALL_IN_A_MANAGED_CALL: &str =
    "This process is under managed execution while a managed call is open: this call carries no grant";

/// The kind of weights a managed load expects its grant to have declared.
type Kind = fn(&WeightSpec) -> bool;

/// One checkpoint a managed handle was loaded from, as its grant declared it.
struct Loaded {
    role: &'static str,
    path: PathBuf,
    kind: Kind,
}

/// How a handle came to hold its model: through the ungranted API (the default), or
/// under a grant, which its calls then require.
#[derive(Default)]
pub struct Execution(Option<Bound>);

struct Bound {
    loaded: Vec<Loaded>,
    backends: Vec<Arc<CudaBackend>>,
    /// The grant each calling thread bound for its call. A call runs under the grant
    /// its own thread bound, and reads it once, when it starts: a grant bound on another
    /// thread, or bound later, changes nothing for it.
    grants: Mutex<HashMap<ThreadId, Weak<ManagedGrant>>>,
}

impl Execution {
    fn managed(grant: &Arc<ManagedGrant>, backends: Vec<Arc<CudaBackend>>, loaded: Vec<Loaded>) -> Self {
        let grants = HashMap::from([(thread::current().id(), Arc::downgrade(grant))]);
        Self(Some(Bound { loaded, backends, grants: Mutex::new(grants) }))
    }

    /// Starts a call on the handle. A managed handle runs under the grant the calling
    /// thread bound to it, which the call holds until it returns. The call is refused
    /// when its thread bound none or the one it bound has closed, whatever other grants
    /// are live on the device or bound to the handle by other threads. A handle the
    /// ungranted API loaded gets `None`: its backend was never given to managed
    /// execution. Its call starts only while no managed call is open (`direct`).
    pub(crate) fn run(&self) -> Result<Option<Running>> {
        let Some(bound) = &self.0 else {
            Self::direct()?;
            return Ok(None);
        };
        let grant = bound.grants.lock().unwrap().get(&thread::current().id()).cloned().context(
            "This model runs under managed execution: no grant was bound to it for a call on \
             this thread",
        )?;
        let running = grant.upgrade().and_then(|grant| grant.run().ok()).context(
            "This model runs under managed execution and the grant bound to it has closed",
        )?;
        Ok(Some(running))
    }

    /// Starts a call on a handle the ungranted API loaded. It is refused while a managed
    /// call is open in the process, as a load without a grant is: what it took would be
    /// taken beside that call's memory and under no grant. A call that has started is
    /// not stopped by a managed call that opens after it, and a model is destroyed,
    /// parked and measured at any time.
    fn direct() -> Result<()> {
        ensure!(!dinkster_hal::managed_call_open(), "{NO_GRANT_FOR_A_CALL_IN_A_MANAGED_CALL}");
        Ok(())
    }

    fn ensure_ungranted(&self) -> Result<()> {
        self.ensure_ungranted_for("This model runs under managed execution: the call carries no grant")
    }

    /// Starts a use that no declaration can cover: one a managed handle refuses with
    /// `refusal`, which says what the handle's weights were declared as and what they do
    /// not do, and a handle the ungranted API loaded starts as it starts any call
    /// (`direct`).
    pub(crate) fn ensure_ungranted_for(&self, refusal: &str) -> Result<()> {
        ensure!(self.0.is_none(), "{refusal}");
        Self::direct()
    }

    /// Checks that the grant a call runs under declared what the call hands the
    /// handle's weights, before anything is copied or allocated for it. `used` is given
    /// the checkpoint the handle was loaded from and returns its weights as the call
    /// would have had to declare them for this use. A call on a handle the ungranted
    /// API loaded has no declaration to stay within.
    pub(crate) fn ensure_within(
        &self,
        running: Option<&Running>,
        used: impl FnOnce(PathBuf) -> WeightSpec,
    ) -> Result<()> {
        if let (Some(running), Some(bound)) = (running, &self.0) {
            let loaded = &bound.loaded[0];
            running.authorize_use(loaded.role, &used(loaded.path.clone()))?;
        }
        Ok(())
    }

    /// `run` for a call that hands the handle's weights something its grant declared a
    /// size for, checked as `ensure_within` checks it.
    pub(crate) fn run_within(
        &self,
        used: impl FnOnce(PathBuf) -> WeightSpec,
    ) -> Result<Option<Running>> {
        let running = self.run()?;
        self.ensure_within(running.as_ref(), used)?;
        Ok(running)
    }

    /// `run_on_ranks` for a call that draws a sample of `steps` steps of `sampler` from
    /// `latent`, which the bound grant has to have declared
    /// (`ManagedGrant::authorize_sample`). The check comes before a hint or a prompt is
    /// copied for the call. A handle the ungranted API loaded samples what it is asked.
    pub(crate) fn run_sample(
        &self,
        ranks: &[usize],
        steps: usize,
        sampler: &str,
        latent: SampledLatent,
    ) -> Result<Option<Running>> {
        let running = self.run_on_ranks(ranks)?;
        if let Some(running) = &running {
            running.authorize_sample(steps, sampler, latent)?;
        }
        Ok(running)
    }

    /// `run` for a call that samples on the `ranks` of a managed handle, each of whose
    /// devices the bound grant has to be assigned.
    fn run_on_ranks(&self, ranks: &[usize]) -> Result<Option<Running>> {
        let running = self.run()?;
        if let (Some(running), Some(bound)) = (&running, &self.0) {
            let device = |&rank: &usize| bound.backends.get(rank).cloned();
            let devices: Vec<_> = ranks
                .iter()
                .map(device)
                .collect::<Option<_>>()
                .context("The call samples on a rank the model is not loaded on")?;
            running.ensure_assigned(&devices)?;
        }
        Ok(running)
    }

    /// Binds a later call's grant for the calls the binding thread makes. The grant has
    /// to declare every checkpoint the handle was created from and be assigned one of
    /// its devices. A call may sample on some of the devices the model is loaded on,
    /// whichever they are, so each is checked when it samples. A call already running
    /// on the handle keeps the grant it started under.
    fn bind(&self, grant: &Arc<ManagedGrant>) -> Result<()> {
        let bound = self
            .0
            .as_ref()
            .context("This model was loaded without a grant and cannot run under one")?;
        let is_assigned = |backend: &&Arc<CudaBackend>| {
            grant.ensure_assigned(std::slice::from_ref(*backend)).is_ok()
        };
        let device = bound.backends.iter().find(is_assigned).unwrap_or(&bound.backends[0]);
        for loaded in &bound.loaded {
            let device = std::slice::from_ref(device);
            grant.authorize(loaded.role, &loaded.path, device, loaded.kind)?;
        }
        let mut grants = bound.grants.lock().unwrap();
        grants.retain(|_, held| held.upgrade().is_some_and(|held| held.is_live()));
        grants.insert(thread::current().id(), Arc::downgrade(grant));
        Ok(())
    }

    /// `run` for a call that uses a part of a managed handle only some calls use, and
    /// that loads with the first of them. The bound grant has to declare the part; a
    /// grant that leaves it out can still be bound for the calls that do not use it.
    fn run_part(
        &self,
        role: &'static str,
        path: &str,
        backend: &Arc<CudaBackend>,
        kind: Kind,
    ) -> Result<Option<Running>> {
        let running = self.run()?;
        if let Some(running) = &running {
            running.authorize(role, path.as_ref(), std::slice::from_ref(backend), kind)?;
        }
        Ok(running)
    }

    pub(crate) fn run_vision_tower(&self, path: &str, backend: &Arc<CudaBackend>) -> Result<Option<Running>> {
        self.run_part("a Qwen3-VL vision tower", path, backend, is_qwen3vl_vision)
    }

    pub(crate) fn run_frame_encoder(&self, path: &str, backend: &Arc<CudaBackend>) -> Result<Option<Running>> {
        self.run_part("a MiniMax H3 frame encoder", path, backend, is_h3_frame_encoder)
    }
}

fn is_flux1_diffusion(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::Flux1Diffusion { .. })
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
fn is_kl_decoder(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::AutoencoderKlDecoder { .. })
}
fn is_qwen3vl_text(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::Qwen3VlText { .. })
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
/// (`{"video": [1, 24, frames, height, width], "audio": [1, 32, 2, steps]}`).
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
        let (admission, sizes) =
            admit(&spec, live_owners(owners, count), live_owners(factors, factor_count))?;
        let core = Arc::new(ManagedGrant::new(spec.weights, spec.ranks).sampling(sample));
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        grants().lock().unwrap().insert(number, Arc::new(Grant { core, admission }));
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
/// still counts, or `usize::MAX` with the error set when the grant is not live.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_grant_loaded(
    grant: u64,
    owners: *const *const DkWeightOwners,
    count: usize,
) -> usize {
    match live(grant) {
        Ok(grant) => grant.admission.loaded(&live_owners(owners, count)),
        Err(error) => {
            set_err(&error);
            usize::MAX
        }
    }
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
    let assigned = (|| -> Result<usize> {
        let grant = live(grant)?;
        let backend = &backend.as_ref().context("Null DkBackendHandle")?.backend;
        ensure!(budget_bytes > 0, "Expected a positive device budget");
        // The device is the call's before its budget is touched, so a backend the call
        // is refused keeps its budget and its memory.
        grant.core.assign_device(backend)?;
        Ok(resize_budget(backend, budget_bytes))
    })();
    assigned.unwrap_or_else(|error| {
        set_err(&error);
        usize::MAX
    })
}

/// Closes a grant: its number is refused from then on, and once the calls running under
/// it have returned its devices take no model memory for it and its admission is
/// released. This waits for those calls, so it must not be called from a callback of one.
/// Closing a number that is not live does nothing.
#[no_mangle]
pub extern "C" fn dk_managed_grant_close(grant: u64) {
    let closing = grants().lock().unwrap().get(&grant).cloned();
    if let Some(closing) = closing {
        closing.core.close();
        // The calls that ran under it found its admission here until they returned.
        grants().lock().unwrap().remove(&grant);
    }
}

/// Says that the sampler of a call holds its copy of `stream`, a conditioning input the
/// call's admission counted. The admission stops counting the copy's bytes as ones the
/// call has yet to allocate until the result is dropped, as
/// `DkHostAdmission::conditioning_copied` has it: only this copy is taken off, and the
/// next sample under the grant finds the room for its own. A call on a handle the
/// ungranted API loaded has no admission to tell and gets `None`.
pub(crate) fn conditioning_copied(
    running: Option<&Running>,
    stream: &DiffusionConditioning,
) -> Option<CopiedInputs> {
    let held = admission_of(running?)?.admission.conditioning_copied(&stream.host_copies());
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
    running: Option<&Running>,
    hints: &[Arc<dyn HostCopy>],
) -> Option<CopiedInputs> {
    Some(admission_of(running?)?.admission.hints_copied(hints))
}

/// The grant `running` runs under, with its admission. It is found for as long as the
/// call runs, also while the grant is being closed.
fn admission_of(running: &Running) -> Option<Arc<Grant>> {
    let grants = grants().lock().unwrap();
    grants.values().find(|grant| Arc::ptr_eq(&grant.core, running.grant())).cloned()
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
    let engine = spawn_diffusion(&running, backends.clone(), path, adapters)?;
    ensure!(engine.family_kind() == family, "Expected a {family:?} checkpoint");
    Ok(DkDiffusionHandle {
        engine,
        window_layers: Vec::new(),
        execution: Execution::managed(
            running.grant(),
            backends,
            vec![Loaded { role, path: path.into(), kind }],
        ),
    })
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
        let Execution(Some(bound)) = &mut handle.execution else {
            bail!("This model was loaded without a grant and cannot run under one");
        };
        ensure_backing(std::slice::from_ref(backend))?;
        add_replica(&running, &mut handle.engine, Arc::clone(backend))?;
        bound.backends.push(Arc::clone(backend));
        Ok(())
    })())
}

fn status(result: Result<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(error) => {
            set_err(&error);
            -1
        }
    }
}

/// One stage on one device: checks the grant, loads, and marks the handle managed.
unsafe fn stage<T>(
    grant: u64,
    backend: *const DkBackendHandle,
    loaded: Vec<(&'static str, *const c_char, Kind)>,
    load: impl FnOnce(&Arc<CudaBackend>, &[&str]) -> Result<T>,
    execution: impl FnOnce(&mut T) -> &mut Execution,
) -> *mut T {
    into_handle((|| {
        let running = run(grant)?;
        let backend = &backend.as_ref().context("Null DkBackendHandle")?.backend;
        let mut paths = Vec::with_capacity(loaded.len());
        let mut declared = Vec::with_capacity(loaded.len());
        for (role, path, kind) in loaded {
            let path = cstr_to_str(path)?;
            running.authorize(role, path.as_ref(), std::slice::from_ref(backend), kind)?;
            paths.push(path);
            declared.push(Loaded { role, path: path.into(), kind });
        }
        ensure_backing(std::slice::from_ref(backend))?;
        let mut handle = load(backend, &paths)?;
        *execution(&mut handle) = Execution::managed(running.grant(), vec![Arc::clone(backend)], declared);
        Ok(handle)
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
        |backend, paths| load_text_encoder(backend, paths[0], paths[1]),
        |handle| &mut handle.execution,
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
        |backend, paths| load_vae(backend, paths[0]),
        |handle| &mut handle.execution,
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
    stage(
        grant,
        backend,
        vec![("a Qwen3-VL text encoder", checkpoint, is_qwen3vl_text as Kind)],
        |backend, paths| load_qwen3vl(backend, paths[0]),
        |handle| &mut handle.execution,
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
        |backend, paths| load_video_vae(backend, paths[0], true),
        |handle| &mut handle.execution,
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
        |backend, paths| load_video_vae(backend, paths[0], false),
        |handle| &mut handle.execution,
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
        |backend, paths| load_audio_vae(backend, paths[0]),
        |handle| &mut handle.execution,
    )
}

unsafe fn bind(grant: u64, execution: Option<&Execution>) -> i32 {
    status((|| {
        let grant = live(grant)?;
        execution.context("Null model handle")?.bind(&grant.core)
    })())
}

/// Binds `grant` to a managed handle for the calls the calling thread makes next. The
/// grant has to declare the handle's checkpoints and be assigned its first device. A
/// call already running on the handle keeps the grant it started under, and calls made
/// from other threads keep the grants those threads bound. Each handle type has its own
/// export.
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
pub unsafe extern "C" fn dk_managed_minimax_video_vae_bind(
    grant: u64,
    handle: *mut DkMiniMaxVideoVaeHandle,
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

/// Refuses the ungranted `dk_diffusion_add_replica` on a managed handle.
pub(crate) fn ensure_ungranted(handle: &DkDiffusionHandle) -> Result<()> {
    handle.execution.ensure_ungranted()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_admission::admit_demand;
    use dinkster_models::host_demand::HostDemand;
    use std::sync::mpsc;
    use std::time::Duration;

    /// Room for a device's own context, so the tests also open a CUDA device.
    const BUDGET: usize = 2 << 30;

    fn declared_flux(path: &str) -> Arc<ManagedGrant> {
        Arc::new(ManagedGrant::new(vec![WeightSpec::Flux1Diffusion { path: path.into() }], 1))
    }

    fn flux_weights() -> Loaded {
        Loaded {
            role: "Flux.1 diffusion weights",
            path: "flux.safetensors".into(),
            kind: is_flux1_diffusion as Kind,
        }
    }

    fn refusal(run: Result<Option<Running>>) -> String {
        run.map(drop).unwrap_err().to_string()
    }

    /// A model loaded under a grant runs only while a grant that covers it is live: its
    /// calls are refused once the loading call's grant has closed, and run again under
    /// the grant of a later call that declares the same checkpoint on the same device.
    #[test]
    fn a_managed_handle_runs_only_under_a_live_grant_that_declares_it() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let first = declared_flux("flux.safetensors");
        first.assign_device(&backend).unwrap();
        let handle = Execution::managed(&first, vec![backend.clone()], vec![flux_weights()]);
        assert!(handle.run().unwrap().is_some());

        first.close();
        let stale = refusal(handle.run());
        assert!(stale.contains("the grant bound to it has closed"), "{stale}");

        // A later call for another checkpoint does not cover this model.
        let unrelated = declared_flux("other.safetensors");
        unrelated.assign_device(&backend).unwrap();
        assert!(handle.bind(&unrelated).is_err());
        assert!(handle.run().is_err());
        unrelated.close();

        // Nor does a call that declares it and was assigned no device yet.
        let next = declared_flux("flux.safetensors");
        assert!(handle.bind(&next).is_err());
        next.assign_device(&backend).unwrap();
        handle.bind(&next).unwrap();
        assert!(Arc::ptr_eq(handle.run().unwrap().unwrap().grant(), &next));

        // A model loaded on two devices runs for a call that was assigned the first, on
        // that device alone.
        let second = CudaBackend::new(BUDGET).unwrap();
        let both = vec![backend.clone(), second.clone()];
        let wide = Execution::managed(&next, both, vec![flux_weights()]);
        wide.bind(&next).unwrap();
        assert!(wide.run_on_ranks(&[0]).unwrap().is_some());
        for ranks in [&[0, 1][..], &[1], &[1, 0]] {
            let unassigned = refusal(wide.run_on_ranks(ranks));
            assert!(unassigned.contains("was not assigned to this call"), "{unassigned}");
        }
        assert!(wide.run_on_ranks(&[0, 2]).is_err());

        // A call that was assigned the second runs it there alone, and one that was
        // assigned neither cannot be bound to it.
        let other = declared_flux("flux.safetensors");
        assert!(wide.bind(&other).is_err());
        other.assign_device(&second).unwrap();
        wide.bind(&other).unwrap();
        assert!(wide.run_on_ranks(&[1]).unwrap().is_some());
        let unassigned = refusal(wide.run_on_ranks(&[0]));
        assert!(unassigned.contains("was not assigned to this call"), "{unassigned}");

        // A handle the ungranted API loaded cannot take a grant. No call starts on it
        // while a managed call is open, and between calls it needs no grant.
        let ungranted = Execution::default();
        assert!(ungranted.bind(&next).is_err());
        for run in [ungranted.run(), ungranted.run_on_ranks(&[0])] {
            let open = refusal(run);
            assert!(open.contains("while a managed call is open"), "{open}");
        }
        let open = ungranted.ensure_ungranted().unwrap_err().to_string();
        assert!(open.contains("while a managed call is open"), "{open}");
        next.close();
        other.close();
        assert!(ungranted.run().unwrap().is_none());
        ungranted.ensure_ungranted().unwrap();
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
        let handle = Execution::managed(&first, vec![backend.clone()], vec![flux_weights()]);

        first.close();
        assert!(backend.has_live_grant(), "the other call's grant is still live");
        let stale = refusal(handle.run_on_ranks(&[0]));
        assert!(stale.contains("the grant bound to it has closed"), "{stale}");
        // The live grant did not declare the model, so it cannot be bound to it either.
        let undeclared = handle.bind(&other).unwrap_err().to_string();
        assert!(undeclared.contains("did not declare flux.safetensors"), "{undeclared}");
        assert!(handle.run().is_err());

        // A call that did declare it runs it, under its own grant.
        let same = declared_flux("flux.safetensors");
        same.assign_device(&backend).unwrap();
        handle.bind(&same).unwrap();
        assert!(Arc::ptr_eq(handle.run().unwrap().unwrap().grant(), &same));

        // That grant is this caller's. A caller on another thread that bound nothing
        // does not run the model on it, although it is live and bound to the handle.
        let unbound = thread::scope(|scope| scope.spawn(|| refusal(handle.run())).join().unwrap());
        assert!(unbound.contains("no grant was bound to it for a call on this thread"), "{unbound}");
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
            let grant = Arc::clone(&live(number).unwrap().core);
            grant.assign_device(&backend).unwrap();
            (number, Execution::managed(&grant, vec![backend.clone()], Vec::new()))
        };
        let image = |height, width| SampledLatent::Image { height, width };

        let (number, flux) =
            sampler(r#", "schedule": {"steps": 20, "sampler": "euler"}, "latent": [1, 16, 96, 128]"#);
        assert!(flux.run_sample(&[0], 20, "euler", image(96, 128)).unwrap().is_some());
        let longer = refusal(flux.run_sample(&[0], 30, "euler", image(96, 128)));
        assert!(longer.contains("declared 20 steps of euler and samples 30 steps of euler"), "{longer}");
        let turned = refusal(flux.run_sample(&[0], 20, "euler", image(128, 96)));
        assert!(turned.contains("declared a sample from Tensor([1, 16, 96, 128])"), "{turned}");
        dk_managed_grant_close(number);

        let av = SampledLatent::VideoAudio { video: [7, 30, 52], audio_steps: 11 };
        let (number, h3) = sampler(
            r#", "schedule": {"steps": 8, "sampler": "heun"},
                "latent": {"video": [1, 24, 7, 30, 52], "audio": [1, 32, 2, 11]}"#,
        );
        assert!(h3.run_sample(&[0], 8, "heun", av).unwrap().is_some());
        assert!(h3.run_sample(&[0], 8, "heun", image(30, 52)).is_err());
        dk_managed_grant_close(number);

        // A call that named no sample draws none, whatever it is asked for.
        let (number, silent) = sampler("");
        let unnamed = refusal(silent.run_sample(&[0], 20, "euler", image(96, 128)));
        assert!(unnamed.contains("declared no sampling schedule"), "{unnamed}");
        assert!(silent.run().unwrap().is_some(), "the grant still runs what is no sample");
        dk_managed_grant_close(number);

        assert!(Execution::default().run_sample(&[0], 30, "heun", image(1, 1)).unwrap().is_none());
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
        let handle = Execution::managed(&mine, vec![backend.clone()], vec![flux_weights()]);

        thread::scope(|scope| {
            let other = scope.spawn(|| {
                handle.bind(&theirs).unwrap();
                assert!(Arc::ptr_eq(handle.run().unwrap().unwrap().grant(), &theirs));
            });
            other.join().unwrap();
        });
        assert!(Arc::ptr_eq(handle.run().unwrap().unwrap().grant(), &mine));

        mine.close();
        assert!(backend.has_live_grant());
        let stale = refusal(handle.run());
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
        let handle = Execution::managed(&first, vec![backend.clone()], vec![flux_weights()]);

        let running = handle.run().unwrap().unwrap();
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
        assert!(Arc::ptr_eq(handle.run().unwrap().unwrap().grant(), &next));
        next.close();
        assert!(handle.run().is_err());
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
        grants().lock().unwrap().insert(number, Arc::new(Grant { core, admission }));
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

        // What a model makes of a stream after the sampler took its own copy, as a
        // MiniMax H3 model does the refined text on its first pass, comes off when it is
        // made, once, and counts again when the sample returns.
        let call = run(guided).unwrap();
        let positive = stream(6);
        let held = conditioning_copied(Some(&call), &positive);
        let model = dinkster_models::unified::next_derivation_id();
        let refined = positive.context_f32.derived(model, [0, 1, 6], || Ok(vec![0; 50])).unwrap();
        assert_eq!(counted(), (24 + 50, 115 - 24 - 50));
        // A window's conditioning shares the prompt's text and reads what the prompt keeps.
        let again = positive.clone().context_f32.derived(model, [0, 1, 6], || unreachable!()).unwrap();
        assert_eq!(counted(), (24 + 50, 115 - 24 - 50));
        drop((held, positive, refined, again, call));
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

    /// An encoder's vision tower is a part only prompts with images use. A call that
    /// declared the text weights alone binds the encoder and is refused the tower, even
    /// after an earlier call loaded it; a call that declared both gets both.
    #[test]
    fn a_part_only_some_calls_use_needs_a_grant_that_declares_it() {
        let _device = dinkster_hal::device_test_guard();
        let backend = CudaBackend::new(BUDGET).unwrap();
        let text = || WeightSpec::Qwen3VlText { path: "qwen.safetensors".into() };
        let grant = |weights| {
            let grant = Arc::new(ManagedGrant::new(weights, 1));
            grant.assign_device(&backend).unwrap();
            grant
        };
        let with_images =
            grant(vec![text(), WeightSpec::Qwen3VlVision { path: "qwen.safetensors".into() }]);
        let encoder = Loaded {
            role: "a Qwen3-VL text encoder",
            path: "qwen.safetensors".into(),
            kind: is_qwen3vl_text as Kind,
        };
        let handle = Execution::managed(&with_images, vec![backend.clone()], vec![encoder]);
        assert!(handle.run_vision_tower("qwen.safetensors", &backend).unwrap().is_some());

        let text_only = grant(vec![text()]);
        handle.bind(&text_only).unwrap();
        assert!(handle.run().unwrap().is_some());
        let refused = refusal(handle.run_vision_tower("qwen.safetensors", &backend));
        assert!(refused.contains("vision tower"), "{refused}");

        // The ungranted API keeps loading the tower on first use, between calls.
        with_images.close();
        text_only.close();
        assert!(Execution::default().run_vision_tower("qwen.safetensors", &backend).unwrap().is_none());
    }
}
