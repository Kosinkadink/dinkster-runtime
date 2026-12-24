//! Managed execution across the C ABI: a call's grant, and the loads that carry it.
//!
//! A worker that manages memory opens a grant for each call with the weights the call
//! runs (`dk_managed_grant_open`), assigns the call's devices to it with their budgets
//! (`dk_managed_grant_assign_device`) and closes it when the call ends. The exports here
//! that load a model take the grant and refuse, before a weight is read, a checkpoint the
//! call did not declare, a device it was not assigned and a grant that is closed or was
//! never opened. A handle loaded this way belongs to managed execution: each call on it
//! needs a live grant bound to the handle (`dk_managed_*_bind`).
//!
//! A grant is named by a number that is never used again, so a number kept past its
//! grant is refused and reaches no memory.

use crate::flux::{load_text_encoder, DkFluxTextEncoderHandle};
use crate::host_admission::{admit, live_owners, AdmissionSpec, DkHostAdmission};
use crate::{
    cstr_to_str, into_handle, load_audio_vae, load_qwen3vl, load_vae, load_video_vae,
    resize_budget, set_err, DkBackendHandle, DkDiffusionHandle, DkMiniMaxAudioVaeHandle,
    DkMiniMaxVideoVaeHandle, DkQwen3VlEncoderHandle, DkVaeEngineHandle, DkWeightOwners,
};
use anyhow::{bail, ensure, Context, Result};
use dinkster_hal::CudaBackend;
use dinkster_models::flux::is_guidance_distilled_flux1;
use dinkster_models::host_demand::WeightSpec;
use dinkster_models::managed::{add_replica, spawn_diffusion, ManagedGrant};
use dinkster_models::unified::DiffusionFamilyKind;
use std::collections::HashMap;
use std::ffi::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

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
    grants().lock().unwrap().get(&grant).cloned().with_context(|| {
        format!("Managed grant {grant} is not live: it was closed or never opened")
    })
}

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
    grant: Weak<ManagedGrant>,
}

impl Execution {
    fn managed(grant: &Arc<ManagedGrant>, backends: Vec<Arc<CudaBackend>>, loaded: Vec<Loaded>) -> Self {
        Self(Some(Bound { loaded, backends, grant: Arc::downgrade(grant) }))
    }

    /// The live grant a call on a managed handle runs under, or `None` for a handle the
    /// ungranted API loaded. A managed handle whose bound grant has closed is refused.
    pub(crate) fn grant(&self) -> Result<Option<Arc<ManagedGrant>>> {
        let Some(bound) = &self.0 else { return Ok(None) };
        let grant = bound.grant.upgrade().filter(|grant| grant.is_live()).context(
            "This model runs under managed execution and the grant bound to it has closed",
        )?;
        Ok(Some(grant))
    }

    fn ensure_ungranted(&self) -> Result<()> {
        ensure!(self.0.is_none(), "This model runs under managed execution: the call carries no grant");
        Ok(())
    }

    /// `grant` for a call that samples on the first `ranks` devices of a managed handle,
    /// each of which the bound grant has to be assigned.
    pub(crate) fn grant_on_ranks(&self, ranks: usize) -> Result<Option<Arc<ManagedGrant>>> {
        let grant = self.grant()?;
        if let (Some(grant), Some(bound)) = (&grant, &self.0) {
            let devices = bound
                .backends
                .get(..ranks)
                .context("The call samples on more devices than the model is loaded on")?;
            grant.ensure_assigned(devices)?;
        }
        Ok(grant)
    }

    /// Binds a later call's grant, which has to declare every checkpoint the handle
    /// was created from and be assigned its first device. A call may sample on fewer
    /// devices than the model is loaded on, so the rest are checked when it samples.
    fn bind(&mut self, grant: &Arc<ManagedGrant>) -> Result<()> {
        let bound = self
            .0
            .as_mut()
            .context("This model was loaded without a grant and cannot run under one")?;
        for loaded in &bound.loaded {
            grant.authorize(loaded.role, &loaded.path, &bound.backends[..1], loaded.kind)?;
        }
        bound.grant = Arc::downgrade(grant);
        Ok(())
    }

    /// Checks a part of a managed handle that only some calls use, and that loads with
    /// the first of them, against the bound grant. A grant that leaves the part out can
    /// still be bound for the calls that do not use it. An ungranted handle passes.
    fn grant_part(&self, role: &'static str, path: &str, backend: &Arc<CudaBackend>, kind: Kind) -> Result<()> {
        let Some(grant) = self.grant()? else { return Ok(()) };
        grant.authorize(role, path.as_ref(), std::slice::from_ref(backend), kind).map(drop)
    }

    pub(crate) fn grant_vision_tower(&self, path: &str, backend: &Arc<CudaBackend>) -> Result<()> {
        self.grant_part("a Qwen3-VL vision tower", path, backend, is_qwen3vl_vision)
    }

    pub(crate) fn grant_frame_encoder(&self, path: &str, backend: &Arc<CudaBackend>) -> Result<()> {
        self.grant_part("a MiniMax H3 frame encoder", path, backend, is_h3_frame_encoder)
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

/// Opens a grant for a call and returns its number, or `0` with the error set. `spec`,
/// `owners` and `factors` are read as `dk_host_admit` reads them, and `out` receives the
/// same `[required, persistent]` figures: the grant holds that admission until it is
/// closed, together with the weights `spec` names and its rank count.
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
        let spec: AdmissionSpec = serde_json::from_str(cstr_to_str(spec)?)?;
        let (admission, sizes) =
            admit(&spec, live_owners(owners, count), live_owners(factors, factor_count))?;
        let core = Arc::new(ManagedGrant::new(spec.weights, spec.ranks));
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
/// from then on. Returns the limit, or `0` with the error set.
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
        let limit = resize_budget(backend, budget_bytes);
        ensure!(limit > 0, "Cannot fit live device allocations in {budget_bytes} bytes");
        grant.core.assign_device(backend)?;
        Ok(limit)
    })();
    assigned.unwrap_or_else(|error| {
        set_err(&error);
        0
    })
}

/// Closes a grant: its admission is released, its devices take no model memory for it,
/// and its number is refused from then on. Closing a number that is not live does nothing.
#[no_mangle]
pub extern "C" fn dk_managed_grant_close(grant: u64) {
    let closed = grants().lock().unwrap().remove(&grant);
    if let Some(grant) = closed {
        grant.core.close();
    }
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
    let grant = live(grant)?;
    let (backends, path) = (backends?, Path::new(checkpoint?));
    // The kind is checked here and the header's family in `spawn_diffusion`, both before
    // a weight is read.
    grant.core.authorize(role, path, &backends, kind)?;
    accepts(path)?;
    let engine = spawn_diffusion(&grant.core, backends.clone(), path, adapters)?;
    ensure!(engine.family_kind() == family, "Expected a {family:?} checkpoint");
    Ok(DkDiffusionHandle {
        engine,
        window_layers: Vec::new(),
        execution: Execution::managed(
            &grant.core,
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
        let grant = live(grant)?;
        let handle = handle.as_mut().context("Null diffusion handle")?;
        let backend = &backend.as_ref().context("Null DkBackendHandle")?.backend;
        let Execution(Some(bound)) = &mut handle.execution else {
            bail!("This model was loaded without a grant and cannot run under one");
        };
        add_replica(&grant.core, &mut handle.engine, Arc::clone(backend))?;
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
        let grant = live(grant)?;
        let backend = &backend.as_ref().context("Null DkBackendHandle")?.backend;
        let mut paths = Vec::with_capacity(loaded.len());
        let mut declared = Vec::with_capacity(loaded.len());
        for (role, path, kind) in loaded {
            let path = cstr_to_str(path)?;
            grant.core.authorize(role, path.as_ref(), std::slice::from_ref(backend), kind)?;
            paths.push(path);
            declared.push(Loaded { role, path: path.into(), kind });
        }
        let mut handle = load(backend, &paths)?;
        *execution(&mut handle) = Execution::managed(&grant.core, vec![Arc::clone(backend)], declared);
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

unsafe fn bind(grant: u64, execution: Option<&mut Execution>) -> i32 {
    status((|| {
        let grant = live(grant)?;
        execution.context("Null model handle")?.bind(&grant.core)
    })())
}

/// Binds `grant` to a managed handle for the calls that follow. The grant has to
/// declare the handle's checkpoints and be assigned its devices. Each handle type has
/// its own export.
#[no_mangle]
pub unsafe extern "C" fn dk_managed_diffusion_bind(grant: u64, handle: *mut DkDiffusionHandle) -> i32 {
    bind(grant, handle.as_mut().map(|handle| &mut handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_flux_text_encoder_bind(
    grant: u64,
    handle: *mut DkFluxTextEncoderHandle,
) -> i32 {
    bind(grant, handle.as_mut().map(|handle| &mut handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_vae_engine_bind(grant: u64, handle: *mut DkVaeEngineHandle) -> i32 {
    bind(grant, handle.as_mut().map(|handle| &mut handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_qwen3vl_encoder_bind(
    grant: u64,
    handle: *mut DkQwen3VlEncoderHandle,
) -> i32 {
    bind(grant, handle.as_mut().map(|handle| &mut handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_minimax_video_vae_bind(
    grant: u64,
    handle: *mut DkMiniMaxVideoVaeHandle,
) -> i32 {
    bind(grant, handle.as_mut().map(|handle| &mut handle.execution))
}

#[no_mangle]
pub unsafe extern "C" fn dk_managed_minimax_audio_vae_bind(
    grant: u64,
    handle: *mut DkMiniMaxAudioVaeHandle,
) -> i32 {
    bind(grant, handle.as_mut().map(|handle| &mut handle.execution))
}

/// Refuses the ungranted `dk_diffusion_add_replica` on a managed handle.
pub(crate) fn ensure_ungranted(handle: &DkDiffusionHandle) -> Result<()> {
    handle.execution.ensure_ungranted()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Room for a device's own context, so the tests also open a CUDA device.
    const BUDGET: usize = 2 << 30;

    fn declared_flux(path: &str) -> Arc<ManagedGrant> {
        Arc::new(ManagedGrant::new(vec![WeightSpec::Flux1Diffusion { path: path.into() }], 1))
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
        let loaded = |role| Loaded { role, path: "flux.safetensors".into(), kind: is_flux1_diffusion as Kind };
        let mut handle =
            Execution::managed(&first, vec![backend.clone()], vec![loaded("Flux.1 diffusion weights")]);
        assert!(handle.grant().unwrap().is_some());

        first.close();
        let stale = handle.grant().map(drop).unwrap_err();
        assert!(stale.to_string().contains("the grant bound to it has closed"), "{stale}");

        // A later call for another checkpoint does not cover this model.
        let unrelated = declared_flux("other.safetensors");
        unrelated.assign_device(&backend).unwrap();
        assert!(handle.bind(&unrelated).is_err());
        assert!(handle.grant().is_err());
        unrelated.close();

        // Nor does a call that declares it and was assigned no device yet.
        let next = declared_flux("flux.safetensors");
        assert!(handle.bind(&next).is_err());
        next.assign_device(&backend).unwrap();
        handle.bind(&next).unwrap();
        assert!(Arc::ptr_eq(&handle.grant().unwrap().unwrap(), &next));

        // A model loaded on two devices runs for a call that was assigned the first, on
        // that device alone.
        let second = CudaBackend::new(BUDGET).unwrap();
        let mut wide = Execution::managed(
            &next,
            vec![backend.clone(), second],
            vec![loaded("Flux.1 diffusion weights")],
        );
        wide.bind(&next).unwrap();
        assert!(wide.grant_on_ranks(1).unwrap().is_some());
        let unassigned = wide.grant_on_ranks(2).map(drop).unwrap_err();
        assert!(unassigned.to_string().contains("was not assigned to this call"), "{unassigned}");
        assert!(wide.grant_on_ranks(3).is_err());

        // A handle the ungranted API loaded needs no grant and cannot take one.
        let mut ungranted = Execution::default();
        assert!(ungranted.grant().unwrap().is_none());
        assert!(ungranted.bind(&next).is_err());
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
        let mut handle = Execution::managed(&with_images, vec![backend.clone()], vec![encoder]);
        handle.grant_vision_tower("qwen.safetensors", &backend).unwrap();

        let text_only = grant(vec![text()]);
        handle.bind(&text_only).unwrap();
        assert!(handle.grant().unwrap().is_some());
        let refused = handle.grant_vision_tower("qwen.safetensors", &backend).unwrap_err();
        assert!(refused.to_string().contains("vision tower"), "{refused}");

        // The ungranted API keeps loading the tower on first use.
        Execution::default().grant_vision_tower("qwen.safetensors", &backend).unwrap();
    }
}
