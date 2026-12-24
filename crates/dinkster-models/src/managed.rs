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
//! A diffusion family takes part by naming its admitted kind in `diffusion_family` and
//! implementing `ManagedResources` on its unified model. A family that has done neither
//! cannot be named in a grant, and one that is named but declares nothing is refused.

use crate::host_demand::WeightSpec;
use crate::unified::{
    detect_diffusion_family, DiffusionFamilyKind, DiffusionModel, UniversalMultiGpuEngine,
};
use anyhow::{ensure, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, HostWeightOwner};
use dinkster_safetensors::SafetensorsFile;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// What a managed port states about one class of resource: what it holds, or why it
/// holds none. An inherited default cannot stand in for either.
pub enum Declared<T> {
    Present(T),
    Absent(&'static str),
}

/// The resources a diffusion family accounts for under managed execution. Every method
/// is required, so a port cannot leave one unstated.
pub trait ManagedResources {
    /// Host copies of the checkpoint's weights. Ranks of one checkpoint share them, and
    /// an admission counts and holds them through these owners.
    fn host_weights(&self) -> Declared<Vec<Arc<dyn HostWeightOwner>>>;

    /// This rank's own adapter factors: their owner once adapters are loaded.
    fn adapter_factors(&self) -> Declared<Option<Arc<dyn HostWeightOwner>>>;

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
        WeightSpec::H3FrameEncoder { .. }
        | WeightSpec::H3VideoDecoder { .. }
        | WeightSpec::H3AudioDecoder { .. }
        | WeightSpec::Qwen3VlText { .. }
        | WeightSpec::Qwen3VlVision { .. }
        | WeightSpec::ClipText { .. }
        | WeightSpec::T5Text { .. }
        | WeightSpec::AutoencoderKlDecoder { .. } => None,
    }
}

fn checkpoint(weights: &WeightSpec) -> &Path {
    match weights {
        WeightSpec::H3Diffusion { path, .. }
        | WeightSpec::H3FrameEncoder { path }
        | WeightSpec::H3VideoDecoder { path, .. }
        | WeightSpec::H3AudioDecoder { path, .. }
        | WeightSpec::Qwen3VlText { path }
        | WeightSpec::Qwen3VlVision { path }
        | WeightSpec::ClipText { path }
        | WeightSpec::T5Text { path }
        | WeightSpec::AutoencoderKlDecoder { path, .. }
        | WeightSpec::Flux1Diffusion { path } => path,
    }
}

/// Whether two paths name one file. A path that cannot be resolved names only itself.
fn same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// What one call was admitted with: the weights it declared, the number of devices it
/// was admitted for and the devices it has been assigned since.
pub struct ManagedGrant {
    weights: Vec<WeightSpec>,
    ranks: usize,
    devices: Mutex<Vec<Arc<CudaBackend>>>,
    live: AtomicBool,
}

impl ManagedGrant {
    /// A grant for a call admitted to run `weights` on `ranks` devices.
    pub fn new(weights: Vec<WeightSpec>, ranks: usize) -> Self {
        Self {
            weights,
            ranks,
            devices: Mutex::new(Vec::new()),
            live: AtomicBool::new(true),
        }
    }

    pub fn is_live(&self) -> bool {
        self.live.load(Ordering::Acquire)
    }

    fn ensure_live(&self) -> Result<()> {
        ensure!(self.is_live(), "The managed grant has been closed");
        Ok(())
    }

    /// Gives the call `backend`, which takes model memory from then until the grant
    /// closes. A call is given at most the devices it was admitted for, each once.
    pub fn assign_device(&self, backend: &Arc<CudaBackend>) -> Result<()> {
        let mut devices = self.devices.lock().unwrap();
        // Checked under the lock `close` takes, so a closed grant never opens a device.
        self.ensure_live()?;
        if devices.iter().any(|held| held.shares_grants_with(backend)) {
            return Ok(());
        }
        ensure!(
            devices.len() < self.ranks,
            "The call was admitted for {} device(s) and has them all",
            self.ranks
        );
        ensure!(
            devices.iter().all(|held| {
                held.kind() != backend.kind() || held.device_ordinal() != backend.device_ordinal()
            }),
            "Device {} is already assigned to this call through another backend",
            backend.device_ordinal()
        );
        backend.open_managed_grant();
        devices.push(Arc::clone(backend));
        Ok(())
    }

    /// Ends the grant. Its devices take no model memory for it afterwards, and nothing
    /// is authorized by it again.
    pub fn close(&self) {
        let mut devices = self.devices.lock().unwrap();
        if self.live.swap(false, Ordering::AcqRel) {
            for backend in devices.drain(..) {
                backend.close_managed_grant();
            }
        }
    }

    /// Checks that every one of `backends` is a device the call was assigned.
    pub fn ensure_assigned(&self, backends: &[Arc<CudaBackend>]) -> Result<()> {
        ensure!(!backends.is_empty(), "A managed load needs at least one device");
        let devices = self.devices.lock().unwrap();
        for backend in backends {
            ensure!(
                devices.iter().any(|held| held.shares_grants_with(backend)),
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
        let declared = self
            .weights
            .iter()
            .find(|weights| is_kind(weights) && same_file(checkpoint(weights), path))
            .with_context(|| format!("The call did not declare {} as {role}", path.display()))?;
        self.ensure_assigned(backends)?;
        Ok(declared)
    }

    /// Checks that `file` is an adapter or control patch the live grant declared beside
    /// its MiniMax H3 diffusion weights.
    pub fn authorize_attached(&self, file: &Path) -> Result<()> {
        self.ensure_live()?;
        let declared = self.weights.iter().any(|weights| match weights {
            WeightSpec::H3Diffusion { adapters, controls, .. } => adapters
                .iter()
                .map(PathBuf::as_path)
                .chain(controls.iter().map(|control| control.path.as_path()))
                .any(|listed| same_file(listed, file)),
            _ => false,
        });
        ensure!(declared, "The call did not declare {} beside its weights", file.display());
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
        Ok(declared)
    }
}

impl Drop for ManagedGrant {
    fn drop(&mut self) {
        self.close();
    }
}

/// Refuses a model that does not state the resources managed execution accounts for.
pub fn verify_declarations(model: &dyn DiffusionModel) -> Result<()> {
    let family = model.family_name();
    let resources = model
        .managed()
        .with_context(|| format!("{family} has not been ported to managed execution"))?;
    match resources.host_weights() {
        Declared::Present(owners) => ensure!(
            !owners.is_empty(),
            "{family} declares host weights and names no owner"
        ),
        Declared::Absent(reason) => ensure!(
            !reason.trim().is_empty(),
            "{family} declares no host weights without saying why"
        ),
    }
    if let Declared::Absent(reason) = resources.adapter_factors() {
        ensure!(
            !reason.trim().is_empty(),
            "{family} declares no adapter factors without saying why"
        );
    }
    Ok(())
}

/// Loads the diffusion checkpoint `grant` declared onto devices it was assigned, with the
/// adapters it declared. Nothing is read beyond the checkpoint's header before the grant
/// has authorized the load, and a model that does not declare its resources is dropped.
pub fn spawn_diffusion(
    grant: &ManagedGrant,
    backends: Vec<Arc<CudaBackend>>,
    path: &Path,
    adapters: Vec<(PathBuf, f32)>,
) -> Result<UniversalMultiGpuEngine> {
    grant.ensure_live()?;
    let found = {
        let header = SafetensorsFile::open(path)
            .with_context(|| format!("Failed to inspect {}", path.display()))?;
        detect_diffusion_family(&header)?
    };
    grant.authorize_diffusion(path, found, &backends)?;
    for (file, _) in &adapters {
        grant.authorize_attached(file)?;
    }
    let mut engine =
        UniversalMultiGpuEngine::spawn_on_backends(backends, path)?.with_static_loras(adapters)?;
    engine.check_models(verify_declarations)?;
    Ok(engine)
}

/// `UniversalMultiGpuEngine::add_replica` on a device `grant` was assigned.
pub fn add_replica(
    grant: &ManagedGrant,
    engine: &mut UniversalMultiGpuEngine,
    backend: Arc<CudaBackend>,
) -> Result<()> {
    grant.ensure_live()?;
    grant.ensure_assigned(std::slice::from_ref(&backend))?;
    engine.add_replica(backend)
}
