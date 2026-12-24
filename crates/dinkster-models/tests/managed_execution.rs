//! What a managed grant authorizes, and what a diffusion family has to declare to run
//! under one.

use anyhow::Result;
use dinkster_hal::pool::ManagedGrantRequired;
use dinkster_hal::{CudaBackend, DType, HostWeightOwner, VmmAllocation};
use dinkster_models::host_demand::{H3ControlSpec, WeightSpec};
use dinkster_models::managed::{verify_declarations, Declared, ManagedGrant, ManagedResources};
use dinkster_models::unified::{
    DiffusionConditioning, DiffusionFamilyKind, DiffusionModel, DiffusionTensorShape,
};
use dinkster_nn::adapter_hooks::AdapterHookSpec;
use dinkster_nn::orchestrator::ParkableStage;
use dinkster_nn::shared_host::SharedHostWeights;
use dinkster_nn::window_plan::{FamilyMediaDescriptor, WindowPlanLayer};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const MIB: usize = 1 << 20;

fn backend() -> Arc<CudaBackend> {
    // Room for a device's own context, so the tests also open a CUDA device.
    CudaBackend::new(2048 * MIB).unwrap()
}

fn flux(path: &str) -> WeightSpec {
    WeightSpec::Flux1Diffusion { path: path.into() }
}

fn is_flux(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::Flux1Diffusion { .. })
}

fn is_clip(weights: &WeightSpec) -> bool {
    matches!(weights, WeightSpec::ClipText { .. })
}

#[test]
fn a_load_is_authorized_only_for_a_checkpoint_the_call_declared_as_that_kind() {
    let _device = dinkster_hal::device_test_guard();
    let device = backend();
    let grant = ManagedGrant::new(
        vec![
            flux("flux.safetensors"),
            WeightSpec::H3Diffusion {
                path: "h3.safetensors".into(),
                adapters: vec!["turbo.safetensors".into()],
                controls: vec![H3ControlSpec {
                    path: "fun.safetensors".into(),
                    latent: [5, 30, 52],
                    channels: Some(49),
                }],
                windowed: false,
            },
        ],
        1,
    );
    grant.assign_device(&device).unwrap();
    let devices = std::slice::from_ref(&device);
    let authorize = |path: &str, kind: fn(&WeightSpec) -> bool| {
        grant.authorize("weights", Path::new(path), devices, kind).map(drop)
    };

    assert!(authorize("flux.safetensors", is_flux).is_ok());
    let other_file = authorize("other.safetensors", is_flux).unwrap_err();
    assert!(other_file.to_string().contains("did not declare other.safetensors"), "{other_file}");
    // The file is declared, but as diffusion weights: a text encoder load is another kind.
    assert!(authorize("flux.safetensors", is_clip).is_err());

    assert!(grant.authorize_attached(Path::new("turbo.safetensors")).is_ok());
    assert!(grant.authorize_attached(Path::new("fun.safetensors")).is_ok());
    assert!(grant.authorize_attached(Path::new("undeclared-lora.safetensors")).is_err());
}

#[test]
fn diffusion_weights_of_a_family_the_call_did_not_declare_are_refused_from_the_header() {
    let _device = dinkster_hal::device_test_guard();
    let device = backend();
    let devices = std::slice::from_ref(&device);
    let path = Path::new("model.safetensors");
    let declared_as_flux = ManagedGrant::new(vec![flux("model.safetensors")], 1);
    declared_as_flux.assign_device(&device).unwrap();
    assert!(declared_as_flux
        .authorize_diffusion(path, DiffusionFamilyKind::Flux1, devices)
        .is_ok());
    // Flux.2 and Chroma load through the same Rust model as Flux.1 and are not ports.
    for found in [
        DiffusionFamilyKind::Flux2,
        DiffusionFamilyKind::Chroma,
        DiffusionFamilyKind::Wan,
        DiffusionFamilyKind::Ltx2,
        DiffusionFamilyKind::ConvUNet,
        DiffusionFamilyKind::MiniMaxH3,
    ] {
        let refused = declared_as_flux.authorize_diffusion(path, found, devices).map(drop).unwrap_err();
        assert!(refused.to_string().contains("not the family the call declared"), "{refused}");
    }
    // A text encoder kind registers no diffusion family, whatever the header says.
    let declared_as_text =
        ManagedGrant::new(vec![WeightSpec::ClipText { path: "model.safetensors".into() }], 1);
    declared_as_text.assign_device(&device).unwrap();
    assert!(declared_as_text
        .authorize_diffusion(path, DiffusionFamilyKind::Flux1, devices)
        .is_err());
}

#[test]
fn a_load_is_refused_on_a_device_the_call_was_not_assigned() {
    let _device = dinkster_hal::device_test_guard();
    let (assigned, other) = (backend(), backend());
    let grant = ManagedGrant::new(vec![flux("flux.safetensors")], 1);
    let load_on = |device: &Arc<CudaBackend>| {
        grant
            .authorize("weights", Path::new("flux.safetensors"), std::slice::from_ref(device), is_flux)
            .map(drop)
    };
    let unassigned = load_on(&assigned).unwrap_err();
    assert!(unassigned.to_string().contains("was not assigned to this call"), "{unassigned}");

    grant.assign_device(&assigned).unwrap();
    assert!(load_on(&assigned).is_ok());
    // Assigning the same device again changes nothing, and counts as one grant on it.
    grant.assign_device(&assigned).unwrap();
    // The call was admitted for one device: a second backend is not its to take.
    let beyond = grant.assign_device(&other).unwrap_err();
    assert!(beyond.to_string().contains("admitted for 1 device"), "{beyond}");
    assert!(load_on(&other).is_err());
    assert!(!other.is_managed(), "a refused assignment took the backend");

    drop(grant);
    assert!(assigned.is_managed() && !assigned.has_live_grant());
}

#[test]
fn a_closed_grant_authorizes_nothing_and_its_device_refuses_model_memory() {
    let _device = dinkster_hal::device_test_guard();
    let (managed, ungranted) = (backend(), backend());
    let grant = ManagedGrant::new(vec![flux("flux.safetensors")], 1);
    grant.assign_device(&managed).unwrap();
    drop(VmmAllocation::alloc(&managed, MIB).unwrap());

    grant.close();
    let devices = std::slice::from_ref(&managed);
    let stale = grant
        .authorize("weights", Path::new("flux.safetensors"), devices, is_flux)
        .map(drop)
        .unwrap_err();
    assert!(stale.to_string().contains("has been closed"), "{stale}");
    assert!(grant.assign_device(&managed).is_err());
    assert!(grant.authorize_attached(Path::new("flux.safetensors")).is_err());

    let held = managed.pool().stats().held_bytes();
    let refused = VmmAllocation::alloc(&managed, MIB).map(drop).unwrap_err();
    assert!(refused.downcast_ref::<ManagedGrantRequired>().is_some(), "{refused}");
    assert_eq!(managed.pool().stats().held_bytes(), held);
    // A backend no grant was ever given still serves the ungranted API.
    drop(VmmAllocation::alloc(&ungranted, MIB).unwrap());

    // The next call's grant opens the device again.
    let next = ManagedGrant::new(vec![flux("flux.safetensors")], 1);
    next.assign_device(&managed).unwrap();
    drop(VmmAllocation::alloc(&managed, MIB).unwrap());
}

/// A diffusion model that runs nothing, with whatever a port chose to declare.
struct Port {
    backend: Arc<CudaBackend>,
    family: DiffusionFamilyKind,
    declares: Option<Stated>,
    left_idle: usize,
}

struct Stated {
    host_weights: fn(&Port) -> Declared<Vec<Arc<dyn HostWeightOwner>>>,
    owner: Arc<SharedHostWeights>,
}

impl ManagedResources for Port {
    fn host_weights(&self) -> Declared<Vec<Arc<dyn HostWeightOwner>>> {
        (self.declares.as_ref().unwrap().host_weights)(self)
    }
    fn adapter_factors(&self) -> Declared<Option<Arc<dyn HostWeightOwner>>> {
        Declared::Absent("this port loads no adapters")
    }
    fn leave_workspace_idle(&mut self) -> Declared<()> {
        self.left_idle += 1;
        Declared::Present(())
    }
}

impl ParkableStage for Port {
    fn stage_name(&self) -> &str {
        "port"
    }
    fn is_parked(&self) -> bool {
        false
    }
    fn park_to_host(&mut self) -> Result<usize> {
        Ok(0)
    }
    fn resume_on_gpu(&mut self, _: usize) -> Result<usize> {
        Ok(0)
    }
}

impl DiffusionModel for Port {
    fn managed(&self) -> Option<&dyn ManagedResources> {
        self.declares.is_some().then_some(self as &dyn ManagedResources)
    }
    fn managed_mut(&mut self) -> Option<&mut dyn ManagedResources> {
        self.declares.is_some().then_some(self as &mut dyn ManagedResources)
    }
    fn family_kind(&self) -> DiffusionFamilyKind {
        self.family
    }
    fn media_descriptor(&self) -> FamilyMediaDescriptor {
        FamilyMediaDescriptor::flux_mmdit()
    }
    fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }
    fn in_channels(&self) -> usize {
        1
    }
    fn out_channels(&self) -> usize {
        1
    }
    fn context_dim(&self) -> usize {
        1
    }
    fn patch_size(&self) -> usize {
        1
    }
    fn num_resident_blocks(&self) -> usize {
        0
    }
    fn total_blocks(&self) -> usize {
        0
    }
    fn mapped_vmm_bytes(&self) -> usize {
        0
    }
    fn attach_adapter_hooks(&mut self, _: Vec<AdapterHookSpec>) -> Result<usize> {
        Ok(0)
    }
    fn clear_adapter_hooks(&mut self) {}
    fn update_hook_step_scales(&mut self, _: f32, _: f32, _: usize, _: Option<&[f32]>) -> Result<u64> {
        Ok(0)
    }
    fn set_window_plan_layers(&mut self, _: Vec<WindowPlanLayer>) {}
    fn clear_window_plan(&mut self) {}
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
        _: &[f32],
        _: DiffusionTensorShape,
        _: &[f32],
        _: &DiffusionConditioning,
        _: (f32, f32),
        _: Option<(usize, usize)>,
    ) -> Result<Vec<f32>> {
        unreachable!()
    }
}

#[test]
fn a_family_that_declares_nothing_is_refused_and_a_port_that_states_its_resources_is_accepted() {
    let _device = dinkster_hal::device_test_guard();
    let port = |declares: Option<fn(&Port) -> Declared<Vec<Arc<dyn HostWeightOwner>>>>| Port {
        backend: backend(),
        family: DiffusionFamilyKind::Wan,
        declares: declares.map(|host_weights| Stated {
            host_weights,
            owner: SharedHostWeights::new(&[MIB]),
        }),
        left_idle: 0,
    };

    // An unported family inherits `None`: the engine reads no owners from it, and a
    // managed load refuses it by name.
    let mut unported = port(None);
    let refused = verify_declarations(&unported).unwrap_err();
    assert!(refused.to_string().contains("wan has not been ported to managed execution"), "{refused}");
    assert!(unported.host_weight_owners().is_empty());
    DiffusionModel::leave_workspace_idle(&mut unported);
    assert_eq!(unported.left_idle, 0);

    // Saying "I hold host weights" and naming none is the omission, stated.
    let nameless = port(Some(|_| Declared::Present(Vec::new())));
    assert!(verify_declarations(&nameless).is_err());
    let unexplained = port(Some(|_| Declared::Absent(" ")));
    assert!(verify_declarations(&unexplained).is_err());

    // A port with nothing on the host says so, and one with weights names their owner.
    let hostless = port(Some(|_| Declared::Absent("every weight is generated on the device")));
    verify_declarations(&hostless).unwrap();
    assert!(hostless.host_weight_owners().is_empty());

    let mut owning = port(Some(|port| {
        Declared::Present(vec![port.declares.as_ref().unwrap().owner.clone() as Arc<dyn HostWeightOwner>])
    }));
    verify_declarations(&owning).unwrap();
    // What the port declared is what the engine hands an admission and calls between samples.
    let owners = owning.host_weight_owners();
    let declared: Arc<dyn HostWeightOwner> = owning.declares.as_ref().unwrap().owner.clone();
    assert!(owners.len() == 1 && Arc::ptr_eq(&owners[0], &declared));
    assert!(owning.factor_owner().is_none());
    DiffusionModel::leave_workspace_idle(&mut owning);
    assert_eq!(owning.left_idle, 1);
}
