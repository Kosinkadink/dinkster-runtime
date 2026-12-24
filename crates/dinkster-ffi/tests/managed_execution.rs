//! The C ABI refuses a managed load that has no live grant, names a checkpoint its grant
//! did not declare, or carries no grant onto a device under managed execution, and takes
//! no memory before it refuses. It also refuses to give a call a backend that has loaded
//! models without a grant.

use dinkster_ffi::managed::*;
use dinkster_ffi::*;
use dinkster_hal::{ComputeBackend, HostRamPool};
use std::ffi::{c_char, CStr, CString};

/// A backend's budget with room for a device's own context, and the smaller budget a
/// grant gives it, so the tests also run on a CUDA device.
const BUDGET: usize = 2 << 30;
const GRANTED: usize = 1 << 30;

fn last_error() -> String {
    unsafe { CStr::from_ptr(dk_last_error_message()) }.to_string_lossy().into_owned()
}

/// Opens a grant for a call that declares `weights` on one device.
fn open(weights: &str) -> u64 {
    let spec = CString::new(format!(r#"{{"weights": {weights}}}"#)).unwrap();
    let mut sizes = [0; 2];
    let grant = unsafe {
        dk_managed_grant_open(spec.as_ptr(), std::ptr::null(), 0, std::ptr::null(), 0, &mut sizes)
    };
    assert_ne!(grant, 0, "{}", last_error());
    grant
}

/// Every managed load of `path` on `backend` under `grant`, by export name, with whether
/// it returned a handle.
unsafe fn managed_loads(
    grant: u64,
    backend: *const DkBackendHandle,
    path: *const c_char,
) -> Vec<(&'static str, bool, String)> {
    let adapters = CString::new("[]").unwrap();
    let mut loads = Vec::new();
    let mut note = |name, loaded: bool| loads.push((name, loaded, last_error()));
    note("flux_sampler", !dk_managed_flux_sampler_create(grant, &backend, 1, path).is_null());
    note(
        "h3_sampler",
        !dk_managed_h3_sampler_create(grant, &backend, 1, path, adapters.as_ptr()).is_null(),
    );
    note(
        "flux_text_encoder",
        !dk_managed_flux_text_encoder_create(grant, backend, path, path).is_null(),
    );
    note("vae_engine", !dk_managed_vae_engine_create(grant, backend, path).is_null());
    note("qwen3vl_encoder", !dk_managed_qwen3vl_encoder_create(grant, backend, path).is_null());
    note("h3_frame_encoder", !dk_managed_h3_frame_encoder_create(grant, backend, path).is_null());
    note("minimax_video_vae", !dk_managed_minimax_video_vae_create(grant, backend, path).is_null());
    note("minimax_audio_vae", !dk_managed_minimax_audio_vae_create(grant, backend, path).is_null());
    loads
}

#[test]
fn a_grant_that_is_not_live_loads_nothing_and_takes_no_device() {
    let _device = dinkster_hal::device_test_guard();
    let path = CString::new("weights.safetensors").unwrap();
    unsafe {
        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        let device = &(*backend).backend;
        let (held, host) = (device.pool().stats().held_bytes(), HostRamPool::global().held_bytes());

        let closed = open("[]");
        dk_managed_grant_close(closed);
        // No call opened zero or the last number, and one call's grant has ended.
        for grant in [0, u64::MAX, closed] {
            for (name, loaded, error) in managed_loads(grant, backend, path.as_ptr()) {
                assert!(!loaded, "{name} loaded under grant {grant}");
                assert!(error.contains("is not live"), "{name}: {error}");
            }
            assert_eq!(dk_managed_grant_assign_device(grant, backend, GRANTED), usize::MAX);
            assert!(last_error().contains("is not live"), "{}", last_error());
            assert_eq!(dk_managed_grant_loaded(grant, std::ptr::null(), 0), usize::MAX);
        }
        assert!(!device.is_managed(), "a refused grant took the device");
        assert_eq!(device.pool().stats().held_bytes(), held);
        assert_eq!(HostRamPool::global().held_bytes(), host);
        dk_backend_destroy(backend);
    }
}

#[test]
fn a_live_grant_loads_only_what_its_call_declared() {
    let _device = dinkster_hal::device_test_guard();
    let path = CString::new("undeclared.safetensors").unwrap();
    unsafe {
        let backend = dk_backend_create(BUDGET);
        let device = &(*backend).backend;
        let grant = open("[]");
        let limit = dk_managed_grant_assign_device(grant, backend, GRANTED);
        assert!((1..=GRANTED).contains(&limit), "{}", last_error());
        assert!(device.has_live_grant());
        let held = device.pool().stats().held_bytes();
        for (name, loaded, error) in managed_loads(grant, backend, path.as_ptr()) {
            assert!(!loaded, "{name} loaded a checkpoint the call did not declare");
            assert!(error.contains("did not declare undeclared.safetensors"), "{name}: {error}");
        }
        assert_eq!(device.pool().stats().held_bytes(), held);
        dk_managed_grant_close(grant);
        assert!(!device.has_live_grant());
        dk_backend_destroy(backend);
    }
}

#[test]
fn a_backend_serves_loads_without_a_grant_or_managed_calls_never_both() {
    let _device = dinkster_hal::device_test_guard();
    let path = CString::new("missing.safetensors").unwrap();
    /// Every ungranted load reachable from here, with whether it was refused for the device.
    unsafe fn refused_for_the_device(backend: *const DkBackendHandle, path: *const c_char) -> Vec<bool> {
        let mut refused = Vec::new();
        let mut note = |loaded: bool| {
            assert!(!loaded);
            refused.push(last_error().contains("under managed execution: this load carries no grant"));
        };
        note(!dk_vae_engine_create(backend, path).is_null());
        note(!dk_qwen3vl_encoder_create(backend, path).is_null());
        note(!dk_minimax_audio_vae_create(backend, path).is_null());
        note(!dk_minimax_video_vae_create(backend, path).is_null());
        note(!dk_h3_frame_encoder_create(backend, path).is_null());
        note(!dk_clip_text_engine_create(backend, path).is_null());
        note(!dk_t5_encoder_create(backend, path).is_null());
        note(!dk_flux_engine_create(backend, path).is_null());
        note(!dk_mgpu_wan_engine_create_on_backends(&backend, 1, path).is_null());
        refused
    }
    unsafe {
        // On a backend of its own, an ungranted load gets as far as its checkpoint.
        let own = dk_backend_create(BUDGET);
        assert!(refused_for_the_device(own, path.as_ptr()).iter().all(|&refused| !refused));

        // That backend may hold models no grant covers, so no call is given it: a model
        // loaded without a grant never sits on a backend where a later grant is live.
        let grant = open("[]");
        let budget = (*own).backend.vram_budget_bytes();
        assert_eq!(dk_managed_grant_assign_device(grant, own, GRANTED), usize::MAX);
        assert!(last_error().contains("without a grant"), "{}", last_error());
        assert!(!(*own).backend.is_managed() && !(*own).backend.has_live_grant());
        assert_eq!((*own).backend.vram_budget_bytes(), budget, "a refused call resized the device");
        for (name, loaded, error) in managed_loads(grant, own, path.as_ptr()) {
            assert!(!loaded, "{name} loaded on a device its call was refused: {error}");
        }

        let backend = dk_backend_create(BUDGET);
        let limit = dk_managed_grant_assign_device(grant, backend, GRANTED);
        assert!((1..=GRANTED).contains(&limit), "{}", last_error());
        // No ungranted load while a grant is live on the device, and none after it closed.
        assert!(refused_for_the_device(backend, path.as_ptr()).iter().all(|&refused| refused));
        dk_managed_grant_close(grant);
        assert!(refused_for_the_device(backend, path.as_ptr()).iter().all(|&refused| refused));
        // A caller outside managed execution keeps loading on the backend it opened.
        assert!(refused_for_the_device(own, path.as_ptr()).iter().all(|&refused| !refused));
        dk_backend_destroy(own);
        dk_backend_destroy(backend);
    }
}
