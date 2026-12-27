//! The C ABI refuses a managed load that has no live grant, names a checkpoint its grant
//! did not declare, or carries no grant onto a device under managed execution, and takes
//! no memory before it refuses. It refuses to give a call a backend that has loaded
//! models without a grant, and refuses every load without a grant while a managed call is
//! open in the process, with every call that would start then on a model loaded without
//! one. A real decoder loaded under a grant runs only under the live grant its own caller
//! bound. A grant reads a call's spec as an admission alone reads it.

use dinkster_ffi::managed::*;
use dinkster_ffi::*;
use dinkster_hal::{ComputeBackend, HostRamPool};
use dinkster_models::host_demand::WeightSpec;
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
    note("wan_sampler", !dk_managed_wan_sampler_create(grant, &backend, 1, path).is_null());
    note("wan_text_encoder", !dk_managed_wan_text_encoder_create(grant, backend, path).is_null());
    note("wan_video_vae", !dk_managed_wan_video_vae_create(grant, backend, path).is_null());
    note("qwen_image_sampler", !dk_managed_qwen_image_sampler_create(grant, &backend, 1, path).is_null());
    note(
        "qwen_image_text_encoder",
        !dk_managed_qwen_image_text_encoder_create(grant, backend, path).is_null(),
    );
    note("llm_engine", !dk_managed_llm_engine_create(grant, backend, path, 0, 0, 0.0).is_null());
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

// Loads of modules the crate does not open to Rust, declared as a C caller declares
// them.
#[allow(improper_ctypes)]
extern "C" {
    fn dk_flux_sampler_create(
        backends: *const *const DkBackendHandle,
        count: usize,
        checkpoint: *const c_char,
    ) -> *mut DkDiffusionHandle;
    fn dk_flux_text_encoder_create(
        backend: *const DkBackendHandle,
        clip_checkpoint: *const c_char,
        t5_checkpoint: *const c_char,
    ) -> *mut std::ffi::c_void;
    fn dk_mgpu_diffusion_engine_create_with_adapters(
        backends: *const *const DkBackendHandle,
        count: usize,
        checkpoint: *const c_char,
        adapters: *const c_char,
    ) -> *mut DkDiffusionHandle;
    fn dk_wan_sampler_create(
        backends: *const *const DkBackendHandle,
        count: usize,
        checkpoint: *const c_char,
    ) -> *mut DkDiffusionHandle;
    fn dk_wan_text_encoder_create(
        backend: *const DkBackendHandle,
        checkpoint: *const c_char,
    ) -> *mut std::ffi::c_void;
    fn dk_wan_video_vae_create(
        backend: *const DkBackendHandle,
        checkpoint: *const c_char,
    ) -> *mut std::ffi::c_void;
    fn dk_block_graph_create(
        backend: *const DkBackendHandle,
        graph: *const c_char,
        checkpoint: *const c_char,
    ) -> *mut std::ffi::c_void;
    fn dk_block_graph_run(
        graph: *mut std::ffi::c_void,
        batch: usize,
        seq_names: *const *const c_char,
        seq_lens: *const usize,
        n_seqs: usize,
        io_names: *const *const c_char,
        io_ptrs: *const *mut std::ffi::c_void,
        n_io: usize,
        caller_stream: *mut std::ffi::c_void,
    ) -> i32;
}

/// What each export that opens weights without a grant on a backend it is handed says
/// of a checkpoint that is not there, by export name: the forms without a grant of the
/// stages a call can run under one, the older entry points of Flux.1, MiniMax H3, Wan and
/// Qwen-Image, and the families that have no managed form.
unsafe fn loads_without_a_grant(
    backend: *const DkBackendHandle,
    path: *const c_char,
) -> Vec<(&'static str, String)> {
    let (empty, mode) = (CString::new("[]").unwrap(), CString::new("tp").unwrap());
    let null = std::ptr::null();
    let text = [0.0f32; 1];
    let (mut bytes, mut pixels, mut rows) = ([0u8; 1], [0.0f32; 1], 0usize);
    let mut said = Vec::new();
    let mut note = |name: &'static str, loaded: bool| {
        assert!(!loaded, "{name} loaded a checkpoint that is not there");
        said.push((name, last_error()));
    };
    // The forms without a grant of what a managed call loads.
    note("dk_vae_engine_create", !dk_vae_engine_create(backend, path).is_null());
    note("dk_qwen3vl_encoder_create", !dk_qwen3vl_encoder_create(backend, path).is_null());
    note("dk_minimax_audio_vae_create", !dk_minimax_audio_vae_create(backend, path).is_null());
    note("dk_minimax_video_vae_create", !dk_minimax_video_vae_create(backend, path).is_null());
    note("dk_h3_frame_encoder_create", !dk_h3_frame_encoder_create(backend, path).is_null());
    note("dk_flux_sampler_create", !dk_flux_sampler_create(&backend, 1, path).is_null());
    note("dk_flux_text_encoder_create", !dk_flux_text_encoder_create(backend, path, path).is_null());
    note("dk_wan_sampler_create", !dk_wan_sampler_create(&backend, 1, path).is_null());
    note("dk_wan_text_encoder_create", !dk_wan_text_encoder_create(backend, path).is_null());
    note("dk_wan_video_vae_create", !dk_wan_video_vae_create(backend, path).is_null());
    note(
        "dk_mgpu_diffusion_engine_create_with_adapters",
        !dk_mgpu_diffusion_engine_create_with_adapters(&backend, 1, path, empty.as_ptr()).is_null(),
    );
    // The older entry points of Flux.1, MiniMax H3, Wan and Qwen-Image.
    note("dk_flux_engine_create", !dk_flux_engine_create(backend, path).is_null());
    note(
        "dk_mgpu_flux_engine_create_on_backends",
        !dk_mgpu_flux_engine_create_on_backends(&backend, 1, path).is_null(),
    );
    note("dk_clip_text_engine_create", !dk_clip_text_engine_create(backend, path).is_null());
    note("dk_t5_encoder_create", !dk_t5_encoder_create(backend, path).is_null());
    note(
        "dk_h3_engine_create",
        !dk_h3_engine_create(backend, path, null, 0.0, 0, 0, 0, null, std::ptr::null(), 0, 0).is_null(),
    );
    note(
        "dk_h3_refine_text_standalone",
        dk_h3_refine_text_standalone(backend, path, null, 0.0, text.as_ptr(), 0, bytes.as_mut_ptr()) == 0,
    );
    note(
        "dk_h3_refine_text_with_hooks",
        dk_h3_refine_text_with_hooks(backend, path, null, text.as_ptr(), 0, bytes.as_mut_ptr()) == 0,
    );
    note(
        "dk_minimax_image_vae_decode_f32",
        dk_minimax_image_vae_decode_f32(backend, path, text.as_ptr(), 0, 0, 0, pixels.as_mut_ptr(), 0) == 0,
    );
    note("dk_wan_engine_create", !dk_wan_engine_create(backend, path).is_null());
    note(
        "dk_mgpu_wan_engine_create_on_backends",
        !dk_mgpu_wan_engine_create_on_backends(&backend, 1, path).is_null(),
    );
    note("dk_wan_vae_engine_create", !dk_wan_vae_engine_create(backend, path).is_null());
    note("dk_qwen_image_engine_create", !dk_qwen_image_engine_create(backend, path).is_null());
    // Families that have no managed form.
    note("dk_block_graph_create", !dk_block_graph_create(backend, empty.as_ptr(), path).is_null());
    note("dk_unet_engine_create", !dk_unet_engine_create(backend, path).is_null());
    note("dk_ltx2_engine_create", !dk_ltx2_engine_create(backend, path, 0, 0, 0, null).is_null());
    note(
        "dk_ltx2_preprocess_text_standalone",
        dk_ltx2_preprocess_text_standalone(
            backend,
            path,
            text.as_ptr(),
            0,
            bytes.as_mut_ptr(),
            bytes.as_mut_ptr(),
            &mut rows,
        ) == 0,
    );
    note("dk_llm_engine_create", !dk_llm_engine_create(backend, path, 0, 0, 0.0).is_null());
    note(
        "dk_llm_engine_create_on_backends",
        !dk_llm_engine_create_on_backends(&backend, 1, mode.as_ptr(), path, 0, 0, 0.0).is_null(),
    );
    note("dk_nextdit_engine_create", !dk_nextdit_engine_create(backend, path).is_null());
    said
}

/// What each load that is handed no backend says: the ones that open backends of their
/// own, of a checkpoint that is not there, and the ones that add weights to an engine
/// loaded without a grant, of an engine that is not there.
unsafe fn loads_on_their_own_backends(path: *const c_char) -> Vec<(&'static str, String)> {
    let (empty, mode) = (CString::new("[]").unwrap(), CString::new("tp").unwrap());
    let (null, matched) = (std::ptr::null(), std::ptr::null_mut());
    let mut said = Vec::new();
    let mut note = |name: &'static str, loaded: bool| {
        assert!(!loaded, "{name} loaded what is not there");
        said.push((name, last_error()));
    };
    note("dk_mgpu_flux_engine_create", !dk_mgpu_flux_engine_create(1, BUDGET, path).is_null());
    note("dk_mgpu_wan_engine_create", !dk_mgpu_wan_engine_create(1, BUDGET, path).is_null());
    note(
        "dk_mgpu_llm_engine_create",
        !dk_mgpu_llm_engine_create(1, BUDGET, mode.as_ptr(), path, 0, 0).is_null(),
    );
    use std::ptr::null_mut as none;
    note(
        "dk_unet_attach_animatediff",
        dk_unet_attach_animatediff(none(), path, 8, 1.0, 1.0, 0, 0, 0, null, null, 0) == 0,
    );
    note("dk_h3_attach_adapter_hooks", dk_h3_attach_adapter_hooks(none(), empty.as_ptr(), matched) == 0);
    note("dk_unet_attach_adapter_hooks", dk_unet_attach_adapter_hooks(none(), empty.as_ptr(), matched) == 0);
    note("dk_flux_attach_adapter_hooks", dk_flux_attach_adapter_hooks(none(), empty.as_ptr(), matched) == 0);
    note("dk_wan_attach_adapter_hooks", dk_wan_attach_adapter_hooks(none(), empty.as_ptr(), matched) == 0);
    note(
        "dk_h3_set_static_lora_merge",
        dk_h3_set_static_lora_merge(none(), mode.as_ptr(), empty.as_ptr(), matched) == 0,
    );
    // Clearing the merge reads the engine's weights back from its checkpoint.
    note("dk_h3_clear_static_lora_merge", dk_h3_clear_static_lora_merge(none()) == 0);
    said
}

/// What each export that starts work on an engine only a load without a grant returns
/// says when it is called with no engine, by export name: a pass, an encode, a decode, a
/// generation, a schedule's rows, and bringing weights back to the device. An export
/// that reports nothing wrong with no engine says nothing.
#[rustfmt::skip]
unsafe fn calls_on_engines_loaded_without_a_grant() -> Vec<(&'static str, String)> {
    use std::ptr::{null, null_mut};
    let mut said = Vec::new();
    macro_rules! call {
        ($export:ident($($argument:expr),*)) => {
            let status = $export($($argument),*);
            said.push((stringify!($export), if status == 0 { String::new() } else { last_error() }));
        };
    }
    call!(dk_block_graph_run(null_mut(), 0, null(), null(), 0, null(), null(), 0, null_mut()));
    call!(dk_h3_prehoist_sigmas(null_mut(), null(), 0));
    call!(dk_h3_refine_text(null(), null(), 0, null_mut()));
    call!(dk_h3_forward_velocity(null_mut(), null(), 0, null(), 0, null(), null(), 0, 0, 0, 0, 0.0, 0, null(), null(), null(), 0, null(), null(), null_mut(), null_mut()));
    call!(dk_h3_forward_velocity_device(null_mut(), null(), 0, null(), 0, null(), null(), 0, 0, 0, 0, 0, 0.0, null(), null(), null(), 0, null(), null_mut(), null_mut(), 0, null_mut()));
    call!(dk_ltx2_resume_on_gpu(null_mut(), 0, null_mut()));
    call!(dk_ltx2_prehoist_sigmas(null_mut(), null(), 0));
    call!(dk_ltx2_preprocess_text(null(), null(), 0, null_mut(), null_mut(), null_mut()));
    call!(dk_ltx2_forward_velocity(null_mut(), null(), null(), 0, null(), null(), 0, 0, 0, 0, 0.0, 0.0, 0.0, null(), null_mut(), null_mut()));
    call!(dk_ltx2_forward_velocity_device(null_mut(), null(), null(), 0, null(), null(), 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, null(), null_mut(), null_mut(), 0, null_mut()));
    call!(dk_ltx2_forward_velocity_device_lanes(null_mut(), 0, null(), null(), 0, null(), null(), 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, null(), null(), null(), 0, null_mut()));
    call!(dk_unet_forward_device(null_mut(), null(), 0, null(), 0, null(), 0, 0, 0, null(), null_mut(), 0, 0, 0, 0, null_mut()));
    call!(dk_flux_forward_device(null_mut(), null(), 0, null(), 0, null(), 0, null(), null(), 0, null_mut(), 0, 0, 0, 0, null_mut()));
    call!(dk_wan_forward_device(null_mut(), null(), 0, null(), 0, null(), 0, 0, 0, null(), 0, null_mut(), 0, 0, 0, 0, 0, null_mut()));
    call!(dk_h3_resume_on_gpu(null_mut(), 0, null_mut()));
    call!(dk_unet_resume_on_gpu(null_mut(), 0, null_mut()));
    call!(dk_flux_resume_on_gpu(null_mut(), 0, null_mut()));
    call!(dk_wan_resume_on_gpu(null_mut(), 0, null_mut()));
    call!(dk_mgpu_llm_generate(null_mut(), null(), 0, 0, 0, 0.0, 0, 0.0, 0, null_mut(), null_mut(), null_mut()));
    call!(dk_mgpu_flux_forward_f32(null_mut(), null(), null(), 0, 0.0, 0, null(), 0, 0, null(), 0, 0.0, 0, null(), 0, 0, null(), 0, 0.0, 0, 0, 0, null_mut(), 0));
    call!(dk_mgpu_wan_forward_f32(null_mut(), null(), null(), 0, 0.0, 0, null(), 0, 0, null(), 0, 0, 0.0, 0, 0, 0, 0, null_mut(), 0));
    call!(dk_nextdit_forward_device(null_mut(), null(), 0, 0, 0, 0, 0, null(), 0, null(), 0, 0, null_mut(), 0, null_mut()));
    call!(dk_nextdit_resume_on_gpu(null_mut(), 0, null_mut()));
    call!(dk_qwen_image_forward_device(null_mut(), null(), 0, null(), 0, null(), 0, null_mut(), 0, 0, 0, 0, null_mut()));
    call!(dk_qwen_image_resume_on_gpu(null_mut(), 0, null_mut()));
    call!(dk_wan_vae_decode_device(null_mut(), null(), 0, null_mut(), 0, 0, 0, 0, 0, null_mut()));
    call!(dk_wan_vae_encode_device(null_mut(), null(), 0, null_mut(), 0, 0, 0, 0, 0, null_mut()));
    call!(dk_wan_vae_resume_on_gpu(null_mut(), 0, null_mut()));
    call!(dk_clip_text_encode_ids(null_mut(), null(), 0, 0, null_mut(), null_mut(), null_mut(), null_mut()));
    call!(dk_clip_text_resume_on_gpu(null_mut(), 0, null_mut()));
    call!(dk_t5_encoder_encode_ids(null_mut(), null(), 0, 0, null_mut()));
    call!(dk_t5_encoder_resume_on_gpu(null_mut(), 0, null_mut()));
    call!(dk_h3_refine_text_with_ctx(null(), null(), null(), 0, null_mut()));
    call!(dk_h3_forward_velocity_with_ctx(null(), null(), null(), 0, null(), 0, null(), null(), 0, 0, 0, 0, 0.0, null(), null(), null(), 0, null(), null_mut(), null_mut()));
    said
}

const MANAGED_DEVICE: &str = "under managed execution: this load carries no grant";
const MANAGED_CALL_OPEN: &str = "while a managed call is open: this load carries no grant";

/// Fails unless every load was refused with `refusal`, naming the ones that were not.
#[track_caller]
fn all(said: &[(&'static str, String)], refusal: &str) -> bool {
    let others: Vec<_> = said.iter().filter(|(_, said)| !said.contains(refusal)).collect();
    assert!(others.is_empty(), "not refused with {refusal:?}: {others:#?}");
    true
}

/// Fails if a load was refused for want of a grant, naming the ones that were.
#[track_caller]
fn none(said: &[(&'static str, String)]) -> bool {
    let refused: Vec<_> = said.iter().filter(|(_, said)| said.contains("grant")).collect();
    assert!(refused.is_empty(), "refused for want of a grant: {refused:#?}");
    true
}

#[test]
fn a_backend_serves_loads_without_a_grant_or_managed_calls_never_both() {
    let _device = dinkster_hal::device_test_guard();
    let path = CString::new("missing.safetensors").unwrap();
    let path = path.as_ptr();
    unsafe {
        // On a backend of its own, a load without a grant gets as far as its checkpoint.
        let own = dk_backend_create(BUDGET);
        assert!(none(&loads_without_a_grant(own, path)));

        // That backend may hold models no grant covers, so no call is given it: a model
        // loaded without a grant never sits on a backend where a later grant is live.
        let grant = open("[]");
        let budget = (*own).backend.vram_budget_bytes();
        assert_eq!(dk_managed_grant_assign_device(grant, own, GRANTED), usize::MAX);
        assert!(last_error().contains("without a grant"), "{}", last_error());
        assert!(!(*own).backend.is_managed() && !(*own).backend.has_live_grant());
        assert_eq!((*own).backend.vram_budget_bytes(), budget, "a refused call resized the device");
        for (name, loaded, error) in managed_loads(grant, own, path) {
            assert!(!loaded, "{name} loaded on a device its call was refused: {error}");
        }

        let backend = dk_backend_create(BUDGET);
        let limit = dk_managed_grant_assign_device(grant, backend, GRANTED);
        assert!((1..=GRANTED).contains(&limit), "{}", last_error());
        // No load without a grant on the call's device, while its grant is live and after
        // it has closed.
        assert!(all(&loads_without_a_grant(backend, path), MANAGED_DEVICE));
        dk_managed_grant_close(grant);
        assert!(all(&loads_without_a_grant(backend, path), MANAGED_DEVICE));
        // A caller outside managed execution keeps loading on the backend it opened.
        assert!(none(&loads_without_a_grant(own, path)));
        dk_backend_destroy(own);
        dk_backend_destroy(backend);
    }
}

#[test]
fn no_load_without_a_grant_starts_in_the_process_while_a_managed_call_is_open() {
    let _device = dinkster_hal::device_test_guard();
    let path = CString::new("missing.safetensors").unwrap();
    let path = path.as_ptr();
    unsafe {
        let (own, fresh) = (dk_backend_create(BUDGET), dk_backend_create(BUDGET));
        assert!(none(&loads_without_a_grant(own, path)));
        assert!(none(&loads_on_their_own_backends(path)));
        let held = ((*fresh).backend.pool().stats().held_bytes(), HostRamPool::global().held_bytes());

        // The call is open from its admission, before it is given any device. It covers
        // the backend that already serves loads without a grant, one nothing has used,
        // and the backends a load would open for itself.
        let grant = open("[]");
        // These are all the loads without a grant, and the managed loads are those that
        // stand in their place and those of stages that load under a grant alone.
        let name = |(name, _): &(&'static str, String)| *name;
        let mut called: Vec<_> = loads_without_a_grant(own, path).iter().map(name).collect();
        called.extend(loads_on_their_own_backends(path).iter().map(name));
        called.sort_unstable();
        let mut listed: Vec<_> = LOADS_WITHOUT_A_GRANT.iter().map(|(name, _)| *name).collect();
        listed.sort_unstable();
        assert_eq!(called, listed);
        let mut managed: Vec<_> = managed_loads(grant, own, path)
            .iter()
            .map(|(stage, ..)| format!("dk_managed_{stage}_create"))
            .collect();
        managed.sort_unstable();
        let mut in_their_place: Vec<_> = LOADS_WITHOUT_A_GRANT
            .iter()
            .filter_map(|(_, form)| match form {
                ManagedForm::Export(name) => Some(name.to_string()),
                _ => None,
            })
            .chain(LOADS_UNDER_A_GRANT_ALONE.iter().map(|name| name.to_string()))
            .collect();
        in_their_place.sort_unstable();
        assert_eq!(managed, in_their_place);
        assert!(all(&loads_without_a_grant(own, path), MANAGED_CALL_OPEN));
        assert!(all(&loads_without_a_grant(fresh, path), MANAGED_CALL_OPEN));
        assert!(all(&loads_on_their_own_backends(path), MANAGED_CALL_OPEN));
        assert!(!(*fresh).backend.is_managed());
        assert_eq!(
            ((*fresh).backend.pool().stats().held_bytes(), HostRamPool::global().held_bytes()),
            held
        );

        // Between calls, code that was never ported loads as before.
        dk_managed_grant_close(grant);
        assert!(none(&loads_without_a_grant(own, path)));
        assert!(none(&loads_without_a_grant(fresh, path)));
        assert!(none(&loads_on_their_own_backends(path)));
        dk_backend_destroy(own);
        dk_backend_destroy(fresh);
    }
}

mod support;
use support::ungranted::{ManagedForm, LOADS_UNDER_A_GRANT_ALONE, LOADS_WITHOUT_A_GRANT};

// An export of a module the crate does not open to Rust, declared as a C caller declares
// it.
#[allow(improper_ctypes)]
extern "C" {
    fn dk_flux_vae_decode_f32(
        vae: *mut DkVaeEngineHandle,
        latent: *const f32,
        n: usize,
        height: usize,
        width: usize,
        image: *mut f32,
        image_len: usize,
    ) -> i32;
    fn dk_flux_vae_mapped_bytes(vae: &DkVaeEngineHandle) -> usize;
    fn dk_flux_vae_park(vae: *mut DkVaeEngineHandle) -> usize;
}

/// A loaded decoder, for a test to call from more than one thread.
#[derive(Clone, Copy)]
struct Decoder(*mut DkVaeEngineHandle);
unsafe impl Send for Decoder {}
unsafe impl Sync for Decoder {}

impl Decoder {
    const SIDE: usize = 8;

    /// Decodes the tiny latent, or returns the error the export left.
    fn decode(self) -> Result<Vec<f32>, String> {
        self.decode_latents(1, Self::SIDE)
    }

    /// Decodes `count` tiny latents of `side` by `side`, or returns the error the export
    /// left. A decode that fails has to leave the image as it was.
    fn decode_latents(self, count: usize, side: usize) -> Result<Vec<f32>, String> {
        let latent = support::tiny_latent(side).repeat(count);
        let mut pixels = vec![f32::NAN; count * 3 * side * side];
        let status = unsafe {
            dk_flux_vae_decode_f32(
                self.0,
                latent.as_ptr(),
                count,
                side,
                side,
                pixels.as_mut_ptr(),
                pixels.len(),
            )
        };
        if status == 0 {
            Ok(pixels)
        } else {
            assert!(pixels.iter().all(|v| v.is_nan()), "a decode that failed wrote to its image");
            Err(last_error())
        }
    }

    fn bind(self, grant: u64) -> Result<(), String> {
        match unsafe { dk_managed_vae_engine_bind(grant, self.0) } {
            0 => Ok(()),
            _ => Err(last_error()),
        }
    }

    /// The decoder as the call that holds `grant` uses it.
    fn under(self, grant: u64) -> Call {
        Call(self, grant)
    }
}

/// One call's use of a decoder loaded under a grant: each decode binds the call's grant
/// first, as every managed call does.
#[derive(Clone, Copy)]
struct Call(Decoder, u64);

impl Call {
    fn decode(self) -> Result<Vec<f32>, String> {
        self.decode_latents(1, Decoder::SIDE)
    }

    fn decode_latents(self, count: usize, side: usize) -> Result<Vec<f32>, String> {
        self.0.bind(self.1)?;
        self.0.decode_latents(count, side)
    }
}

/// The weights a call that decodes the tiny latent with `path` declares.
fn decoder_call(path: &std::path::Path) -> String {
    format!("[{}]", decoder(path, 1, Decoder::SIDE))
}

/// The decoder at `path` as a call declares it to decode `count` latents of `side` by
/// `side`.
fn decoder(path: &std::path::Path, count: usize, side: usize) -> String {
    format!(
        r#"{{"kind": "autoencoder_kl.decoder", "path": {:?}, "latent": [{count}, {side}, {side}]}}"#,
        path.to_str().unwrap()
    )
}

/// Opens a grant for a call that declares `weights` and gives it `backend`.
unsafe fn open_on(weights: &str, backend: *const DkBackendHandle) -> u64 {
    let grant = open(weights);
    let limit = dk_managed_grant_assign_device(grant, backend, GRANTED);
    assert!((1..=GRANTED).contains(&limit), "{}", last_error());
    grant
}

/// A real decoder, loaded and run through the exports a worker calls. Each decode runs
/// under the grant its caller bound for it and takes the binding with it: the load binds
/// none, and a grant bound for an earlier decode starts no later one. Two calls hold
/// grants on one device. The decoder the first loaded stops when that call's grant
/// closes, although the second call's grant is live on the device, and runs for a caller
/// only under a grant that caller bound itself and that declared the decoder.
#[test]
fn a_loaded_model_runs_each_call_only_under_the_live_grant_bound_for_it() {
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("callers");
    let checkpoint = CString::new(path.to_str().unwrap()).unwrap();
    let declared = decoder_call(&path);
    unsafe {
        let backend = dk_backend_create(BUDGET);
        let device = &(*backend).backend;
        let unloaded = device.pool().stats().held_bytes();

        let first = open_on(&declared, backend);
        let vae = Decoder(dk_managed_vae_engine_create(first, backend, checkpoint.as_ptr()));
        assert!(!vae.0.is_null(), "{}", last_error());
        let unbound = vae.decode().unwrap_err();
        assert!(unbound.contains("no grant was bound to it"), "{unbound}");
        let pixels = vae.under(first).decode().unwrap();
        assert!(pixels.iter().all(|v| v.is_finite()) && pixels.iter().any(|&v| v != pixels[0]));
        // The grant is live and this thread bound it, for the decode that has returned.
        let spent = vae.decode().unwrap_err();
        assert!(spent.contains("no grant was bound to it"), "{spent}");

        // A second call declares the same decoder and one more declares nothing. Both
        // hold the device while the first call's grant closes.
        let second = open_on(&declared, backend);
        let other = open_on("[]", backend);
        vae.bind(first).unwrap();
        dk_managed_grant_close(first);
        assert!(device.has_live_grant());
        let stale = vae.decode().unwrap_err();
        assert!(stale.contains("the grant bound to it has closed"), "{stale}");
        // A number kept past its grant binds nothing, and neither does a live grant
        // that did not declare the decoder.
        assert!(vae.bind(first).unwrap_err().contains("is not live"));
        assert!(vae.bind(other).unwrap_err().contains("did not declare"));
        assert!(vae.decode().is_err());

        // The second call binds its own grant and gets the same pixels, nothing reloaded.
        let loaded = device.pool().stats().held_bytes();
        assert_eq!(vae.under(second).decode().unwrap(), pixels);
        assert_eq!(device.pool().stats().held_bytes(), loaded);

        // A binding is its thread's. A caller on another thread that bound none is
        // refused while the grant is live, and one that binds its own grant runs under
        // that. Neither takes the binding this thread made for its next decode.
        vae.bind(second).unwrap();
        std::thread::scope(|scope| {
            let unbound = scope.spawn(move || vae.decode()).join().unwrap().unwrap_err();
            assert!(unbound.contains("no grant was bound to it"), "{unbound}");
            let third = open_on(&declared, backend);
            let theirs = scope.spawn(move || vae.under(third).decode()).join().unwrap();
            assert_eq!(theirs.unwrap(), pixels);
            dk_managed_grant_close(third);
        });
        assert_eq!(vae.decode().unwrap(), pixels);

        // With every grant closed nothing runs, and the decoder still unloads.
        vae.bind(second).unwrap();
        dk_managed_grant_close(second);
        dk_managed_grant_close(other);
        assert!(vae.decode().unwrap_err().contains("the grant bound to it has closed"));
        dk_vae_engine_destroy(vae.0);
        assert_eq!(device.pool().stats().held_bytes(), unloaded);

        // The same file loads without a grant on a backend of its own and decodes the
        // same, so the direct exports are as they were.
        let own = dk_backend_create(BUDGET);
        let direct = Decoder(dk_vae_engine_create(own, checkpoint.as_ptr()));
        assert!(!direct.0.is_null(), "{}", last_error());
        assert_eq!(direct.decode().unwrap(), pixels);
        // It cannot be bound to a grant.
        let later = open(&declared);
        assert!(direct.bind(later).unwrap_err().contains("loaded without a grant"));
        dk_managed_grant_close(later);
        dk_vae_engine_destroy(direct.0);
        dk_backend_destroy(own);
        dk_backend_destroy(backend);
    }
    support::remove(&path);
}

/// A text encoder loaded through the exports a worker calls, with the grant each encode
/// binds for it.
#[derive(Clone, Copy)]
struct TextEncoder(*mut DkQwen3VlEncoderHandle);

const TEXT_TOKENS: [i64; 7] = [3, 17, 40, 8, 25, 1, 47];

impl TextEncoder {
    /// Loads `checkpoint` on `backends` by `method` under `grant`, or says why not.
    unsafe fn load(
        grant: u64,
        backends: &[*const DkBackendHandle],
        method: &str,
        checkpoint: &CString,
    ) -> Result<Self, String> {
        let method = CString::new(method).unwrap();
        let handle = dk_managed_qwen3vl_encoder_create_on_backends(
            grant,
            backends.as_ptr(),
            backends.len(),
            method.as_ptr(),
            checkpoint.as_ptr(),
        );
        if handle.is_null() { Err(last_error()) } else { Ok(Self(handle)) }
    }

    /// The hidden states of `TEXT_TOKENS` under `grant`.
    unsafe fn encode(self, grant: u64) -> Result<Vec<f32>, String> {
        if dk_managed_qwen3vl_encoder_bind(grant, self.0) != 0 {
            return Err(last_error());
        }
        let mut states = vec![0f32; TEXT_TOKENS.len() * dk_qwen3vl_encoder_hidden_size(self.0)];
        let tags = [1i64; TEXT_TOKENS.len()];
        let status = dk_qwen3vl_encoder_encode(
            self.0,
            TEXT_TOKENS.as_ptr(),
            tags.as_ptr(),
            TEXT_TOKENS.len(),
            states.as_mut_ptr(),
            states.len(),
        );
        if status == 0 { Ok(states) } else { Err(last_error()) }
    }

    /// What the encoder says it runs as, and the device bytes of each of its parts.
    unsafe fn layout(self) -> (serde_json::Value, Vec<usize>) {
        let dispatch = CStr::from_ptr(dk_qwen3vl_encoder_dispatch(self.0)).to_str().unwrap();
        let mut parts = [usize::MAX; 8];
        let count = dk_qwen3vl_mapped_bytes_by_device(&*self.0, parts.as_mut_ptr(), parts.len());
        (serde_json::from_str(dispatch).unwrap(), parts[..count].to_vec())
    }
}

/// Opens a grant for a call that declares `weights` on `backends`, each once.
unsafe fn open_on_all(weights: &str, backends: &[*const DkBackendHandle]) -> u64 {
    let spec = format!(r#"{{"weights": {weights}, "ranks": {}}}"#, backends.len());
    let spec = CString::new(spec).unwrap();
    let none = std::ptr::null();
    let grant = dk_managed_grant_open(spec.as_ptr(), none, 0, none, 0, &mut [0; 2]);
    assert_ne!(grant, 0, "{}", last_error());
    for &backend in backends {
        let limit = dk_managed_grant_assign_device(grant, backend, GRANTED);
        assert!((1..=GRANTED).contains(&limit), "{}", last_error());
    }
    grant
}

fn tiny_text_encoder(name: &str) -> (std::path::PathBuf, CString) {
    let file = format!("tiny-qwen-{name}-{}.safetensors", std::process::id());
    let path = std::env::temp_dir().join(file);
    dinkster_models::text_encoder_group::write_tiny_qwen(&path).unwrap();
    let checkpoint = CString::new(path.to_str().unwrap()).unwrap();
    (path, checkpoint)
}

/// A text encoder loads as the layout its call declared and no other: tensor parallel
/// ranks only under a declaration of that many ranks, the whole encoder and a pipeline
/// only under one without ranks, each part on a device of its own. A later call runs the
/// encoder only when it declared the same layout. Nothing is read for a load that is
/// refused.
#[test]
fn a_text_encoder_loads_as_the_layout_its_call_declared() {
    let _device = dinkster_hal::device_test_guard();
    let (path, checkpoint) = tiny_text_encoder("layout");
    let declared = |ranks: &str| format!(r#"[{{"kind": "qwen3_vl.text", "path": {path:?}{ranks}}}]"#);
    unsafe {
        let backend = dk_backend_create(BUDGET) as *const DkBackendHandle;
        let device = &(*backend).backend;
        let unloaded = device.pool().stats().held_bytes();
        let refused = |grant, backends: &[*const DkBackendHandle], method| {
            let said = TextEncoder::load(grant, backends, method, &checkpoint).err().unwrap();
            assert_eq!(device.pool().stats().held_bytes(), unloaded, "{said}");
            said
        };

        let whole = open_on(&declared(""), backend);
        let said = refused(whole, &[backend, backend], "tp");
        assert!(said.contains("keeps each layer once and loads it as 2 tensor parallel ranks"), "{said}");
        assert!(said.ends_with("Declare it with tp_ranks of 2"), "{said}");
        let said = refused(whole, &[backend, backend], "pp");
        assert!(said.contains("is given a device twice"), "{said}");
        let said = refused(whole, &[backend], "pp");
        assert!(said.contains("runs on 2 to 8 devices and was given 1"), "{said}");
        let said = refused(whole, &[backend], "auto");
        assert!(said.contains("expected single, pp or tp"), "{said}");

        let ranks = open_on(&declared(r#", "tp_ranks": 2"#), backend);
        let said = refused(ranks, &[backend], "single");
        assert!(said.contains("for 2 tensor parallel ranks and loads it whole or as a pipeline"), "{said}");
        let said = refused(ranks, &[backend, backend, backend, backend], "tp");
        assert!(said.contains("for 2 tensor parallel ranks and loads it as 4"), "{said}");
        let said = refused(ranks, &[backend, backend], "tp");
        assert!(said.contains("is given a device twice"), "{said}");

        // The whole encoder loads through the export for one device and through the one
        // for several, and says what it runs as.
        let encoder = TextEncoder::load(whole, &[backend], "single", &checkpoint).unwrap();
        let states = encoder.encode(whole).unwrap();
        assert!(states.iter().all(|v| v.is_finite()) && states.iter().any(|&v| v != states[0]));
        let (dispatch, parts) = encoder.layout();
        assert_eq!(dispatch["method"], "single");
        assert_eq!(dispatch["parts"].as_array().unwrap().len(), 1);
        assert_eq!(dispatch["parts"][0]["layers"], serde_json::json!([0, 4]));
        assert_eq!(parts, [dk_qwen3vl_mapped_vmm_bytes(&*encoder.0)]);
        let single = TextEncoder(dk_managed_qwen3vl_encoder_create(whole, backend, checkpoint.as_ptr()));
        assert!(!single.0.is_null(), "{}", last_error());
        assert_eq!(single.encode(whole).unwrap(), states);
        // A call that declared ranks did not declare this layout.
        let other = encoder.encode(ranks).unwrap_err();
        assert!(other.contains("did not declare"), "{other}");

        dk_managed_grant_close(whole);
        dk_managed_grant_close(ranks);
        dk_qwen3vl_encoder_destroy(encoder.0);
        dk_qwen3vl_encoder_destroy(single.0);
        assert_eq!(device.pool().stats().held_bytes(), unloaded);
        dk_backend_destroy(backend.cast_mut());
    }
    support::remove(&path);
}

/// A pipeline under a grant runs its stages on the two devices the grant was given and
/// computes what the whole encoder computes: to the bit on devices of one kind, and
/// within the rounding of their kernels on a CUDA device and the host. Each stage holds
/// its layers on its own device. The machine needs two devices: a second CUDA device,
/// or a CUDA device beside the host.
#[test]
fn a_managed_pipeline_runs_its_stages_on_the_devices_of_its_grant() {
    use dinkster_hal::{BackendKind, CudaBackend};
    let _device = dinkster_hal::device_test_guard();
    let first = CudaBackend::new(BUDGET).unwrap();
    if first.kind() != BackendKind::Cuda {
        return;
    }
    let second = match CudaBackend::device_count() {
        1 => CudaBackend::open_kind(BackendKind::Cpu, 0, BUDGET).unwrap(),
        _ => CudaBackend::new_on_device(1, BUDGET).unwrap(),
    };
    let alike = second.kind() == BackendKind::Cuda;
    let (path, checkpoint) = tiny_text_encoder("pipeline");
    let declared = format!(r#"[{{"kind": "qwen3_vl.text", "path": {path:?}}}]"#);
    unsafe {
        let handle = |backend| Box::into_raw(Box::new(DkBackendHandle { backend })) as *const DkBackendHandle;
        let backends = [handle(first), handle(second)];
        let grant = open_on_all(&declared, &backends);
        let whole = TextEncoder::load(grant, &backends[..1], "single", &checkpoint).unwrap();
        let want = whole.encode(grant).unwrap();
        let pipeline = TextEncoder::load(grant, &backends, "pp", &checkpoint).unwrap();
        let got = pipeline.encode(grant).unwrap();
        if alike {
            assert_eq!(got, want);
        } else {
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum::<f64>();
            let cosine = dot(&got, &want) / (dot(&got, &got) * dot(&want, &want)).sqrt();
            assert!(got.len() == want.len() && cosine > 0.9999, "cosine {cosine}");
        }
        let (dispatch, parts) = pipeline.layout();
        assert_eq!(dispatch["method"], "pp");
        assert_eq!(dispatch["handoff"], if alike { dispatch["handoff"].clone() } else { "host".into() });
        let stages = dispatch["parts"].as_array().unwrap();
        assert_eq!(stages[0]["layers"], serde_json::json!([0, 2]));
        assert_eq!(stages[1]["layers"], serde_json::json!([2, 4]));
        assert_eq!(stages[1]["backend"], if alike { "cuda" } else { "cpu" });
        assert!(parts.len() == 2 && parts[0] > 0, "{parts:?}");

        // A call that was given one of the two devices does not run the pipeline.
        let narrow = open_on(&declared, backends[0]);
        let outside = pipeline.encode(narrow).unwrap_err();
        assert!(outside.contains("was not assigned to this call"), "{outside}");
        dk_managed_grant_close(narrow);
        dk_managed_grant_close(grant);
        dk_qwen3vl_encoder_destroy(whole.0);
        dk_qwen3vl_encoder_destroy(pipeline.0);
        for backend in backends {
            dk_backend_destroy(backend.cast_mut());
        }
    }
    support::remove(&path);
}

/// A language model that generates, loaded through the exports a worker calls.
#[derive(Clone, Copy)]
struct Generator(*mut DkLlmEngineHandle);

const PROMPT: [i32; 6] = [3, 17, 40, 8, 25, 1];

impl Generator {
    /// Loads `checkpoint` on `backends` by `method` under `grant`, or says why not.
    unsafe fn load(
        grant: u64,
        backends: &[*const DkBackendHandle],
        method: &str,
        checkpoint: &CString,
    ) -> Result<Self, String> {
        let method = CString::new(method).unwrap();
        let handle = dk_managed_llm_engine_create_on_backends(
            grant,
            backends.as_ptr(),
            backends.len(),
            method.as_ptr(),
            checkpoint.as_ptr(),
            0,
            0,
            0.0,
        );
        if handle.is_null() { Err(last_error()) } else { Ok(Self(handle)) }
    }

    /// The tokens that follow `PROMPT`: twelve sampled with one seed, or the four most
    /// likely. A generation that fails has to leave the tokens as they were.
    unsafe fn generate(self, sampled: bool) -> Result<Vec<i32>, String> {
        let mut tokens = vec![i32::MIN; if sampled { 12 } else { 4 }];
        let status = dk_llm_generate_with_penalties(
            self.0,
            PROMPT.as_ptr(),
            PROMPT.len(),
            tokens.len(),
            sampled as i32,
            20.0,
            0,
            1.0,
            7,
            tokens.as_mut_ptr(),
            std::ptr::null_mut(),
            0.0,
            1.0,
            0.0,
        );
        if status == 0 {
            Ok(tokens)
        } else {
            assert!(tokens.iter().all(|&token| token == i32::MIN), "a refused generation wrote tokens");
            Err(last_error())
        }
    }

    /// `generate` as the call that holds `grant` makes it: it binds its grant first.
    unsafe fn generate_under(self, grant: u64, sampled: bool) -> Result<Vec<i32>, String> {
        if dk_managed_llm_engine_bind(grant, self.0) != 0 {
            return Err(last_error());
        }
        self.generate(sampled)
    }

    /// What the model says it runs as, and the device bytes of each of its parts.
    unsafe fn layout(self) -> (serde_json::Value, Vec<usize>) {
        let dispatch = CStr::from_ptr(dk_llm_engine_dispatch(self.0)).to_str().unwrap();
        let mut parts = [usize::MAX; 8];
        let count = dk_llm_engine_mapped_bytes_by_device(&*self.0, parts.as_mut_ptr(), parts.len());
        (serde_json::from_str(dispatch).unwrap(), parts[..count].to_vec())
    }

    /// Host bytes of the model's weights, as an admission reads them of its owners.
    unsafe fn host_weights(self) -> usize {
        let owners = dk_llm_engine_weight_owners(&*self.0);
        let mut bytes = 0;
        dk_host_weight_bytes_by_group(&owners.cast_const(), 1, &mut bytes);
        dk_weight_owners_destroy(owners);
        bytes
    }
}

/// A language model loads under a grant that declared it to generate, as the layout the
/// grant declared, and then generates only for a call that bound a live grant with the
/// same declaration: what the model generates when it is loaded without a grant. That
/// model goes on as before between managed calls, starts nothing while one is open and
/// is bound to none.
#[test]
fn a_language_model_generates_only_under_the_grant_bound_for_the_call() {
    let _device = dinkster_hal::device_test_guard();
    let (path, checkpoint) = tiny_text_encoder("generation");
    let declared = |ranks: &str| format!(r#"[{{"kind": "qwen3_llm.generation", "path": {path:?}{ranks}}}]"#);
    unsafe {
        let backend = dk_backend_create(BUDGET) as *const DkBackendHandle;
        let device = &(*backend).backend;
        let own = dk_backend_create(BUDGET);
        // What the two backends hold of the device themselves.
        let unloaded = device.pool().stats().held_bytes();
        let direct = Generator(dk_llm_engine_create(own, checkpoint.as_ptr(), 0, 0, 0.0));
        assert!(!direct.0.is_null(), "{}", last_error());
        let want = direct.generate(true).unwrap();
        assert!(want.iter().any(|&token| token != want[0]) && want.iter().all(|token| (0..48).contains(token)));

        let before = device.pool().stats().held_bytes();
        let refused = |grant, backends: &[*const DkBackendHandle], method| {
            let said = Generator::load(grant, backends, method, &checkpoint).err().unwrap();
            assert_eq!(device.pool().stats().held_bytes(), before, "{said}");
            said
        };
        // The same file declared to encode text is not declared to generate.
        let encodes = open_on(&format!(r#"[{{"kind": "qwen3_vl.text", "path": {path:?}}}]"#), backend);
        let said = refused(encodes, &[backend], "single");
        assert!(said.ends_with("as a Qwen3 language model"), "{said}");
        let ranks = open_on(&declared(r#", "tp_ranks": 2"#), backend);
        let said = refused(ranks, &[backend], "single");
        assert!(said.contains("for 2 tensor parallel ranks and loads it whole or as a pipeline"), "{said}");
        let whole = open_on(&declared(""), backend);
        let said = refused(whole, &[backend, backend], "tp");
        assert!(said.contains("keeps each layer once and loads it as 2 tensor parallel ranks"), "{said}");
        let said = refused(whole, &[backend, backend], "pp");
        assert!(said.contains("A pipeline language model puts each of its parts on a device"), "{said}");

        let model = Generator::load(whole, &[backend], "single", &checkpoint).unwrap();
        // The load bound nothing, and a generation takes the binding it runs under.
        let unbound = model.generate(true).unwrap_err();
        assert!(unbound.contains("no grant was bound to it for a call on this thread"), "{unbound}");
        assert_eq!(model.generate_under(whole, true).unwrap(), want);
        let unbound = model.generate(true).unwrap_err();
        assert!(unbound.contains("no grant was bound to it for a call on this thread"), "{unbound}");
        // A call that declared ranks did not declare this layout.
        let other = model.generate_under(ranks, true).unwrap_err();
        assert!(other.contains("did not declare"), "{other}");

        let (dispatch, parts) = model.layout();
        assert_eq!(dispatch["method"], "single");
        assert_eq!(dispatch["parts"].as_array().unwrap().len(), 1);
        assert_eq!(dispatch["parts"][0]["layers"], serde_json::json!([0, 4]));
        assert!(parts.len() == 1 && parts[0] > 0, "{parts:?}");
        // Where the device computes in host memory the weights hold what a call that
        // declares them is counted: four layers and the embedding, each in a host
        // mapping of its own.
        if device.computes_in_host_memory() {
            let generation = WeightSpec::Qwen3LlmGeneration { path: path.clone(), tp_ranks: None };
            assert_eq!(model.host_weights(), generation.demand(None).unwrap().streamed);
            assert_eq!(dk_llm_engine_resident_ram_bytes(model.0), model.host_weights() + parts[0]);
        }

        // The model loaded without a grant starts nothing while a managed call is open,
        // and no grant is bound to it.
        let said = direct.generate(true).unwrap_err();
        assert!(said.contains(CALL_WHILE_A_MANAGED_CALL_IS_OPEN), "{said}");
        assert_ne!(dk_managed_llm_engine_bind(whole, direct.0), 0);
        assert!(last_error().contains("loaded without a grant"), "{}", last_error());

        // The model leaves its device under no grant, and the next call brings it back.
        let mut freed = 0;
        assert_eq!(dk_llm_engine_park_to_host(model.0, &mut freed), 0, "{}", last_error());
        assert_eq!((freed, model.layout().1), (parts[0], vec![0]));
        assert_eq!(model.generate_under(whole, true).unwrap(), want);
        assert!(model.layout().1[0] > 0);

        // The export for one device loads the same model.
        let single = Generator(dk_managed_llm_engine_create(whole, backend, checkpoint.as_ptr(), 0, 0, 0.0));
        assert!(!single.0.is_null(), "{}", last_error());
        assert_eq!(single.generate_under(whole, true).unwrap(), want);

        for grant in [whole, ranks, encodes] {
            dk_managed_grant_close(grant);
        }
        let closed = model.generate_under(whole, true).unwrap_err();
        assert!(closed.contains("is not live"), "{closed}");
        // A later call that declared the model runs it, and between calls the model
        // loaded without a grant generates as it did.
        let later = open_on(&declared(""), backend);
        assert_eq!(model.generate_under(later, true).unwrap(), want);
        dk_managed_grant_close(later);
        assert_eq!(direct.generate(true).unwrap(), want);

        for loaded in [model, single, direct] {
            dk_llm_engine_destroy(loaded.0);
        }
        assert_eq!(device.pool().stats().held_bytes(), unloaded);
        dk_backend_destroy(own);
        dk_backend_destroy(backend.cast_mut());
    }
    support::remove(&path);
}

/// A pipeline under a grant generates with its stages on the two devices the grant was
/// given, each holding its layers on its own device, and picks the tokens the whole
/// model picks: on devices of one kind also the tokens it samples. The machine needs two
/// devices: a second CUDA device, or a CUDA device beside the host.
#[test]
fn a_managed_pipeline_generates_on_the_devices_of_its_grant() {
    use dinkster_hal::{BackendKind, CudaBackend};
    let _device = dinkster_hal::device_test_guard();
    let first = CudaBackend::new(BUDGET).unwrap();
    if first.kind() != BackendKind::Cuda {
        return;
    }
    let second = match CudaBackend::device_count() {
        1 => CudaBackend::open_kind(BackendKind::Cpu, 0, BUDGET).unwrap(),
        _ => CudaBackend::new_on_device(1, BUDGET).unwrap(),
    };
    let alike = second.kind() == BackendKind::Cuda;
    let (path, checkpoint) = tiny_text_encoder("generation-pipeline");
    let declared = format!(r#"[{{"kind": "qwen3_llm.generation", "path": {path:?}}}]"#);
    unsafe {
        let handle = |backend| Box::into_raw(Box::new(DkBackendHandle { backend })) as *const DkBackendHandle;
        let backends = [handle(first), handle(second)];
        let grant = open_on_all(&declared, &backends);
        let whole = Generator::load(grant, &backends[..1], "single", &checkpoint).unwrap();
        let pipeline = Generator::load(grant, &backends, "pp", &checkpoint).unwrap();
        assert_eq!(pipeline.generate_under(grant, false).unwrap(), whole.generate_under(grant, false).unwrap());
        if alike {
            assert_eq!(pipeline.generate_under(grant, true).unwrap(), whole.generate_under(grant, true).unwrap());
        }
        let (dispatch, parts) = pipeline.layout();
        assert_eq!(dispatch["method"], "pp");
        assert_eq!(dispatch["handoff"], if alike { dispatch["handoff"].clone() } else { "host".into() });
        let stages = dispatch["parts"].as_array().unwrap();
        assert_eq!(stages[0]["layers"], serde_json::json!([0, 2]));
        assert_eq!(stages[1]["layers"], serde_json::json!([2, 4]));
        assert_eq!(stages[1]["backend"], if alike { "cuda" } else { "cpu" });
        assert!(parts.len() == 2 && parts.iter().all(|&bytes| bytes > 0), "{parts:?}");

        // A call that was given one of the two devices does not run the pipeline.
        let narrow = open_on(&declared, backends[0]);
        let outside = pipeline.generate_under(narrow, false).unwrap_err();
        assert!(outside.contains("was not assigned to this call"), "{outside}");
        dk_managed_grant_close(narrow);
        dk_managed_grant_close(grant);
        dk_llm_engine_destroy(whole.0);
        dk_llm_engine_destroy(pipeline.0);
        for backend in backends {
            dk_backend_destroy(backend.cast_mut());
        }
    }
    support::remove(&path);
}

/// A decoder runs what the grant bound to it declared for it, and less when the layout
/// of the smaller decode fits in the declared one. More in any dimension is refused
/// before anything is taken, whatever the handle decoded under an earlier grant or for
/// another call that shares it on the same thread. A VAE declared as a decoder does not
/// encode for a managed call.
#[test]
fn a_decoder_runs_within_what_the_grant_bound_to_it_declared() {
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("declared-latents");
    let checkpoint = CString::new(path.to_str().unwrap()).unwrap();
    unsafe {
        let backend = dk_backend_create(BUDGET);
        let device = &(*backend).backend;
        let held = || (device.pool().stats().held_bytes(), HostRamPool::global().held_bytes());
        let refused = |vae: Call, count, side, declared: &str| {
            let loaded = held();
            let said = vae.decode_latents(count, side).unwrap_err();
            assert!(
                said.contains(&format!("of {declared} and was handed [{count}, {side}, {side}]")),
                "{said}"
            );
            assert_eq!(held(), loaded, "a refused decode took memory");
        };

        let large = open_on(&format!("[{}]", decoder(&path, 1, 16)), backend);
        let loaded = Decoder(dk_managed_vae_engine_create(large, backend, checkpoint.as_ptr()));
        assert!(!loaded.0.is_null(), "{}", last_error());
        let vae = loaded.under(large);
        vae.decode_latents(1, 16).unwrap();
        // One smaller latent fits in the declared one. Four of them are as many pixels
        // and more latents than the call declared.
        let pixels = vae.decode_latents(1, 8).unwrap();
        refused(vae, 4, 8, "[1, 16, 16]");
        refused(vae, 1, 17, "[1, 16, 16]");

        let mut latent = [0.0f32; 4];
        let image = [0.0f32; 3 * 8 * 8];
        assert_ne!(dk_vae_encode_host_f32(loaded.0, image.as_ptr(), 1, 8, 8, latent.as_mut_ptr()), 0);
        assert!(last_error().contains("declared as a decoder"), "{}", last_error());

        // A second call declared less and shares the decoder. The two take turns on this
        // thread, and each decode is held to the declaration of the call that makes it,
        // whichever call decoded before it.
        let small = open_on(&decoder_call(&path), backend);
        let lesser = loaded.under(small);
        for turn in [small, large, large, small, large, small, small] {
            if turn == small {
                refused(lesser, 1, 16, "[1, 8, 8]");
                assert_eq!(lesser.decode_latents(1, 8).unwrap(), pixels);
            } else {
                vae.decode_latents(1, 16).unwrap();
                refused(vae, 1, 17, "[1, 16, 16]");
            }
        }
        // A decode that binds nothing is neither call's, with both grants live.
        let unbound = loaded.decode().unwrap_err();
        assert!(unbound.contains("no grant was bound to it"), "{unbound}");
        dk_managed_grant_close(large);
        refused(lesser, 1, 16, "[1, 8, 8]");
        dk_managed_grant_close(small);

        // A call that declared two decodes with the decoder runs either.
        let both = format!("[{}, {}]", decoder(&path, 1, 8), decoder(&path, 2, 4));
        let both = open_on(&both, backend);
        let vae = loaded.under(both);
        assert_eq!(vae.decode_latents(1, 8).unwrap(), pixels);
        vae.decode_latents(2, 4).unwrap();
        refused(vae, 2, 8, "[1, 8, 8]");
        dk_managed_grant_close(both);

        dk_vae_engine_destroy(loaded.0);
        dk_backend_destroy(backend);
    }
    support::remove(&path);
}

const CALL_WHILE_A_MANAGED_CALL_IS_OPEN: &str =
    "while a managed call is open: this call carries no grant";

/// What `dk_vae_encode_host_f32` says of one tiny image, or nothing when it encoded it.
unsafe fn encode_said(vae: Decoder) -> String {
    let image = [0.0f32; 3 * 8 * 8];
    let mut latent = [0.0f32; TINY_LATENT_VALUES];
    match dk_vae_encode_host_f32(vae.0, image.as_ptr(), 1, 8, 8, latent.as_mut_ptr()) {
        0 => String::new(),
        _ => last_error(),
    }
}

/// Room for the latent of one 8 by 8 image, whatever the encoder's scale.
const TINY_LATENT_VALUES: usize = support::TINY_VAE_LATENT_CHANNELS * 8 * 8;

/// A decoder loaded without a grant runs for its caller between calls. A call on it that
/// starts while a managed call is open is refused as a load without a grant is, on the
/// thread that loaded it and on any other, whether the open call was given a device or
/// none, and takes no memory for the refusal: a decode, and an encode, which only a
/// model loaded without a grant can be asked for. The decoder is still measured, parked
/// and destroyed while the call is open, and decodes the same image once it has closed.
#[test]
fn no_call_on_a_model_loaded_without_a_grant_starts_while_a_managed_call_is_open() {
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("direct-calls");
    let checkpoint = CString::new(path.to_str().unwrap()).unwrap();
    unsafe {
        let (own, managed) = (dk_backend_create(BUDGET), dk_backend_create(BUDGET));
        let device = &(*own).backend;
        let held = || (device.pool().stats().held_bytes(), HostRamPool::global().held_bytes());
        let unloaded = device.pool().stats().held_bytes();
        let direct = Decoder(dk_vae_engine_create(own, checkpoint.as_ptr()));
        assert!(!direct.0.is_null(), "{}", last_error());
        let pixels = direct.decode().unwrap();
        // The tiny file holds no encoder, so between calls an encode gets as far as that.
        let unencoded = encode_said(direct);
        assert!(!unencoded.contains("managed"), "{unencoded}");

        let refused_while_open = |grant: u64| {
            let loaded = held();
            let said = direct.decode().unwrap_err();
            assert!(said.contains(CALL_WHILE_A_MANAGED_CALL_IS_OPEN), "{said}");
            let said = encode_said(direct);
            assert!(said.contains(CALL_WHILE_A_MANAGED_CALL_IS_OPEN), "{said}");
            let said = std::thread::scope(|scope| scope.spawn(move || direct.decode()).join())
                .unwrap()
                .unwrap_err();
            assert!(said.contains(CALL_WHILE_A_MANAGED_CALL_IS_OPEN), "{said}");
            assert_eq!(held(), loaded, "a refused call took memory");
            // What takes no memory for a model answers as it does between calls.
            assert_eq!(dk_vae_z_channels(direct.0), support::TINY_VAE_LATENT_CHANNELS);
            assert_eq!(dk_flux_vae_mapped_bytes(&*direct.0), loaded.0 - unloaded);
            dk_managed_grant_close(grant);
            assert_eq!(direct.decode().unwrap(), pixels);
            assert_eq!(encode_said(direct), unencoded);
        };
        // A call that was given no device yet, and one that runs on another backend.
        refused_while_open(open("[]"));
        refused_while_open(open_on(&decoder_call(&path), managed));

        // The families that have no managed form start nothing either: every export
        // that would start work on an engine of theirs asks before it reads the engine.
        assert!(none(&calls_on_engines_loaded_without_a_grant()));
        let grant = open("[]");
        assert!(all(&calls_on_engines_loaded_without_a_grant(), CALL_WHILE_A_MANAGED_CALL_IS_OPEN));
        dk_managed_grant_close(grant);
        assert!(none(&calls_on_engines_loaded_without_a_grant()));

        // The decoder leaves its device and is destroyed while a call is open.
        let grant = open("[]");
        assert_ne!(dk_flux_vae_park(direct.0), usize::MAX, "{}", last_error());
        assert_eq!(dk_flux_vae_mapped_bytes(&*direct.0), 0);
        dk_vae_engine_destroy(direct.0);
        assert_eq!(device.pool().stats().held_bytes(), unloaded);
        dk_managed_grant_close(grant);
        dk_backend_destroy(own);
        dk_backend_destroy(managed);
    }
    support::remove(&path);
}

// The admission a caller outside managed execution makes, declared as a C caller declares
// it: its module is not open to Rust.
extern "C" {
    fn dk_host_admit(
        spec: *const c_char,
        owners: *const std::ffi::c_void,
        count: usize,
        factors: *const std::ffi::c_void,
        factor_count: usize,
        out: &mut [usize; 2],
    ) -> *mut std::ffi::c_void;
    fn dk_host_admission_release(admission: *mut std::ffi::c_void);
}

/// What one of the two entries that admit a call makes of `spec`: the host bytes the call
/// has to be able to allocate, or what the entry said in refusing. `dk_managed_grant_open`
/// when `grant` is set, `dk_host_admit` otherwise.
fn admitted(spec: &str, grant: bool) -> Result<usize, String> {
    let text = CString::new(spec).unwrap();
    let mut sizes = [usize::MAX; 2];
    unsafe {
        if grant {
            let none = std::ptr::null();
            let number = dk_managed_grant_open(text.as_ptr(), none, 0, none, 0, &mut sizes);
            if number == 0 {
                return Err(last_error());
            }
            dk_managed_grant_close(number);
        } else {
            let none = std::ptr::null();
            let admission = dk_host_admit(text.as_ptr(), none, 0, none, 0, &mut sizes);
            if admission.is_null() {
                return Err(last_error());
            }
            dk_host_admission_release(admission);
        }
    }
    Ok(sizes[0])
}

/// A grant reads a call's spec as an admission alone reads it. A key either of them reads
/// is refused when the spec gives it twice, by name and at every depth, so neither keeps
/// one of two values. A key neither reads is admitted by both and counts nothing: callers
/// of the admission send a schedule that says more than its steps and sampler.
#[test]
fn a_grant_reads_a_calls_spec_as_an_admission_alone_reads_it() {
    let _device = dinkster_hal::device_test_guard();
    let both = |call: &str| {
        let spec = format!(r#"{{"weights": [], {call}}}"#);
        (admitted(&spec, false), admitted(&spec, true))
    };

    for (key, twice) in [
        ("weights", r#""weights": []"#),
        ("extra", r#""extra": 9, "extra": 9"#),
        ("extra", r#""extra": 9, "extra": 7"#),
        ("ranks", r#""ranks": 1, "ranks": 2"#),
        ("schedule", r#""schedule": {"steps": 20, "sampler": "euler"}, "schedule": null"#),
        ("steps", r#""schedule": {"steps": 20, "steps": 8, "sampler": "euler"}"#),
        ("sampler", r#""schedule": {"steps": 20, "sampler": "euler", "sampler": "heun"}"#),
        ("cfg", r#""conditioning": {"cfg": 1.0, "cfg": 3.5, "positive": {"shape": [6]}}"#),
        ("shape", r#""conditioning": {"cfg": 1.0, "positive": {"shape": [6], "shape": [7]}}"#),
    ] {
        let duplicate = format!("duplicate field `{key}`");
        let (alone, granted) = both(twice);
        for refused in [alone, granted] {
            assert!(
                refused.as_ref().is_err_and(|said| said.contains(&duplicate)),
                "{twice}: {refused:?}"
            );
        }
    }
    // The sample a call may draw is the one key only the grant reads.
    let (alone, granted) = both(r#""latent": [1, 16, 96, 128], "latent": [1, 16, 96, 128]"#);
    assert_eq!(alone, Ok(0));
    assert!(granted.is_err_and(|said| said.contains("duplicate field `latent`")));

    for unread in [
        r#""extra": 9"#,
        r#""extra": 9, "surprise": {"extra": 7}"#,
        r#""extra": 9, "schedule": {"steps": 20, "sampler": "euler"}"#,
        r#""extra": 9, "schedule": {"steps": 20, "sampler": "euler", "shift": 3.0}"#,
        r#""extra": 9, "schedule": {"steps": 20, "sampler": "euler"}, "latent": [1, 16, 96, 128]"#,
    ] {
        assert_eq!(both(unread), (Ok(9), Ok(9)), "{unread}");
    }
}
