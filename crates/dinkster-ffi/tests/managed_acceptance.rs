//! What managed execution has to hold at the two places a model family joins it: the
//! registration that lets a grant name the family, and the exports of the C ABI that load
//! weights.
//!
//! Nothing here reads source. A family is judged by what `diffusion_family` returns and by
//! whether the compiler accepts its model as one that states its resources. An export is
//! judged by calling it: a load that may not happen must stop before it reads its
//! checkpoint and must leave the device and host pools as they were, whatever its
//! signature carries. `managed_boundary_source.rs` checks that every export that opens
//! weights is named in this file.

#[allow(dead_code)]
mod support;

use dinkster_ffi::managed::*;
use dinkster_ffi::*;
use dinkster_hal::{BackendKind, ComputeBackend, HostRamPool};
use dinkster_models::host_demand::WeightSpec;
use dinkster_models::managed::{diffusion_family, family_declaration, ManagedResources};
use dinkster_models::unified::{
    DiffusionFamilyKind, DiffusionModel, UnifiedFluxModel, UnifiedMiniMaxH3Model,
};
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::PathBuf;

/// A backend's budget with room for a device's own context, and the smaller budget a
/// grant gives it.
const BUDGET: usize = 2 << 30;
const GRANTED: usize = 1 << 30;

// Exports of modules the crate does not open to Rust, declared as a C caller declares
// them. The handles they take and return are opaque on both sides.
#[allow(improper_ctypes)]
extern "C" {
    fn dk_block_graph_create(
        backend: *const DkBackendHandle,
        graph_json: *const c_char,
        checkpoint: *const c_char,
    ) -> *mut c_void;
    fn dk_flux_sampler_create(
        backends: *const *const DkBackendHandle,
        count: usize,
        checkpoint: *const c_char,
    ) -> *mut c_void;
    fn dk_flux_text_encoder_create(
        backend: *const DkBackendHandle,
        clip_checkpoint: *const c_char,
        t5_checkpoint: *const c_char,
    ) -> *mut c_void;
    fn dk_mgpu_diffusion_engine_create_with_adapters(
        backends: *const *const DkBackendHandle,
        count: usize,
        checkpoint: *const c_char,
        adapters: *const c_char,
    ) -> *mut c_void;
}

fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(dk_last_error_message()) }
        .to_string_lossy()
        .into_owned()
}

/// One load of the C ABI, called with a grant number, a backend and a checkpoint path.
/// A load that takes no grant ignores the number.
type Load = unsafe fn(u64, *const DkBackendHandle, *const c_char);

macro_rules! load {
    (|$grant:ident, $backend:ident, $path:ident| $call:expr) => {{
        unsafe fn call($grant: u64, $backend: *const DkBackendHandle, $path: *const c_char) {
            let _ = ($grant, $backend, $path);
            let _ = $call;
        }
        call as Load
    }};
}

/// A block graph with nothing in it: enough for the load to go on to its checkpoint.
const EMPTY_GRAPH: &str = r#"{"tensors":{},"inputs":[],"outputs":[],"block":[],"num_blocks":0}"#;

/// Room for a load that writes a result, should one get that far.
static mut SCRATCH_F32: [f32; 4096] = [0.0; 4096];
static mut SCRATCH_U8: [u8; 16384] = [0; 16384];
static mut SCRATCH_LEN: usize = 0;

unsafe fn floats() -> *mut f32 {
    std::ptr::addr_of_mut!(SCRATCH_F32).cast()
}

unsafe fn bytes() -> *mut u8 {
    std::ptr::addr_of_mut!(SCRATCH_U8).cast()
}

/// Every export that loads weights onto a backend it is handed and takes no grant.
const LOADS_WITHOUT_A_GRANT: &[(&str, Load)] = &[
    (
        "dk_block_graph_create",
        load!(|g, b, p| dk_block_graph_create(b, c(EMPTY_GRAPH).as_ptr(), p)),
    ),
    (
        "dk_flux_sampler_create",
        load!(|g, b, p| dk_flux_sampler_create(&b, 1, p)),
    ),
    (
        "dk_flux_text_encoder_create",
        load!(|g, b, p| dk_flux_text_encoder_create(b, p, p)),
    ),
    (
        "dk_h3_engine_create",
        load!(|g, b, p| dk_h3_engine_create(
            b,
            p,
            std::ptr::null(),
            0.0,
            0,
            0,
            0,
            std::ptr::null(),
            std::ptr::null(),
            0,
            0
        )),
    ),
    (
        "dk_h3_refine_text_standalone",
        load!(|g, b, p| dk_h3_refine_text_standalone(
            b,
            p,
            std::ptr::null(),
            0.0,
            floats(),
            1,
            bytes()
        )),
    ),
    (
        "dk_h3_refine_text_with_hooks",
        load!(|g, b, p| dk_h3_refine_text_with_hooks(b, p, std::ptr::null(), floats(), 1, bytes())),
    ),
    (
        "dk_ltx2_engine_create",
        load!(|g, b, p| dk_ltx2_engine_create(b, p, 0, 0, 0, std::ptr::null())),
    ),
    (
        "dk_ltx2_preprocess_text_standalone",
        load!(|g, b, p| dk_ltx2_preprocess_text_standalone(
            b,
            p,
            floats(),
            1,
            bytes(),
            bytes(),
            std::ptr::addr_of_mut!(SCRATCH_LEN)
        )),
    ),
    (
        "dk_llm_engine_create",
        load!(|g, b, p| dk_llm_engine_create(b, p, 0, 0, 0.0)),
    ),
    (
        "dk_llm_engine_create_on_backends",
        load!(|g, b, p| dk_llm_engine_create_on_backends(&b, 1, std::ptr::null(), p, 0, 0, 0.0)),
    ),
    (
        "dk_unet_engine_create",
        load!(|g, b, p| dk_unet_engine_create(b, p)),
    ),
    (
        "dk_vae_engine_create",
        load!(|g, b, p| dk_vae_engine_create(b, p)),
    ),
    (
        "dk_flux_engine_create",
        load!(|g, b, p| dk_flux_engine_create(b, p)),
    ),
    (
        "dk_wan_engine_create",
        load!(|g, b, p| dk_wan_engine_create(b, p)),
    ),
    (
        "dk_minimax_image_vae_decode_f32",
        load!(|g, b, p| dk_minimax_image_vae_decode_f32(b, p, floats(), 16, 1, 1, floats(), 192)),
    ),
    (
        "dk_qwen3vl_encoder_create",
        load!(|g, b, p| dk_qwen3vl_encoder_create(b, p)),
    ),
    (
        "dk_minimax_audio_vae_create",
        load!(|g, b, p| dk_minimax_audio_vae_create(b, p)),
    ),
    (
        "dk_h3_frame_encoder_create",
        load!(|g, b, p| dk_h3_frame_encoder_create(b, p)),
    ),
    (
        "dk_minimax_video_vae_create",
        load!(|g, b, p| dk_minimax_video_vae_create(b, p)),
    ),
    (
        "dk_nextdit_engine_create",
        load!(|g, b, p| dk_nextdit_engine_create(b, p)),
    ),
    (
        "dk_qwen_image_engine_create",
        load!(|g, b, p| dk_qwen_image_engine_create(b, p)),
    ),
    (
        "dk_wan_vae_engine_create",
        load!(|g, b, p| dk_wan_vae_engine_create(b, p)),
    ),
    (
        "dk_clip_text_engine_create",
        load!(|g, b, p| dk_clip_text_engine_create(b, p)),
    ),
    (
        "dk_t5_encoder_create",
        load!(|g, b, p| dk_t5_encoder_create(b, p)),
    ),
];

/// Exports that load without a grant and take only GPUs: the CPU device turns them away
/// for what it is, before the load, so they are judged on a GPU.
const LOADS_WITHOUT_A_GRANT_ON_GPUS: &[(&str, Load)] = &[
    (
        "dk_mgpu_flux_engine_create_on_backends",
        load!(|g, b, p| dk_mgpu_flux_engine_create_on_backends(&b, 1, p)),
    ),
    (
        "dk_mgpu_wan_engine_create_on_backends",
        load!(|g, b, p| dk_mgpu_wan_engine_create_on_backends(&b, 1, p)),
    ),
    (
        "dk_mgpu_diffusion_engine_create_with_adapters",
        load!(|g, b, p| dk_mgpu_diffusion_engine_create_with_adapters(&b, 1, p, c("[]").as_ptr())),
    ),
];

/// The loads without a grant that `backend` can be judged with.
unsafe fn loads_without_a_grant(backend: *const DkBackendHandle) -> Vec<(&'static str, Load)> {
    let mut loads = LOADS_WITHOUT_A_GRANT.to_vec();
    if (*backend).backend.kind() == BackendKind::Cuda {
        loads.extend_from_slice(LOADS_WITHOUT_A_GRANT_ON_GPUS);
    }
    loads
}

/// Every export that loads weights for the call a grant was opened for.
const LOADS_UNDER_A_GRANT: &[(&str, Load)] = &[
    (
        "dk_managed_flux_sampler_create",
        load!(|g, b, p| dk_managed_flux_sampler_create(g, &b, 1, p)),
    ),
    (
        "dk_managed_h3_sampler_create",
        load!(|g, b, p| dk_managed_h3_sampler_create(g, &b, 1, p, c("[]").as_ptr())),
    ),
    (
        "dk_managed_flux_text_encoder_create",
        load!(|g, b, p| dk_managed_flux_text_encoder_create(g, b, p, p)),
    ),
    (
        "dk_managed_vae_engine_create",
        load!(|g, b, p| dk_managed_vae_engine_create(g, b, p)),
    ),
    (
        "dk_managed_qwen3vl_encoder_create",
        load!(|g, b, p| dk_managed_qwen3vl_encoder_create(g, b, p)),
    ),
    (
        "dk_managed_h3_frame_encoder_create",
        load!(|g, b, p| dk_managed_h3_frame_encoder_create(g, b, p)),
    ),
    (
        "dk_managed_minimax_video_vae_create",
        load!(|g, b, p| dk_managed_minimax_video_vae_create(g, b, p)),
    ),
    (
        "dk_managed_minimax_audio_vae_create",
        load!(|g, b, p| dk_managed_minimax_audio_vae_create(g, b, p)),
    ),
];

/// Exports that open backends of their own on the GPUs they count from zero, with the
/// budget their caller names. They are handed no backend, so they are judged on a GPU.
const LOADS_ON_THEIR_OWN_BACKENDS: &[(&str, Load)] = &[
    (
        "dk_mgpu_flux_engine_create",
        load!(|g, b, p| dk_mgpu_flux_engine_create(1, BUDGET, p)),
    ),
    (
        "dk_mgpu_wan_engine_create",
        load!(|g, b, p| dk_mgpu_wan_engine_create(1, BUDGET, p)),
    ),
    (
        "dk_mgpu_llm_engine_create",
        load!(|g, b, p| dk_mgpu_llm_engine_create(1, BUDGET, c("tp").as_ptr(), p, 0, 0)),
    ),
];

/// Exports that open weights and cannot be called here, with the reason.
const NOT_CALLED: &[(&str, &str)] = &[(
    "dk_unet_attach_animatediff",
    "attaches to a UNet handle, and no checkpoint small enough to load one is at hand",
)];

/// Two paths a load can be given: no file, and a file that is not a checkpoint.
struct Files {
    dir: PathBuf,
    absent: PathBuf,
    present: PathBuf,
}

impl Files {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "dinkster-managed-acceptance-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let files = Self {
            absent: dir.join("absent.safetensors"),
            present: dir.join("present.safetensors"),
            dir,
        };
        std::fs::write(&files.present, [0xA5u8; 4096]).unwrap();
        files
    }

    fn without_paths(&self, message: &str) -> String {
        let mut message = message.to_string();
        for path in [&self.absent, &self.present] {
            let name = path.file_name().unwrap().to_string_lossy();
            message = message
                .replace(&*path.to_string_lossy(), "<checkpoint>")
                .replace(&*name, "<checkpoint>");
        }
        message
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A grant number no call was given, for an error no load returns.
const NO_ONES_GRANT: u64 = u64::MAX - 7;

/// What `load` said of each of the two paths, with the paths taken out, and whether the
/// device and host pools held more afterwards.
struct Outcome {
    said: [String; 2],
    took_memory: bool,
}

impl Outcome {
    /// A load that stops before it opens its checkpoint cannot tell a file that is
    /// absent from one that is not a checkpoint, so it says the same of both.
    fn read_its_checkpoint(&self) -> bool {
        self.said[0] != self.said[1]
    }
}

unsafe fn outcome(
    load: Load,
    grant: u64,
    backend: *const DkBackendHandle,
    files: &Files,
) -> Outcome {
    let device = &(*backend).backend;
    let held = || {
        (
            device.pool().stats().held_bytes(),
            HostRamPool::global().held_bytes(),
        )
    };
    let before = held();
    let said = [&files.absent, &files.present].map(|path| {
        // Leaves an error no load returns, so a load that sets none is seen to.
        dk_managed_grant_assign_device(NO_ONES_GRANT, backend, GRANTED);
        let unset = last_error();
        let path = c(&path.to_string_lossy());
        load(grant, backend, path.as_ptr());
        let said = last_error();
        assert_ne!(
            said, unset,
            "a load of a file that is no checkpoint set no error"
        );
        files.without_paths(&said)
    });
    Outcome {
        said,
        took_memory: held() != before,
    }
}

/// Opens a grant for a call that declares no weights on one device.
fn open_grant() -> u64 {
    let spec = c(r#"{"weights": []}"#);
    let mut sizes = [0; 2];
    let grant = unsafe {
        dk_managed_grant_open(
            spec.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            &mut sizes,
        )
    };
    assert_ne!(grant, 0, "{}", last_error());
    grant
}

/// The table's calls are real loads: on a backend no managed call was given, each one
/// gets as far as its checkpoint. Without this a call that fails on its arguments would
/// pass for a refusal.
#[test]
fn every_load_without_a_grant_reads_its_checkpoint_on_a_backend_outside_managed_execution() {
    let _device = dinkster_hal::device_test_guard();
    let files = Files::new("outside");
    let mut stopped_early = Vec::new();
    unsafe {
        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        for (name, load) in loads_without_a_grant(backend) {
            let outcome = outcome(load, 0, backend, &files);
            if !outcome.read_its_checkpoint() {
                stopped_early.push(format!("{name}: {}", outcome.said[0]));
            }
        }
        dk_backend_destroy(backend);
    }
    assert!(
        stopped_early.is_empty(),
        "never reached a checkpoint: {stopped_early:#?}"
    );
}

/// What `load` got away with on a backend under managed execution: while a grant is
/// live on it, and after that grant closed.
unsafe fn reached_a_managed_device(load: Load, files: &Files) -> Vec<String> {
    let mut reached = Vec::new();
    let backend = dk_backend_create(BUDGET);
    assert!(!backend.is_null(), "{}", last_error());
    let grant = open_grant();
    assert_ne!(
        dk_managed_grant_assign_device(grant, backend, GRANTED),
        0,
        "{}",
        last_error()
    );
    for moment in ["while a grant is live", "after its grant closed"] {
        let outcome = outcome(load, 0, backend, files);
        if outcome.read_its_checkpoint() {
            reached.push(format!("read its checkpoint {moment}: {}", outcome.said[1]));
        }
        if outcome.took_memory {
            reached.push(format!("took memory {moment}"));
        }
        dk_managed_grant_close(grant);
    }
    dk_backend_destroy(backend);
    reached
}

#[test]
fn no_load_without_a_grant_reads_a_checkpoint_on_a_device_under_managed_execution() {
    let _device = dinkster_hal::device_test_guard();
    let files = Files::new("legacy");
    let mut reached = Vec::new();
    let loads = unsafe {
        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        let loads = loads_without_a_grant(backend);
        dk_backend_destroy(backend);
        loads
    };
    for (name, load) in loads {
        for what in unsafe { reached_a_managed_device(load, &files) } {
            reached.push(format!("{name} {what}"));
        }
    }
    assert!(reached.is_empty(), "{reached:#?}");
}

/// What `load` got away with under grants that authorize nothing: a number no call was
/// given, a grant that closed, each alone and while another call's grant is live on the
/// device, and a live grant, assigned the device, that did not declare the checkpoint.
/// A number that names no live grant has to be refused as that, whatever else is live:
/// a load that stops for another reason has not been seen to check its grant.
unsafe fn reached_without_authority(load: Load, files: &Files) -> Vec<String> {
    let mut reached = Vec::new();
    let mut judge = |grant: u64, backend: *const DkBackendHandle, which: &str, live: bool| {
        let outcome = outcome(load, grant, backend, files);
        if outcome.read_its_checkpoint() {
            reached.push(format!(
                "read its checkpoint under {which}: {}",
                outcome.said[1]
            ));
        } else if !live && !outcome.said[0].contains("grant") {
            reached.push(format!(
                "stopped under {which} without naming the grant: {}",
                outcome.said[0]
            ));
        }
        if outcome.took_memory {
            reached.push(format!("took memory under {which}"));
        }
    };

    // No grant has been given this backend, so nothing but the grant can stop a load.
    let backend = dk_backend_create(BUDGET);
    assert!(!backend.is_null(), "{}", last_error());
    let closed = open_grant();
    dk_managed_grant_close(closed);
    judge(0, backend, "grant number 0", false);
    judge(u64::MAX, backend, "a number no call was given", false);
    judge(closed, backend, "a grant that closed", false);
    assert!(
        !(*backend).backend.is_managed(),
        "a grant that authorizes nothing took the device"
    );

    let live = open_grant();
    assert_ne!(
        dk_managed_grant_assign_device(live, backend, GRANTED),
        0,
        "{}",
        last_error()
    );
    judge(live, backend, "a live grant that did not declare it", true);
    // The live grant lends nothing to a number that is not its own.
    for (number, which) in [
        (
            0,
            "grant number 0 while another grant is live on the device",
        ),
        (
            closed,
            "a grant that closed while another grant is live on the device",
        ),
        (
            live + 1,
            "the number after the live grant's, which no call was given",
        ),
        (
            live ^ (1 << 40),
            "the live grant's number with one bit changed",
        ),
    ] {
        judge(number, backend, which, false);
    }
    dk_managed_grant_close(live);
    dk_backend_destroy(backend);
    reached
}

#[test]
fn no_load_under_a_grant_reads_a_checkpoint_its_grant_does_not_authorize() {
    let _device = dinkster_hal::device_test_guard();
    let files = Files::new("managed");
    let mut reached = Vec::new();
    for (name, load) in LOADS_UNDER_A_GRANT {
        for what in unsafe { reached_without_authority(*load, &files) } {
            reached.push(format!("{name} {what}"));
        }
    }
    assert!(reached.is_empty(), "{reached:#?}");
}

/// An export whose signature carries a grant and whose body never looks at it is caught
/// by the same judgement: a grant in a signature proves nothing.
#[test]
fn a_load_that_carries_a_grant_and_ignores_it_is_caught() {
    let _device = dinkster_hal::device_test_guard();
    let files = Files::new("ignored");
    let ignores_its_grant = load!(|grant, b, p| dk_vae_engine_create(b, p));
    let reached = unsafe { reached_without_authority(ignores_its_grant, &files) };
    for which in [
        "grant number 0",
        "a number no call was given",
        "a grant that closed",
    ] {
        assert!(
            reached
                .iter()
                .any(|what| what.starts_with(&format!("read its checkpoint under {which}"))),
            "not caught under {which}: {reached:#?}"
        );
    }
    // While another call's grant is live, a load that looks at no grant is stopped all
    // the same, by the rule that nothing loads without one beside a managed call.
    assert!(
        reached
            .iter()
            .all(|what| !what.contains("is live on the device")),
        "{reached:#?}"
    );
}

/// A load that reads its checkpoint on a backend of its own, whatever the one it was
/// handed is given to, is caught by the judgement the exports without a grant are held
/// to: it reads once the grant has closed, where a load on the handed device may not.
/// While the grant is live it gets nowhere, on the CPU device as on a GPU: managed
/// execution covers every backend the process creates until the grant has closed.
#[test]
fn a_load_that_skips_the_device_check_is_caught_and_is_refused_while_a_grant_is_live() {
    let _device = dinkster_hal::device_test_guard();
    let files = Files::new("unchecked");
    let skips_the_check = load!(|g, b, p| {
        let own = dk_backend_create(BUDGET);
        dk_vae_engine_create(own, p);
        dk_backend_destroy(own);
    });
    let reached = unsafe { reached_a_managed_device(skips_the_check, &files) };
    assert!(
        reached
            .iter()
            .any(|what| what.starts_with("read its checkpoint after its grant closed")),
        "not caught: {reached:#?}"
    );
    let beside_the_call: Vec<_> = reached
        .iter()
        .filter(|what| what.contains("while a grant is live"))
        .collect();
    assert!(beside_the_call.is_empty(), "{beside_the_call:#?}");
}

/// Managed execution covers the worker process and every backend it creates. In a
/// process that has given a GPU to a managed call, an export that opens backends of its
/// own is a load without a grant like any other. A separate process that never opens a
/// grant is not judged here.
#[test]
fn no_load_opens_a_backend_of_its_own_in_a_process_under_managed_execution() {
    let _device = dinkster_hal::device_test_guard();
    let files = Files::new("own-backend");
    let mut reached = Vec::new();
    unsafe {
        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        if (*backend).backend.kind() != BackendKind::Cuda {
            // These exports open GPUs by index and fail on a host without one before they
            // reach a checkpoint, so there is nothing to judge.
            dk_backend_destroy(backend);
            return;
        }
        // Before the GPU is given to a managed call, each of them gets to its checkpoint.
        for (name, load) in LOADS_ON_THEIR_OWN_BACKENDS {
            let outcome = outcome(*load, 0, backend, &files);
            assert!(
                outcome.read_its_checkpoint(),
                "{name} never reached a checkpoint: {}",
                outcome.said[0]
            );
        }
        let grant = open_grant();
        assert_ne!(
            dk_managed_grant_assign_device(grant, backend, GRANTED),
            0,
            "{}",
            last_error()
        );
        for (name, load) in LOADS_ON_THEIR_OWN_BACKENDS {
            let outcome = outcome(*load, 0, backend, &files);
            if outcome.read_its_checkpoint() {
                reached.push(format!(
                    "{name} read its checkpoint in a process with a live grant: {}",
                    outcome.said[1]
                ));
            }
        }
        dk_managed_grant_close(grant);
        dk_backend_destroy(backend);
    }
    assert!(reached.is_empty(), "{reached:#?}");
}

/// With a checkpoint that loads, the number is all that tells two grants apart: two
/// calls declare the same decoder and are given the same device. Once the first has
/// closed, its number loads nothing, though the other call's grant is live there and
/// declares the very file; neither does a number no call was given. The live call's own
/// number loads the decoder, so nothing but the number stood in the way.
#[test]
fn a_load_is_authorized_by_its_own_grants_number_and_by_no_other() {
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("grant-numbers");
    let checkpoint = c(path.to_str().unwrap());
    let declared = path.to_str().unwrap();
    let mut loaded = Vec::new();
    unsafe {
        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        let device = &(*backend).backend;
        let held = || {
            (
                device.pool().stats().held_bytes(),
                HostRamPool::global().held_bytes(),
            )
        };
        let (expired, live) = (
            open_grant_for_decoder(declared),
            open_grant_for_decoder(declared),
        );
        for grant in [expired, live] {
            assert_ne!(
                dk_managed_grant_assign_device(grant, backend, GRANTED),
                0,
                "{}",
                last_error()
            );
        }
        dk_managed_grant_close(expired);
        let before = held();
        for (number, which) in [
            (expired, "the number of the call that ended"),
            (0, "grant number 0"),
            (live + 1, "the number after the live grant's"),
            (
                live ^ (1 << 40),
                "the live grant's number with one bit changed",
            ),
            (u64::MAX, "the largest number"),
        ] {
            let handle = dk_managed_vae_engine_create(number, backend, checkpoint.as_ptr());
            if handle.is_null() {
                let refused = last_error();
                if !refused.contains("grant") {
                    loaded.push(format!("{which}, refused otherwise: {refused}"));
                }
                if held() != before {
                    loaded.push(format!("{which}, which took memory before {refused}"));
                }
            } else {
                loaded.push(which.to_string());
                dk_vae_engine_destroy(handle);
            }
        }
        // A device that reads weights from the checkpoint as it runs holds nothing for a
        // model that has not run, so the handle is all a load has to show.
        let handle = dk_managed_vae_engine_create(live, backend, checkpoint.as_ptr());
        let own = (!handle.is_null()).then_some(()).ok_or_else(last_error);
        if !handle.is_null() {
            dk_vae_engine_destroy(handle);
        }
        dk_managed_grant_close(live);
        dk_backend_destroy(backend);
        own.unwrap_or_else(|error| panic!("the live call's own number: {error}"));
    }
    support::remove(&path);
    assert!(loaded.is_empty(), "not refused as it must be: {loaded:#?}");
}

/// Opens a grant for a call that decodes one 8 by 8 latent with the autoencoder at `path`.
fn open_grant_for_decoder(path: &str) -> u64 {
    let spec = c(&format!(
        r#"{{"weights": [{{"kind": "autoencoder_kl.decoder", "path": "{path}", "latent": [1, 8, 8]}}]}}"#
    ));
    let mut sizes = [0; 2];
    let grant = unsafe {
        dk_managed_grant_open(
            spec.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            &mut sizes,
        )
    };
    assert_ne!(grant, 0, "{}", last_error());
    grant
}

/// Decodes a fixed 8 by 8 latent on `handle`: the image, or the error the export set.
/// A refused decode has to leave the image as it was.
unsafe fn decode(handle: *mut DkVaeEngineHandle) -> Result<Vec<f32>, String> {
    let channels = dk_vae_z_channels(handle);
    let latent: Vec<f32> = (0..channels * 64)
        .map(|i| ((i % 17) as f32 - 8.0) / 8.0)
        .collect();
    let mut image = vec![f32::NAN; 3 * 64 * 64];
    let status = dk_vae_decode_device(
        handle,
        latent.as_ptr().cast(),
        0,
        image.as_mut_ptr().cast(),
        0,
        1,
        8,
        8,
        std::ptr::null_mut(),
    );
    if status == 0 {
        assert!(
            image.iter().all(|v| v.is_finite()),
            "the decode left pixels unwritten"
        );
        Ok(image)
    } else {
        assert!(
            image.iter().all(|v| v.is_nan()),
            "a decode that failed wrote to its image"
        );
        Err(last_error())
    }
}

/// With a model that really loads, through the exports a worker calls: a handle runs
/// only under a live grant that the calling thread bound to it. A grant that closed
/// authorizes nothing while another grant is live on the device, the live grant does not
/// stand in for it, and a grant that declares the handle's checkpoint takes it over with
/// nothing loaded again.
#[test]
#[ignore = "needs DINKSTER_FLUX_VAE, the path of a Flux autoencoder checkpoint, and the CPU device"]
fn a_real_handle_runs_only_under_a_live_grant_its_caller_bound_to_it() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_FLUX_VAE").expect("DINKSTER_FLUX_VAE names the checkpoint");
    let checkpoint = c(&path);
    let mut accepted = Vec::new();
    unsafe {
        let backend = dk_backend_create(4 << 30);
        assert!(!backend.is_null(), "{}", last_error());
        let device = &(*backend).backend;
        assert!(
            device.kind() != BackendKind::Cuda,
            "this test hands the decoder host memory and runs on the CPU device"
        );
        let held = || {
            (
                device.pool().stats().held_bytes(),
                HostRamPool::global().held_bytes(),
            )
        };
        let start = held();

        // The call that loads the decoder runs it.
        let first = open_grant_for_decoder(&path);
        assert_ne!(
            dk_managed_grant_assign_device(first, backend, 2 << 30),
            0,
            "{}",
            last_error()
        );
        let handle = dk_managed_vae_engine_create(first, backend, checkpoint.as_ptr());
        assert!(!handle.is_null(), "{}", last_error());
        let image = decode(handle).unwrap_or_else(|error| panic!("under its own grant: {error}"));
        let loaded = held();

        // Another call is given the device, for no weights, and the first call ends.
        let other = open_grant();
        assert_ne!(
            dk_managed_grant_assign_device(other, backend, 2 << 30),
            0,
            "{}",
            last_error()
        );
        dk_managed_grant_close(first);

        let mut challenge = |what: &'static str, outcome: Result<(), String>| match outcome {
            Ok(()) => accepted.push(what),
            Err(error) => {
                // A decode that breaks for another reason is not a refusal.
                assert!(
                    error.contains("grant") || error.contains("did not declare"),
                    "{what} failed otherwise: {error}"
                );
                assert_eq!(held(), loaded, "{what} took memory before {error}");
            }
        };
        challenge(
            "a decode on the handle after its grant closed, while another grant is live",
            decode(handle).map(drop),
        );
        challenge(
            "binding the live grant, which did not declare the checkpoint, to the handle",
            (dk_managed_vae_engine_bind(other, handle) == 0)
                .then_some(())
                .ok_or_else(last_error),
        );
        challenge(
            "a decode on the handle after the live grant was refused it",
            decode(handle).map(drop),
        );
        challenge(
            "binding the closed grant to the handle again",
            (dk_managed_vae_engine_bind(first, handle) == 0)
                .then_some(())
                .ok_or_else(last_error),
        );
        challenge(
            "a new load under the closed grant",
            (!dk_managed_vae_engine_create(first, backend, checkpoint.as_ptr()).is_null())
                .then_some(())
                .ok_or_else(last_error),
        );

        // A later call that declares the checkpoint takes the handle over as it is.
        let later = open_grant_for_decoder(&path);
        assert_ne!(
            dk_managed_grant_assign_device(later, backend, 2 << 30),
            0,
            "{}",
            last_error()
        );
        assert_eq!(
            dk_managed_vae_engine_bind(later, handle),
            0,
            "{}",
            last_error()
        );
        assert_eq!(
            held().0,
            loaded.0,
            "handing the handle over loaded something"
        );
        let again = decode(handle).unwrap_or_else(|error| panic!("under the later grant: {error}"));
        assert!(
            again == image,
            "the handle decodes differently after it was handed over"
        );

        // The grant was bound by this thread, for this thread's calls.
        let address = handle as usize;
        let elsewhere =
            std::thread::spawn(move || decode(address as *mut DkVaeEngineHandle).map(drop))
                .join()
                .unwrap();
        challenge(
            "a decode from a thread that bound no grant to the handle",
            elsewhere,
        );

        dk_managed_grant_close(later);
        challenge(
            "a decode with the other call's grant the only one live on the device",
            decode(handle).map(drop),
        );
        dk_managed_grant_close(other);
        challenge(
            "a decode with no grant live on the device",
            decode(handle).map(drop),
        );

        dk_vae_engine_destroy(handle);
        assert_eq!(held(), start, "the decoder left memory behind");
        dk_backend_destroy(backend);
    }
    assert!(accepted.is_empty(), "accepted: {accepted:#?}");
}

/// Proof, checked by the compiler, that a model type states its managed resources.
struct Stated;

fn states<T: ManagedResources + DiffusionModel>() -> Stated {
    Stated
}

/// The model each family samples with, where that model states its resources. A family
/// can only be given `Some` by naming a type the compiler accepts as `ManagedResources`,
/// and a family added to the runtime has to be placed here before this file builds.
fn stated_by(family: DiffusionFamilyKind) -> Option<Stated> {
    use DiffusionFamilyKind::*;
    match family {
        Flux1 => Some(states::<UnifiedFluxModel>()),
        MiniMaxH3 => Some(states::<UnifiedMiniMaxH3Model>()),
        Flux2 | Chroma | Sd3 | HiDream | AuraFlow | Sana | StableCascade | NextDiT | QwenImage
        | Wan | HunyuanVideo | Cosmos | Mochi | CogVideoX | ConvUNet | Ltx2 | StableAudio
        | AceStepV1 | AceStepV15 | Trellis2 | Hunyuan3D | TripoSplat => None,
    }
}

/// The name a grant declares each kind of weights by. A kind added to the runtime has to
/// be named here, and in `DECLARED_KINDS`, before this file builds.
fn declared_as(weights: &WeightSpec) -> &'static str {
    match weights {
        WeightSpec::H3Diffusion { .. } => "minimax_h3.diffusion",
        WeightSpec::H3FrameEncoder { .. } => "minimax_h3.frame_encoder",
        WeightSpec::H3VideoDecoder { .. } => "minimax_h3.video_decoder",
        WeightSpec::H3AudioDecoder { .. } => "minimax_h3.audio_decoder",
        WeightSpec::Qwen3VlText { .. } => "qwen3_vl.text",
        WeightSpec::Qwen3VlVision { .. } => "qwen3_vl.vision",
        WeightSpec::ClipText { .. } => "clip.text",
        WeightSpec::T5Text { .. } => "t5.text",
        WeightSpec::AutoencoderKlDecoder { .. } => "autoencoder_kl.decoder",
        WeightSpec::Flux1Diffusion { .. } => "flux1.diffusion",
    }
}

const DECLARED_KINDS: &[&str] = &[
    "minimax_h3.diffusion",
    "minimax_h3.frame_encoder",
    "minimax_h3.video_decoder",
    "minimax_h3.audio_decoder",
    "qwen3_vl.text",
    "qwen3_vl.vision",
    "clip.text",
    "t5.text",
    "autoencoder_kl.decoder",
    "flux1.diffusion",
];

/// One declaration of each kind, as a worker writes it.
fn declarations() -> Vec<WeightSpec> {
    DECLARED_KINDS
        .iter()
        .map(|kind| {
            let json = format!(
                r#"{{"kind": "{kind}", "path": "w.safetensors", "latent": [1, 1, 1], "steps": 1}}"#
            );
            let weights: WeightSpec = serde_json::from_str(&json)
                .unwrap_or_else(|error| panic!("{kind} is not a kind a grant declares: {error}"));
            assert_eq!(declared_as(&weights), *kind);
            weights
        })
        .collect()
}

/// Every kind `registry` lets a grant sample with whose family's model states nothing.
fn registered_without_stating(
    registry: impl Fn(&WeightSpec) -> Option<DiffusionFamilyKind>,
) -> Vec<String> {
    declarations()
        .iter()
        .filter_map(|weights| {
            let family = registry(weights)?;
            stated_by(family).is_none().then(|| {
                format!(
                    "{} is registered to sample as {}, whose model states no managed resources",
                    declared_as(weights),
                    family.as_str()
                )
            })
        })
        .collect()
}

#[test]
fn every_family_a_grant_can_name_samples_with_a_model_that_states_its_resources() {
    let registered: Vec<&str> = declarations()
        .iter()
        .filter(|weights| diffusion_family(weights).is_some())
        .map(declared_as)
        .collect();
    assert_eq!(
        registered,
        ["minimax_h3.diffusion", "flux1.diffusion"],
        "the registration this file was written against"
    );
    let unstated = registered_without_stating(diffusion_family);
    assert!(unstated.is_empty(), "{unstated:#?}");
    // The runtime agrees with the compiler: it has a statement for each, to hold a load
    // to before a weight is read.
    for weights in declarations() {
        if let Some(family) = diffusion_family(&weights) {
            assert!(
                family_declaration(family).is_some(),
                "{} is registered and the runtime has no statement of what it holds",
                family.as_str()
            );
        }
    }
}

/// A registration added for a family whose model shares a file with a managed one and
/// states nothing: `UnifiedWanModel` is declared in `unified/video_unet_av.rs`, beside
/// `UnifiedMiniMaxH3Model`. The file a model lives in says nothing of it; the
/// registration does.
#[test]
fn a_family_registered_without_a_model_that_states_its_resources_is_caught() {
    let with_one_more = |weights: &WeightSpec| match weights {
        WeightSpec::ClipText { .. } => Some(DiffusionFamilyKind::Wan),
        _ => diffusion_family(weights),
    };
    let unstated = registered_without_stating(with_one_more);
    assert_eq!(unstated.len(), 1, "{unstated:#?}");
    assert!(
        unstated[0].starts_with("clip.text is registered to sample as"),
        "{unstated:#?}"
    );
}

/// The exports this file does not call are named, each with its reason, and none of them
/// is in a table as well.
#[test]
fn every_export_left_uncalled_says_why() {
    for (name, reason) in NOT_CALLED {
        assert!(!reason.trim().is_empty(), "{name}");
        for table in [
            LOADS_WITHOUT_A_GRANT,
            LOADS_WITHOUT_A_GRANT_ON_GPUS,
            LOADS_UNDER_A_GRANT,
            LOADS_ON_THEIR_OWN_BACKENDS,
        ] {
            assert!(table.iter().all(|(called, _)| called != name), "{name}");
        }
    }
}
