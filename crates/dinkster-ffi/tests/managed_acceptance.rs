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
    UnifiedQwenImageModel, UnifiedWanModel,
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
    fn dk_flux_vae_weight_owners(handle: *const DkVaeEngineHandle) -> *mut DkWeightOwners;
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
    fn dk_wan_sampler_create(
        backends: *const *const DkBackendHandle,
        count: usize,
        checkpoint: *const c_char,
    ) -> *mut c_void;
    fn dk_wan_text_encoder_create(
        backend: *const DkBackendHandle,
        checkpoint: *const c_char,
    ) -> *mut c_void;
    fn dk_wan_video_vae_create(
        backend: *const DkBackendHandle,
        checkpoint: *const c_char,
    ) -> *mut c_void;
    fn dk_flux_vae_park(vae: *mut DkVaeEngineHandle) -> usize;
    fn dk_block_graph_park(graph: *mut c_void) -> i32;
    fn dk_block_graph_destroy(graph: *mut c_void);
    fn dk_block_graph_num_resident(graph: *const c_void) -> usize;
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
        "dk_wan_sampler_create",
        load!(|g, b, p| dk_wan_sampler_create(&b, 1, p)),
    ),
    (
        "dk_wan_text_encoder_create",
        load!(|g, b, p| dk_wan_text_encoder_create(b, p)),
    ),
    (
        "dk_wan_video_vae_create",
        load!(|g, b, p| dk_wan_video_vae_create(b, p)),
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
    (
        "dk_managed_qwen_image_sampler_create",
        load!(|g, b, p| dk_managed_qwen_image_sampler_create(g, &b, 1, p)),
    ),
    (
        "dk_managed_qwen_image_text_encoder_create",
        load!(|g, b, p| dk_managed_qwen_image_text_encoder_create(g, b, p)),
    ),
    (
        "dk_managed_wan_sampler_create",
        load!(|g, b, p| dk_managed_wan_sampler_create(g, &b, 1, p)),
    ),
    (
        "dk_managed_wan_text_encoder_create",
        load!(|g, b, p| dk_managed_wan_text_encoder_create(g, b, p)),
    ),
    (
        "dk_managed_wan_video_vae_create",
        load!(|g, b, p| dk_managed_wan_video_vae_create(g, b, p)),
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

/// One export that adds weights to an engine already loaded, called with no engine and
/// the path or hooks it would read.
type Adds = fn(*const c_char) -> i32;

/// Exports that read adapter or motion files, or the engine's own checkpoint again, onto
/// the backend of an engine that was loaded without a grant. They are handed no backend
/// to claim and take no grant. No
/// engine of these families loads from a checkpoint small enough to write here, so each
/// is called with no engine: what is seen is whether it asks about an open call before it
/// looks at anything it was given.
const ADDS_TO_A_LOADED_ENGINE: &[(&str, Adds)] = &[
    ("dk_h3_attach_adapter_hooks", |hooks| unsafe {
        dk_h3_attach_adapter_hooks(std::ptr::null_mut(), hooks, std::ptr::null_mut())
    }),
    ("dk_h3_set_static_lora_merge", |hooks| unsafe {
        dk_h3_set_static_lora_merge(
            std::ptr::null_mut(),
            c("merged").as_ptr(),
            hooks,
            std::ptr::null_mut(),
        )
    }),
    // Takes no path: the engine reads the weights it merged over from its checkpoint.
    ("dk_h3_clear_static_lora_merge", |_| unsafe {
        dk_h3_clear_static_lora_merge(std::ptr::null_mut())
    }),
    ("dk_unet_attach_adapter_hooks", |hooks| unsafe {
        dk_unet_attach_adapter_hooks(std::ptr::null_mut(), hooks, std::ptr::null_mut())
    }),
    ("dk_flux_attach_adapter_hooks", |hooks| unsafe {
        dk_flux_attach_adapter_hooks(std::ptr::null_mut(), hooks, std::ptr::null_mut())
    }),
    ("dk_wan_attach_adapter_hooks", |hooks| unsafe {
        dk_wan_attach_adapter_hooks(std::ptr::null_mut(), hooks, std::ptr::null_mut())
    }),
    ("dk_unet_attach_animatediff", |path| unsafe {
        dk_unet_attach_animatediff(
            std::ptr::null_mut(),
            path,
            16,
            1.0,
            1.0,
            0,
            0,
            0,
            std::ptr::null(),
            std::ptr::null(),
            0,
        )
    }),
];

/// Exports that open weights and cannot be called here, with the reason.
const NOT_CALLED: &[(&str, &str)] = &[];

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

/// Gives the call of `grant` the device behind `backend` with a limit of `budget` bytes.
/// The export answers a refusal with `usize::MAX` and a limit the device's memory does
/// not fit in with `0`, so a test that goes on has seen neither.
unsafe fn assign(grant: u64, backend: *const DkBackendHandle, budget: usize) {
    let limit = dk_managed_grant_assign_device(grant, backend, budget);
    assert!(
        limit != 0 && limit != usize::MAX,
        "the call was not given its device: {}",
        last_error()
    );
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
    assign(grant, backend, GRANTED);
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
    let limit = dk_managed_grant_assign_device(live, backend, GRANTED);
    if limit == 0 || limit == usize::MAX {
        // A load that authorized nothing still claimed the backend for loads without a
        // grant, so no call can be given it.
        reached.push(format!(
            "left its backend unfit to be given to a call: {}",
            last_error()
        ));
        dk_managed_grant_close(live);
        dk_backend_destroy(backend);
        return reached;
    }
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
    // Having loaded as a load without a grant does, it has claimed the backend, which
    // no call can be given afterwards.
    assert!(
        reached
            .iter()
            .any(|what| what.starts_with("left its backend unfit to be given to a call")),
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

/// An export that adds weights to an engine loaded without a grant reads its files onto
/// that engine's backend under no grant, so while a managed call is open in the process
/// it is refused for the call, as a load without a grant is: with the grant opened and
/// given nothing yet, and with a device assigned. Before the call and after it, the same
/// calls are not refused for a call; they get as far as the engine they were not given.
#[test]
fn nothing_is_added_without_a_grant_to_a_loaded_engine_while_a_call_is_open() {
    let _device = dinkster_hal::device_test_guard();
    let files = Files::new("adds");
    let present = c(files.present.to_str().unwrap());
    let mut wrong = Vec::new();
    // What each export says, and whether that is a refusal for the open call.
    let mut asked = |when: &str, open: bool| {
        for (name, add) in ADDS_TO_A_LOADED_ENGINE {
            let status = add(present.as_ptr());
            let said = if status == 0 {
                String::new()
            } else {
                last_error()
            };
            let for_the_call = said.contains("grant");
            if open && !for_the_call {
                wrong.push(format!(
                    "{name} {when} was not refused for the call: status {status}, `{said}`"
                ));
            }
            if !open && for_the_call {
                wrong.push(format!("{name} {when} was refused for a call: `{said}`"));
            }
        }
    };
    unsafe {
        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        asked("before any call", false);
        let grant = open_grant();
        asked("beside a call that was given no device yet", true);
        let limit = dk_managed_grant_assign_device(grant, backend, GRANTED);
        asked("beside a call on its device", true);
        dk_managed_grant_close(grant);
        asked("after the call closed", false);
        dk_backend_destroy(backend);
        assert!(
            limit != 0 && limit != usize::MAX,
            "the call was not given its device"
        );
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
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
        assign(grant, backend, GRANTED);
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
            assign(grant, backend, GRANTED);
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
    decode_to(handle, 64)
}

/// `decode` on the decoder `support::write_tiny_autoencoder_kl` writes, whose image is
/// the size of its latent.
unsafe fn decode_tiny(handle: *mut DkVaeEngineHandle) -> Result<Vec<f32>, String> {
    decode_to(handle, 8)
}

/// Decodes a fixed 8 by 8 latent on `handle` to an image of `side` pixels a side.
unsafe fn decode_to(handle: *mut DkVaeEngineHandle, side: usize) -> Result<Vec<f32>, String> {
    let channels = dk_vae_z_channels(handle);
    let latent: Vec<f32> = (0..channels * 64)
        .map(|i| ((i % 17) as f32 - 8.0) / 8.0)
        .collect();
    let mut image = vec![f32::NAN; 3 * side * side];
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

/// `handle` for one call under `grant`: the grant is bound to it on this thread, as every
/// managed call binds before it runs. A binding starts one call, so each decode a call
/// makes takes the handle from here. What the bind said when it was refused.
unsafe fn under(
    grant: u64,
    handle: *mut DkVaeEngineHandle,
) -> Result<*mut DkVaeEngineHandle, String> {
    match dk_managed_vae_engine_bind(grant, handle) {
        0 => Ok(handle),
        _ => Err(last_error()),
    }
}

/// A handle on each device the worker can open a backend on beside the one its call was
/// given: the call's own device again, and a second GPU where there is one.
unsafe fn opened_afresh(
    assigned: *const DkBackendHandle,
) -> Vec<(&'static str, *mut DkBackendHandle)> {
    let mut fresh = vec![(
        "a backend opened afresh on the call's device",
        dk_backend_create(BUDGET),
    )];
    if (*assigned).backend.kind() == BackendKind::Cuda && dk_cuda_visible_device_count() >= 2 {
        let other = (0..2)
            .find(|&ordinal| ordinal != (*assigned).backend.device_ordinal())
            .unwrap();
        fresh.push((
            "a backend opened on a GPU the call was not given",
            dk_backend_create_on_device(other, BUDGET),
        ));
    }
    for (which, backend) in &fresh {
        assert!(!backend.is_null(), "{which}: {}", last_error());
    }
    fresh
}

/// Managed execution covers the worker and every backend it opens, not the handle its
/// call began with. While a call is open, a backend the worker opens afresh, on the
/// call's device or on another, loads nothing without a grant, through any export, and
/// nothing under the call's grant either, which was not assigned it. A refusal takes
/// nothing and leaves the fresh backend outside managed execution. The call goes on
/// loading and decoding on its own device, and a caller that never opened a grant loaded
/// the same decoder through the direct export before the call began.
#[test]
fn a_backend_opened_afresh_in_a_managed_worker_loads_nothing_past_the_calls_grants() {
    let _device = dinkster_hal::device_test_guard();
    let files = Files::new("opened-afresh");
    let path = support::write_tiny_autoencoder_kl("opened-afresh");
    let checkpoint = c(path.to_str().unwrap());
    let mut got_past = Vec::new();
    unsafe {
        // Before any call is open the direct export serves its caller.
        let standalone = dk_backend_create(BUDGET);
        assert!(!standalone.is_null(), "{}", last_error());
        let direct = dk_vae_engine_create(standalone, checkpoint.as_ptr());
        assert!(!direct.is_null(), "a direct caller: {}", last_error());
        let image = decode_tiny(direct).unwrap_or_else(|error| panic!("a direct caller: {error}"));
        dk_vae_engine_destroy(direct);
        dk_backend_destroy(standalone);

        let assigned = dk_backend_create(BUDGET);
        assert!(!assigned.is_null(), "{}", last_error());
        let grant = open_grant_for_decoder(path.to_str().unwrap());
        assign(grant, assigned, GRANTED);
        for (which, fresh) in opened_afresh(assigned) {
            let device = &(*fresh).backend;
            let held = || {
                (
                    device.pool().stats().held_bytes(),
                    HostRamPool::global().held_bytes(),
                )
            };
            // Every load that takes no grant, judged by whether it got to its checkpoint.
            for (name, load) in loads_without_a_grant(fresh) {
                let outcome = outcome(load, 0, fresh, &files);
                if outcome.read_its_checkpoint() {
                    got_past.push(format!(
                        "{name} read its checkpoint on {which}: {}",
                        outcome.said[1]
                    ));
                }
                if outcome.took_memory {
                    got_past.push(format!("{name} took memory on {which}"));
                }
            }
            // And with a decoder that would load: without a grant, then under the call's
            // grant, which this backend was not assigned to.
            let before = held();
            for managed in [false, true] {
                // One at a time: each load's error is read before the next sets its own.
                let (how, names, handle) = if managed {
                    (
                        "under the call's grant, which was not assigned it",
                        "assigned",
                        dk_managed_vae_engine_create(grant, fresh, checkpoint.as_ptr()),
                    )
                } else {
                    (
                        "without a grant",
                        "grant",
                        dk_vae_engine_create(fresh, checkpoint.as_ptr()),
                    )
                };
                if handle.is_null() {
                    let refused = last_error();
                    if !refused.contains(names) {
                        got_past.push(format!(
                            "the decoder {how} on {which} failed otherwise: {refused}"
                        ));
                    }
                } else {
                    got_past.push(format!("the decoder loaded {how} on {which}"));
                    dk_vae_engine_destroy(handle);
                }
                if held() != before {
                    got_past.push(format!("the decoder {how} took memory on {which}"));
                }
            }
            if device.is_managed() {
                got_past.push(format!(
                    "a refused load put {which} under managed execution"
                ));
            }
            dk_backend_destroy(fresh);
        }

        // None of it touched the call: it loads and decodes on the device it was given.
        let handle = dk_managed_vae_engine_create(grant, assigned, checkpoint.as_ptr());
        let own = (!handle.is_null())
            .then(|| under(grant, handle).and_then(|handle| decode_tiny(handle)))
            .unwrap_or_else(|| Err(last_error()));
        if !handle.is_null() {
            dk_vae_engine_destroy(handle);
        }
        dk_managed_grant_close(grant);
        dk_backend_destroy(assigned);
        assert_eq!(own, Ok(image), "the call on its own device");
    }
    support::remove(&path);
    assert!(got_past.is_empty(), "{got_past:#?}");
}

/// A load of the decoder at `checkpoint` without a grant on `backend` and one decode on
/// it: the image, or what the load said and whether the refusal took memory.
unsafe fn loaded_without_a_grant(
    backend: *const DkBackendHandle,
    checkpoint: &CStr,
) -> Result<Vec<f32>, (String, bool)> {
    let device = &(*backend).backend;
    let held = || {
        (
            device.pool().stats().held_bytes(),
            HostRamPool::global().held_bytes(),
        )
    };
    let before = held();
    let handle = dk_vae_engine_create(backend, checkpoint.as_ptr());
    if handle.is_null() {
        let said = last_error();
        return Err((said, held() != before));
    }
    let image = decode_tiny(handle);
    dk_vae_engine_destroy(handle);
    image.map_err(|said| (said, false))
}

/// Between calls, with no grant open in the process, the exports that take no grant load
/// for their caller on a backend no grant was ever given. That is the whole of the direct
/// path. A backend a grant was given stays under managed execution after the grant closed
/// and loads nothing without one, and a backend that loaded without a grant is given to
/// no grant afterwards. A call that is open is open: a grant that was opened and given
/// nothing yet, or one left open by a thread that has ended, stops a load without a grant
/// on every backend, takes nothing for the refusal and leaves the backend free to load
/// once the grant has closed. Of two calls that overlap, the one that closes first ends
/// nothing: the process is under managed execution until the last grant has closed.
#[test]
fn between_calls_a_load_without_a_grant_runs_only_on_a_backend_no_grant_was_given() {
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("between-calls");
    let checkpoint = c(path.to_str().unwrap());
    let mut wrong = Vec::new();
    unsafe {
        // A managed call runs and ends.
        let managed = dk_backend_create(BUDGET);
        assert!(!managed.is_null(), "{}", last_error());
        let grant = open_grant_for_decoder(path.to_str().unwrap());
        let assigned = dk_managed_grant_assign_device(grant, managed, GRANTED);
        let handle = dk_managed_vae_engine_create(grant, managed, checkpoint.as_ptr());
        let image = (!handle.is_null())
            .then(|| under(grant, handle).and_then(|handle| decode_tiny(handle)))
            .unwrap_or_else(|| Err(last_error()));
        if !handle.is_null() {
            dk_vae_engine_destroy(handle);
        }
        dk_managed_grant_close(grant);
        assert!(
            assigned != 0 && assigned != usize::MAX,
            "the managed call was not given its device"
        );
        let image = image.unwrap_or_else(|error| panic!("the managed call: {error}"));
        assert!(
            !dinkster_hal::managed_call_open(),
            "a call is open after the only grant closed"
        );

        // What went wrong with a load that has to run, and with one that has to be refused.
        let ran = |backend: *const DkBackendHandle, when: &str| -> Vec<String> {
            let mut wrong = Vec::new();
            match loaded_without_a_grant(backend, &checkpoint) {
                Ok(direct) if direct == image => {}
                Ok(_) => wrong.push(format!("{when}: decoded otherwise than the managed call")),
                Err((said, _)) => wrong.push(format!("{when}: refused: {said}")),
            }
            if (*backend).backend.is_managed() {
                wrong.push(format!(
                    "{when}: the load put its backend under managed execution"
                ));
            }
            wrong
        };
        let refused = |backend: *const DkBackendHandle, when: &str| -> Vec<String> {
            let mut wrong = Vec::new();
            match loaded_without_a_grant(backend, &checkpoint) {
                Ok(_) => wrong.push(format!("{when}: a load without a grant ran")),
                Err((said, took_memory)) => {
                    if !said.contains("grant") {
                        wrong.push(format!("{when}: failed otherwise: {said}"));
                    }
                    if took_memory {
                        wrong.push(format!("{when}: the refused load took memory"));
                    }
                }
            }
            wrong
        };

        // Between calls, on a backend no grant was given.
        let fresh = dk_backend_create(BUDGET);
        assert!(!fresh.is_null(), "{}", last_error());
        wrong.extend(ran(fresh, "between calls on a backend opened afresh"));
        wrong.extend(ran(fresh, "between calls on that backend again"));
        // Between calls still, on the backend the closed grant was given.
        wrong.extend(refused(
            managed,
            "between calls on a backend a closed grant was given",
        ));

        // A backend that loaded without a grant is given to no grant afterwards.
        let next = open_grant_for_decoder(path.to_str().unwrap());
        let given = dk_managed_grant_assign_device(next, fresh, GRANTED);
        let said = last_error();
        dk_managed_grant_close(next);
        if given != usize::MAX {
            wrong.push("a backend that loaded without a grant was given to a grant".into());
        } else if !said.contains("grant") {
            wrong.push(format!(
                "giving a grant a backend that loaded without one failed otherwise: {said}"
            ));
        }

        // A call that is open and was given nothing yet, and one whose thread has ended.
        let (second, third) = (dk_backend_create(BUDGET), dk_backend_create(BUDGET));
        assert!(!second.is_null() && !third.is_null(), "{}", last_error());
        let pending = open_grant_for_decoder(path.to_str().unwrap());
        let mut while_open = refused(
            second,
            "on a backend opened afresh while a call is open that was given nothing",
        );
        while_open.extend(refused(
            fresh,
            "on a backend that loaded between calls while a call is open",
        ));
        if (*second).backend.is_managed() {
            while_open.push("a refused load put its backend under managed execution".into());
        }
        dk_managed_grant_close(pending);
        wrong.extend(while_open);
        let stale = {
            let path = path.to_str().unwrap().to_string();
            std::thread::spawn(move || open_grant_for_decoder(&path))
                .join()
                .unwrap()
        };
        let while_open = refused(
            third,
            "on a backend opened afresh while a call is open whose thread has ended",
        );
        dk_managed_grant_close(stale);
        wrong.extend(while_open);
        if dinkster_hal::managed_call_open() {
            wrong.push("a call is open after every grant closed".into());
        }
        // The refusals left both backends free to load once no call was open.
        wrong.extend(ran(second, "after the call that was given nothing closed"));
        wrong.extend(ran(third, "after the call whose thread had ended closed"));

        // Two calls that overlap: the process is under managed execution from the first
        // grant's opening until the last one has closed, whichever closes first.
        let (first, last) = (
            open_grant_for_decoder(path.to_str().unwrap()),
            open_grant_for_decoder(path.to_str().unwrap()),
        );
        let mut overlapping = refused(second, "while two calls are open");
        dk_managed_grant_close(first);
        overlapping.extend(refused(
            second,
            "after the first of two calls closed, with the other open",
        ));
        dk_managed_grant_close(last);
        wrong.extend(overlapping);
        wrong.extend(ran(second, "after the last of two calls closed"));

        for backend in [managed, fresh, second, third] {
            dk_backend_destroy(backend);
        }
    }
    support::remove(&path);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// What went wrong with a decoder loaded without a grant, between calls, when a managed
/// call opened in the process beside it. The handles are the direct caller's: they decode
/// before the call and after it. While the call is open a new decode on it is refused as
/// a load without a grant is, since it would run on memory the call's admission never
/// counted, and the refusal takes none, even for a moment. Reading the handle and
/// freeing another like it are not refused, and the handle is as it was once the call
/// has closed. `budget` is the limit of each backend and `decode` decodes one latent.
unsafe fn used_beside_an_open_call(
    checkpoint: &CStr,
    budget: usize,
    decode: unsafe fn(*mut DkVaeEngineHandle) -> Result<Vec<f32>, String>,
) -> Vec<String> {
    let mut wrong = Vec::new();
    let (own, call) = (dk_backend_create(budget), dk_backend_create(budget));
    assert!(!own.is_null() && !call.is_null(), "{}", last_error());
    let direct = dk_vae_engine_create(own, checkpoint.as_ptr());
    assert!(!direct.is_null(), "a direct caller: {}", last_error());
    let spare = dk_vae_engine_create(own, checkpoint.as_ptr());
    assert!(!spare.is_null(), "a direct caller: {}", last_error());
    // The caller decodes with one of its handles before the call. The other has yet to
    // run, so its first decode is the one that puts its weights on the device.
    let image = decode(spare).unwrap_or_else(|error| panic!("a direct caller: {error}"));
    let channels = dk_vae_z_channels(direct);
    let device = &(*own).backend;
    let held = || {
        (
            device.allocated_vram_bytes(),
            HostRamPool::global().held_bytes(),
        )
    };

    let grant = open_grant();
    let limit = dk_managed_grant_assign_device(grant, call, GRANTED);
    HostRamPool::global().reset_stats();
    device.reset_peak_stats();
    let before = held();
    match decode(direct) {
        Ok(_) => wrong.push(format!(
            "a decode on a handle loaded without a grant ran beside an open call, with peaks \
             of {} device and {} host bytes over the {before:?} held before it",
            device.peak_vram_bytes(),
            HostRamPool::global().stats().peak_held_host_bytes
        )),
        Err(said) => {
            if !said.contains("grant") {
                wrong.push(format!(
                    "the decode beside an open call failed otherwise: {said}"
                ));
            }
            let peaks = (
                device.peak_vram_bytes(),
                HostRamPool::global().stats().peak_held_host_bytes,
            );
            if held() != before || peaks != before {
                wrong.push(format!(
                    "the decode refused beside an open call took memory: {before:?} held \
                     before, {:?} after, peaks of {peaks:?}",
                    held()
                ));
            }
        }
    }
    // Reading the handle and freeing one are not uses that take memory.
    if dk_vae_z_channels(direct) != channels {
        wrong.push("the handle could not be read beside an open call".into());
    }
    let with_spare = held();
    dk_vae_engine_destroy(spare);
    if held().0 > with_spare.0 || held().1 > with_spare.1 {
        wrong.push("freeing a handle beside an open call took memory".into());
    }
    dk_managed_grant_close(grant);
    if limit == 0 || limit == usize::MAX {
        wrong.push("the call was not given its device".into());
    }

    // The call is over: the handle serves its caller as before.
    match decode(direct) {
        Ok(after) if after == image => {}
        Ok(_) => wrong.push("after the call closed the handle decoded otherwise".into()),
        Err(said) => wrong.push(format!(
            "after the call closed the handle was refused: {said}"
        )),
    }
    if device.is_managed() {
        wrong.push("the direct caller's backend came under managed execution".into());
    }
    dk_vae_engine_destroy(direct);
    dk_backend_destroy(own);
    dk_backend_destroy(call);
    wrong
}

#[test]
fn a_handle_loaded_without_a_grant_is_not_used_anew_while_a_call_is_open() {
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("used-beside");
    let checkpoint = c(path.to_str().unwrap());
    let wrong = unsafe { used_beside_an_open_call(&checkpoint, BUDGET, decode_tiny) };
    support::remove(&path);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The same with a Flux autoencoder, whose decode takes memory by the hundred megabytes.
#[test]
#[ignore = "needs DINKSTER_FLUX_VAE, the path of a Flux autoencoder checkpoint, and the CPU device"]
fn a_real_decoder_loaded_without_a_grant_is_not_used_anew_while_a_call_is_open() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_FLUX_VAE").expect("DINKSTER_FLUX_VAE names the checkpoint");
    let wrong = unsafe { used_beside_an_open_call(&c(&path), 4 << 30, decode) };
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A model loaded without a grant, as the park controls take it: how a handle is loaded,
/// run for an output two runs are compared by, parked for the device bytes it gave back
/// or what it said in refusing, and freed.
struct Direct<'a> {
    load: &'a dyn Fn(*const DkBackendHandle) -> *mut c_void,
    run: &'a dyn Fn(*mut c_void) -> Result<Vec<f32>, String>,
    park: &'a dyn Fn(*mut c_void) -> Result<usize, String>,
    destroy: &'a dyn Fn(*mut c_void),
}

/// Writes down one park for whoever reads the run: how it ended, and what the device and
/// the host held before and after it, in bytes, with the most the host held during it
/// over what it held before. A test passes or fails by its checks, not by this.
fn note_park(
    what: &str,
    ended: &dyn std::fmt::Debug,
    before: (usize, usize),
    after: (usize, usize),
    took: usize,
) {
    eprintln!(
        "PARK {what}: ended {ended:?}; device {} -> {} ({} left it); host {} -> {}, \
         {took} over at the most",
        before.0,
        after.0,
        before.0.saturating_sub(after.0),
        before.1,
        after.1
    );
}

/// What a model is parked from, and whether the host pool was first asked for all it can
/// give back, as an application asks it when memory runs short. Weights the host still
/// holds a copy of leave the device without a copy being made. Weights whose host copy
/// was given up are on the device alone, and parking them makes the copy again where
/// the device does not compute in host memory.
const PARKED_FROM: [(&str, bool); 3] = [
    ("a first park", false),
    ("a park after the model ran again", false),
    ("a park once the host gave up its copy of the weights", true),
];

/// What went wrong with parks on a model loaded without a grant when a managed call
/// opened in the process beside it. Between calls a park serves its caller from each
/// state of `PARKED_FROM`: the device holds less afterwards, the handle gives the same
/// output when it runs again, and what the park took from the host pool is measured.
/// While a call is open, a park the direct caller starts takes no host memory, at its
/// end or for a moment, since no admission counted it. Either it is refused for the
/// call before it gave anything back, so that the device and the host hold what they
/// held, or it only gives memory back. Once the call has closed every handle is parked
/// again as it stands, which takes off whatever a park beside the call left on the
/// device, then runs as before, parks and runs again. `budget` is the limit of each
/// backend, `open` opens the call's grant and `own` is what the call does on its device
/// beside the direct caller, with what went wrong in it.
unsafe fn parked_beside_an_open_call(
    model: &Direct,
    budget: usize,
    open: &dyn Fn() -> u64,
    own: &dyn Fn(u64, *const DkBackendHandle) -> Vec<String>,
) -> Vec<String> {
    let mut wrong = Vec::new();
    let (direct, call) = (dk_backend_create(budget), dk_backend_create(budget));
    assert!(!direct.is_null() && !call.is_null(), "{}", last_error());
    let device = &(*direct).backend;
    let held = || {
        (
            device.allocated_vram_bytes(),
            HostRamPool::global().held_bytes(),
        )
    };
    // A park from the state `gave_up` names: how it ended, what the device and the host
    // held before and after it, and the most the host held during it over what it held
    // before.
    let park = |handle: *mut c_void, gave_up: bool| {
        if gave_up {
            dk_host_ram_pool_release(usize::MAX);
        }
        HostRamPool::global().reset_stats();
        let before = held();
        let ended = (model.park)(handle);
        let after = held();
        let most = HostRamPool::global().stats().peak_held_host_bytes;
        (
            ended,
            before,
            after,
            most.max(after.1).saturating_sub(before.1),
        )
    };
    // A handle whose weights are on the device, and what it gives when it runs.
    let load = || {
        let handle = (model.load)(direct);
        assert!(!handle.is_null(), "a direct caller: {}", last_error());
        let output = (model.run)(handle).unwrap_or_else(|e| panic!("a direct caller: {e}"));
        (handle, output)
    };

    // Between calls one handle is parked from each state in turn.
    let (alone, output) = load();
    let mut took_alone = [0usize; PARKED_FROM.len()];
    for ((which, gave_up), took_alone) in PARKED_FROM.into_iter().zip(&mut took_alone) {
        let (ended, before, after, took) = park(alone, gave_up);
        note_park(
            &format!("between calls, {which}"),
            &ended,
            before,
            after,
            took,
        );
        match ended {
            Ok(_) if after.0 < before.0 => {}
            Ok(freed) => wrong.push(format!(
                "between calls {which} reported {freed} bytes freed and left the device \
                 holding {} of {}",
                after.0, before.0
            )),
            Err(said) => wrong.push(format!("between calls {which} was refused: {said}")),
        }
        *took_alone = took;
        if (model.run)(alone).as_ref() != Ok(&output) {
            wrong.push(format!(
                "between calls the model ran otherwise after {which}"
            ));
        }
    }
    // A handle for each state: the one that parked and ran again between two that have
    // only run.
    let handles = [load().0, alone, load().0];

    let grant = open();
    assign(grant, call, GRANTED);
    wrong.extend(own(grant, call));
    for (((which, gave_up), handle), took_alone) in
        PARKED_FROM.into_iter().zip(handles).zip(took_alone)
    {
        let (ended, before, after, took) = park(handle, gave_up);
        note_park(
            &format!("beside an open call, {which}"),
            &ended,
            before,
            after,
            took,
        );
        match ended {
            Err(said) => {
                if !said.contains("grant") && !said.contains("managed call") {
                    wrong.push(format!(
                        "{which} beside an open call failed otherwise: {said}"
                    ));
                }
                if after != before || took != 0 {
                    wrong.push(format!(
                        "{which} refused beside an open call changed memory: the device \
                         and the host held {before:?} before and {after:?} after, with \
                         {took} host bytes taken at the most"
                    ));
                }
            }
            Ok(freed) => {
                if took != 0 || after.0 > before.0 {
                    wrong.push(format!(
                        "{which} on a model loaded without a grant ran beside an open \
                         call and took {took} host bytes ({took_alone} between calls): it \
                         reported {freed} device bytes freed, and the device and the host \
                         held {before:?} before and {after:?} after"
                    ));
                }
            }
        }
    }
    dk_managed_grant_close(grant);

    // The call is over. A park beside it may have left weights on the device with its
    // model parked all the same, so each model is parked again as it stands, with no
    // run in between, and that park takes off what stayed.
    for ((which, _), handle) in PARKED_FROM.into_iter().zip(handles) {
        let (ended, before, after, took) = park(handle, false);
        note_park(
            &format!("again after the call closed, with no run in between, the model of {which}"),
            &ended,
            before,
            after,
            took,
        );
        if let Err(said) = ended {
            wrong.push(format!(
                "after the call closed a second park of the model of {which}, with no run \
                 in between, was refused: {said}"
            ));
        }
    }
    let parked_again = device.allocated_vram_bytes();

    // Each handle serves its caller as before, and parks.
    for ((which, _), handle) in PARKED_FROM.into_iter().zip(handles) {
        match (model.run)(handle) {
            Ok(after) if after == output => {}
            Ok(_) => wrong.push(format!(
                "after the call closed the model of {which} ran otherwise"
            )),
            Err(said) => wrong.push(format!(
                "after the call closed the model of {which} was refused: {said}"
            )),
        }
        let (ended, before, after, took) = park(handle, false);
        note_park(
            &format!("afresh after the call closed, once it ran again, the model of {which}"),
            &ended,
            before,
            after,
            took,
        );
        if let Err(said) = ended {
            wrong.push(format!(
                "after the call closed a park of the model of {which} was refused: {said}"
            ));
        }
    }
    // Every model has now run and parked with no call open. The parks made straight
    // after the call left the device no more than these do.
    let parked_afresh = device.allocated_vram_bytes();
    eprintln!(
        "PARK the device held {parked_again} bytes with every model parked again straight \
         after the call, and {parked_afresh} with every model parked afresh"
    );
    if parked_again > parked_afresh {
        wrong.push(format!(
            "after the call closed, parks with no run in between left the device holding \
             {parked_again} bytes, and {parked_afresh} once every model had run and parked \
             again: a park did not take off what an earlier park left"
        ));
    }
    for ((which, _), handle) in PARKED_FROM.into_iter().zip(handles) {
        if (model.run)(handle).as_ref() != Ok(&output) {
            wrong.push(format!(
                "after the call closed and a park the model of {which} ran otherwise"
            ));
        }
        (model.destroy)(handle);
    }
    if device.is_managed() {
        wrong.push("the direct caller's backend came under managed execution".into());
    }
    dk_backend_destroy(direct);
    dk_backend_destroy(call);
    wrong
}

/// `parked_beside_an_open_call` for the decoder at `path`, whose park export takes
/// handles of managed loads too. The call loads the decoder under its grant, decodes,
/// gives the memory of its own decoder back, which no rule stops, and decodes again.
unsafe fn decoder_parked_beside_an_open_call(
    path: &str,
    budget: usize,
    decode: unsafe fn(*mut DkVaeEngineHandle) -> Result<Vec<f32>, String>,
) -> Vec<String> {
    let checkpoint = c(path);
    let park = |handle: *mut c_void| match dk_flux_vae_park(handle.cast()) {
        usize::MAX => Err(last_error()),
        freed => Ok(freed),
    };
    let own = |grant: u64, call: *const DkBackendHandle| {
        let mut wrong = Vec::new();
        let managed = dk_managed_vae_engine_create(grant, call, checkpoint.as_ptr());
        assert!(
            !managed.is_null(),
            "under the call's grant: {}",
            last_error()
        );
        let device = &(*call).backend;
        let image = under(grant, managed).and_then(|managed| decode(managed));
        let loaded = device.allocated_vram_bytes();
        match park(managed.cast()) {
            Ok(_) if device.allocated_vram_bytes() < loaded => {}
            Ok(freed) => wrong.push(format!(
                "the call's park of its own decoder reported {freed} bytes freed and \
                 left its device holding {} of {loaded}",
                device.allocated_vram_bytes()
            )),
            Err(said) => wrong.push(format!(
                "the call's park of its own decoder was refused: {said}"
            )),
        }
        let again = under(grant, managed).and_then(|managed| decode(managed));
        if image.is_err() || again != image {
            wrong.push(format!(
                "the call's decoder gave {:?} and, after its park, {:?}",
                image.as_ref().map(Vec::len),
                again.as_ref().map(Vec::len)
            ));
        }
        dk_vae_engine_destroy(managed);
        wrong
    };
    parked_beside_an_open_call(
        &Direct {
            load: &|backend| dk_vae_engine_create(backend, checkpoint.as_ptr()).cast(),
            run: &|handle| decode(handle.cast()),
            park: &park,
            destroy: &|handle| dk_vae_engine_destroy(handle.cast()),
        },
        budget,
        &|| open_grant_for_decoder(path),
        &own,
    )
}

#[test]
fn no_park_on_a_decoder_loaded_without_a_grant_takes_host_memory_while_a_call_is_open() {
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("parked-beside");
    let wrong =
        unsafe { decoder_parked_beside_an_open_call(path.to_str().unwrap(), BUDGET, decode_tiny) };
    support::remove(&path);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The same with a Flux autoencoder, whose host copy is 160 MiB.
#[test]
#[ignore = "needs DINKSTER_FLUX_VAE, the path of a Flux autoencoder checkpoint"]
fn no_park_on_a_real_decoder_loaded_without_a_grant_takes_host_memory_while_a_call_is_open() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_FLUX_VAE").expect("DINKSTER_FLUX_VAE names the checkpoint");
    let wrong = unsafe { decoder_parked_beside_an_open_call(&path, 4 << 30, decode) };
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The same for a park export that only takes engines loaded without a grant, with a
/// CLIP text encoder. The call beside it is given its device and loads nothing.
#[test]
#[ignore = "needs DINKSTER_CLIP_L, the path of a CLIP-L text encoder checkpoint"]
fn no_park_on_a_text_encoder_loaded_without_a_grant_takes_host_memory_while_a_call_is_open() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_CLIP_L").expect("DINKSTER_CLIP_L names the checkpoint");
    let checkpoint = c(&path);
    let wrong = unsafe {
        let encode = |handle: *mut c_void| {
            let handle: *mut DkClipTextEngineHandle = handle.cast();
            // The start token, a few words, and the end token to the full length.
            let mut ids = [49407u32; 77];
            ids[..4].copy_from_slice(&[49406, 320, 1125, 539]);
            let mut pooled = vec![f32::NAN; dk_clip_text_hidden_size(handle)];
            let status = dk_clip_text_encode_ids(
                handle,
                ids.as_ptr(),
                1,
                ids.len(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                pooled.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if status != 0 {
                return Err(last_error());
            }
            assert!(
                pooled.iter().all(|v| v.is_finite()),
                "the encoder left its output unwritten"
            );
            Ok(pooled)
        };
        parked_beside_an_open_call(
            &Direct {
                load: &|backend| dk_clip_text_engine_create(backend, checkpoint.as_ptr()).cast(),
                run: &encode,
                park: &|handle| {
                    let mut freed = 0;
                    match dk_clip_text_park_to_host(handle.cast(), &mut freed) {
                        0 => Ok(freed),
                        _ => Err(last_error()),
                    }
                },
                destroy: &|handle| dk_clip_text_engine_destroy(handle.cast()),
            },
            4 << 30,
            &open_grant,
            &|_, _| Vec::new(),
        )
    };
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Writes a block graph of four blocks, each one linear layer of 512 by 512 weights, to
/// a new file in the system's temporary directory: the checkpoint's path and the graph
/// `dk_block_graph_create` loads it with, which reserves the working memory of a run so
/// that the loaded engine holds a workspace beside its weights.
fn write_tiny_block_graph(name: &str) -> (PathBuf, CString) {
    const WIDTH: usize = 512;
    const BLOCKS: usize = 4;
    let mut header = String::from("{");
    let mut data = Vec::new();
    for block in 0..BLOCKS {
        let start = data.len();
        for i in 0..WIDTH * WIDTH {
            data.extend_from_slice(&(((i + block) % 13) as f32 / 130.0).to_le_bytes());
        }
        header += &format!(
            r#""blocks.{block}.proj.weight":{{"dtype":"F32","shape":[{WIDTH},{WIDTH}],"data_offsets":[{start},{}]}},"#,
            data.len()
        );
    }
    header.pop();
    header.push('}');
    // The data starts at a multiple of eight bytes, as writers of the format leave it.
    while (8 + header.len()) % 8 != 0 {
        header.push(' ');
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&data);
    let path = std::env::temp_dir().join(format!(
        "dinkster-tiny-graph-{}-{name}.safetensors",
        std::process::id()
    ));
    std::fs::write(&path, file).unwrap();
    let graph = c(&format!(
        r#"{{"tensors": {{"x": {{"width": {WIDTH}, "seq": "S"}}, "y": {{"width": {WIDTH}, "seq": "S"}}}}, "inputs": ["x"], "outputs": ["y"], "num_blocks": {BLOCKS}, "block": [{{"op": "linear", "x": "x", "out": "y", "weights": ["blocks.{{i}}.proj"]}}], "reserve": {{"batch": 1, "seqs": {{"S": 256}}}}}}"#
    ));
    (path, graph)
}

/// A park that is refused beside an open call is refused whole. A block graph loaded
/// without a grant holds a workspace, the weights of its stem and head and the weights
/// of its blocks, and its park gives them back one after another. Beside an open call
/// the park takes no host memory, and when it is refused for the call it has given
/// nothing back first: the device and the host hold what they held and the same blocks
/// are resident. That is held for a graph as it was loaded and for one whose host copy
/// the pool gave up. Between calls a graph in either state parks, and the graph that
/// was refused parks once the call has closed and gives back all it held.
#[test]
fn a_park_refused_beside_an_open_call_has_given_nothing_back() {
    let wrong = block_graph_off_its_device_beside_an_open_call("refused-whole", Leaves::ByItsPark);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// How a block graph loaded without a grant comes off its device: by its own park
/// export, or by a pass on the same backend that is short of memory and asks the models
/// idle beside it to give way, in part where a part is enough
/// (`CudaBackend::reclaim_vram`, as an allocation that was refused asks). A pass that
/// began before a managed call opened is left to finish, so it can ask beside the call.
#[derive(Clone, Copy, Debug)]
enum Leaves {
    ByItsPark,
    /// The pass is short of all the backend holds but so many bytes.
    ForARunningPassAllBut(usize),
}

/// Ruled 2026-12-24: a model that gives way in part copies nothing to the host that no
/// admission counted. A block graph gives way block by block. A pass on the direct
/// caller's backend that is short of all the backend holds but 2 MiB takes the graph's
/// idle workspace and then its blocks. Between calls the blocks leave, with a copy to
/// the host where the host had given its own up. Beside an open call that takes no
/// host memory, at the end or for a moment, whether the blocks leave or stay.
#[test]
fn no_block_graph_loaded_without_a_grant_that_gives_way_in_part_takes_host_memory_while_a_call_is_open(
) {
    let wrong = block_graph_off_its_device_beside_an_open_call(
        "gives-way-in-part",
        Leaves::ForARunningPassAllBut(2 << 20),
    );
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// What went wrong when a block graph loaded without a grant came off its device by
/// `way`, between calls and beside an open call, as it was loaded and once the host
/// pool gave up its copy; `name` names its checkpoint file.
fn block_graph_off_its_device_beside_an_open_call(name: &str, way: Leaves) -> Vec<String> {
    let _device = dinkster_hal::device_test_guard();
    let (path, graph) = write_tiny_block_graph(name);
    let checkpoint = c(path.to_str().unwrap());
    let mut wrong = Vec::new();
    let how = match way {
        Leaves::ByItsPark => "a park of".to_string(),
        Leaves::ForARunningPassAllBut(keep) => {
            format!("a pass short of all but {keep} bytes on the backend of")
        }
    };
    unsafe {
        for (state, gave_up) in [
            ("as it was loaded", false),
            ("once the host gave up its copy of the weights", true),
        ] {
            let (direct, call) = (dk_backend_create(BUDGET), dk_backend_create(BUDGET));
            assert!(!direct.is_null() && !call.is_null(), "{}", last_error());
            let device = &(*direct).backend;
            let held = || {
                (
                    device.allocated_vram_bytes(),
                    HostRamPool::global().held_bytes(),
                )
            };
            let unloaded = held().0;
            let load = || {
                let graph = dk_block_graph_create(direct, graph.as_ptr(), checkpoint.as_ptr());
                assert!(!graph.is_null(), "a direct caller: {}", last_error());
                graph
            };
            // How a park ended, what the device and the host held before and after it,
            // and the most the host held during it over what it held before.
            let leave = |graph: *mut c_void, way: Leaves| {
                if gave_up {
                    dk_host_ram_pool_release(usize::MAX);
                }
                HostRamPool::global().reset_stats();
                let before = held();
                let refused = match way {
                    Leaves::ByItsPark => (dk_block_graph_park(graph) != 0).then(last_error),
                    Leaves::ForARunningPassAllBut(keep) => {
                        let short = device.allocated_vram_bytes().saturating_sub(keep);
                        device.reclaim_vram(short, false);
                        None
                    }
                };
                let after = held();
                let most = HostRamPool::global().stats().peak_held_host_bytes;
                (
                    refused,
                    before,
                    after,
                    most.max(after.1).saturating_sub(before.1),
                )
            };

            // Between calls the park serves its caller.
            let alone = load();
            let (refused, before, after, took_alone) = leave(alone, way);
            note_park(
                &format!("between calls, {how} a graph {state}"),
                &refused,
                before,
                after,
                took_alone,
            );
            if let Some(said) = refused {
                wrong.push(format!(
                    "between calls {how} a graph {state} was refused: {said}"
                ));
            } else if after.0 >= before.0 {
                wrong.push(format!(
                    "between calls {how} a graph {state} left the device holding {} of {}",
                    after.0, before.0
                ));
            }
            dk_block_graph_destroy(alone);

            let beside = load();
            let resident = dk_block_graph_num_resident(beside);
            let grant = open_grant();
            assign(grant, call, GRANTED);
            let (refused, before, after, took) = leave(beside, way);
            let still_resident = dk_block_graph_num_resident(beside);
            note_park(
                &format!(
                    "beside an open call, {how} a graph {state}, {still_resident} of \
                     {resident} blocks resident afterwards"
                ),
                &refused,
                before,
                after,
                took,
            );
            dk_managed_grant_close(grant);
            match refused {
                Some(said) => {
                    if !said.contains("grant") && !said.contains("managed call") {
                        wrong.push(format!(
                            "{how} a graph {state} beside an open call failed otherwise: {said}"
                        ));
                    }
                    if after != before || took != 0 || still_resident != resident {
                        wrong.push(format!(
                            "{how} a graph {state} was refused beside an open call after it \
                             gave back {} device bytes: the device and the host held {before:?} \
                             before and {after:?} after, with {took} host bytes taken at the most \
                             and {still_resident} of {resident} blocks resident. It said: {said}",
                            before.0.saturating_sub(after.0)
                        ));
                    }
                }
                None => {
                    if took != 0 || after.0 > before.0 {
                        wrong.push(format!(
                            "{how} a graph {state} ran beside an open call and took {took} \
                             host bytes ({took_alone} between calls), with {before:?} held before \
                             and {after:?} after"
                        ));
                    }
                }
            }
            // The call is over: the graph parks, and gives back all it held.
            let (refused, before, after, took) = leave(beside, Leaves::ByItsPark);
            note_park(
                &format!(
                    "after the call closed, with no run in between, a park of a graph {state}, \
                     where the device held {unloaded} with nothing loaded"
                ),
                &refused,
                before,
                after,
                took,
            );
            if let Some(said) = refused {
                wrong.push(format!(
                    "after the call closed a park of a graph {state} was refused: {said}"
                ));
            } else if after.0 != unloaded {
                wrong.push(format!(
                    "after the call closed a park of a graph {state} left the device holding {} \
                     over the {unloaded} it held with nothing loaded",
                    after.0
                ));
            }
            dk_block_graph_destroy(beside);
            if device.is_managed() {
                wrong.push("the direct caller's backend came under managed execution".into());
            }
            dk_backend_destroy(direct);
            dk_backend_destroy(call);
        }
    }
    support::remove(&path);
    wrong
}

/// A direct decode that was already running when a managed call opened is left to finish.
/// The decoder is a Flux autoencoder, whose decode lasts long enough to open a call
/// beside it. Each try decodes on a handle that has not run, whose first decode puts its
/// weights on the device: the call opens once the device holds more than it did, so the
/// decode started first. It ends with the image the caller's other handle gave alone. A
/// decode that starts on that other handle while the first still runs is refused, so
/// the call was open in the process while the first decode ran beside it, and once the
/// call has closed both handles decode as before.
#[test]
#[ignore = "needs DINKSTER_FLUX_VAE, the path of a Flux autoencoder checkpoint"]
fn a_direct_decode_already_running_when_a_call_opens_is_left_to_finish() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_FLUX_VAE").expect("DINKSTER_FLUX_VAE names the checkpoint");
    let checkpoint = c(&path);
    let mut wrong = Vec::new();
    unsafe {
        let (own, call) = (dk_backend_create(4 << 30), dk_backend_create(4 << 30));
        assert!(!own.is_null() && !call.is_null(), "{}", last_error());
        let spare = dk_vae_engine_create(own, checkpoint.as_ptr());
        assert!(!spare.is_null(), "a direct caller: {}", last_error());
        let alone = decode(spare).unwrap_or_else(|error| panic!("a direct caller: {error}"));
        let device = &(*own).backend;

        // A try shows nothing when the decode ends before the call has opened and a new
        // decode has been asked for beside it, so it is made again on another handle.
        let mut handles = vec![spare];
        let mut shown = None;
        for _ in 0..4 {
            let direct = dk_vae_engine_create(own, checkpoint.as_ptr());
            assert!(!direct.is_null(), "a direct caller: {}", last_error());
            handles.push(direct);
            let idle = device.allocated_vram_bytes();
            let lent = Lent(direct);
            let (beside, limit, new, image) = std::thread::scope(|scope| {
                let running = scope.spawn(move || {
                    let lent = lent;
                    decode(lent.0)
                });
                while device.allocated_vram_bytes() <= idle && !running.is_finished() {
                    std::thread::yield_now();
                }
                let grant = open_grant();
                let limit = dk_managed_grant_assign_device(grant, call, GRANTED);
                let opened_beside = !running.is_finished();
                let new = decode(spare);
                let beside = opened_beside && !running.is_finished();
                let image = running.join().unwrap();
                dk_managed_grant_close(grant);
                (beside, limit, new, image)
            });
            if limit == 0 || limit == usize::MAX {
                wrong.push("the call was not given its device".to_string());
            }
            if beside {
                shown = Some((new, image));
                break;
            }
        }
        match shown {
            None => wrong.push(
                "nothing was shown: in four tries the decode ended before a call had opened \
                 beside it"
                    .to_string(),
            ),
            Some((new, image)) => {
                match image {
                    Ok(image) if image == alone => {}
                    Ok(_) => wrong.push(
                        "the decode that was running when the call opened gave another image"
                            .to_string(),
                    ),
                    Err(said) => wrong.push(format!(
                        "the decode that was running when the call opened was stopped: {said}"
                    )),
                }
                match new {
                    Ok(_) => wrong.push(
                        "a decode started on another handle loaded without a grant while the \
                         call was open"
                            .to_string(),
                    ),
                    Err(said) if !said.contains("grant") => wrong.push(format!(
                        "the decode started beside the open call failed otherwise: {said}"
                    )),
                    Err(_) => {}
                }
            }
        }
        for (handle, which) in [
            (handles[handles.len() - 1], "the first"),
            (spare, "the other"),
        ] {
            match decode(handle) {
                Ok(after) if after == alone => {}
                Ok(_) => wrong.push(format!(
                    "after the call closed {which} handle decoded otherwise"
                )),
                Err(said) => wrong.push(format!(
                    "after the call closed {which} handle was refused: {said}"
                )),
            }
        }
        if device.is_managed() {
            wrong.push("the direct caller's backend came under managed execution".to_string());
        }
        for handle in handles {
            dk_vae_engine_destroy(handle);
        }
        dk_backend_destroy(own);
        dk_backend_destroy(call);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Names a checkpoint for the direct caller below, in the process started for it.
const DIRECT_CALLER: &str = "DINKSTER_ACCEPTANCE_DIRECT_CALLER";

fn digest(values: &[f32]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |sum, value| {
        (sum ^ u64::from(value.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The other process of the test below: a caller that opens no grant, loads the decoder
/// through the direct export and decodes. It does nothing in the run of the suite.
#[test]
fn the_direct_caller_started_in_a_process_of_its_own() {
    let Ok(path) = std::env::var(DIRECT_CALLER) else {
        return;
    };
    let checkpoint = c(&path);
    unsafe {
        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        let handle = dk_vae_engine_create(backend, checkpoint.as_ptr());
        assert!(!handle.is_null(), "{}", last_error());
        let image = decode_tiny(handle).unwrap();
        println!("direct caller decoded {:016x}", digest(&image));
        dk_vae_engine_destroy(handle);
        dk_backend_destroy(backend);
    }
}

/// Managed execution is the worker's, not the machine's. While this process has a call
/// open and refuses its own direct load, a process that never opened a grant loads the
/// same decoder through the direct export on the same device and decodes the same image.
#[test]
fn a_direct_caller_in_another_process_is_not_stopped_by_this_workers_grants() {
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("another-process");
    let checkpoint = c(path.to_str().unwrap());
    unsafe {
        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        let grant = open_grant_for_decoder(path.to_str().unwrap());
        assign(grant, backend, GRANTED);
        let handle = dk_managed_vae_engine_create(grant, backend, checkpoint.as_ptr());
        assert!(!handle.is_null(), "{}", last_error());
        let image = under(grant, handle).and_then(|handle| decode_tiny(handle));
        // In this process the direct export is closed while the call is open.
        let fresh = dk_backend_create(BUDGET);
        assert!(!fresh.is_null(), "{}", last_error());
        let direct = dk_vae_engine_create(fresh, checkpoint.as_ptr());
        let open_here = !direct.is_null();
        if open_here {
            dk_vae_engine_destroy(direct);
        }
        dk_backend_destroy(fresh);

        let other = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "the_direct_caller_started_in_a_process_of_its_own",
                "--nocapture",
            ])
            .env(DIRECT_CALLER, &path)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&other.stdout).into_owned()
            + &String::from_utf8_lossy(&other.stderr);
        // The call here is as it was while the other process ran.
        let after = under(grant, handle).and_then(|handle| decode_tiny(handle));
        dk_vae_engine_destroy(handle);
        dk_managed_grant_close(grant);
        dk_backend_destroy(backend);
        support::remove(&path);
        let image = image.unwrap_or_else(|error| panic!("the call's own decode: {error}"));

        assert!(
            !open_here,
            "this worker loaded without a grant with a call open"
        );
        assert!(
            other.status.success(),
            "the other process was stopped: {said}"
        );
        let decoded = format!("direct caller decoded {:016x}", digest(&image));
        assert!(said.contains(&decoded), "expected `{decoded}` in: {said}");
        assert_eq!(after, Ok(image));
    }
}

/// A pointer handed to one other thread for the length of a scope.
struct Lent<T>(*mut T);
unsafe impl<T> Send for Lent<T> {}

/// Two calls run in one worker, each with its own grant, device and decoder, and neither
/// lends the other anything. One decodes in a loop on a thread of its own. Beside it the
/// other loads and decodes, and loads are attempted that must be refused: each call's
/// grant on the other call's device, without a grant on a backend opened afresh, and
/// under a number no call was given. Every decode of the first call equals the one it
/// took alone and its device holds what it held, through the refusals and through the
/// other call's end.
#[test]
fn a_call_is_left_as_it_was_by_loads_refused_and_run_beside_it() {
    let _device = dinkster_hal::device_test_guard();
    let (ours, theirs) = (
        support::write_tiny_autoencoder_kl("beside-ours"),
        support::write_tiny_autoencoder_kl("beside-theirs"),
    );
    let (our_file, their_file) = (c(ours.to_str().unwrap()), c(theirs.to_str().unwrap()));
    let mut wrong = Vec::new();
    unsafe {
        let (our_backend, their_backend) = (dk_backend_create(BUDGET), dk_backend_create(BUDGET));
        assert!(
            !our_backend.is_null() && !their_backend.is_null(),
            "{}",
            last_error()
        );
        let our_grant = open_grant_for_decoder(ours.to_str().unwrap());
        assign(our_grant, our_backend, GRANTED);
        let our_handle = dk_managed_vae_engine_create(our_grant, our_backend, our_file.as_ptr());
        assert!(!our_handle.is_null(), "{}", last_error());
        let alone = under(our_grant, our_handle).and_then(|handle| decode_tiny(handle));
        let Ok(alone) = alone else {
            dk_vae_engine_destroy(our_handle);
            dk_managed_grant_close(our_grant);
            panic!("the first call alone: {alone:?}");
        };
        let our_device = &(*our_backend).backend;
        let held_alone = our_device.pool().stats().held_bytes();

        let (started, has_started) = std::sync::mpsc::channel::<()>();
        let (stop, stopped) = std::sync::mpsc::channel::<()>();
        let lent = Lent(our_handle);
        let decodes = std::thread::scope(|scope| {
            let decoding = scope.spawn(move || {
                let lent = lent;
                // Each decode runs under the grant its own thread bound for it.
                let decode = || under(our_grant, lent.0).and_then(|handle| decode_tiny(handle));
                let mut decodes = vec![decode()];
                started.send(()).unwrap();
                while stopped.try_recv().is_err() {
                    decodes.push(decode());
                }
                decodes.push(decode());
                decodes
            });
            has_started.recv().unwrap();

            // The other call: its own grant, device and decoder.
            let their_grant = open_grant_for_decoder(theirs.to_str().unwrap());
            assign(their_grant, their_backend, GRANTED);
            let their_handle =
                dk_managed_vae_engine_create(their_grant, their_backend, their_file.as_ptr());
            match (!their_handle.is_null())
                .then(|| under(their_grant, their_handle).and_then(|handle| decode_tiny(handle)))
                .unwrap_or_else(|| Err(last_error()))
            {
                Ok(image) if image == alone => {}
                Ok(_) => wrong.push("the other call decoded another image".to_string()),
                Err(error) => wrong.push(format!("the other call was stopped: {error}")),
            }
            let fresh = dk_backend_create(BUDGET);
            assert!(!fresh.is_null(), "{}", last_error());
            for (what, handle) in [
                (
                    "the first call's grant on the other call's device",
                    dk_managed_vae_engine_create(our_grant, their_backend, our_file.as_ptr()),
                ),
                (
                    "the other call's grant on the first call's device",
                    dk_managed_vae_engine_create(their_grant, our_backend, their_file.as_ptr()),
                ),
                (
                    "the first call's grant for the other call's decoder",
                    dk_managed_vae_engine_create(our_grant, our_backend, their_file.as_ptr()),
                ),
                (
                    "no grant, on a backend opened afresh",
                    dk_vae_engine_create(fresh, our_file.as_ptr()),
                ),
                (
                    "a number no call was given",
                    dk_managed_vae_engine_create(NO_ONES_GRANT, our_backend, our_file.as_ptr()),
                ),
            ] {
                if !handle.is_null() {
                    wrong.push(format!("loaded a decoder with {what}"));
                    dk_vae_engine_destroy(handle);
                }
            }
            dk_backend_destroy(fresh);
            // The other call ends.
            if !their_handle.is_null() {
                dk_vae_engine_destroy(their_handle);
            }
            dk_managed_grant_close(their_grant);
            stop.send(()).unwrap();
            decoding.join().unwrap()
        });

        let held_after = our_device.pool().stats().held_bytes();
        dk_vae_engine_destroy(our_handle);
        dk_managed_grant_close(our_grant);
        dk_backend_destroy(their_backend);
        dk_backend_destroy(our_backend);
        assert!(decodes.len() >= 2);
        for (turn, decoded) in decodes.iter().enumerate() {
            if decoded.as_ref() != Ok(&alone) {
                wrong.push(format!(
                    "decode {turn} of {} of the first call: {}",
                    decodes.len(),
                    decoded
                        .as_ref()
                        .map_or_else(|e| e.clone(), |_| "another image".into())
                ));
            }
        }
        if held_after != held_alone {
            wrong.push("the first call's device holds other than it held alone".to_string());
        }
    }
    for path in [&ours, &theirs] {
        support::remove(path);
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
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
        assign(first, backend, 2 << 30);
        let handle = dk_managed_vae_engine_create(first, backend, checkpoint.as_ptr());
        assert!(!handle.is_null(), "{}", last_error());
        // A load binds nothing: the call binds its grant for each decode it makes.
        let unbound = decode(handle).map(drop);
        let image = under(first, handle)
            .and_then(|handle| decode(handle))
            .unwrap_or_else(|error| panic!("under its own grant: {error}"));
        let loaded = held();
        // The decode took its binding with it, and the grant is still live.
        let spent = decode(handle).map(drop);

        // Another call is given the device, for no weights, and the first call ends.
        let other = open_grant();
        assign(other, backend, 2 << 30);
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
            "a decode on the handle its load left with no grant bound",
            unbound,
        );
        challenge(
            "a second decode under the binding the first decode took",
            spent,
        );
        challenge(
            "a decode on the handle after its grant closed, while another grant is live",
            under(first, handle)
                .and_then(|handle| decode(handle))
                .map(drop),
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
        assign(later, backend, 2 << 30);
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

        // A binding is its thread's: with this thread's next decode bound, a thread that
        // bound nothing is refused and takes nothing of it.
        assert!(under(later, handle).is_ok(), "{}", last_error());
        let address = handle as usize;
        let elsewhere =
            std::thread::spawn(move || decode(address as *mut DkVaeEngineHandle).map(drop))
                .join()
                .unwrap();
        challenge(
            "a decode from a thread that bound no grant to the handle",
            elsewhere,
        );
        assert!(
            decode(handle).as_ref() == Ok(&image),
            "the decode this thread bound was taken by another thread: {}",
            last_error()
        );

        dk_managed_grant_close(later);
        challenge(
            "a decode with the other call's grant the only one live on the device",
            under(other, handle)
                .and_then(|handle| decode(handle))
                .map(drop),
        );
        challenge(
            "a decode that binds nothing, with the other call's grant live on the device",
            decode(handle).map(drop),
        );
        dk_managed_grant_close(other);
        challenge(
            "a decode with no grant live on the device",
            under(later, handle)
                .and_then(|handle| decode(handle))
                .map(drop),
        );

        dk_vae_engine_destroy(handle);
        assert_eq!(held(), start, "the decoder left memory behind");
        dk_backend_destroy(backend);
    }
    assert!(accepted.is_empty(), "accepted: {accepted:#?}");
}

/// A binding that is refused takes the place of the one its thread made before it. A
/// thread binds its call's grant to a decoder, then asks for a grant that cannot be
/// bound: a number no call was given, a live grant whose call declared other weights, a
/// grant that has closed. The decode it makes next is refused and takes nothing. It
/// does not run under the grant bound first, which is live throughout: whoever asked for
/// a grant that could not be bound gets no other.
///
/// Controls: the first binding alone runs its decode; after each refusal the thread's
/// next binding of the first grant decodes the same image; and a refusal on one thread
/// leaves the binding another thread made, whose decode runs.
#[test]
fn a_refused_binding_does_not_leave_the_one_before_it_to_run_the_next_call() {
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("refused-binding");
    let file = c(path.to_str().unwrap());
    let mut ran = Vec::new();
    unsafe {
        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        let device = &(*backend).backend;
        let grant = open_grant_for_decoder(path.to_str().unwrap());
        assign(grant, backend, GRANTED);
        let handle = dk_managed_vae_engine_create(grant, backend, file.as_ptr());
        assert!(!handle.is_null(), "{}", last_error());
        let image = under(grant, handle)
            .and_then(|handle| decode_tiny(handle))
            .unwrap_or_else(|error| panic!("under its own grant: {error}"));

        // A live grant on the same device whose call declared no weights, and a grant
        // that declared the decoder, was bound to it for a decode, and has closed.
        let other = open_grant();
        assign(other, backend, GRANTED);
        let closed = open_grant_for_decoder(path.to_str().unwrap());
        assign(closed, backend, GRANTED);
        let while_live = under(closed, handle).and_then(|handle| decode_tiny(handle));
        assert!(while_live.as_ref() == Ok(&image), "{while_live:?}");
        dk_managed_grant_close(closed);

        let held = || {
            (
                device.pool().stats().held_bytes(),
                HostRamPool::global().held_bytes(),
            )
        };
        for (what, number) in [
            ("a number no call was given", NO_ONES_GRANT),
            ("a live grant whose call declared other weights", other),
            ("a grant that has closed", closed),
        ] {
            assert_eq!(
                dk_managed_vae_engine_bind(grant, handle),
                0,
                "{}",
                last_error()
            );
            assert_ne!(
                dk_managed_vae_engine_bind(number, handle),
                0,
                "{what} was bound to the handle"
            );
            let before = held();
            match decode_tiny(handle) {
                Ok(_) => ran.push(what),
                Err(error) => {
                    assert!(error.contains("grant"), "after {what}: {error}");
                    assert_eq!(held(), before, "a refused decode took memory: {error}");
                }
            }
            let again = under(grant, handle).and_then(|handle| decode_tiny(handle));
            assert!(
                again.as_ref() == Ok(&image),
                "the next binding after {what}: {again:?}"
            );
        }

        // Another thread's binding is not this thread's to replace.
        let (bound, is_bound) = std::sync::mpsc::channel::<()>();
        let (go_on, refused_here) = std::sync::mpsc::channel::<()>();
        let lent = Lent(handle);
        let elsewhere = std::thread::scope(|scope| {
            let decoding = scope.spawn(move || {
                let lent = lent;
                let handle = under(grant, lent.0);
                bound.send(()).unwrap();
                refused_here.recv().unwrap();
                handle.and_then(|handle| decode_tiny(handle))
            });
            is_bound.recv().unwrap();
            assert_ne!(dk_managed_vae_engine_bind(NO_ONES_GRANT, handle), 0);
            go_on.send(()).unwrap();
            decoding.join().unwrap()
        });
        assert!(
            elsewhere.as_ref() == Ok(&image),
            "a binding refused on one thread took another thread's: {elsewhere:?}"
        );

        dk_vae_engine_destroy(handle);
        dk_managed_grant_close(other);
        dk_managed_grant_close(grant);
        dk_backend_destroy(backend);
    }
    support::remove(&path);
    assert!(
        ran.is_empty(),
        "a decode ran under the binding made before a refused one, after binding: {ran:#?}"
    );
}

/// When the close of a grant returns, the pool counts nothing of the grant, whatever
/// the grant was being asked meanwhile. One thread tells a grant's admission of loads,
/// over and over, with the weight owners of a loaded decoder; another closes the grant
/// and reads the pool as soon as the close returns. A close that returns while the
/// admission is still being told leaves it counted by whoever is telling it.
///
/// The two threads are not held in step, so a round shows the fault only when the close
/// lands inside a telling: the rounds are many, and one late release fails the test.
#[test]
fn nothing_of_a_grant_is_counted_once_its_close_returns_while_it_is_told_of_loads() {
    const ROUNDS: usize = 400;
    const EXTRA: usize = 4096;
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("told-of-loads");
    let file = c(path.to_str().unwrap());
    let spec = c(&format!(r#"{{"weights": [], "extra": {EXTRA}}}"#));
    let pool = HostRamPool::global();
    let (mut late, mut told_in_all) = (Vec::new(), 0);
    unsafe {
        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        let holder = open_grant_for_decoder(path.to_str().unwrap());
        assign(holder, backend, GRANTED);
        let handle = dk_managed_vae_engine_create(holder, backend, file.as_ptr());
        assert!(!handle.is_null(), "{}", last_error());
        let owners = dk_flux_vae_weight_owners(handle);
        assert!(!owners.is_null(), "{}", last_error());
        // The same owners many times over, so that a telling takes a while.
        let groups = vec![owners as usize; 256];

        // Control: a grant told of the same loads by the thread that then closes it is
        // counted until its close and not after, so a late release below is the race's.
        let none = std::ptr::null();
        let before = pool.required_bytes();
        let grant = dk_managed_grant_open(spec.as_ptr(), none, 0, none, 0, &mut [0; 2]);
        assert_ne!(grant, 0, "{}", last_error());
        let groups_here: Vec<_> = groups
            .iter()
            .map(|&group| group as *const DkWeightOwners)
            .collect();
        assert_eq!(
            dk_managed_grant_loaded(grant, groups_here.as_ptr(), groups_here.len()),
            EXTRA,
            "{}",
            last_error()
        );
        assert_eq!(pool.required_bytes() - before, EXTRA);
        dk_managed_grant_close(grant);
        assert_eq!(pool.required_bytes(), before);

        for round in 0..ROUNDS {
            let before = pool.required_bytes();
            let grant = dk_managed_grant_open(spec.as_ptr(), none, 0, none, 0, &mut [0; 2]);
            assert_ne!(grant, 0, "{}", last_error());
            assert_eq!(pool.required_bytes() - before, EXTRA);
            let told = std::sync::atomic::AtomicUsize::new(0);
            let counted = std::thread::scope(|scope| {
                scope.spawn(|| {
                    let groups: Vec<_> = groups
                        .iter()
                        .map(|&group| group as *const DkWeightOwners)
                        .collect();
                    while dk_managed_grant_loaded(grant, groups.as_ptr(), groups.len())
                        != usize::MAX
                    {
                        told.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                });
                while told.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                    std::thread::yield_now();
                }
                dk_managed_grant_close(grant);
                pool.required_bytes() - before
            });
            told_in_all += told.into_inner();
            if counted != 0 {
                late.push(format!("round {round}: {counted} bytes"));
            }
            assert_eq!(
                pool.required_bytes(),
                before,
                "round {round} left bytes counted"
            );
        }

        dk_weight_owners_destroy(owners);
        dk_vae_engine_destroy(handle);
        dk_managed_grant_close(holder);
        dk_backend_destroy(backend);
    }
    support::remove(&path);
    // Each round told its grant at least once before the close, so every close raced
    // a thread that was telling.
    assert!(told_in_all >= ROUNDS);
    assert!(
        late.is_empty(),
        "a close returned with its grant's admission still counted in {} of {ROUNDS} rounds: {:?}",
        late.len(),
        &late[..late.len().min(5)]
    );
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
        QwenImage => Some(states::<UnifiedQwenImageModel>()),
        Wan => Some(states::<UnifiedWanModel>()),
        Flux2 | Chroma | Sd3 | HiDream | AuraFlow | Sana | StableCascade | NextDiT
        | HunyuanVideo | Cosmos | Mochi | CogVideoX | ConvUNet | Ltx2 | StableAudio | AceStepV1
        | AceStepV15 | Trellis2 | Hunyuan3D | TripoSplat => None,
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
        WeightSpec::QwenImageDiffusion { .. } => "qwen_image.diffusion",
        WeightSpec::Qwen25VlText { .. } => "qwen25_vl.text",
        WeightSpec::WanDiffusion { .. } => "wan.diffusion",
        WeightSpec::WanVideoDecoder { .. } => "wan.video_decoder",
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
    "qwen_image.diffusion",
    "qwen25_vl.text",
    "wan.diffusion",
    "wan.video_decoder",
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
        [
            "minimax_h3.diffusion",
            "flux1.diffusion",
            "qwen_image.diffusion",
            "wan.diffusion"
        ],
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
/// states nothing: `UnifiedHunyuanVideoModel` is declared in `unified/video_unet_av.rs`,
/// beside `UnifiedMiniMaxH3Model` and `UnifiedWanModel`. The file a model lives in says
/// nothing of it; the registration does.
#[test]
fn a_family_registered_without_a_model_that_states_its_resources_is_caught() {
    let with_one_more = |weights: &WeightSpec| match weights {
        WeightSpec::ClipText { .. } => Some(DiffusionFamilyKind::HunyuanVideo),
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
        assert!(
            ADDS_TO_A_LOADED_ENGINE
                .iter()
                .all(|(called, _)| called != name),
            "{name}"
        );
    }
}
