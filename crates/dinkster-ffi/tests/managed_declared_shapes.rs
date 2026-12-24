//! A grant's admission counts the tensors its call declared: the latent a decoder turns
//! into pixels, the hint a control patch reads. These tests hold the exports that take
//! those tensors to the declaration. A call that hands a managed handle more than it
//! declared has to be refused before the runtime copies or allocates anything for it,
//! and a call that hands it what it declared has to run.
//!
//! The decoder is the 60,000-weight AutoencoderKL that `support` writes, loaded and run
//! by the production exports. The control patch needs a MiniMax H3 checkpoint, which no
//! test can write, and is named by the environment.

#[allow(dead_code)]
mod support;

use dinkster_ffi::managed::*;
use dinkster_ffi::*;
use dinkster_hal::{BackendKind, ComputeBackend, HostRamPool};
use std::ffi::{c_char, c_void, CStr, CString};

const BUDGET: usize = 2 << 30;
const GRANTED: usize = 1 << 30;

/// `DkH3Prompt` as a C caller declares it.
#[repr(C)]
struct Prompt {
    data: *const f32,
    len: usize,
    tags: *const u8,
    tag_count: usize,
    images: *const c_void,
    image_count: usize,
    audio: *const c_void,
    audio_count: usize,
}

/// `DkH3Control` as a C caller declares it.
#[repr(C)]
struct Control {
    checkpoint: *const c_char,
    data: *const f32,
    len: usize,
    channels: usize,
    strength: f32,
    start: f32,
    end: f32,
}

// Exports of modules the crate does not open to Rust, declared as a C caller declares
// them.
#[allow(improper_ctypes)]
extern "C" {
    fn dk_flux_vae_decode_f32(
        handle: *mut DkVaeEngineHandle,
        latent: *const f32,
        n: usize,
        height: usize,
        width: usize,
        image: *mut f32,
        image_len: usize,
    ) -> i32;
    fn dk_sample_conditioned_av_f32_with_events_v10(
        handle: *mut DkDiffusionHandle,
        granted: usize,
        seed: u64,
        steps: usize,
        cfg: f32,
        sampler: *const c_char,
        attention: *const c_char,
        strategy: *const c_char,
        windows: *const c_char,
        positive: *const Prompt,
        negative: *const Prompt,
        guides: *const c_void,
        guide_count: usize,
        controls: *const Control,
        control_count: usize,
        video_prefix: *const f32,
        video_prefix_len: usize,
        audio_prefix: *const f32,
        audio_prefix_len: usize,
        frames: usize,
        height: usize,
        width: usize,
        audio_frames: usize,
        video: *mut f32,
        video_len: usize,
        audio: *mut f32,
        audio_len: usize,
        cancelled: Option<extern "C" fn() -> bool>,
        progress: Option<extern "C" fn(usize, usize) -> bool>,
        dispatch: Option<extern "C" fn(usize, *const c_char) -> bool>,
    ) -> i32;
}

fn c(text: &str) -> CString {
    CString::new(text).unwrap()
}

fn last_error() -> String {
    unsafe { CStr::from_ptr(dk_last_error_message()) }
        .to_string_lossy()
        .into_owned()
}

/// Opens a grant for a call that declares `weights` and gives it `backend`.
unsafe fn open_on(weights: &str, backend: *const DkBackendHandle, budget: usize) -> u64 {
    let spec = c(&format!(r#"{{"weights": {weights}}}"#));
    let mut sizes = [0; 2];
    let grant = dk_managed_grant_open(
        spec.as_ptr(),
        std::ptr::null(),
        0,
        std::ptr::null(),
        0,
        &mut sizes,
    );
    assert_ne!(grant, 0, "{}", last_error());
    let limit = dk_managed_grant_assign_device(grant, backend, budget);
    assert!((1..=budget).contains(&limit), "{}", last_error());
    grant
}

/// The weights a call declares to decode `[n, 4, side, side]` with the decoder at `path`.
fn decoder_call(path: &std::path::Path, n: usize, side: usize) -> String {
    format!(
        r#"[{{"kind": "autoencoder_kl.decoder", "path": {:?}, "latent": [{n}, {side}, {side}]}}]"#,
        path.to_str().unwrap()
    )
}

/// One way a worker decodes `[n, 4, side, side]` on a handle: the pixels, or the error
/// the export left. A decode that fails has to leave the image as it was.
type Decode = unsafe fn(*mut DkVaeEngineHandle, usize, usize) -> Result<Vec<f32>, String>;

fn latent(n: usize, side: usize) -> Vec<f32> {
    (0..n * support::TINY_VAE_LATENT_CHANNELS * side * side)
        .map(|i| (i % 17) as f32 / 17.0 - 0.5)
        .collect()
}

fn judged(status: i32, image: Vec<f32>) -> Result<Vec<f32>, String> {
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

unsafe fn decode_host(
    handle: *mut DkVaeEngineHandle,
    n: usize,
    side: usize,
) -> Result<Vec<f32>, String> {
    let latent = latent(n, side);
    let mut image = vec![f32::NAN; n * 3 * side * side];
    let status = dk_flux_vae_decode_f32(
        handle,
        latent.as_ptr(),
        n,
        side,
        side,
        image.as_mut_ptr(),
        image.len(),
    );
    judged(status, image)
}

/// The export that decodes between buffers of the device, which are host memory on the
/// CPU device.
unsafe fn decode_device(
    handle: *mut DkVaeEngineHandle,
    n: usize,
    side: usize,
) -> Result<Vec<f32>, String> {
    let latent = latent(n, side);
    let mut image = vec![f32::NAN; n * 3 * side * side];
    let status = dk_vae_decode_device(
        handle,
        latent.as_ptr().cast(),
        0,
        image.as_mut_ptr().cast(),
        0,
        n,
        side,
        side,
        std::ptr::null_mut(),
    );
    judged(status, image)
}

/// A call declared one 8 by 8 latent, and its admission counted the pixels of one. Four
/// times that, as one larger latent or as four of them, is refused by every export that
/// decodes, with nothing taken, and the handle goes on decoding what was declared. The
/// same decode runs under a grant that declared it, so the refusal is the declaration's.
#[test]
fn a_decode_larger_than_the_call_declared_is_refused_before_it_takes_memory() {
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("declared-shapes");
    let checkpoint = c(path.to_str().unwrap());
    let mut accepted = Vec::new();
    unsafe {
        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        let device = &(*backend).backend;
        let mut exports: Vec<(&str, Decode)> = vec![("dk_flux_vae_decode_f32", decode_host)];
        if device.kind() != BackendKind::Cuda {
            exports.push(("dk_vae_decode_device", decode_device));
        }
        let held = || {
            (
                device.pool().stats().held_bytes(),
                HostRamPool::global().held_bytes(),
            )
        };

        let small = open_on(&decoder_call(&path, 1, 8), backend, GRANTED);
        let handle = dk_managed_vae_engine_create(small, backend, checkpoint.as_ptr());
        assert!(!handle.is_null(), "{}", last_error());
        for (export, decode) in &exports {
            let declared = decode(handle, 1, 8)
                .unwrap_or_else(|error| panic!("{export} of the declared latent: {error}"));
            let loaded = held();
            for (what, n, side) in [
                ("one 16 by 16 latent", 1, 16),
                ("four 8 by 8 latents", 4, 8),
            ] {
                match decode(handle, n, side) {
                    Ok(_) => accepted.push(format!(
                        "{export} decoded {what} for a call that declared one 8 by 8 latent"
                    )),
                    Err(error) => {
                        // A decode that breaks for another reason is not a refusal.
                        assert!(
                            error.contains("declare"),
                            "{export} of {what} failed otherwise: {error}"
                        );
                        assert_eq!(
                            held(),
                            loaded,
                            "{export} of {what} took memory before {error}"
                        );
                    }
                }
            }
            let after = decode(handle, 1, 8)
                .unwrap_or_else(|error| panic!("{export} of the declared latent again: {error}"));
            assert!(
                after == declared,
                "{export} decodes differently after the larger decodes"
            );
        }
        dk_managed_grant_close(small);

        // A call that declares the larger decodes runs them on the same handle.
        for (n, side) in [(1, 16), (4, 8)] {
            let large = open_on(&decoder_call(&path, n, side), backend, GRANTED);
            assert_eq!(
                dk_managed_vae_engine_bind(large, handle),
                0,
                "{}",
                last_error()
            );
            for (export, decode) in &exports {
                decode(handle, n, side).unwrap_or_else(|error| {
                    panic!("{export} of the [{n}, {side}, {side}] its call declared: {error}")
                });
            }
            dk_managed_grant_close(large);
        }

        dk_vae_engine_destroy(handle);
        dk_backend_destroy(backend);
    }
    support::remove(&path);
    assert!(accepted.is_empty(), "accepted: {accepted:#?}");
}

/// Writes a control patch of one block whose layers are two by two: enough for the
/// runtime to lay it out, which reads no weight.
fn write_tiny_control_patch() -> std::path::PathBuf {
    let mut header = String::from("{");
    let layers = [
        "attn.qkv_proj",
        "attn.out_proj",
        "mlp.fc1",
        "mlp.fc2",
        "after_proj",
    ];
    let names = std::iter::once("control_proj_in".to_string()).chain(
        layers
            .iter()
            .map(|layer| format!("control_blocks.0.{layer}")),
    );
    let mut end = 0;
    for name in names {
        header += &format!(
            r#""{name}.weight":{{"dtype":"F32","shape":[2,2],"data_offsets":[{end},{}]}},"#,
            end + 16
        );
        end += 16;
    }
    header.pop();
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.resize(file.len() + end, 0);
    let path = std::env::temp_dir().join(format!(
        "dinkster-tiny-control-{}.safetensors",
        std::process::id()
    ));
    std::fs::write(&path, file).unwrap();
    path
}

/// The channels a call declares for a control hint are bytes of its admission: the copy
/// of the hint the sample export makes, and for a call sampled in context windows the
/// crop of it each rank keeps. A hint of 49 channels under a declaration of 24 is 25
/// channels of host memory that no admission counted.
#[test]
fn the_hint_channels_a_call_declares_are_host_bytes_of_its_admission() {
    use dinkster_models::dit_control::MiniMaxH3FunControlEngine as Control;
    let path = write_tiny_control_patch();
    let latent = [9, 30, 52];
    let voxels: usize = latent.iter().product();
    let demand =
        |channels, windowed| Control::host_demand(&path, latent, channels, windowed).unwrap();

    let ((unnamed, _), (narrow, _), (wide, _)) = (
        demand(None, false),
        demand(Some(24), false),
        demand(Some(49), false),
    );
    assert_eq!(
        unnamed.total, narrow.total,
        "a hint is 24 channels unless the call says"
    );
    assert_eq!(wide.total - narrow.total, 25 * voxels * size_of::<f32>());
    assert_eq!(
        (wide.streamed, wide.largest, wide.per_rank),
        (narrow.streamed, narrow.largest, narrow.per_rank),
        "the hint is the caller's, and is counted once"
    );
    // Sampled whole, a rank's buffer is the same for both. Sampled in windows it has to
    // fit the crop of the wide hint, which is the whole of it for a video this short.
    assert_eq!(demand(Some(49), false).1, demand(Some(24), false).1);
    assert_eq!(demand(Some(49), true).1, 49 * voxels * size_of::<f32>());
    assert!(demand(Some(24), true).1 < 49 * voxels * size_of::<f32>());
    std::fs::remove_file(&path).unwrap();
}

/// What the sample export said to one control hint of `channels` channels for a video of
/// `latent` frames, height and width, on a sampler whose grant declared the patch at
/// `patch`. The prompt is empty, so a call that gets past its controls stops at its
/// conditioning, before it samples.
unsafe fn sample_with_hint(
    handle: *mut DkDiffusionHandle,
    patch: &CStr,
    channels: usize,
    [frames, height, width]: [usize; 3],
) -> String {
    let hint = vec![0.0f32; channels * frames * height * width];
    let control = Control {
        checkpoint: patch.as_ptr(),
        data: hint.as_ptr(),
        len: hint.len(),
        channels,
        strength: 1.0,
        start: 0.0,
        end: 1.0,
    };
    let empty = Prompt {
        data: std::ptr::null(),
        len: 0,
        tags: std::ptr::null(),
        tag_count: 0,
        images: std::ptr::null(),
        image_count: 0,
        audio: std::ptr::null(),
        audio_count: 0,
    };
    let (sampler, none) = (c("euler"), c(""));
    let mut video = vec![f32::NAN; 24 * frames * height * width];
    let mut audio = vec![f32::NAN; 32 * 2];
    let status = dk_sample_conditioned_av_f32_with_events_v10(
        handle,
        1,
        0,
        1,
        1.0,
        sampler.as_ptr(),
        std::ptr::null(),
        std::ptr::null(),
        none.as_ptr(),
        &empty,
        std::ptr::null(),
        std::ptr::null(),
        0,
        &control,
        1,
        std::ptr::null(),
        0,
        std::ptr::null(),
        0,
        frames,
        height,
        width,
        1,
        video.as_mut_ptr(),
        video.len(),
        audio.as_mut_ptr(),
        audio.len(),
        None,
        None,
        None,
    );
    assert_ne!(status, 0, "a call with no prompt sampled");
    assert!(
        video.iter().chain(&audio).all(|v| v.is_nan()),
        "a call that failed wrote to its outputs"
    );
    last_error()
}

/// The error of a call that got past its controls: its empty prompt.
const PAST_THE_CONTROLS: &str = "Expected nonempty text rows";

/// A call declared a control hint of the control latent's 24 channels, and its admission
/// counted the copy of one. The sample export copies the hint it is handed, so a hint of
/// 49 channels for that call, or one for a longer video than it declared, is refused
/// where the patch is checked against the grant. The hints a call did declare, of 24 and
/// of 49 channels, get past the controls.
#[test]
#[ignore = "needs DINKSTER_H3_DIFFUSION and DINKSTER_H3_CONTROL, the paths of a MiniMax H3 checkpoint and of a Fun control patch for it"]
fn a_control_hint_larger_than_the_call_declared_is_refused_before_it_is_copied() {
    let _device = dinkster_hal::device_test_guard();
    let named = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"));
    let (diffusion, patch) = (named("DINKSTER_H3_DIFFUSION"), named("DINKSTER_H3_CONTROL"));
    let budget = std::env::var("DINKSTER_H3_DEVICE_GIB")
        .map_or(16, |gib| gib.parse::<usize>().expect("a number of GiB"))
        << 30;
    const LATENT: [usize; 3] = [5, 30, 52];
    let call = |channels: Option<usize>| {
        let channels = channels.map_or(String::new(), |c| format!(r#", "channels": {c}"#));
        format!(
            r#"[{{"kind": "minimax_h3.diffusion", "path": {diffusion:?}, "controls": [{{"path": {patch:?}, "latent": {LATENT:?}{channels}}}]}}]"#
        )
    };
    let (checkpoint, patch_path, no_adapters) = (c(&diffusion), c(&patch), c("[]"));
    let mut accepted = Vec::new();
    unsafe {
        let backend = dk_backend_create(budget);
        assert!(!backend.is_null(), "{}", last_error());

        // The call that loads the sampler declares a hint of the control latent's channels.
        let narrow = open_on(&call(None), backend, budget);
        let handle = dk_managed_h3_sampler_create(
            narrow,
            &(backend as *const DkBackendHandle),
            1,
            checkpoint.as_ptr(),
            no_adapters.as_ptr(),
        );
        assert!(!handle.is_null(), "{}", last_error());
        let host = HostRamPool::global().held_bytes();
        let said = sample_with_hint(handle, &patch_path, 24, LATENT);
        assert!(
            said.contains(PAST_THE_CONTROLS),
            "the declared hint: {said}"
        );
        for (what, channels, latent) in [
            ("a hint of 49 channels", 49, LATENT),
            ("a hint for 9 frames", 24, [9, 30, 52]),
        ] {
            let said = sample_with_hint(handle, &patch_path, channels, latent);
            if said.contains(PAST_THE_CONTROLS) {
                accepted.push(format!(
                    "{what} for a call that declared 24 channels and 5 frames"
                ));
            } else {
                assert!(said.contains("declare"), "{what} failed otherwise: {said}");
            }
            assert_eq!(
                HostRamPool::global().held_bytes(),
                host,
                "{what} left host memory held"
            );
        }
        dk_managed_grant_close(narrow);

        // A call that declares the 49 channels hands them over.
        let wide = open_on(&call(Some(49)), backend, budget);
        assert_eq!(
            dk_managed_diffusion_bind(wide, handle),
            0,
            "{}",
            last_error()
        );
        let said = sample_with_hint(handle, &patch_path, 49, LATENT);
        assert!(
            said.contains(PAST_THE_CONTROLS),
            "the declared hint of 49 channels: {said}"
        );
        dk_managed_grant_close(wide);

        dk_mgpu_diffusion_engine_destroy(handle);
        dk_backend_destroy(backend);
    }
    assert!(accepted.is_empty(), "accepted: {accepted:#?}");
}

/// The sample export as this file declares it reaches the runtime: with no handle it
/// says so, whatever else it was handed.
#[test]
fn the_sample_export_is_declared_as_the_runtime_exports_it() {
    let said = unsafe { sample_with_hint(std::ptr::null_mut(), &c("patch"), 24, [1, 2, 2]) };
    assert!(said.contains("Null diffusion handle"), "{said}");
}
