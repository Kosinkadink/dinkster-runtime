//! A grant's admission counts the tensors its call declared: the latent a decoder turns
//! into pixels, the hint a control patch reads. These tests hold the exports that take
//! those tensors to the declaration. A call that hands a managed handle more than it
//! declared has to be refused before the runtime copies or allocates anything for it,
//! and a call that hands it what it declared has to run.
//!
//! The decoder is the 60,000-weight AutoencoderKL that `support` writes, loaded and run
//! by the production exports. The control patch needs a MiniMax H3 checkpoint, and the
//! Wan and Qwen-Image samplers and the Wan decoder need theirs, which no test can write:
//! each is named by the environment.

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

/// `DkWanPrompt` and `DkQwenImagePrompt` as a C caller declares them: rows of text states.
#[repr(C)]
struct TextRows {
    text: *const f32,
    text_len: usize,
}

// Exports of modules the crate does not open to Rust, declared as a C caller declares
// them.
#[allow(improper_ctypes)]
extern "C" {
    fn dk_wan_sample_f32(
        handle: *mut DkDiffusionHandle,
        ranks: *const usize,
        rank_count: usize,
        seed: u64,
        steps: usize,
        cfg: f32,
        shift: f64,
        sampler: *const c_char,
        strategy: *const c_char,
        positive: *const TextRows,
        negative: *const TextRows,
        frames: usize,
        height: usize,
        width: usize,
        latent: *mut f32,
        latent_len: usize,
        cancelled: Option<extern "C" fn() -> bool>,
        progress: Option<extern "C" fn(usize, usize) -> bool>,
        dispatch: Option<extern "C" fn(usize, *const c_char) -> bool>,
    ) -> i32;
    fn dk_qwen_image_sample_f32(
        handle: *mut DkDiffusionHandle,
        ranks: *const usize,
        rank_count: usize,
        seed: u64,
        steps: usize,
        cfg: f32,
        sampler: *const c_char,
        strategy: *const c_char,
        shift: f64,
        positive: *const TextRows,
        negative: *const TextRows,
        height: usize,
        width: usize,
        latent: *mut f32,
        latent_len: usize,
        cancelled: Option<extern "C" fn() -> bool>,
        progress: Option<extern "C" fn(usize, usize) -> bool>,
        dispatch: Option<extern "C" fn(usize, *const c_char) -> bool>,
    ) -> i32;
    fn dk_wan_video_vae_latent_channels(handle: *const c_void) -> usize;
    fn dk_wan_video_vae_decoded_shape(
        handle: *const c_void,
        frames: usize,
        height: usize,
        width: usize,
        shape: &mut [usize; 4],
    ) -> i32;
    fn dk_wan_video_vae_decode_f32(
        handle: *mut c_void,
        latent: *const f32,
        frames: usize,
        height: usize,
        width: usize,
        video: *mut f32,
        video_len: usize,
    ) -> i32;
    fn dk_wan_video_vae_destroy(handle: *mut c_void);
    fn dk_flux_vae_image_shape(
        handle: *const DkVaeEngineHandle,
        n: usize,
        height: usize,
        width: usize,
        shape: &mut [usize; 4],
    ) -> i32;
    fn dk_flux_vae_decode_f32(
        handle: *mut DkVaeEngineHandle,
        latent: *const f32,
        n: usize,
        height: usize,
        width: usize,
        image: *mut f32,
        image_len: usize,
    ) -> i32;
    fn dk_host_admit(
        spec: *const c_char,
        owners: *const c_void,
        count: usize,
        factors: *const c_void,
        factor_count: usize,
        out: &mut [usize; 2],
    ) -> *mut c_void;
    fn dk_host_admission_release(admission: *mut c_void);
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
    open_spec(&format!(r#"{{"weights": {weights}}}"#), backend, budget)
}

/// `open_on` for a call that also names the sample `sample` below draws: one step of
/// `euler` from a video latent of `video` frames, height and width with one step of
/// audio. A managed sampler draws no other sample, so a call that hands it something
/// else it did not declare is judged for that thing alone.
unsafe fn open_sampling_on(
    weights: &str,
    [frames, height, width]: [usize; 3],
    backend: *const DkBackendHandle,
    budget: usize,
) -> u64 {
    open_spec(
        &format!(
            r#"{{"weights": {weights}, "schedule": {{"steps": 1, "sampler": "euler"}}, "latent": {{"video": [1, 24, {frames}, {height}, {width}], "audio": [1, 32, 2, 1]}}}}"#
        ),
        backend,
        budget,
    )
}

/// Whether a refusal is about the sample a call named, its schedule or its latent, and
/// not about what else the call handed its sampler.
fn about_the_sample(said: &str) -> bool {
    [
        "steps of",
        "and samples from",
        "no sampling schedule",
        "no latent to sample from",
    ]
    .iter()
    .any(|phrase| said.contains(phrase))
}

unsafe fn open_spec(spec: &str, backend: *const DkBackendHandle, budget: usize) -> u64 {
    let spec = c(spec);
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

/// What became of the calls that handed a managed handle more than their grant declared.
/// Such a call has to be refused for the declaration, with the pools as they were.
#[derive(Default)]
struct Judge {
    accepted: Vec<String>,
}

impl Judge {
    fn larger<T>(&mut self, what: String, outcome: Result<T, String>, held: [(usize, usize); 2]) {
        match outcome {
            Ok(_) => self.accepted.push(what),
            Err(error) => {
                // A call that breaks for another reason is not a refusal.
                assert!(
                    error.contains("declare"),
                    "{what} failed otherwise: {error}"
                );
                assert_eq!(held[0], held[1], "{what} took memory before {error}");
            }
        }
    }

    fn verdict(self) {
        assert!(self.accepted.is_empty(), "accepted: {:#?}", self.accepted);
    }
}

/// The weights a call declares to decode `[n, z, side, side]` with the decoder at `path`.
fn decoder(path: &std::path::Path, n: usize, side: usize) -> String {
    format!(
        r#"{{"kind": "autoencoder_kl.decoder", "path": {:?}, "latent": [{n}, {side}, {side}]}}"#,
        path.to_str().unwrap()
    )
}

/// One way a worker decodes `[n, z, side, side]` on a handle: the pixels, or the error
/// the export left. A decode that fails has to leave the image as it was.
type Decode = unsafe fn(*mut DkVaeEngineHandle, usize, usize) -> Result<Vec<f32>, String>;

/// A latent of `[n, z, side, side]` for `handle`, and an unwritten image of the shape it
/// decodes to.
unsafe fn latent_and_image(
    handle: *mut DkVaeEngineHandle,
    n: usize,
    side: usize,
) -> (Vec<f32>, Vec<f32>) {
    let latent = (0..n * dk_vae_z_channels(handle) * side * side)
        .map(|i| (i % 17) as f32 / 17.0 - 0.5)
        .collect();
    let mut shape = [0; 4];
    assert_eq!(
        dk_flux_vae_image_shape(handle, n, side, side, &mut shape),
        0,
        "{}",
        last_error()
    );
    (latent, vec![f32::NAN; shape.iter().product()])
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
    let (latent, mut image) = latent_and_image(handle, n, side);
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
    let (latent, mut image) = latent_and_image(handle, n, side);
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

/// `handle` for one call under `grant`: the grant is bound to it on this thread, as every
/// managed call binds before it runs. A binding starts one call.
unsafe fn under(grant: u64, handle: *mut DkVaeEngineHandle) -> *mut DkVaeEngineHandle {
    assert_eq!(
        dk_managed_vae_engine_bind(grant, handle),
        0,
        "{}",
        last_error()
    );
    handle
}

/// The exports that decode on `backend`.
unsafe fn decodes(backend: *const DkBackendHandle) -> Vec<(&'static str, Decode)> {
    let mut exports: Vec<(&str, Decode)> = vec![("dk_flux_vae_decode_f32", decode_host)];
    if (*backend).backend.kind() != BackendKind::Cuda {
        exports.push(("dk_vae_decode_device", decode_device));
    }
    exports
}

/// A call declared one latent of `side` by `side`, and its admission counted the pixels
/// of one. Four times that, as one latent of twice the side or as four latents, is
/// refused by every export that decodes, with nothing taken, and the handle goes on
/// decoding what was declared and a latent of half the side. The larger decodes run
/// under a grant that declared them, and are refused again once a call that declared
/// the small latent is bound: the grant bound for the call decides, not the one the
/// decoder was loaded under or the last one it ran under.
unsafe fn a_decoder_is_held_to_what_its_call_declared(path: &std::path::Path, side: usize) {
    let checkpoint = c(path.to_str().unwrap());
    let mut judge = Judge::default();
    let backend = dk_backend_create(BUDGET);
    assert!(!backend.is_null(), "{}", last_error());
    let device = &(*backend).backend;
    let exports = decodes(backend);
    let held = || {
        (
            device.pool().stats().held_bytes(),
            HostRamPool::global().held_bytes(),
        )
    };
    let larger = [
        ("one latent of twice the side", 1, 2 * side),
        ("four latents", 4, side),
    ];
    let call = |n, side| format!("[{}]", decoder(path, n, side));

    let small = open_on(&call(1, side), backend, GRANTED);
    let handle = dk_managed_vae_engine_create(small, backend, checkpoint.as_ptr());
    assert!(!handle.is_null(), "{}", last_error());
    let mut refuses_the_larger = |grant: u64, when: &str| {
        for (export, decode) in &exports {
            let declared = decode(under(grant, handle), 1, side)
                .unwrap_or_else(|error| panic!("{export} of the declared latent {when}: {error}"));
            for (what, n, side) in larger {
                let bound = under(grant, handle);
                let before = held();
                let outcome = decode(bound, n, side);
                judge.larger(
                    format!("{export} decoded {what} for a call that declared one, {when}"),
                    outcome,
                    [before, held()],
                );
            }
            let after = decode(under(grant, handle), 1, side)
                .unwrap_or_else(|error| panic!("{export} of the declared latent again: {error}"));
            assert!(
                after == declared,
                "{export} decodes differently after the larger decodes"
            );
            decode(under(grant, handle), 1, side / 2).unwrap_or_else(|error| {
                panic!("{export} of a latent of half the declared side: {error}")
            });
        }
    };
    refuses_the_larger(small, "under the grant the decoder was loaded with");
    dk_managed_grant_close(small);

    // A call that declares the larger decodes runs them on the same handle.
    for (_, n, side) in larger {
        let large = open_on(&call(n, side), backend, GRANTED);
        for (export, decode) in &exports {
            decode(under(large, handle), n, side).unwrap_or_else(|error| {
                panic!("{export} of the [{n}, {side}, {side}] its call declared: {error}")
            });
        }
        dk_managed_grant_close(large);
    }

    let small = open_on(&call(1, side), backend, GRANTED);
    refuses_the_larger(small, "bound after calls that declared more");
    dk_managed_grant_close(small);

    dk_vae_engine_destroy(handle);
    dk_backend_destroy(backend);
    judge.verdict();
}

#[test]
fn a_decode_larger_than_the_call_declared_is_refused_before_it_takes_memory() {
    let _device = dinkster_hal::device_test_guard();
    let path = support::write_tiny_autoencoder_kl("declared-shapes");
    unsafe { a_decoder_is_held_to_what_its_call_declared(&path, 8) };
    support::remove(&path);
}

/// The same with a Flux autoencoder, whose latents decode to eight times their side.
#[test]
#[ignore = "needs DINKSTER_FLUX_VAE, the path of a Flux autoencoder checkpoint"]
fn a_flux_decode_larger_than_the_call_declared_is_refused_before_it_takes_memory() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_FLUX_VAE").expect("DINKSTER_FLUX_VAE names the checkpoint");
    unsafe { a_decoder_is_held_to_what_its_call_declared(path.as_ref(), 4) };
}

/// Encodes one 32 by 32 image on `handle`: the latent, or the error the export left. An
/// encode that fails has to leave the latent as it was. The buffer has room for the mean
/// and the variance of the posterior; the export writes the mean.
unsafe fn encode(handle: *mut DkVaeEngineHandle) -> Result<Vec<f32>, String> {
    let image: Vec<f32> = (0..3 * 32 * 32)
        .map(|i| (i % 23) as f32 / 23.0 - 0.5)
        .collect();
    let mean = dk_vae_z_channels(handle) * 4 * 4;
    let mut latent = vec![f32::NAN; 2 * mean];
    let status = dk_vae_encode_host_f32(handle, image.as_ptr(), 1, 32, 32, latent.as_mut_ptr());
    if status != 0 {
        assert!(
            latent.iter().all(|v| v.is_nan()),
            "an encode that failed wrote to its latent"
        );
        return Err(last_error());
    }
    let written = latent.iter().take_while(|v| v.is_finite()).count();
    assert!(
        written == mean || written == 2 * mean,
        "the encode wrote {written} values"
    );
    latent.truncate(written);
    Ok(latent)
}

/// `autoencoder_kl.decoder` declares a decode: its admission counted the decoder's
/// weights and the pixels of the declared latent. An encode on the handle runs weights
/// and makes copies the call declared nothing of, and is refused with nothing taken. A
/// handle loaded without a grant, outside managed execution, encodes as before.
#[test]
#[ignore = "needs DINKSTER_FLUX_VAE, the path of a Flux autoencoder checkpoint, which has an encoder"]
fn an_encode_on_a_decoder_whose_call_declared_only_a_decode_is_refused() {
    let _device = dinkster_hal::device_test_guard();
    let path = std::env::var("DINKSTER_FLUX_VAE").expect("DINKSTER_FLUX_VAE names the checkpoint");
    let checkpoint = c(&path);
    let mut judge = Judge::default();
    unsafe {
        // The direct API, before any call is managed in this process.
        let own = dk_backend_create(BUDGET);
        assert!(!own.is_null(), "{}", last_error());
        let direct = dk_vae_engine_create(own, checkpoint.as_ptr());
        assert!(!direct.is_null(), "{}", last_error());
        let expected = encode(direct).unwrap_or_else(|error| panic!("a direct encode: {error}"));
        dk_vae_engine_destroy(direct);
        dk_backend_destroy(own);

        let backend = dk_backend_create(BUDGET);
        assert!(!backend.is_null(), "{}", last_error());
        let device = &(*backend).backend;
        let held = || {
            (
                device.pool().stats().held_bytes(),
                HostRamPool::global().held_bytes(),
            )
        };
        let grant = open_on(
            &format!("[{}]", decoder(path.as_ref(), 1, 4)),
            backend,
            GRANTED,
        );
        let handle = dk_managed_vae_engine_create(grant, backend, checkpoint.as_ptr());
        assert!(!handle.is_null(), "{}", last_error());
        decode_host(under(grant, handle), 1, 4)
            .unwrap_or_else(|error| panic!("the declared decode: {error}"));
        let bound = under(grant, handle);
        let before = held();
        let outcome = encode(bound);
        if let Ok(latent) = &outcome {
            assert!(
                *latent == expected,
                "the managed handle encodes differently from the direct one"
            );
        }
        judge.larger(
            "dk_vae_encode_host_f32 encoded an image for a call that declared only a decode"
                .to_string(),
            outcome,
            [before, held()],
        );
        decode_host(under(grant, handle), 1, 4)
            .unwrap_or_else(|error| panic!("the declared decode, again: {error}"));
        dk_managed_grant_close(grant);
        dk_vae_engine_destroy(handle);
        dk_backend_destroy(backend);
    }
    judge.verdict();
}

/// A call that runs two decoders declares a latent for each. A decoder is held to the
/// declaration of its own checkpoint: the larger latent the call declared for the other
/// decoder, which is weights of the same kind, is not its to decode.
#[test]
fn a_decoder_is_held_to_the_declaration_of_its_own_checkpoint() {
    let _device = dinkster_hal::device_test_guard();
    let (small, large) = (
        support::write_tiny_autoencoder_kl("declared-small"),
        support::write_tiny_autoencoder_kl("declared-large"),
    );
    let mut judge = Judge::default();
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
        let both = format!("[{}, {}]", decoder(&small, 1, 8), decoder(&large, 1, 16));
        let grant = open_on(&both, backend, GRANTED);
        let load = |path: &std::path::Path| {
            let handle =
                dk_managed_vae_engine_create(grant, backend, c(path.to_str().unwrap()).as_ptr());
            assert!(!handle.is_null(), "{}", last_error());
            handle
        };
        let (on_small, on_large) = (load(&small), load(&large));
        for (export, decode) in decodes(backend) {
            for (handle, side) in [(on_small, 8), (on_large, 16)] {
                decode(under(grant, handle), 1, side).unwrap_or_else(|error| {
                    panic!("{export} of the latent declared for its decoder: {error}")
                });
            }
            let bound = under(grant, on_small);
            let before = held();
            let outcome = decode(bound, 1, 16);
            judge.larger(
                format!(
                    "{export} decoded on the decoder declared for 8 by 8 the 16 by 16 latent \
                     declared for the call's other decoder"
                ),
                outcome,
                [before, held()],
            );
        }
        dk_managed_grant_close(grant);
        dk_vae_engine_destroy(on_small);
        dk_vae_engine_destroy(on_large);
        dk_backend_destroy(backend);
    }
    support::remove(&small);
    support::remove(&large);
    judge.verdict();
}

/// What `dk_host_admit` makes of `spec`, given whole and as written: the bytes the call
/// has to be able to allocate, or what the entry said in refusing. The pool counts the
/// bytes while the admission is open and nothing of it afterwards.
unsafe fn admitted_alone(spec: &str) -> Result<usize, String> {
    let text = c(spec);
    let pool = HostRamPool::global();
    let before = pool.required_bytes();
    let none = std::ptr::null();
    let mut sizes = [usize::MAX; 2];
    let admission = dk_host_admit(text.as_ptr(), none, 0, none, 0, &mut sizes);
    let answer = if admission.is_null() {
        Err(last_error())
    } else {
        assert_eq!(pool.required_bytes() - before, sizes[0], "{spec}");
        dk_host_admission_release(admission);
        Ok(sizes[0])
    };
    assert_eq!(pool.required_bytes(), before, "an admission of {spec}");
    answer
}

/// What `dk_managed_grant_open` makes of `spec`, read and counted as `admitted_alone`
/// reads and counts the other entry.
unsafe fn granted(spec: &str) -> Result<usize, String> {
    let text = c(spec);
    let pool = HostRamPool::global();
    let before = pool.required_bytes();
    let none = std::ptr::null();
    let mut sizes = [usize::MAX; 2];
    let grant = dk_managed_grant_open(text.as_ptr(), none, 0, none, 0, &mut sizes);
    let answer = if grant == 0 {
        Err(last_error())
    } else {
        assert_eq!(pool.required_bytes() - before, sizes[0], "{spec}");
        dk_managed_grant_close(grant);
        Ok(sizes[0])
    };
    assert_eq!(pool.required_bytes(), before, "a grant for {spec}");
    answer
}

/// Whether the two entries made the same of a spec: the same bytes, or a refusal from
/// each. What a refusal says is not compared: the entries word the same refusal apart.
fn agree(alone: &Result<usize, String>, granted: &Result<usize, String>) -> bool {
    match (alone, granted) {
        (Ok(alone), Ok(granted)) => alone == granted,
        (Err(_), Err(_)) => true,
        _ => false,
    }
}

/// What a call with no weights and `call` in its spec has to be able to allocate, through
/// both entries that admit a call, which have to agree: the copies of its own data.
unsafe fn admitted_copies(call: &str) -> Result<usize, String> {
    let spec = format!(r#"{{"weights": [], {call}}}"#);
    let (alone, granted) = (admitted_alone(&spec), granted(&spec));
    assert!(
        agree(&alone, &granted),
        "the two entries admit {call} differently: {alone:?} alone, {granted:?} for a grant"
    );
    alone
}

/// The runtime works out the copies a sampler makes of a call's conditioning from what
/// the caller knows of each stream: the bytes it is stored in or the shape of its tensor,
/// and its element type. A sampler holds every value as an `f32`, copies the positive
/// stream always and the negative only when guidance runs it, and makes one copy for the
/// call however many devices run it. The caller sums nothing.
#[test]
fn an_admission_counts_the_copies_of_each_stream_the_sampler_runs_from_the_callers_facts() {
    let _device = dinkster_hal::device_test_guard();
    let copies = |call: &str| unsafe { admitted_copies(call) };
    let conditioning = |facts: &str| copies(&format!(r#""conditioning": {{{facts}}}"#));
    // Ten values, stored four ways: forty bytes of `f32` each time.
    for stored in [
        r#""storage_bytes": 40"#,
        r#""storage_bytes": 20, "dtype": "F16""#,
        r#""storage_bytes": 20, "dtype": "BF16""#,
        r#""storage_bytes": 80, "dtype": "F64""#,
        r#""shape": [1, 2, 5]"#,
        r#""shape": [2, 5], "dtype": "F16""#,
    ] {
        let positive = format!(r#""cfg": 1.0, "positive": {{{stored}}}"#);
        assert_eq!(conditioning(&positive), Ok(40), "{stored}");
    }
    // Without guidance the negative is not run and not counted. With it, both are,
    // each with its own size and type.
    let both =
        r#""positive": {"storage_bytes": 40}, "negative": {"shape": [3, 7], "dtype": "BF16"}"#;
    assert_eq!(conditioning(&format!(r#""cfg": 1.0, {both}"#)), Ok(40));
    assert_eq!(
        conditioning(&format!(r#""cfg": 7.0, {both}"#)),
        Ok(40 + 3 * 7 * 4)
    );
    assert_eq!(
        conditioning(&format!(r#""cfg": 0.0, {both}"#)),
        Ok(40 + 3 * 7 * 4)
    );
    // One copy for the call on two devices, beside the caller's other data.
    let on_two = format!(r#""ranks": 2, "extra": 9, "conditioning": {{"cfg": 7.0, {both}}}"#);
    assert_eq!(copies(&on_two), Ok(9 + 40 + 3 * 7 * 4));
    assert_eq!(copies(r#""extra": 9"#), Ok(9));

    // Facts that do not say what will be copied are refused, never counted as nothing.
    for (unknown, why) in [
        (
            r#""cfg": 7.0, "positive": {"storage_bytes": 40}"#,
            "guidance with no negative",
        ),
        (r#""cfg": 1.0, "positive": {}"#, "neither bytes nor shape"),
        (
            r#""cfg": 1.0, "positive": {"storage_bytes": 40, "shape": [10]}"#,
            "both",
        ),
        (
            r#""cfg": 1.0, "positive": {"storage_bytes": 40, "dtype": "I8"}"#,
            "no float type",
        ),
        (r#""positive": {"storage_bytes": 40}"#, "no guidance scale"),
    ] {
        assert!(conditioning(unknown).is_err(), "admitted with {why}");
    }
}

/// `dk_managed_grant_open` makes of a call's spec what `dk_host_admit` makes of it,
/// whatever the spec says: the same bytes, or a refusal from each. That holds for a
/// spec both admit, for keys neither reads, for a schedule that says more than its
/// steps and sampler, for a key given twice at either depth, for values of the wrong
/// type and for text that is not a spec at all. It says nothing of which of those an
/// admission should refuse: a stricter or looser admission passes this as long as a
/// grant follows it.
///
/// `latent` is the one key the entries read apart, and the only difference allowed:
/// the grant reads it as the sample the call may draw, and the admission, which does
/// not read it and admits keys it does not read, answers a spec with a latent as it
/// answers the spec without.
#[test]
fn a_grant_reads_a_spec_as_the_admission_alone_reads_it() {
    let _device = dinkster_hal::device_test_guard();
    let schedule = r#""schedule": {"steps": 20, "sampler": "euler"}"#;
    let mut differing = Vec::new();
    for spec in [
        r#"{"weights": []}"#.to_string(),
        r#"{"weights": [], "extra": 9}"#.to_string(),
        r#"{"weights": [], "ranks": 2, "extra": 9}"#.to_string(),
        format!(r#"{{"weights": [], "extra": 9, {schedule}}}"#),
        r#"{"weights": [], "extra": 9, "schedule": null}"#.to_string(),
        // Keys neither entry reads, once and twice.
        r#"{"weights": [], "extra": 9, "surprise": 1}"#.to_string(),
        r#"{"weights": [], "extra": 9, "surprise": 1, "surprise": 2}"#.to_string(),
        r#"{"weights": [], "extra": 9, "surprise": {"weights": 3, "extra": "nine"}}"#.to_string(),
        // A schedule that says more or less than its steps and sampler.
        r#"{"weights": [], "extra": 9, "schedule": {"steps": 20, "sampler": "euler", "shift": 3.0}}"#.to_string(),
        r#"{"weights": [], "extra": 9, "schedule": {"steps": 20}}"#.to_string(),
        r#"{"weights": [], "extra": 9, "schedule": {"steps": "many", "sampler": "euler"}}"#.to_string(),
        r#"{"weights": [], "extra": 9, "schedule": {}}"#.to_string(),
        // A key given twice, with the same value and with another, first and last.
        r#"{"weights": [], "extra": 9, "extra": 9}"#.to_string(),
        r#"{"weights": [], "extra": 9, "extra": 7}"#.to_string(),
        r#"{"weights": [], "extra": "nine", "extra": 9}"#.to_string(),
        r#"{"weights": [], "weights": [], "extra": 9}"#.to_string(),
        r#"{"weights": [], "extra": 9, "ranks": 1, "ranks": 1}"#.to_string(),
        r#"{"weights": [], "extra": 9, "ranks": 0, "ranks": 1}"#.to_string(),
        format!(r#"{{"weights": [], "extra": 9, {schedule}, {schedule}}}"#),
        format!(r#"{{"weights": [], "extra": 9, {schedule}, "schedule": null}}"#),
        r#"{"weights": [], "extra": 9, "schedule": {"steps": 20, "steps": 20, "sampler": "euler"}}"#.to_string(),
        r#"{"weights": [], "extra": 9, "schedule": {"steps": 20, "sampler": "euler", "sampler": "heun"}}"#.to_string(),
        // The same inside the conditioning a call samples with.
        r#"{"weights": [], "conditioning": {"cfg": 1.0, "positive": {"storage_bytes": 40}}}"#
            .to_string(),
        r#"{"weights": [], "conditioning": {"cfg": 1.0, "positive": {"storage_bytes": 40}, "surprise": 1}}"#
            .to_string(),
        r#"{"weights": [], "conditioning": {"cfg": 1.0, "cfg": 7.0, "positive": {"storage_bytes": 40}}}"#
            .to_string(),
        r#"{"weights": [], "conditioning": {"cfg": 1.0, "positive": {"storage_bytes": 40, "storage_bytes": 80}}}"#
            .to_string(),
        r#"{"weights": [], "conditioning": {"cfg": 1.0, "positive": {"storage_bytes": 40, "surprise": 1}}}"#
            .to_string(),
        // Values of the wrong type or out of range.
        r#"{"weights": [], "ranks": 0}"#.to_string(),
        r#"{"weights": [], "extra": "nine"}"#.to_string(),
        r#"{"weights": [], "extra": -1}"#.to_string(),
        r#"{"weights": [], "extra": 9.5}"#.to_string(),
        r#"{"weights": 3}"#.to_string(),
        r#"{"weights": [{"kind": "no.such.kind", "path": "x"}]}"#.to_string(),
        // Not a spec.
        r#"{"extra": 9}"#.to_string(),
        "{}".to_string(),
        "[]".to_string(),
        "null".to_string(),
        r#"{"weights": ["#.to_string(),
        r#"{"weights": [],}"#.to_string(),
        r#"{"weights": []} trailing"#.to_string(),
        "not json".to_string(),
        String::new(),
    ] {
        let (alone, granted) = unsafe { (admitted_alone(&spec), granted(&spec)) };
        if !agree(&alone, &granted) {
            differing.push(format!("{spec}\n    alone:   {alone:?}\n    a grant: {granted:?}"));
        }
    }

    // The key only the grant reads does not change what the admission alone answers.
    let plain = r#""weights": [], "extra": 9"#;
    let unread = unsafe { admitted_alone(&format!("{{{plain}}}")) };
    assert_eq!(unread, Ok(9));
    for (latent, the_grant_admits) in [
        (r#""latent": [1, 16, 96, 128]"#, true),
        (r#""latent": null"#, true),
        (r#""latent": "wide""#, false),
    ] {
        let spec = format!("{{{plain}, {latent}}}");
        let (alone, granted) = unsafe { (admitted_alone(&spec), granted(&spec)) };
        let as_the_grant_reads_it = if the_grant_admits {
            granted == unread
        } else {
            granted.is_err()
        };
        if alone != unread || !as_the_grant_reads_it {
            differing.push(format!(
                "{spec}\n    alone:   {alone:?}\n    a grant: {granted:?}"
            ));
        }
    }
    assert!(
        differing.is_empty(),
        "the two entries make different calls of the same spec:\n{}",
        differing.join("\n")
    );
}

/// What a caller of `dk_host_admit` could rely on before a grant read the same spec,
/// and still can: keys the admission does not read are admitted and count nothing,
/// at the top of a spec and inside its schedule, and a key it does read is refused
/// when it is given twice, as a duplicate and whether or not the two values agree.
/// Refusing more than this is a change for callers of the admission, to be ruled on
/// and not reached as a side effect of how a grant reads its spec.
///
/// The grant keeps the same rule for the key only it reads.
#[test]
fn an_admission_admits_keys_it_does_not_read_and_refuses_a_key_given_twice() {
    let _device = dinkster_hal::device_test_guard();
    let alone = |call: &str| unsafe { admitted_alone(&format!(r#"{{"weights": [], {call}}}"#)) };

    let schedule = r#""schedule": {"steps": 20, "sampler": "euler"}"#;
    for (admitted, bytes) in [
        (r#""extra": 9"#.to_string(), 9),
        (r#""extra": 9, "surprise": 1"#.to_string(), 9),
        (r#""surprise": {"extra": 7}, "extra": 9"#.to_string(), 9),
        (format!(r#""extra": 9, {schedule}"#), 9),
        (r#""extra": 9, "schedule": {"steps": 20, "sampler": "euler", "shift": 3.0}"#.to_string(), 9),
        (r#""extra": 9, "schedule": {"shift": 3.0, "sigmas": [1.0, 0.0], "steps": 20, "sampler": "euler"}"#.to_string(), 9),
        (r#""extra": 9, "latent": "wide""#.to_string(), 9),
        (r#""ranks": 2"#.to_string(), 0),
    ] {
        assert_eq!(alone(&admitted), Ok(bytes), "{admitted}");
    }

    for (twice, key) in [
        (r#""extra": 9, "extra": 9"#.to_string(), "extra"),
        (r#""extra": 9, "extra": 7"#.to_string(), "extra"),
        (r#""weights": [], "extra": 9"#.to_string(), "weights"),
        (r#""extra": 9, "ranks": 1, "ranks": 1"#.to_string(), "ranks"),
        (format!(r#""extra": 9, {schedule}, {schedule}"#), "schedule"),
        (
            r#""extra": 9, "schedule": {"steps": 20, "steps": 20, "sampler": "euler"}"#.to_string(),
            "steps",
        ),
        (
            r#""extra": 9, "schedule": {"steps": 20, "sampler": "euler", "sampler": "heun"}"#
                .to_string(),
            "sampler",
        ),
    ] {
        let refused = alone(&twice).expect_err(&twice);
        assert!(
            refused.contains(&format!("duplicate field `{key}`")),
            "{twice} was refused for another reason: {refused}"
        );
        // A grant refuses the same spec for the same reason.
        let refused =
            unsafe { granted(&format!(r#"{{"weights": [], {twice}}}"#)) }.expect_err(&twice);
        assert!(
            refused.contains(&format!("duplicate field `{key}`")),
            "a grant for {twice} was refused for another reason: {refused}"
        );
    }

    let latent = r#""latent": [1, 16, 96, 128]"#;
    let twice = format!(r#"{{"weights": [], "extra": 9, {latent}, {latent}}}"#);
    let refused = unsafe { granted(&twice) }.expect_err(&twice);
    assert!(refused.contains("duplicate field `latent`"), "{refused}");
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
/// channels of host memory that no admission counted. A patch's layout states the copy
/// apart from its weights (`hints`), by the rule the sampler sizes a hint with, and an
/// admission counts it beside them; a hint is 24 channels or 49 and nothing else.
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
        unnamed.hints, narrow.hints,
        "a hint is 24 channels unless the call says"
    );
    assert_eq!(narrow.hints, 24 * voxels * size_of::<f32>());
    assert_eq!(wide.hints - narrow.hints, 25 * voxels * size_of::<f32>());
    for (channels, counted) in [(24, narrow.hints), (49, wide.hints)] {
        assert_eq!(
            Control::hint_values(channels, latent).unwrap() * size_of::<f32>(),
            counted,
            "the admission and the sampler size a hint of {channels} channels alike"
        );
    }
    assert_eq!(
        (wide.total, wide.streamed, wide.largest, wide.per_rank),
        (
            narrow.total,
            narrow.streamed,
            narrow.largest,
            narrow.per_rank
        ),
        "the hint is the caller's, counted once and apart from the patch's weights"
    );
    for channels in [0, 1, 25, 48, 50] {
        assert!(
            Control::host_demand(&path, latent, Some(channels), false).is_err(),
            "a hint of {channels} channels was laid out"
        );
    }
    // Sampled whole, a rank's buffer is the same for both. Sampled in windows it has to
    // fit the crop of the wide hint, which is the whole of it for a video this short.
    assert_eq!(demand(Some(49), false).1, demand(Some(24), false).1);
    assert_eq!(demand(Some(49), true).1, 49 * voxels * size_of::<f32>());
    assert!(demand(Some(24), true).1 < 49 * voxels * size_of::<f32>());
    std::fs::remove_file(&path).unwrap();
}

/// What the sample export said to control hints of `channels` channels each, one for
/// every entry, for a video of `latent` frames, height and width, on a sampler whose
/// grant declared the patch at `patch`. The prompt is empty, so a call that gets past
/// its controls stops at its conditioning, before it samples. `grant` is the call's,
/// bound to the sampler for this one sample as every managed call binds, or 0 to bind
/// none.
unsafe fn sample_with_hints(
    grant: u64,
    handle: *mut DkDiffusionHandle,
    patch: &CStr,
    channels: &[usize],
    latent: [usize; 3],
) -> String {
    sample(grant, handle, patch, channels, latent, "")
}

/// Context windows of three latent frames that overlap by one, as the sample export
/// reads them.
const WINDOWS: &str = r#"{"temporal": {"schedule": "standard_static", "fuse_method": "pyramid", "context_length": 3, "context_overlap": 1}}"#;

/// `sample_with_hints` for a call sampled in the context windows `windows` describes,
/// or whole when it is empty.
unsafe fn sample(
    grant: u64,
    handle: *mut DkDiffusionHandle,
    patch: &CStr,
    channels: &[usize],
    [frames, height, width]: [usize; 3],
    windows: &str,
) -> String {
    if grant != 0 && dk_managed_diffusion_bind(grant, handle) != 0 {
        return last_error();
    }
    let hints: Vec<Vec<f32>> = channels
        .iter()
        .map(|channels| vec![0.0f32; channels * frames * height * width])
        .collect();
    let controls: Vec<Control> = hints
        .iter()
        .zip(channels)
        .map(|(hint, &channels)| Control {
            checkpoint: patch.as_ptr(),
            data: hint.as_ptr(),
            len: hint.len(),
            channels,
            strength: 1.0,
            start: 0.0,
            end: 1.0,
        })
        .collect();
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
    let (sampler, windows) = (c("euler"), c(windows));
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
        windows.as_ptr(),
        &empty,
        std::ptr::null(),
        std::ptr::null(),
        0,
        controls.as_ptr(),
        controls.len(),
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

/// Whether a call got past its controls and stopped at its conditioning: the sampler
/// was handed an empty prompt, which is not the conditioning a grant declares and is
/// not a prompt to import either.
fn past_the_controls(said: &str) -> bool {
    said.contains("Expected nonempty text rows")
        || said.contains("The call declared conditioning of")
}

/// A checkpoint no test can write, named by the environment, and the budget of the device
/// it loads on.
fn h3_fixture(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"))
}

fn h3_budget() -> usize {
    std::env::var("DINKSTER_H3_DEVICE_GIB")
        .map_or(16, |gib| gib.parse::<usize>().expect("a number of GiB"))
        << 30
}

/// A call declared one control hint of the control latent's 24 channels, and its
/// admission counted the copy of one. The sample export copies the hints it is handed,
/// so a hint of 49 channels for that call, one for a longer video than it declared, or
/// two hints for the patch it declared once are refused where the patch is checked
/// against the grant. The hints a call did declare, of 24 channels, of 49, and two of
/// them, get past the controls.
#[test]
#[ignore = "needs DINKSTER_H3_DIFFUSION and DINKSTER_H3_CONTROL, the paths of a MiniMax H3 checkpoint and of a Fun control patch for it"]
fn a_control_hint_larger_than_the_call_declared_is_refused_before_it_is_copied() {
    let _device = dinkster_hal::device_test_guard();
    let (diffusion, patch) = (
        h3_fixture("DINKSTER_H3_DIFFUSION"),
        h3_fixture("DINKSTER_H3_CONTROL"),
    );
    let budget = h3_budget();
    const LATENT: [usize; 3] = [5, 30, 52];
    // The weights of a call with one control for each entry, of those channels: the
    // control latent's when the call names none.
    let call = |controls: &[Option<usize>]| {
        let controls: Vec<String> = controls
            .iter()
            .map(|channels| {
                let channels = channels.map_or(String::new(), |c| format!(r#", "channels": {c}"#));
                format!(r#"{{"path": {patch:?}, "latent": {LATENT:?}{channels}}}"#)
            })
            .collect();
        format!(
            r#"[{{"kind": "minimax_h3.diffusion", "path": {diffusion:?}, "controls": [{}]}}]"#,
            controls.join(", ")
        )
    };
    let (checkpoint, patch_path, no_adapters) = (c(&diffusion), c(&patch), c("[]"));
    let mut accepted = Vec::new();
    unsafe {
        let backend = dk_backend_create(budget);
        assert!(!backend.is_null(), "{}", last_error());

        // The call that loads the sampler declares one hint of the control latent's
        // channels.
        let narrow = open_sampling_on(&call(&[None]), LATENT, backend, budget);
        let handle = dk_managed_h3_sampler_create(
            narrow,
            &(backend as *const DkBackendHandle),
            1,
            checkpoint.as_ptr(),
            no_adapters.as_ptr(),
        );
        assert!(!handle.is_null(), "{}", last_error());
        let host = HostRamPool::global().held_bytes();
        let said = sample_with_hints(narrow, handle, &patch_path, &[24], LATENT);
        assert!(past_the_controls(&said), "the declared hint: {said}");
        // Each call below samples what its grant named, so that only its hints are more
        // than it declared. The call with a hint for 9 frames names a sample of 9 frames
        // and declares, like the others, one hint for 5.
        const LONGER: [usize; 3] = [9, 30, 52];
        let judge = |grant: u64, what: &str, channels: &[usize], latent: [usize; 3]| {
            let mut wrong = Vec::new();
            let said = sample_with_hints(grant, handle, &patch_path, channels, latent);
            if past_the_controls(&said) {
                wrong.push(format!(
                    "{what} for a call that declared one hint of 24 channels and 5 frames"
                ));
            } else if about_the_sample(&said) || !said.contains("hint") {
                wrong.push(format!(
                    "{what} failed otherwise than for its hints: {said}"
                ));
            }
            if HostRamPool::global().held_bytes() != host {
                wrong.push(format!("{what} left host memory held"));
            }
            wrong
        };
        accepted.extend(judge(narrow, "a hint of 49 channels", &[49], LATENT));
        accepted.extend(judge(narrow, "two hints", &[24, 24], LATENT));
        // A sample the call did not name is refused as that, whatever its hints.
        let said = sample_with_hints(narrow, handle, &patch_path, &[24], LONGER);
        if !about_the_sample(&said) {
            accepted.push(format!(
                "a sample of 9 frames for a call that named 5 was not refused for the sample: \
                 {said}"
            ));
        }
        dk_managed_grant_close(narrow);

        let longer = open_sampling_on(&call(&[None]), LONGER, backend, budget);
        let bound = dk_managed_diffusion_bind(longer, handle);
        let said = last_error();
        if bound == 0 {
            accepted.extend(judge(longer, "a hint for 9 frames", &[24], LONGER));
        }
        dk_managed_grant_close(longer);
        assert_eq!(bound, 0, "{said}");

        // A call that declares the 49 channels, or the two hints, hands them over.
        for (declared, channels) in [(&[Some(49)][..], &[49][..]), (&[None, None], &[24, 24])] {
            let grant = open_sampling_on(&call(declared), LATENT, backend, budget);
            assert_eq!(
                dk_managed_diffusion_bind(grant, handle),
                0,
                "{}",
                last_error()
            );
            let said = sample_with_hints(grant, handle, &patch_path, channels, LATENT);
            assert!(
                past_the_controls(&said),
                "the declared hints of {channels:?} channels: {said}"
            );
            dk_managed_grant_close(grant);
        }

        dk_mgpu_diffusion_engine_destroy(handle);
        dk_backend_destroy(backend);
    }
    assert!(accepted.is_empty(), "accepted: {accepted:#?}");
}

/// A call that did not declare context windows was admitted for a sample run whole: a
/// rank's buffer for a control is sized for its modulation, not for a crop of the hint.
/// The same sample in context windows is work the call did not declare and is refused
/// before anything is copied for it, with a control and without one. A call that
/// declared windows runs them.
#[test]
#[ignore = "needs DINKSTER_H3_DIFFUSION and DINKSTER_H3_CONTROL, the paths of a MiniMax H3 checkpoint and of a Fun control patch for it"]
fn a_windowed_sample_for_a_call_that_declared_none_is_refused_before_it_is_copied() {
    let _device = dinkster_hal::device_test_guard();
    let (diffusion, patch) = (
        h3_fixture("DINKSTER_H3_DIFFUSION"),
        h3_fixture("DINKSTER_H3_CONTROL"),
    );
    let budget = h3_budget();
    const LATENT: [usize; 3] = [5, 30, 52];
    let call = |windowed: bool| {
        format!(
            r#"[{{"kind": "minimax_h3.diffusion", "path": {diffusion:?}, "windowed": {windowed}, "controls": [{{"path": {patch:?}, "latent": {LATENT:?}}}]}}]"#
        )
    };
    let (checkpoint, patch_path, no_adapters) = (c(&diffusion), c(&patch), c("[]"));
    let mut accepted = Vec::new();
    unsafe {
        let backend = dk_backend_create(budget);
        assert!(!backend.is_null(), "{}", last_error());
        let whole = open_sampling_on(&call(false), LATENT, backend, budget);
        let handle = dk_managed_h3_sampler_create(
            whole,
            &(backend as *const DkBackendHandle),
            1,
            checkpoint.as_ptr(),
            no_adapters.as_ptr(),
        );
        assert!(!handle.is_null(), "{}", last_error());
        let host = HostRamPool::global().held_bytes();
        let said = sample(whole, handle, &patch_path, &[24], LATENT, "");
        assert!(past_the_controls(&said), "the declared sample: {said}");
        for (what, channels) in [("with its control", &[24][..]), ("with no control", &[])] {
            let said = sample(whole, handle, &patch_path, channels, LATENT, WINDOWS);
            if past_the_controls(&said) {
                accepted.push(format!(
                    "a sample in context windows {what} for a call that declared none"
                ));
            } else {
                assert!(
                    said.contains("context windows") && !about_the_sample(&said),
                    "a windowed sample {what} failed otherwise than for its windows: {said}"
                );
            }
            assert_eq!(
                HostRamPool::global().held_bytes(),
                host,
                "a windowed sample {what} left host memory held"
            );
        }
        dk_managed_grant_close(whole);

        let windowed = open_sampling_on(&call(true), LATENT, backend, budget);
        assert_eq!(
            dk_managed_diffusion_bind(windowed, handle),
            0,
            "{}",
            last_error()
        );
        let said = sample(windowed, handle, &patch_path, &[24], LATENT, WINDOWS);
        assert!(past_the_controls(&said), "the declared windows: {said}");
        dk_managed_grant_close(windowed);

        dk_mgpu_diffusion_engine_destroy(handle);
        dk_backend_destroy(backend);
    }
    assert!(accepted.is_empty(), "accepted: {accepted:#?}");
}

/// One decode of a family's own decoder at a size: `Ok`, or the error the export left.
type H3Decode<'a, H> = &'a dyn Fn(*mut H, usize) -> Result<(), String>;

/// Holds a family's own decoder to what its call declared, as the autoencoder is held: the
/// call that loads it declares `small`, every export decodes that and is refused
/// `large`, with nothing taken, and a call that declared `large` runs it.
unsafe fn a_stage_decoder_is_held_to_what_its_call_declared<H>(
    declares: &dyn Fn(usize) -> String,
    [small, large]: [usize; 2],
    load: &dyn Fn(u64, *const DkBackendHandle) -> *mut H,
    bind: &dyn Fn(u64, *mut H) -> i32,
    decodes: &dyn Fn(
        *const DkBackendHandle,
    ) -> Vec<(
        &'static str,
        Box<dyn Fn(*mut H, usize) -> Result<(), String>>,
    )>,
) {
    let budget = h3_budget();
    let mut judge = Judge::default();
    let backend = dk_backend_create(budget);
    assert!(!backend.is_null(), "{}", last_error());
    let device = &(*backend).backend;
    let held = || {
        (
            device.pool().stats().held_bytes(),
            HostRamPool::global().held_bytes(),
        )
    };
    let grant = open_on(&declares(small), backend, budget);
    let handle = load(grant, backend);
    assert!(!handle.is_null(), "{}", last_error());
    let exports = decodes(backend);
    // A binding starts one decode, so the call binds its grant before each.
    let bound = |grant: u64| assert_eq!(bind(grant, handle), 0, "{}", last_error());
    for (export, decode) in &exports {
        let decode: H3Decode<H> = decode;
        bound(grant);
        decode(handle, small)
            .unwrap_or_else(|error| panic!("{export} of what was declared: {error}"));
        bound(grant);
        let before = held();
        let outcome = decode(handle, large);
        judge.larger(
            format!("{export} decoded {large} for a call that declared {small}"),
            outcome,
            [before, held()],
        );
        bound(grant);
        decode(handle, small)
            .unwrap_or_else(|error| panic!("{export} of what was declared, again: {error}"));
    }
    dk_managed_grant_close(grant);

    let grant = open_on(&declares(large), backend, budget);
    for (export, decode) in &exports {
        bound(grant);
        decode(handle, large)
            .unwrap_or_else(|error| panic!("{export} of the {large} its call declared: {error}"));
    }
    dk_managed_grant_close(grant);
    judge.verdict();
}

/// A lane of `backend` for the exports that decode in one.
unsafe fn lane(backend: *const DkBackendHandle) -> *const DkExecutionContextHandle {
    let lane = dk_execution_context_create(backend);
    assert!(!lane.is_null(), "{}", last_error());
    lane
}

/// A call declared the decode of one latent frame of 8 by 8, and its admission counted
/// the frames, tiles and plans of one. A frame of 16 by 16 is refused by both exports
/// that decode video.
#[test]
#[ignore = "needs DINKSTER_H3_VIDEO_VAE, the path of a MiniMax H3 video autoencoder checkpoint"]
fn an_h3_video_decode_larger_than_the_call_declared_is_refused_before_it_takes_memory() {
    let _device = dinkster_hal::device_test_guard();
    let path = h3_fixture("DINKSTER_H3_VIDEO_VAE");
    let checkpoint = c(&path);
    unsafe fn decode(
        handle: *mut DkMiniMaxVideoVaeHandle,
        lane: *const DkExecutionContextHandle,
        side: usize,
    ) -> Result<(), String> {
        let latent = vec![0.0f32; 24 * side * side];
        let mut shape = [0usize; 5];
        assert_eq!(
            dk_minimax_video_vae_output_shape(handle, 1, side, side, shape.as_mut_ptr()),
            0
        );
        let mut frames = vec![f32::NAN; shape.iter().product()];
        let (z, len, out, out_len) = (
            latent.as_ptr(),
            latent.len(),
            frames.as_mut_ptr(),
            frames.len(),
        );
        let status = if lane.is_null() {
            dk_minimax_video_vae_decode_f32(handle, z, len, 1, side, side, out, out_len)
        } else {
            dk_minimax_video_vae_decode_f32_with_ctx(
                handle, lane, z, len, 1, side, side, out, out_len,
            )
        };
        judged(status, frames).map(drop)
    }
    unsafe {
        a_stage_decoder_is_held_to_what_its_call_declared(
            &|side| {
                format!(
                    r#"[{{"kind": "minimax_h3.video_decoder", "path": {path:?}, "latent": [1, {side}, {side}]}}]"#
                )
            },
            [8, 16],
            &|grant, backend| {
                dk_managed_minimax_video_vae_create(grant, backend, checkpoint.as_ptr())
            },
            &|grant, handle| dk_managed_minimax_video_vae_bind(grant, handle),
            &|backend| {
                let lane = lane(backend);
                vec![
                    (
                        "dk_minimax_video_vae_decode_f32",
                        Box::new(|handle, side| decode(handle, std::ptr::null(), side)),
                    ),
                    (
                        "dk_minimax_video_vae_decode_f32_with_ctx",
                        Box::new(move |handle, side| decode(handle, lane, side)),
                    ),
                ]
            },
        );
    }
}

/// A call declared the decode of 4 latent steps of audio, and its admission counted the
/// waveform of 4. Sixteen steps are refused by both exports that decode audio.
#[test]
#[ignore = "needs DINKSTER_H3_AUDIO_VAE, the path of a MiniMax H3 audio autoencoder checkpoint"]
fn an_h3_audio_decode_longer_than_the_call_declared_is_refused_before_it_takes_memory() {
    let _device = dinkster_hal::device_test_guard();
    let path = h3_fixture("DINKSTER_H3_AUDIO_VAE");
    let checkpoint = c(&path);
    /// Stereo samples the decoder writes for one latent step: its upsample rates multiply
    /// to 800.
    const SAMPLES_PER_STEP: usize = 2 * 800;
    unsafe fn decode(
        handle: *mut DkMiniMaxAudioVaeHandle,
        lane: *const DkExecutionContextHandle,
        steps: usize,
    ) -> Result<(), String> {
        let latent = vec![0.0f32; 32 * 2 * steps];
        let mut waveform = vec![f32::NAN; SAMPLES_PER_STEP * steps];
        let (z, len, out, out_len) = (
            latent.as_ptr(),
            latent.len(),
            waveform.as_mut_ptr(),
            waveform.len(),
        );
        let status = if lane.is_null() {
            dk_minimax_audio_vae_decode_f32(handle, z, len, steps, out, out_len)
        } else {
            dk_minimax_audio_vae_decode_f32_with_ctx(handle, lane, z, len, steps, out, out_len)
        };
        judged(status, waveform).map(drop)
    }
    unsafe {
        a_stage_decoder_is_held_to_what_its_call_declared(
            &|steps| {
                format!(
                    r#"[{{"kind": "minimax_h3.audio_decoder", "path": {path:?}, "steps": {steps}}}]"#
                )
            },
            [4, 16],
            &|grant, backend| {
                dk_managed_minimax_audio_vae_create(grant, backend, checkpoint.as_ptr())
            },
            &|grant, handle| dk_managed_minimax_audio_vae_bind(grant, handle),
            &|backend| {
                let lane = lane(backend);
                vec![
                    (
                        "dk_minimax_audio_vae_decode_f32",
                        Box::new(|handle, steps| decode(handle, std::ptr::null(), steps)),
                    ),
                    (
                        "dk_minimax_audio_vae_decode_f32_with_ctx",
                        Box::new(move |handle, steps| decode(handle, lane, steps)),
                    ),
                ]
            },
        );
    }
}

/// A Wan decoder is held to the latent its call declared, in each of its three sizes: a
/// call that declared one latent frame of 8 by 8 decodes that and is refused a frame of
/// 16 by 16, and a call that declared one frame is refused two.
#[test]
#[ignore = "needs DINKSTER_WAN_VAE, the path of a Wan 2.1 or Wan 2.2 autoencoder checkpoint"]
fn a_wan_decode_larger_than_the_call_declared_is_refused_before_it_takes_memory() {
    let _device = dinkster_hal::device_test_guard();
    let path = h3_fixture("DINKSTER_WAN_VAE");
    let checkpoint = c(&path);
    unsafe fn decode(handle: *mut c_void, [frames, side]: [usize; 2]) -> Result<(), String> {
        let channels = dk_wan_video_vae_latent_channels(handle);
        let latent = vec![0.0f32; channels * frames * side * side];
        let mut shape = [0usize; 4];
        assert_eq!(
            dk_wan_video_vae_decoded_shape(handle, frames, side, side, &mut shape),
            0
        );
        let mut video = vec![f32::NAN; shape.iter().product()];
        let status = dk_wan_video_vae_decode_f32(
            handle,
            latent.as_ptr(),
            frames,
            side,
            side,
            video.as_mut_ptr(),
            video.len(),
        );
        judged(status, video).map(drop)
    }
    // The sizes of each run are `[frames, side]` with one of the two held still.
    type Sized = fn(usize) -> [usize; 2];
    let runs: [(Sized, [usize; 2]); 2] =
        [(|side| [1, side], [8, 16]), (|frames| [frames, 8], [1, 2])];
    for (sized, sizes) in runs {
        unsafe {
            a_stage_decoder_is_held_to_what_its_call_declared(
                &|size| {
                    let [frames, side] = sized(size);
                    format!(
                        r#"[{{"kind": "wan.video_decoder", "path": {path:?}, "latent": [{frames}, {side}, {side}]}}]"#
                    )
                },
                sizes,
                &|grant, backend| {
                    dk_managed_wan_video_vae_create(grant, backend, checkpoint.as_ptr())
                },
                &|grant, handle| dk_managed_wan_video_vae_bind(grant, handle),
                &|_| {
                    vec![(
                        "dk_wan_video_vae_decode_f32",
                        Box::new(move |handle, size| decode(handle.cast(), sized(size))),
                    )]
                },
            );
        }
    }
}

/// One sample of a text-to-video or text-to-image sampler with no prompt, of `steps`
/// steps of `sampler` from a latent of `size`, under `grant`: what the export said in
/// refusing it. A call with no prompt never samples.
type TextSample<'a> = &'a dyn Fn(u64, *mut DkDiffusionHandle, usize, &str, &[usize]) -> String;

/// Whether a sample with no prompt got past the sample its call declared: it stopped at
/// its output buffer or at its conditioning, both of which are read after the sample is
/// held to the grant.
fn past_the_declared_sample(said: &str) -> bool {
    said.contains("Invalid latent output buffer") || past_the_controls(said)
}

/// Holds a sampler that reads text alone to the sample its call declared: `steps` steps
/// of euler from a latent of `declared`. That sample gets as far as its conditioning.
/// More steps, another sampler, and each latent of `others` are refused for the sample,
/// with no host memory taken, and a call that declared the first of `others` draws it.
unsafe fn a_text_sampler_is_held_to_the_sample_its_call_declared(
    kind: &str,
    path: &str,
    latent: &dyn Fn(&[usize]) -> String,
    declared: &[usize],
    others: &[&[usize]],
    load: &dyn Fn(u64, *const DkBackendHandle) -> *mut DkDiffusionHandle,
    sample: TextSample,
) {
    let budget = h3_budget();
    let call = |size: &[usize]| {
        format!(
            r#"{{"weights": [{{"kind": {kind:?}, "path": {path:?}}}], "schedule": {{"steps": 2, "sampler": "euler"}}, "latent": {}}}"#,
            latent(size)
        )
    };
    let mut accepted = Vec::new();
    let backend = dk_backend_create(budget);
    assert!(!backend.is_null(), "{}", last_error());
    let grant = open_spec(&call(declared), backend, budget);
    let handle = load(grant, backend);
    assert!(!handle.is_null(), "{}", last_error());
    let host = HostRamPool::global().held_bytes();
    let said = sample(grant, handle, 2, "euler", declared);
    assert!(
        past_the_declared_sample(&said),
        "the declared sample: {said}"
    );
    let mut undeclared: Vec<(String, usize, &str, &[usize])> = vec![
        (
            "3 steps for a call that declared 2".into(),
            3,
            "euler",
            declared,
        ),
        (
            "1 step for a call that declared 2".into(),
            1,
            "euler",
            declared,
        ),
        (
            "heun for a call that declared euler".into(),
            2,
            "heun",
            declared,
        ),
    ];
    for other in others {
        undeclared.push((
            format!("a latent of {other:?} for a call that declared {declared:?}"),
            2,
            "euler",
            other,
        ));
    }
    for (what, steps, sampler, size) in undeclared {
        let said = sample(grant, handle, steps, sampler, size);
        if past_the_declared_sample(&said) {
            accepted.push(what.clone());
        } else {
            assert!(about_the_sample(&said), "{what} failed otherwise: {said}");
        }
        assert_eq!(
            HostRamPool::global().held_bytes(),
            host,
            "{what} left host memory held"
        );
    }
    let said = sample(grant, handle, 2, "euler", declared);
    assert!(
        past_the_declared_sample(&said),
        "the declared sample, again: {said}"
    );
    dk_managed_grant_close(grant);

    let grant = open_spec(&call(others[0]), backend, budget);
    let said = sample(grant, handle, 2, "euler", others[0]);
    assert!(
        past_the_declared_sample(&said),
        "the other sample, declared: {said}"
    );
    dk_managed_grant_close(grant);
    dk_mgpu_diffusion_engine_destroy(handle);
    dk_backend_destroy(backend);
    assert!(accepted.is_empty(), "accepted: {accepted:#?}");
}

/// No prompt: a sample handed it stops at its conditioning at the latest.
const NO_TEXT: TextRows = TextRows {
    text: std::ptr::null(),
    text_len: 0,
};

/// A call declared two steps of euler from a Wan latent of two frames of 8 by 8. A sample
/// of another length, of another sampler, or of more or fewer frames, rows or columns is
/// refused before a prompt is copied for it.
#[test]
#[ignore = "needs DINKSTER_WAN_DIFFUSION, the path of a Wan checkpoint that samples from text alone"]
fn a_wan_sample_other_than_the_call_declared_is_refused_before_its_text_is_copied() {
    let _device = dinkster_hal::device_test_guard();
    let path = h3_fixture("DINKSTER_WAN_DIFFUSION");
    let checkpoint = c(&path);
    unsafe {
        a_text_sampler_is_held_to_the_sample_its_call_declared(
            "wan.diffusion",
            &path,
            // The channels are the model's: a declaration matches a sample in the rest.
            &|size| format!("[1, 48, {}, {}, {}]", size[0], size[1], size[2]),
            &[2, 8, 8],
            &[&[3, 8, 8], &[1, 8, 8], &[2, 16, 8], &[2, 8, 16], &[2, 4, 8]],
            &|grant, backend| {
                dk_managed_wan_sampler_create(grant, &backend, 1, checkpoint.as_ptr())
            },
            &|grant, handle, steps, sampler, size| {
                if dk_managed_diffusion_bind(grant, handle) != 0 {
                    return last_error();
                }
                let (sampler, strategy) = (c(sampler), c("auto"));
                // One value: no model's latent of these sizes, so a call that gets past
                // its declaration stops at its output buffer.
                let mut latent = [f32::NAN];
                let status = dk_wan_sample_f32(
                    handle,
                    &0,
                    1,
                    0,
                    steps,
                    1.0,
                    8.0,
                    sampler.as_ptr(),
                    strategy.as_ptr(),
                    &NO_TEXT,
                    std::ptr::null(),
                    size[0],
                    size[1],
                    size[2],
                    latent.as_mut_ptr(),
                    latent.len(),
                    None,
                    None,
                    None,
                );
                assert_ne!(status, 0, "a call with no prompt sampled");
                assert!(latent[0].is_nan(), "a call that failed wrote to its output");
                last_error()
            },
        );
    }
}

/// A call declared two steps of euler from a Qwen-Image latent of 8 by 8. A sample of
/// another length, of another sampler, or of another height or width is refused before a
/// prompt is copied for it.
#[test]
#[ignore = "needs DINKSTER_QWEN_IMAGE_DIFFUSION, the path of a Qwen-Image checkpoint"]
fn a_qwen_image_sample_other_than_the_call_declared_is_refused_before_its_text_is_copied() {
    let _device = dinkster_hal::device_test_guard();
    let path = h3_fixture("DINKSTER_QWEN_IMAGE_DIFFUSION");
    let checkpoint = c(&path);
    unsafe {
        a_text_sampler_is_held_to_the_sample_its_call_declared(
            "qwen_image.diffusion",
            &path,
            &|size| format!("[1, 16, {}, {}]", size[0], size[1]),
            &[8, 8],
            &[&[16, 8], &[8, 16], &[4, 8], &[16, 16]],
            &|grant, backend| {
                dk_managed_qwen_image_sampler_create(grant, &backend, 1, checkpoint.as_ptr())
            },
            &|grant, handle, steps, sampler, size| {
                if dk_managed_diffusion_bind(grant, handle) != 0 {
                    return last_error();
                }
                let (sampler, strategy) = (c(sampler), c("auto"));
                let mut latent = [f32::NAN];
                let status = dk_qwen_image_sample_f32(
                    handle,
                    &0,
                    1,
                    0,
                    steps,
                    1.0,
                    sampler.as_ptr(),
                    strategy.as_ptr(),
                    0.0,
                    &NO_TEXT,
                    std::ptr::null(),
                    size[0],
                    size[1],
                    latent.as_mut_ptr(),
                    latent.len(),
                    None,
                    None,
                    None,
                );
                assert_ne!(status, 0, "a call with no prompt sampled");
                assert!(latent[0].is_nan(), "a call that failed wrote to its output");
                last_error()
            },
        );
    }
}

/// The Wan and Qwen-Image exports as this file declares them reach the runtime: with no
/// handle each says so, whatever else it was handed.
#[test]
fn the_wan_and_qwen_image_exports_are_declared_as_the_runtime_exports_them() {
    let (sampler, strategy) = (c("euler"), c("auto"));
    let mut out = [f32::NAN];
    let none = std::ptr::null_mut();
    unsafe {
        let status = dk_wan_sample_f32(
            none,
            &0,
            1,
            0,
            2,
            1.0,
            8.0,
            sampler.as_ptr(),
            strategy.as_ptr(),
            &NO_TEXT,
            std::ptr::null(),
            2,
            8,
            8,
            out.as_mut_ptr(),
            1,
            None,
            None,
            None,
        );
        assert_ne!(status, 0);
        assert!(
            last_error().contains("Null diffusion handle"),
            "{}",
            last_error()
        );
        let status = dk_qwen_image_sample_f32(
            none,
            &0,
            1,
            0,
            2,
            1.0,
            sampler.as_ptr(),
            strategy.as_ptr(),
            0.0,
            &NO_TEXT,
            std::ptr::null(),
            8,
            8,
            out.as_mut_ptr(),
            1,
            None,
            None,
            None,
        );
        assert_ne!(status, 0);
        assert!(
            last_error().contains("Null diffusion handle"),
            "{}",
            last_error()
        );
        let status = dk_wan_video_vae_decode_f32(
            std::ptr::null_mut(),
            out.as_ptr(),
            1,
            8,
            8,
            out.as_mut_ptr(),
            1,
        );
        assert_ne!(status, 0);
        assert!(
            last_error().contains("Null Wan VAE handle"),
            "{}",
            last_error()
        );
        // Freeing no handle does nothing.
        dk_wan_video_vae_destroy(std::ptr::null_mut());
    }
    assert!(out[0].is_nan());
}

/// The sample export as this file declares it reaches the runtime: with no handle it
/// says so, whatever else it was handed.
#[test]
fn the_sample_export_is_declared_as_the_runtime_exports_it() {
    let said = unsafe { sample_with_hints(0, std::ptr::null_mut(), &c("patch"), &[24], [1, 2, 2]) };
    assert!(said.contains("Null diffusion handle"), "{said}");
}
