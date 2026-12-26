//! Wan text encoding and sampling for hosts that pass plain host buffers.
//!
//! The stages are the engines the rest of the runtime uses: `T5EncoderEngine` on a
//! UMT5-XXL checkpoint and the universal diffusion engine. `wan_vae` decodes what is
//! sampled. Nothing here takes a memory figure from the caller or reports one for it to
//! plan with.

use crate::sampling::{report_dispatch, DkDispatch};
use crate::{
    assigned_backends, cstr_to_str, diffusion_handle,
    host_admission::ConditioningStream,
    into_handle,
    managed::{conditioning_copied, ensure_declared_conditioning, Execution, Keep},
    set_err, ungranted_backend, weight_owners, DkBackendHandle, DkDiffusionHandle, DkWeightOwners,
};
use anyhow::{ensure, Context, Result};
use dinkster_hal::{CudaBackend, HostWeightOwner};
use dinkster_models::{
    managed::{AtRest, SampledLatent},
    text_encoders::{SpieceUnigramTokenizer, T5EncoderEngine},
    unified::{
        ConditioningBuffer, DiffusionConditioning, DiffusionFamilyKind, DiffusionTensorShape,
        UniversalMultiGpuEngine,
    },
    wan::{samples_from_text_alone, simple_sample_schedule},
};
use dinkster_nn::control_slots::wan_process_latent_out_inplace;
use dinkster_nn::orchestrator::ParkableStage;
use dinkster_samplers::{
    multigpu::MultiGpuDiffusionMode, torch_cpu_rng::prepare_multistream_seed_noise_f32, CFGGuider,
    SamplerKind,
};
use std::ffi::c_char;
use std::sync::Arc;

/// ComfyUI pads a Wan prompt to this many tokens (`UMT5XXlTokenizer(min_length=512)`).
const UMT5_MIN_TOKENS: usize = 512;

pub(crate) const TEXT_ALONE: &str = "Expected a Wan checkpoint that samples from text alone";

fn status(result: Result<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// Returns 1 when this route samples `checkpoint`, 0 when it is some other model, and -1
/// when the file cannot be read.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_route_supports(checkpoint: *const c_char) -> i32 {
    match cstr_to_str(checkpoint).and_then(samples_from_text_alone) {
        Ok(supported) => i32::from(supported),
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// Opens a Wan checkpoint that samples from text alone on the given backends. The handle
/// is a diffusion handle: the `dk_diffusion_*` and `dk_mgpu_diffusion_engine_destroy`
/// exports apply.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_sampler_create(
    handles: *const *const DkBackendHandle,
    count: usize,
    checkpoint: *const c_char,
) -> *mut DkDiffusionHandle {
    let _span = dinkster_hal::span_trace::call("dk_wan_sampler_create");
    diffusion_handle(
        assigned_backends(handles, count).and_then(|backends| {
            let path = cstr_to_str(checkpoint)?;
            ensure!(samples_from_text_alone(path)?, TEXT_ALONE);
            UniversalMultiGpuEngine::spawn_on_backends(backends, path)
        }),
        DiffusionFamilyKind::Wan,
    )
}

/// One prompt: `[rows, width]` UMT5 states. The length is in f32 elements.
#[repr(C)]
pub struct DkWanPrompt {
    text: *const f32,
    text_len: usize,
}

/// Host bytes `conditioning` holds for a prompt with `text` values of UMT5 states: its
/// copy of them.
pub(crate) fn prompt_host_bytes(text: usize) -> usize {
    ConditioningBuffer::host_bytes(text)
}

unsafe fn conditioning(prompt: &DkWanPrompt, width: usize) -> Result<DiffusionConditioning> {
    ensure!(
        !prompt.text.is_null() && prompt.text_len > 0 && prompt.text_len % width == 0,
        "Expected nonempty text rows of width {width}"
    );
    Ok(DiffusionConditioning::new(
        std::slice::from_raw_parts(prompt.text, prompt.text_len).to_vec(),
        1,
        prompt.text_len / width,
        width,
    ))
}

/// Full denoise of one `[1, channels, frames, height, width]` latent from seeded noise on
/// the `simple` schedule at the sampling shift `shift`, as KSampler runs it behind
/// `ModelSamplingSD3`, on the `rank_count` ranks of the handle that `ranks` names, the
/// first of them as its rank zero, or on the first of those that its split uses.
/// `strategy` is the requested split. `latent` receives the result in the VAE's own
/// space. The cancellation probe may run on any sampling rank until the call returns.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_sample_f32(
    handle: *mut DkDiffusionHandle,
    ranks: *const usize,
    rank_count: usize,
    seed: u64,
    steps: usize,
    cfg: f32,
    shift: f64,
    sampler: *const c_char,
    strategy: *const c_char,
    positive: &DkWanPrompt,
    negative: *const DkWanPrompt,
    frames: usize,
    height: usize,
    width: usize,
    latent: *mut f32,
    latent_len: usize,
    cancelled: Option<extern "C" fn() -> bool>,
    progress: Option<extern "C" fn(usize, usize) -> bool>,
    dispatch: Option<DkDispatch>,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_wan_sample_f32");
    status(dinkster_hal::with_cancel_probe(cancelled, || -> Result<()> {
        let h = handle.as_mut().context("Null diffusion handle")?;
        let granted = crate::sampling::granted_ranks(ranks, rank_count)?;
        let name = cstr_to_str(sampler)?;
        let sampled = SampledLatent::Video { frames, height, width };
        let call = h.execution.run_sample(&granted, steps, name, sampled)?;
        let running = call.running.as_ref();
        ensure!(call.engine.family_kind() == DiffusionFamilyKind::Wan, "Expected Wan");
        let mode = MultiGpuDiffusionMode::parse(cstr_to_str(strategy)?)?;
        ensure!(cfg.is_finite(), "Invalid CFG");
        ensure!(
            SamplerKind::default_sde_eta(name) == 0.0,
            "Stochastic samplers require SDE settings"
        );
        let report = |event: dinkster_samplers::SamplerProgressEvent| {
            if let Some(callback) = progress {
                ensure!(
                    callback(event.step_idx, event.total_steps),
                    "Sampling progress callback failed"
                );
            }
            Ok(())
        };
        let guider = CFGGuider {
            progress_cb: Some(&report),
            cfg_scale: cfg,
            sampler: SamplerKind::from_name(name)?,
            ..Default::default()
        };
        let sigmas = simple_sample_schedule(shift, steps, guider.sampler)?;
        let channels = call.engine.out_channels();
        ensure!(
            call.engine.in_channels() == channels,
            "Expected a Wan model that reads the latent it predicts"
        );
        let shape = [1, channels, frames, height, width];
        ensure!(
            !latent.is_null()
                && latent_len > 0
                && shape.iter().copied().try_fold(1usize, usize::checked_mul) == Some(latent_len),
            "Invalid latent output buffer"
        );
        let dim = call.engine.context_dim();
        let runs_negative = crate::sampling::runs_negative(cfg);
        // The prompts have to be the conditioning the grant declared, before one is
        // copied.
        if running.is_some() {
            let text = |prompt: &DkWanPrompt| ConditioningStream::new(prompt.text_len, 0, Vec::new());
            let mut handed = vec![text(positive)];
            if runs_negative {
                handed.push(text(negative.as_ref().context("Missing negative prompt")?));
            }
            ensure_declared_conditioning(running, &handed)?;
        }
        // The grant's admission counts each text copy until it is made, and again once
        // this call lets it go.
        let pos = conditioning(positive, dim)?;
        let _positive = conditioning_copied(running, &pos);
        let neg = if runs_negative {
            Some(conditioning(negative.as_ref().context("Missing negative prompt")?, dim)?)
        } else {
            None
        };
        let _negative = neg.as_ref().and_then(|neg| conditioning_copied(running, neg));
        let noise = prepare_multistream_seed_noise_f32(&[&shape], seed, guider.seed_mode, None)?
            .pop()
            .context("Missing seeded noise")?;
        let out = call.engine.sample_f32(
            &granted,
            mode,
            &guider,
            noise,
            Vec::new(),
            DiffusionTensorShape::bcfhw(1, channels, frames, height, width),
            0,
            &sigmas,
            &pos,
            neg.as_ref(),
            &[],
            &[],
            |ranks, split, reason| report_dispatch(dispatch, ranks, split, reason),
        )?;
        ensure!(out.final_video_latent.len() == latent_len, "Unexpected sampled latent shape");
        let result = std::slice::from_raw_parts_mut(latent, latent_len);
        result.copy_from_slice(&out.final_video_latent);
        wan_process_latent_out_inplace(result, channels)
    }))
}

/// The UMT5-XXL encoder a Wan prompt is encoded with.
pub(crate) struct WanTextEncoder(T5EncoderEngine);

impl AtRest for WanTextEncoder {
    fn mapped_bytes(&self) -> usize {
        self.0.mapped_vmm_bytes()
    }

    fn host_weight_owners(&self) -> Vec<Arc<dyn HostWeightOwner>> {
        self.0.host_weight_owners()
    }

    fn is_parked(&self) -> bool {
        self.0.is_parked()
    }

    fn park(&mut self) -> Result<usize> {
        self.0.park_to_host()
    }
}

pub struct DkWanTextEncoderHandle {
    tokenizer: Arc<SpieceUnigramTokenizer>,
    /// Width of one UMT5 row.
    text_width: usize,
    pub(crate) execution: Execution<WanTextEncoder>,
}

/// Opens the UMT5-XXL encoder a Wan prompt is encoded with. The checkpoint carries its
/// tokenizer.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_text_encoder_create(
    backend: *const DkBackendHandle,
    checkpoint: *const c_char,
) -> *mut DkWanTextEncoderHandle {
    let _span = dinkster_hal::span_trace::call("dk_wan_text_encoder_create");
    into_handle(ungranted_backend(backend).and_then(|backend| {
        load_wan_text_encoder(backend, cstr_to_str(checkpoint)?, Keep::Ungranted)
    }))
}

pub(crate) fn load_wan_text_encoder(
    backend: &Arc<CudaBackend>,
    checkpoint: &str,
    keep: Keep,
) -> Result<DkWanTextEncoderHandle> {
    let engine = T5EncoderEngine::open(backend, checkpoint)?;
    ensure!(engine.is_umt5(), "Expected a UMT5-XXL text encoder");
    let tokenizer = engine
        .shared_spiece()
        .context("Expected a UMT5-XXL checkpoint that carries its tokenizer (`spiece_model`)")?;
    Ok(DkWanTextEncoderHandle {
        tokenizer,
        text_width: engine.hidden_size(),
        execution: keep.hold(WanTextEncoder(engine)),
    })
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_text_encoder_destroy(h: *mut DkWanTextEncoderHandle) {
    let _span = dinkster_hal::span_trace::call("dk_wan_text_encoder_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Width of one UMT5 row.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_text_width(h: &DkWanTextEncoderHandle) -> usize {
    h.text_width
}

/// Number of UMT5 rows `prompt` encodes to, or 0 after an error.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_text_rows(h: &DkWanTextEncoderHandle, prompt: *const c_char) -> usize {
    let rows = cstr_to_str(prompt)
        .map(|prompt| h.tokenizer.tokenize_comfy(prompt, UMT5_MIN_TOKENS).0.len());
    rows.unwrap_or_else(|e| {
        set_err(&e);
        0
    })
}

/// Writes the `[rows, width]` UMT5 states of `prompt`, with the rows past its last token
/// zeroed as ComfyUI zeroes them.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_text_encode(
    h: *mut DkWanTextEncoderHandle,
    prompt: *const c_char,
    text: *mut f32,
    text_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_wan_text_encode");
    status((|| -> Result<()> {
        let h = h.as_mut().context("Null Wan text encoder handle")?;
        let (_running, encoder) = h.execution.run()?;
        ensure!(!text.is_null(), "Null text output buffer");
        let (tokens, valid) = h.tokenizer.tokenize_comfy(cstr_to_str(prompt)?, UMT5_MIN_TOKENS);
        let states = encoder
            .0
            .encode_weighted_tokens(&tokens, 1, tokens.len(), Some(&[valid]), true)?
            .hidden_states_f32;
        ensure!(states.len() == text_len, "Expected a text buffer of {} values", states.len());
        std::ptr::copy_nonoverlapping(states.as_ptr(), text, text_len);
        Ok(())
    })())
}

/// Device bytes the encoder holds.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_text_encoder_mapped_bytes(h: &DkWanTextEncoderHandle) -> usize {
    h.execution.at_rest().mapped_bytes()
}

/// The host copies of the encoder's weights, for `dk_host_weight_bytes_by_group`.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_text_encoder_weight_owners(
    h: &DkWanTextEncoderHandle,
) -> *mut DkWeightOwners {
    weight_owners(h.execution.at_rest().host_weight_owners())
}

/// Moves the encoder's weights off the device. Returns the device bytes freed, or
/// `usize::MAX` after an error.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_text_encoder_park(h: *mut DkWanTextEncoderHandle) -> usize {
    let _span = dinkster_hal::span_trace::call("dk_wan_text_encoder_park");
    let freed = h
        .as_mut()
        .context("Null Wan text encoder handle")
        .and_then(|h| h.execution.at_rest_mut().park());
    freed.unwrap_or_else(|e| {
        set_err(&e);
        usize::MAX
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes counted for a prompt are the bytes the host pool holds once the prompt
    /// is imported, for one row of text and for many.
    #[test]
    fn a_prompt_is_counted_at_what_its_import_holds_in_the_host_pool() {
        let _turn = dinkster_hal::device_test_guard();
        let pool = dinkster_hal::HostRamPool::global();
        const WIDTH: usize = 4096;
        for rows in [1, 3, 512] {
            let text = vec![0.5f32; rows * WIDTH];
            let prompt = DkWanPrompt { text: text.as_ptr(), text_len: text.len() };
            let before = pool.held_bytes();
            let imported = unsafe { conditioning(&prompt, WIDTH) }.unwrap();
            let held = pool.held_bytes() - before;
            assert_eq!(prompt_host_bytes(text.len()), held, "{rows} rows");
            // The buffers the admission is told of are all of them.
            let told: usize = imported.host_copies().iter().map(|copy| copy.counted_bytes()).sum();
            assert_eq!(told, held);
            drop(imported);
            assert_eq!(pool.held_bytes(), before);
        }
    }
}
