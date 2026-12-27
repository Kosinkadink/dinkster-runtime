//! Qwen-Image text encoding and sampling for hosts that pass plain host buffers.
//!
//! The stages load under a grant only (`dk_managed_qwen_image_text_encoder_create`,
//! `dk_managed_qwen_image_sampler_create`): the text encoder is the Qwen2.5-VL language
//! model and the sampler the universal diffusion engine. Nothing here takes a memory
//! figure from the caller or reports one for it to plan with.

use crate::sampling::{report_sample_dispatch, DkDispatch};
use crate::{
    cstr_to_str,
    host_admission::ConditioningStream,
    managed::{conditioning_copied, ensure_declared_conditioning, Execution, Keep},
    set_err, weight_owners, DkDiffusionHandle, DkWeightOwners,
};
use anyhow::{ensure, Context, Result};
use dinkster_hal::CudaBackend;
use dinkster_models::{
    managed::SampledLatent,
    qwen_image::{
        is_qwen_image, simple_sample_schedule, QwenImageShift, QWEN_IMAGE_LATENT_MEAN,
        QWEN_IMAGE_LATENT_STD,
    },
    qwen_image_text::{QwenImageTextEncoder, QwenImageTokenizer, QWEN_IMAGE_TEXT_WIDTH},
    text_encoder_group::EncoderMethod,
    unified::{
        ConditioningBuffer, DiffusionConditioning, DiffusionFamilyKind, DiffusionTensorShape,
        SamplingStrategy,
    },
};
use dinkster_samplers::{
    torch_cpu_rng::prepare_multistream_seed_noise_f32, CFGGuider,
    SamplerKind,
};
use std::ffi::{c_char, CString};
use std::sync::Arc;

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
pub unsafe extern "C" fn dk_qwen_image_route_supports(checkpoint: *const c_char) -> i32 {
    match cstr_to_str(checkpoint).and_then(is_qwen_image) {
        Ok(supported) => i32::from(supported),
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// One prompt: the `[rows, width]` states of the Qwen2.5-VL text encoder, in f32
/// elements.
#[repr(C)]
pub struct DkQwenImagePrompt {
    text: *const f32,
    text_len: usize,
}

/// Host bytes `conditioning` holds for a prompt with `text` values of encoder states: its
/// one copy of them.
pub(crate) fn prompt_host_bytes(text: usize) -> usize {
    ConditioningBuffer::host_bytes(text)
}

unsafe fn conditioning(prompt: &DkQwenImagePrompt, width: usize) -> Result<DiffusionConditioning> {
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

/// Full denoise of one `[1, 16, height, width]` latent from seeded noise on the `simple`
/// schedule, as KSampler runs it, on the `rank_count` ranks of the handle that `ranks`
/// names, the first of them as its rank zero, or on the first of those that its split
/// uses. Under a grant those are the ranks the grant's limits choose,
/// which `dk_sampling_dispatched_ranks` names to the dispatch callback.
/// `strategy` is the requested split. A `shift` above zero samples as the
/// `ModelSamplingAuraFlow` node patches the model at that shift; zero samples with the
/// model's own shift. `latent` receives the result in the VAE's own space. The
/// cancellation probe may run on any sampling rank until the call returns.
#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_sample_f32(
    handle: *mut DkDiffusionHandle,
    ranks: *const usize,
    rank_count: usize,
    seed: u64,
    steps: usize,
    cfg: f32,
    sampler: *const c_char,
    strategy: *const c_char,
    shift: f64,
    positive: &DkQwenImagePrompt,
    negative: *const DkQwenImagePrompt,
    height: usize,
    width: usize,
    latent: *mut f32,
    latent_len: usize,
    cancelled: Option<extern "C" fn() -> bool>,
    progress: Option<extern "C" fn(usize, usize) -> bool>,
    dispatch: Option<DkDispatch>,
) -> i32 {
    status(dinkster_hal::with_cancel_probe(
        cancelled,
        || -> Result<()> {
            crate::sampling::forget_weight_ranges();
            let h = handle.as_mut().context("Null diffusion handle")?;
            let _attention = h.attention_scope();
            let granted = crate::sampling::granted_ranks(ranks, rank_count)?;
            let name = cstr_to_str(sampler)?;
            let sampled = SampledLatent::Image { height, width };
            let call = h.execution.run_sample(&granted, steps, name, sampled)?;
            let running = call.running.as_ref();
            ensure!(
                call.engine.family_kind() == DiffusionFamilyKind::QwenImage,
                "Expected Qwen-Image"
            );
            let mode = SamplingStrategy::parse(cstr_to_str(strategy)?)?;
            ensure!(cfg.is_finite(), "Invalid CFG");
            ensure!(
                SamplerKind::default_sde_eta(name) == 0.0,
                "Stochastic samplers require SDE settings"
            );
            ensure!(shift.is_finite() && shift >= 0.0, "Invalid sampling shift");
            let shift = if shift == 0.0 {
                QwenImageShift::ModelDefault
            } else {
                QwenImageShift::DiscreteFlow(shift)
            };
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
            let sigmas = simple_sample_schedule(steps, guider.sampler, shift)?;
            let channels = call.engine.out_channels();
            ensure!(
                channels == QWEN_IMAGE_LATENT_MEAN.len(),
                "Expected a Qwen-Image model of {} latent channels",
                QWEN_IMAGE_LATENT_MEAN.len()
            );
            let shape = [1, channels, height, width];
            ensure!(
                !latent.is_null()
                    && latent_len > 0
                    && shape.iter().copied().try_fold(1usize, usize::checked_mul)
                        == Some(latent_len),
                "Invalid latent output buffer"
            );
            let dim = call.engine.context_dim();
            let runs_negative = crate::sampling::runs_negative(cfg);
            // The prompts have to be the conditioning the grant declared, before one is
            // copied.
            if running.is_some() {
                let text = |prompt: &DkQwenImagePrompt| {
                    ConditioningStream::new(prompt.text_len, 0, Vec::new())
                };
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
                Some(conditioning(
                    negative.as_ref().context("Missing negative prompt")?,
                    dim,
                )?)
            } else {
                None
            };
            let _negative = neg
                .as_ref()
                .and_then(|neg| conditioning_copied(running, neg));
            let noise =
                prepare_multistream_seed_noise_f32(&[&shape], seed, guider.seed_mode, None)?
                    .pop()
                    .context("Missing seeded noise")?;
            let out = call.engine.sample_f32(
                &granted,
                crate::managed::GrantedBudgets::of(&call.budgets),
                mode,
                &guider,
                noise,
                Vec::new(),
                DiffusionTensorShape::bchw(1, channels, height, width),
                0,
                &sigmas,
                &pos,
                neg.as_ref(),
                &[],
                &[],
                |ranks, split, reason| report_sample_dispatch(dispatch, ranks, split, reason),
            )?;
            ensure!(
                out.final_video_latent.len() == latent_len,
                "Unexpected sampled latent shape"
            );
            let result = std::slice::from_raw_parts_mut(latent, latent_len);
            let plane = height * width;
            for (channel, (dst, src)) in result
                .chunks_exact_mut(plane)
                .zip(out.final_video_latent.chunks_exact(plane))
                .enumerate()
            {
                let (mean, std) = (
                    QWEN_IMAGE_LATENT_MEAN[channel],
                    QWEN_IMAGE_LATENT_STD[channel],
                );
                for (dst, &z) in dst.iter_mut().zip(src) {
                    *dst = z * std + mean;
                }
            }
            crate::sampling::keep_weight_ranges(handle, call.engine.block_ranges());
            Ok(())
        },
    ))
}

pub struct DkQwenImageTextEncoderHandle {
    tokenizer: QwenImageTokenizer,
    /// What the model runs as (`dk_qwen_image_text_encoder_dispatch`).
    dispatch: CString,
    pub(crate) execution: Execution<QwenImageTextEncoder>,
}

pub(crate) fn load_qwen_image_text_encoder(
    backends: &[Arc<CudaBackend>],
    method: EncoderMethod,
    checkpoint: &str,
    keep: Keep,
) -> Result<DkQwenImageTextEncoderHandle> {
    let tokenizer = QwenImageTokenizer::auto_discover()?;
    let encoder = QwenImageTextEncoder::load_on(backends, method, checkpoint)?;
    let dispatch = crate::text_encoder::dispatch_json(&encoder.dispatch())?;
    Ok(DkQwenImageTextEncoderHandle { tokenizer, dispatch, execution: keep.hold(encoder) })
}

/// What the model runs as, as `dk_qwen3vl_encoder_dispatch` gives it for its encoder.
#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_text_encoder_dispatch(
    h: *const DkQwenImageTextEncoderHandle,
) -> *const c_char {
    h.as_ref().map_or(std::ptr::null(), |handle| handle.dispatch.as_ptr())
}

/// `dk_qwen3vl_mapped_bytes_by_device` for the model.
#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_text_encoder_mapped_bytes_by_device(
    h: &DkQwenImageTextEncoderHandle,
    out: *mut usize,
    room: usize,
) -> usize {
    crate::text_encoder::write_parts(&h.execution.at_rest().mapped_bytes_by_part(), out, room)
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_text_encoder_destroy(h: *mut DkQwenImageTextEncoderHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Width of one row of text states.
#[no_mangle]
pub extern "C" fn dk_qwen_image_text_width() -> usize {
    QWEN_IMAGE_TEXT_WIDTH
}

/// Number of rows `prompt` encodes to, or 0 after an error.
#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_text_rows(
    h: &DkQwenImageTextEncoderHandle,
    prompt: *const c_char,
) -> usize {
    let rows = cstr_to_str(prompt)
        .and_then(|prompt| h.tokenizer.tokenize(prompt))
        .map(|(tokens, template)| tokens.len() - template);
    rows.unwrap_or_else(|e| {
        set_err(&e);
        0
    })
}

/// Writes the `[rows, width]` text states of `prompt`.
#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_text_encode(
    h: *mut DkQwenImageTextEncoderHandle,
    prompt: *const c_char,
    text: *mut f32,
    text_len: usize,
) -> i32 {
    status((|| -> Result<()> {
        let h = h.as_mut().context("Null Qwen-Image text encoder handle")?;
        let (_running, encoder) = h.execution.run()?;
        ensure!(!text.is_null(), "Null text output buffer");
        let (tokens, template) = h.tokenizer.tokenize(cstr_to_str(prompt)?)?;
        let states = encoder.encode(&tokens, template)?;
        ensure!(
            states.len() == text_len,
            "Expected a text buffer of {} values",
            states.len()
        );
        std::ptr::copy_nonoverlapping(states.as_ptr(), text, text_len);
        Ok(())
    })())
}

/// Device bytes the encoder holds.
#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_text_encoder_mapped_bytes(
    h: &DkQwenImageTextEncoderHandle,
) -> usize {
    h.execution.at_rest().mapped_bytes()
}

/// The host copies of the encoder's weights, for `dk_host_weight_bytes_by_group`.
#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_text_encoder_weight_owners(
    h: &DkQwenImageTextEncoderHandle,
) -> *mut DkWeightOwners {
    weight_owners(h.execution.at_rest().host_weight_owners())
}

/// Moves the encoder's weights off the device. Returns the device bytes freed, or
/// `usize::MAX` after an error.
#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_text_encoder_park(
    h: *mut DkQwenImageTextEncoderHandle,
) -> usize {
    let freed = (|| -> Result<usize> {
        let h = h.as_mut().context("Null Qwen-Image text encoder handle")?;
        h.execution.at_rest_mut().park()
    })();
    freed.unwrap_or_else(|e| {
        set_err(&e);
        usize::MAX
    })
}
