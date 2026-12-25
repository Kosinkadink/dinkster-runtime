//! Qwen-Image sampling for hosts that pass plain host buffers.
//!
//! The sampler is the universal diffusion engine, loaded under a grant
//! (`dk_managed_qwen_image_sampler_create`). Nothing here takes a memory figure from the
//! caller or reports one for it to plan with.

use crate::sampling::{report_dispatch, DkDispatch};
use crate::{
    cstr_to_str,
    host_admission::ConditioningStream,
    managed::{conditioning_copied, ensure_declared_conditioning},
    set_err, DkDiffusionHandle,
};
use anyhow::{ensure, Context, Result};
use dinkster_models::{
    managed::SampledLatent,
    qwen_image::{
        is_qwen_image, simple_sample_schedule, QwenImageShift, QWEN_IMAGE_LATENT_MEAN,
        QWEN_IMAGE_LATENT_STD,
    },
    unified::{
        ConditioningBuffer, DiffusionConditioning, DiffusionFamilyKind, DiffusionTensorShape,
    },
};
use dinkster_samplers::{
    multigpu::MultiGpuDiffusionMode, torch_cpu_rng::prepare_multistream_seed_noise_f32, CFGGuider,
    SamplerKind,
};
use std::ffi::c_char;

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
/// uses. `strategy` is the requested split. A `shift` above zero samples as the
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
    status(dinkster_hal::with_cancel_probe(cancelled, || -> Result<()> {
        let h = handle.as_mut().context("Null diffusion handle")?;
        let granted = crate::sampling::granted_ranks(ranks, rank_count)?;
        let name = cstr_to_str(sampler)?;
        let sampled = SampledLatent::Image { height, width };
        let call = h.execution.run_sample(&granted, steps, name, sampled)?;
        let running = call.running.as_ref();
        ensure!(
            call.engine.family_kind() == DiffusionFamilyKind::QwenImage,
            "Expected Qwen-Image"
        );
        let mode = MultiGpuDiffusionMode::parse(cstr_to_str(strategy)?)?;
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
                && shape.iter().copied().try_fold(1usize, usize::checked_mul) == Some(latent_len),
            "Invalid latent output buffer"
        );
        let dim = call.engine.context_dim();
        let runs_negative = crate::sampling::runs_negative(cfg);
        // The prompts have to be the conditioning the grant declared, before one is
        // copied.
        if running.is_some() {
            let text =
                |prompt: &DkQwenImagePrompt| ConditioningStream::new(prompt.text_len, 0, Vec::new());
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
            DiffusionTensorShape::bchw(1, channels, height, width),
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
        let plane = height * width;
        for (channel, (dst, src)) in
            result.chunks_exact_mut(plane).zip(out.final_video_latent.chunks_exact(plane)).enumerate()
        {
            let (mean, std) = (QWEN_IMAGE_LATENT_MEAN[channel], QWEN_IMAGE_LATENT_STD[channel]);
            for (dst, &z) in dst.iter_mut().zip(src) {
                *dst = z * std + mean;
            }
        }
        Ok(())
    }))
}
