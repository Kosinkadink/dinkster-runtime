//! Flux.1 text encoding, sampling and decoding for hosts that pass plain host buffers.
//!
//! The three stages are the engines the rest of the runtime uses: `ClipTextEngine` and
//! `T5EncoderEngine`, the universal diffusion engine, and `AutoencoderKlEngine`. Nothing here
//! takes a memory figure from the caller or reports one for it to plan with.

use crate::sampling::{report_dispatch, DkDispatch};
use crate::{
    assigned_backends, cstr_to_str, diffusion_handle, into_handle,
    host_admission::ConditioningStream,
    managed::{conditioning_copied, ensure_declared_conditioning, Execution, Keep},
    set_err, ungranted_backend, weight_owners, DkBackendHandle, DkDiffusionHandle,
    DkVaeEngineHandle, DkWeightOwners,
};
use anyhow::{bail, ensure, Context, Result};
use dinkster_models::{
    host_demand::WeightSpec,
    managed::{AtRest, SampledLatent},
    flux::{
        is_guidance_distilled_flux1, simple_sample_schedule, FLUX1_LATENT_SCALE,
        FLUX1_LATENT_SHIFT, FLUX1_POOLED_DIM,
    },
    text_encoders::{ClipTextEngine, ClipTokenizer, T5EncoderEngine, T5FastTokenizer},
    unified::{
        ConditioningBuffer, DiffusionConditioning, DiffusionFamilyKind, DiffusionTensorShape,
        UniversalMultiGpuEngine,
    },
};
use dinkster_hal::{CudaBackend, HostWeightOwner};
use dinkster_nn::orchestrator::ParkableStage;
use dinkster_samplers::{
    multigpu::MultiGpuDiffusionMode, torch_cpu_rng::prepare_multistream_seed_noise_f32, CFGGuider,
    SamplerKind,
};
use std::ffi::c_char;
use std::sync::Arc;

/// ComfyUI pads a Flux T5 prompt to this many tokens (`T5XXLTokenizer(min_length=256)`).
const T5_MIN_TOKENS: usize = 256;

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
pub unsafe extern "C" fn dk_flux_route_supports(checkpoint: *const c_char) -> i32 {
    match cstr_to_str(checkpoint).and_then(is_guidance_distilled_flux1) {
        Ok(supported) => i32::from(supported),
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// Opens a guidance-distilled Flux.1 checkpoint on the given backends. The handle is a
/// diffusion handle: the `dk_diffusion_*` and `dk_mgpu_diffusion_engine_destroy` exports apply.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_sampler_create(
    handles: *const *const DkBackendHandle,
    count: usize,
    checkpoint: *const c_char,
) -> *mut DkDiffusionHandle {
    let _span = dinkster_hal::span_trace::call("dk_flux_sampler_create");
    diffusion_handle(
        assigned_backends(handles, count).and_then(|backends| {
            let path = cstr_to_str(checkpoint)?;
            ensure!(
                is_guidance_distilled_flux1(path)?,
                "Expected a guidance-distilled Flux.1 checkpoint"
            );
            UniversalMultiGpuEngine::spawn_on_backends(backends, path)
        }),
        DiffusionFamilyKind::Flux1,
    )
}

/// One prompt: `[rows, 4096]` T5 states, the `[768]` CLIP-L pooled vector, and the
/// distilled guidance value. Lengths are in f32 elements.
#[repr(C)]
pub struct DkFluxPrompt {
    text: *const f32,
    text_len: usize,
    pooled: *const f32,
    pooled_len: usize,
    guidance: f32,
}

/// Host bytes `conditioning` holds for a prompt with `text` values of T5 states: its copy
/// of the states and its copy of the pooled vector.
pub(crate) fn prompt_host_bytes(text: usize) -> usize {
    ConditioningBuffer::host_bytes(text) + ConditioningBuffer::host_bytes(FLUX1_POOLED_DIM)
}

unsafe fn conditioning(prompt: &DkFluxPrompt, width: usize) -> Result<DiffusionConditioning> {
    ensure!(
        !prompt.text.is_null() && prompt.text_len > 0 && prompt.text_len % width == 0,
        "Expected nonempty text rows of width {width}"
    );
    ensure!(
        !prompt.pooled.is_null() && prompt.pooled_len == FLUX1_POOLED_DIM,
        "Expected a pooled vector of {FLUX1_POOLED_DIM} values"
    );
    ensure!(prompt.guidance.is_finite(), "Invalid Flux guidance");
    Ok(DiffusionConditioning::new(
        std::slice::from_raw_parts(prompt.text, prompt.text_len).to_vec(),
        1,
        prompt.text_len / width,
        width,
    )
    .with_pooled(std::slice::from_raw_parts(prompt.pooled, prompt.pooled_len).to_vec())
    .with_guidance(prompt.guidance))
}

#[allow(clippy::too_many_arguments)]
unsafe fn sample(
    handle: *mut DkDiffusionHandle,
    granted: Result<Vec<usize>>,
    seed: u64,
    steps: usize,
    cfg: f32,
    sampler: *const c_char,
    strategy: &str,
    positive: &DkFluxPrompt,
    negative: *const DkFluxPrompt,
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
            let h = handle.as_mut().context("Null diffusion handle")?;
            let granted = granted?;
            let name = cstr_to_str(sampler)?;
            let sampled = SampledLatent::Image { height, width };
            let call = h.execution.run_sample(&granted, steps, name, sampled)?;
            let running = call.running.as_ref();
            ensure!(
                call.engine.family_kind() == DiffusionFamilyKind::Flux1,
                "Expected Flux.1"
            );
            let mode = MultiGpuDiffusionMode::parse(strategy)?;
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
            let sigmas = simple_sample_schedule(steps, guider.sampler)?;
            let channels = call.engine.out_channels();
            let shape = [1, channels, height, width];
            ensure!(
                !latent.is_null()
                    && latent_len > 0
                    && shape.iter().copied().try_fold(1usize, usize::checked_mul)
                        == Some(latent_len),
                "Invalid latent output buffer"
            );
            let dim = call.engine.context_dim();
            // The prompts have to be the conditioning the grant declared, before one is
            // copied.
            if running.is_some() {
                let text = |prompt: &DkFluxPrompt| {
                    ConditioningStream::new(prompt.text_len, 0, Vec::new())
                };
                let mut handed = vec![text(positive)];
                if crate::sampling::runs_negative(cfg) {
                    handed.push(text(negative.as_ref().context("Missing negative prompt")?));
                }
                ensure_declared_conditioning(running, &handed)?;
            }
            // The grant's admission counts each text copy until it is made, and again
            // once this call lets it go.
            let pos = conditioning(positive, dim)?;
            let _positive = conditioning_copied(running, &pos);
            let neg = if !crate::sampling::runs_negative(cfg) {
                None
            } else {
                Some(conditioning(
                    negative.as_ref().context("Missing negative prompt")?,
                    dim,
                )?)
            };
            let _negative = neg.as_ref().and_then(|neg| conditioning_copied(running, neg));
            let noise =
                prepare_multistream_seed_noise_f32(&[&shape], seed, guider.seed_mode, None)?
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
            ensure!(
                out.final_video_latent.len() == latent_len,
                "Unexpected sampled latent shape"
            );
            let result = std::slice::from_raw_parts_mut(latent, latent_len);
            for (dst, &z) in result.iter_mut().zip(&out.final_video_latent) {
                *dst = z / FLUX1_LATENT_SCALE + FLUX1_LATENT_SHIFT;
            }
            Ok(())
        },
    ))
}

/// Full denoise of one `[1, 16, height, width]` latent from seeded noise on the `simple`
/// schedule, as KSampler runs it, on the `rank_count` ranks of the handle that `ranks`
/// names, the first of them as its rank zero, or on the first of those that its split
/// uses. `strategy` is the requested split. `latent` receives the result in the VAE's
/// own space. The cancellation probe may run on any sampling rank until the call returns.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_sample_f32_v2(
    handle: *mut DkDiffusionHandle,
    ranks: *const usize,
    rank_count: usize,
    seed: u64,
    steps: usize,
    cfg: f32,
    sampler: *const c_char,
    strategy: *const c_char,
    positive: &DkFluxPrompt,
    negative: *const DkFluxPrompt,
    height: usize,
    width: usize,
    latent: *mut f32,
    latent_len: usize,
    cancelled: Option<extern "C" fn() -> bool>,
    progress: Option<extern "C" fn(usize, usize) -> bool>,
    dispatch: Option<DkDispatch>,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_flux_sample_f32_v2");
    let Ok(strategy) = cstr_to_str(strategy).map_err(|e| crate::set_err(&e)) else {
        return -1;
    };
    let granted = crate::sampling::granted_ranks(ranks, rank_count);
    sample(
        handle, granted, seed, steps, cfg, sampler, strategy, positive, negative, height,
        width, latent, latent_len, cancelled, progress, dispatch,
    )
}

/// `dk_flux_sample_f32_v2` on the handle's first rank, with nothing reported.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_sample_f32(
    handle: *mut DkDiffusionHandle,
    seed: u64,
    steps: usize,
    cfg: f32,
    sampler: *const c_char,
    positive: &DkFluxPrompt,
    negative: *const DkFluxPrompt,
    height: usize,
    width: usize,
    latent: *mut f32,
    latent_len: usize,
    cancelled: Option<extern "C" fn() -> bool>,
    progress: Option<extern "C" fn(usize, usize) -> bool>,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_flux_sample_f32");
    sample(
        handle, Ok(vec![0]), seed, steps, cfg, sampler, "auto", positive, negative, height,
        width, latent, latent_len, cancelled, progress, None,
    )
}

/// The two encoders a Flux.1 prompt is encoded with.
pub(crate) struct FluxTextEncoders {
    clip: ClipTextEngine,
    t5: T5EncoderEngine,
}

impl AtRest for FluxTextEncoders {
    fn mapped_bytes(&self) -> usize {
        self.clip.mapped_vmm_bytes() + self.t5.mapped_vmm_bytes()
    }

    fn host_weight_owners(&self) -> Vec<Arc<dyn HostWeightOwner>> {
        let mut owners = self.clip.host_weight_owners();
        owners.extend(self.t5.host_weight_owners());
        owners
    }

    fn is_parked(&self) -> bool {
        self.clip.is_parked() && self.t5.is_parked()
    }

    fn park(&mut self) -> Result<usize> {
        Ok(self.clip.park_to_host()? + self.t5.park_to_host()?)
    }
}

pub struct DkFluxTextEncoderHandle {
    clip_tokenizer: ClipTokenizer,
    t5_tokenizer: T5FastTokenizer,
    /// Width of one T5 row.
    text_width: usize,
    pub(crate) execution: Execution<FluxTextEncoders>,
}

/// Opens the CLIP-L and T5-XXL encoders a Flux.1 prompt is encoded with.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_text_encoder_create(
    backend: *const DkBackendHandle,
    clip_checkpoint: *const c_char,
    t5_checkpoint: *const c_char,
) -> *mut DkFluxTextEncoderHandle {
    let _span = dinkster_hal::span_trace::call("dk_flux_text_encoder_create");
    into_handle(ungranted_backend(backend).and_then(|backend| {
        let (clip, t5) = (cstr_to_str(clip_checkpoint)?, cstr_to_str(t5_checkpoint)?);
        load_text_encoder(backend, clip, t5, Keep::Ungranted)
    }))
}

pub(crate) fn load_text_encoder(
    backend: &Arc<CudaBackend>,
    clip_checkpoint: &str,
    t5_checkpoint: &str,
    keep: Keep,
) -> Result<DkFluxTextEncoderHandle> {
    let clip = ClipTextEngine::load(backend, clip_checkpoint)?;
    ensure!(
        clip.hidden_size() == FLUX1_POOLED_DIM,
        "Expected a CLIP-L text encoder"
    );
    let t5 = T5EncoderEngine::open(backend, t5_checkpoint)?;
    if t5.is_umt5() {
        bail!("Expected a T5-XXL text encoder");
    }
    Ok(DkFluxTextEncoderHandle {
        clip_tokenizer: ClipTokenizer::auto_discover()?,
        t5_tokenizer: T5FastTokenizer::auto_discover()?,
        text_width: t5.hidden_size(),
        execution: keep.hold(FluxTextEncoders { clip, t5 }),
    })
}

#[no_mangle]
pub unsafe extern "C" fn dk_flux_text_encoder_destroy(h: *mut DkFluxTextEncoderHandle) {
    let _span = dinkster_hal::span_trace::call("dk_flux_text_encoder_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Width of one T5 row.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_text_width(h: &DkFluxTextEncoderHandle) -> usize {
    h.text_width
}

/// Number of T5 rows `prompt` encodes to, or 0 after an error.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_text_rows(
    h: &DkFluxTextEncoderHandle,
    prompt: *const c_char,
) -> usize {
    let rows = cstr_to_str(prompt)
        .and_then(|prompt| h.t5_tokenizer.tokenize_comfy(prompt, T5_MIN_TOKENS))
        .map(|(tokens, _)| tokens.len());
    rows.unwrap_or_else(|e| {
        set_err(&e);
        0
    })
}

/// Writes the `[rows, width]` T5 states and the `[768]` CLIP-L pooled vector of `prompt`.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_text_encode(
    h: *mut DkFluxTextEncoderHandle,
    prompt: *const c_char,
    text: *mut f32,
    text_len: usize,
    pooled: *mut f32,
    pooled_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_flux_text_encode");
    status((|| -> Result<()> {
        let h = h.as_mut().context("Null Flux text encoder handle")?;
        let (_running, encoders) = h.execution.run()?;
        ensure!(
            !text.is_null() && !pooled.is_null(),
            "Null text output buffer"
        );
        let prompt = cstr_to_str(prompt)?;
        let (tokens, _) = h.t5_tokenizer.tokenize_comfy(prompt, T5_MIN_TOKENS)?;
        let states = encoders
            .t5
            .encode_weighted_tokens(&tokens, 1, tokens.len(), None, false)?
            .hidden_states_f32;
        ensure!(
            states.len() == text_len,
            "Expected a text buffer of {} values",
            states.len()
        );
        let clip = encoders.clip.encode_prompt(&h.clip_tokenizer, prompt, true)?;
        ensure!(
            clip.pooled_f32.len() == pooled_len,
            "Expected a pooled buffer of {} values",
            clip.pooled_f32.len()
        );
        std::ptr::copy_nonoverlapping(states.as_ptr(), text, text_len);
        std::ptr::copy_nonoverlapping(clip.pooled_f32.as_ptr(), pooled, pooled_len);
        Ok(())
    })())
}

/// Device bytes both encoders hold.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_text_encoder_mapped_bytes(h: &DkFluxTextEncoderHandle) -> usize {
    h.execution.at_rest().mapped_bytes()
}

/// The host copies of both encoders' weights, for `dk_host_weight_bytes_by_group`.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_text_encoder_weight_owners(
    h: &DkFluxTextEncoderHandle,
) -> *mut DkWeightOwners {
    weight_owners(h.execution.at_rest().host_weight_owners())
}

/// Moves both encoders' weights off the device. Returns the device bytes freed, or
/// `usize::MAX` after an error.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_text_encoder_park(h: *mut DkFluxTextEncoderHandle) -> usize {
    let _span = dinkster_hal::span_trace::call("dk_flux_text_encoder_park");
    let freed = (|| -> Result<usize> {
        let h = h.as_mut().context("Null Flux text encoder handle")?;
        h.execution.at_rest_mut().park()
    })();
    freed.unwrap_or_else(|e| {
        set_err(&e);
        usize::MAX
    })
}

/// Writes the `[n, channels, H, W]` shape `[n, z, height, width]` latents decode to.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_vae_image_shape(
    h: *const DkVaeEngineHandle,
    n: usize,
    height: usize,
    width: usize,
    shape: &mut [usize; 4],
) -> i32 {
    status((|| -> Result<()> {
        let kl = &h.as_ref().context("Null VAE handle")?.shape;
        ensure!(!kl.patchified_latents, "Expected a VAE with unpatchified latents");
        let scale = kl.spatial_scale;
        *shape = [n, kl.out_channels, height * scale, width * scale];
        Ok(())
    })())
}

/// Decodes `[n, z, height, width]` latents in the VAE's own space to pixels in `[-1, 1]`.
/// `image_len` must be the length of the shape `dk_flux_vae_image_shape` reports.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_vae_decode_f32(
    h: *mut DkVaeEngineHandle,
    latent: *const f32,
    n: usize,
    height: usize,
    width: usize,
    image: *mut f32,
    image_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_flux_vae_decode_f32");
    status((|| -> Result<()> {
        let h = h.as_mut().context("Null VAE handle")?;
        let (_running, engine) =
            h.execution.run_within(|path| WeightSpec::AutoencoderKlDecoder {
                path,
                latent: [n, height, width],
            })?;
        let latent_len = [n, engine.z_channels(), height, width]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&len| len > 0)
            .context("Invalid latent shape")?;
        ensure!(
            !latent.is_null() && !image.is_null(),
            "Null VAE decode buffer"
        );
        let pixels = engine.decode_nchw_f32(
            std::slice::from_raw_parts(latent, latent_len),
            n,
            height,
            width,
        )?;
        ensure!(
            pixels.len() == image_len,
            "Expected an image buffer of {} values",
            pixels.len()
        );
        std::ptr::copy_nonoverlapping(pixels.as_ptr(), image, image_len);
        Ok(())
    })())
}

/// Device bytes the VAE holds.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_vae_mapped_bytes(h: &DkVaeEngineHandle) -> usize {
    h.execution.at_rest().mapped_bytes()
}

/// The host copies of the VAE's weights, for `dk_host_weight_bytes_by_group`.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_vae_weight_owners(h: &DkVaeEngineHandle) -> *mut DkWeightOwners {
    weight_owners(h.execution.at_rest().host_weight_owners())
}

/// Moves the VAE's weights off the device. Returns the device bytes freed, or `usize::MAX`
/// after an error.
#[no_mangle]
pub unsafe extern "C" fn dk_flux_vae_park(h: *mut DkVaeEngineHandle) -> usize {
    let _span = dinkster_hal::span_trace::call("dk_flux_vae_park");
    let freed = h
        .as_mut()
        .context("Null VAE handle")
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
        for rows in [1, 3, 77] {
            let (text, pooled) = (vec![0.5f32; rows * WIDTH], vec![0.25f32; FLUX1_POOLED_DIM]);
            let prompt = DkFluxPrompt {
                text: text.as_ptr(),
                text_len: text.len(),
                pooled: pooled.as_ptr(),
                pooled_len: pooled.len(),
                guidance: 3.5,
            };
            let before = pool.held_bytes();
            let imported = unsafe { conditioning(&prompt, WIDTH) }.unwrap();
            let held = pool.held_bytes() - before;
            assert_eq!(prompt_host_bytes(text.len()), held, "{rows} rows");
            assert_eq!(held, 4 * (rows * WIDTH + FLUX1_POOLED_DIM));
            // The buffers the admission is told of are all of them.
            let told: usize = imported.host_copies().iter().map(|copy| copy.counted_bytes()).sum();
            assert_eq!(told, held);
            drop(imported);
            assert_eq!(pool.held_bytes(), before);
        }
    }
}
