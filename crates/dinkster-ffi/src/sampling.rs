use crate::{
    assigned_backends, cstr_to_str, diffusion_handle, parse_window_spec, set_err, window_layers,
    DkBackendHandle, DkDiffusionHandle,
};
use anyhow::{ensure, Context, Result};
use dinkster_models::{
    minimax_h3::simple_scheduler_sigmas,
    unified::{
        DiffusionConditioning, DiffusionFamilyKind, DiffusionTensorShape, UniversalMultiGpuEngine,
    },
};
use dinkster_samplers::{
    multigpu::MultiGpuDiffusionMode,
    torch_cpu_rng::{apply_freenoise, prepare_multistream_seed_noise_f32},
    CFGGuider, SamplerKind,
};
use std::ffi::c_char;

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_diffusion_engine_create_on_backends(
    handles: *const *const DkBackendHandle,
    count: usize,
    checkpoint: *const c_char,
) -> *mut DkDiffusionHandle {
    diffusion_handle(
        assigned_backends(handles, count).and_then(|backends| {
            UniversalMultiGpuEngine::spawn_on_backends(backends, cstr_to_str(checkpoint)?)
        }),
        DiffusionFamilyKind::MiniMaxH3,
    )
}

#[no_mangle]
pub unsafe extern "C" fn dk_diffusion_add_replica(
    handle: &mut DkDiffusionHandle,
    backend: &DkBackendHandle,
) -> i32 {
    match handle.engine.add_replica(backend.backend.clone()) {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

unsafe fn text(ptr: *const f32, len: usize, width: usize) -> Result<DiffusionConditioning> {
    ensure!(
        !ptr.is_null() && len > 0 && len % width == 0,
        "Expected nonempty text rows of width {width}"
    );
    Ok(DiffusionConditioning::new(
        std::slice::from_raw_parts(ptr, len).to_vec(),
        1,
        len / width,
        width,
    ))
}

/// Full denoise from empty video and audio latents. Lengths are in f32 elements.
/// The cancellation probe may run on any sampling rank until the call returns.
#[no_mangle]
pub unsafe extern "C" fn dk_sample_empty_av_f32_with_cancel(
    handle: *mut DkDiffusionHandle,
    seed: u64,
    steps: usize,
    cfg: f32,
    sampler: *const c_char,
    windows: *const c_char,
    positive: *const f32,
    positive_len: usize,
    negative: *const f32,
    negative_len: usize,
    frames: usize,
    height: usize,
    width: usize,
    audio_frames: usize,
    video: *mut f32,
    video_len: usize,
    audio: *mut f32,
    audio_len: usize,
    cancelled: Option<extern "C" fn() -> bool>,
) -> i32 {
    let result = dinkster_hal::with_cancel_probe(cancelled, || -> Result<()> {
        let h = handle.as_mut().context("Null diffusion handle")?;
        ensure!(
            h.engine.family_kind() == DiffusionFamilyKind::MiniMaxH3,
            "Expected MiniMax-H3"
        );
        ensure!(
            (1..=1000).contains(&steps) && cfg.is_finite(),
            "Invalid steps or CFG"
        );
        let spec = parse_window_spec(windows)?;
        let name = cstr_to_str(sampler)?;
        ensure!(
            SamplerKind::default_sde_eta(name) == 0.0,
            "Stochastic samplers require SDE settings"
        );
        let guider = CFGGuider {
            cfg_scale: cfg,
            sampler: SamplerKind::from_name(name)?,
            ..Default::default()
        };
        let video_shape = [1, 24, frames, height, width];
        let audio_shape = [1, 32, 2, audio_frames];
        for (shape, ptr, len) in [
            (video_shape.as_slice(), video, video_len),
            (audio_shape.as_slice(), audio, audio_len),
        ] {
            ensure!(
                !ptr.is_null()
                    && len > 0
                    && shape.iter().copied().try_fold(1usize, usize::checked_mul) == Some(len),
                "Invalid AV output buffer"
            );
        }
        let dim = h.engine.context_dim();
        let pos = text(positive, positive_len, dim)?;
        let neg = if negative.is_null() && negative_len == 0 && cfg == 1.0 {
            None
        } else {
            Some(text(negative, negative_len, dim)?)
        };
        let mut noise = prepare_multistream_seed_noise_f32(
            &[&video_shape, &audio_shape],
            seed,
            guider.seed_mode,
            None,
        )?;
        // Sequential windows continue from a carry instead of repeating initial noise.
        if let Some(tm) = spec
            .temporal
            .as_ref()
            .filter(|tm| tm.freenoise && spec.sequential_steps == 0)
        {
            for (stream, count, stride) in [(0, frames, height * width), (1, audio_frames, 1)] {
                apply_freenoise(
                    &mut noise[stream],
                    count,
                    stride,
                    frames,
                    tm.context_length,
                    tm.context_overlap,
                    seed,
                )?;
            }
        }
        let layers = window_layers(spec)?;
        let mut noise = noise.into_iter();
        let out = h.engine.sample_f32(
            MultiGpuDiffusionMode::Auto,
            &guider,
            noise.next().unwrap(),
            noise.next().unwrap(),
            DiffusionTensorShape::bcfhw(1, 24, frames, height, width),
            audio_frames,
            &simple_scheduler_sigmas(steps),
            &pos,
            neg.as_ref(),
            &layers,
        )?;
        ensure!(
            out.final_video_latent.len() == video_len && out.final_audio_latent.len() == audio_len,
            "Unexpected sampled AV shape"
        );
        std::ptr::copy_nonoverlapping(out.final_video_latent.as_ptr(), video, video_len);
        std::ptr::copy_nonoverlapping(out.final_audio_latent.as_ptr(), audio, audio_len);
        Ok(())
    });
    match result {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}
