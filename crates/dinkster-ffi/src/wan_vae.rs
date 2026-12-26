//! Wan VAE decoding for hosts that pass plain host buffers.
//!
//! The decoder is `WanVaeEngine`, which reads the Wan 2.1 and Wan 2.2 VAEs. A video is a
//! latent of several frames and an image a latent of one. The caller hands over latents in
//! the VAE's own space and the buffer the pixels are written to, and passes no memory
//! figure.

use crate::managed::{Execution, Keep};
use crate::{
    cstr_to_str, into_handle, set_err, ungranted_backend, weight_owners, DkBackendHandle,
    DkWeightOwners,
};
use anyhow::{ensure, Context, Result};
use dinkster_hal::CudaBackend;
use dinkster_models::host_demand::WeightSpec;
use dinkster_models::wan_vae::WanVaeEngine;
use std::ffi::c_char;
use std::sync::Arc;

pub struct DkWanVideoVaeHandle {
    latent_channels: usize,
    image_channels: usize,
    /// Pixels a latent row or column decodes to.
    spatial_scale: usize,
    pub(crate) execution: Execution<WanVaeEngine>,
}

fn status(result: Result<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

pub(crate) fn load_wan_video_vae(
    backend: &Arc<CudaBackend>,
    checkpoint: &str,
    keep: Keep,
) -> Result<DkWanVideoVaeHandle> {
    let engine = WanVaeEngine::load(backend, checkpoint)?;
    Ok(DkWanVideoVaeHandle {
        latent_channels: engine.z_dim(),
        image_channels: engine.image_channels(),
        spatial_scale: engine.spatial_scale_factor(),
        execution: keep.hold(engine),
    })
}

/// Opens a Wan 2.1 or Wan 2.2 VAE for decoding.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_video_vae_create(
    backend: *const DkBackendHandle,
    checkpoint: *const c_char,
) -> *mut DkWanVideoVaeHandle {
    let _span = dinkster_hal::span_trace::call("dk_wan_video_vae_create");
    into_handle(ungranted_backend(backend).and_then(|backend| {
        load_wan_video_vae(backend, cstr_to_str(checkpoint)?, Keep::Ungranted)
    }))
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_video_vae_destroy(h: *mut DkWanVideoVaeHandle) {
    let _span = dinkster_hal::span_trace::call("dk_wan_video_vae_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Channels of the latents the VAE decodes.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_video_vae_latent_channels(h: &DkWanVideoVaeHandle) -> usize {
    let _span = dinkster_hal::span_trace::call("dk_wan_video_vae_latent_channels");
    h.latent_channels
}

/// Writes the `[channels, frames, height, width]` shape a `[z, frames, height, width]`
/// latent decodes to. A latent of one frame decodes to one frame, and every latent
/// frame after the first to four.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_video_vae_decoded_shape(
    h: &DkWanVideoVaeHandle,
    frames: usize,
    height: usize,
    width: usize,
    shape: &mut [usize; 4],
) -> i32 {
    status((|| {
        ensure!(frames > 0 && height > 0 && width > 0, "Invalid latent shape");
        let decoded = [1 + 4 * (frames - 1), height * h.spatial_scale, width * h.spatial_scale];
        *shape = [h.image_channels, decoded[0], decoded[1], decoded[2]];
        Ok(())
    })())
}

/// Decodes one `[z, frames, height, width]` latent in the VAE's own space to pixels in
/// `[-1, 1]`, written to `video`. `video_len` must be the length of the shape
/// `dk_wan_video_vae_decoded_shape` reports.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_video_vae_decode_f32(
    h: *mut DkWanVideoVaeHandle,
    latent: *const f32,
    frames: usize,
    height: usize,
    width: usize,
    video: *mut f32,
    video_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_wan_video_vae_decode_f32");
    status((|| {
        let h = h.as_mut().context("Null Wan VAE handle")?;
        let latent_len = [h.latent_channels, frames, height, width]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&len| len > 0)
            .context("Invalid latent shape")?;
        let (_running, engine) = h.execution.run_within(|path| WeightSpec::WanVideoDecoder {
            path,
            latent: [frames, height, width],
        })?;
        ensure!(!latent.is_null() && !video.is_null(), "Null VAE decode buffer");
        let expected: usize = engine.decoded_shape(frames, height, width).iter().product();
        ensure!(video_len == expected, "Expected a video buffer of {expected} values");
        engine.decode_host_into_f32(
            std::slice::from_raw_parts(latent, latent_len),
            1,
            frames,
            height,
            width,
            std::slice::from_raw_parts_mut(video, video_len),
        )
    })())
}

/// Device bytes the VAE holds.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_video_vae_mapped_bytes(h: &DkWanVideoVaeHandle) -> usize {
    h.execution.at_rest().mapped_bytes()
}

/// The host copies of the VAE's weights, for `dk_host_weight_bytes_by_group`.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_video_vae_weight_owners(
    h: &DkWanVideoVaeHandle,
) -> *mut DkWeightOwners {
    weight_owners(h.execution.at_rest().host_weight_owners())
}

/// Moves the VAE's weights off the device. Returns the device bytes freed, or
/// `usize::MAX` after an error.
#[no_mangle]
pub unsafe extern "C" fn dk_wan_video_vae_park(h: *mut DkWanVideoVaeHandle) -> usize {
    let _span = dinkster_hal::span_trace::call("dk_wan_video_vae_park");
    let freed = h
        .as_mut()
        .context("Null Wan VAE handle")
        .and_then(|h| h.execution.at_rest_mut().park());
    freed.unwrap_or_else(|e| {
        set_err(&e);
        usize::MAX
    })
}
