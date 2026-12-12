//! Unified Structural Channel-Concat & Causal Sub-Frame Masking:
//.
//! Unifies ComfyUI's family-specific `concat_cond` & `nodes_wan.py` / `model_base.py` structural
//! conditioning paths into schedule-aware, lane-scoped, window-sliceable `ControlSlotEnvelope` runners:
//! 1. `WanStructuralConcatRunner`:
//!    - `WanImageToVideo` (`I2V` + `ref_pad_image` SVI anti-drift padding),
//!    - `WanFirstLastFrameToVideo` (`FLF2V` `4x` causal sub-frame start/end frame pinning),
//!    - `WanFunInpaintToVideo`,
//!    - `WanFunControlToVideo` (`2.1` 32-ch `[control(16), start(16)]` Zero-VAE),
//!    - `Wan22FunControlToVideo` (`2.2` 36-ch / 100-ch `[control(C), 4ch_mask, start(C)]` at `concat_mask_index = C`),
//!    - plus `build_wan_vace_context_f32` (`[inactive(16), reactive(16), mask_8x8(64)]` = 96-ch VACE builder).
//! 2. `FluxStructuralConcatRunner`:
//!    - `Flux.1-Fill` (`16_noisy + 16_cond_norm + 64_unshuffled_8x8_mask = 96` channels),
//!    - `Flux.1-Depth` / `Flux.1-Canny` (`16_noisy + 16_cond_norm = 32` channels).
//.
//! Both runners honor `ControlSlotEnvelope` (`start_percent`/`end_percent` step cutoff, 2D
//! `(TimestepKeyframe x LatentKeyframe)` schedules, `ConditioningScope` per-CFG-lane scoping,
//! spatial/temporal `ControlMaskVolume` soft weighting, and `CompositeWindowPlan` coordinate slicing).

use anyhow::{bail, Result};
use dinkster_nn::control_slots::{
    pack_flux_structural_concat_f32, pack_wan_structural_concat_f32, slice_cond_volume_f32,
    wan_process_latent_in_inplace, ControlMaskVolume, ControlSlotEnvelope,
};

pub const FLUX_LATENT_SHIFT: f32 = 0.1159;
pub const FLUX_LATENT_SCALE: f32 = 0.3611;

/// Applies `comfy.latent_formats.Flux.process_in`: `(z - 0.1159) * 0.3611`.
pub fn flux_process_latent_in_inplace(latents: &mut [f32]) {
    for v in latents.iter_mut() {
        *v = (*v - FLUX_LATENT_SHIFT) * FLUX_LATENT_SCALE;
    }
}

#[inline]
fn sample_mask_3d(
    mask: &ControlMaskVolume,
    fi: usize,
    f_tot: usize,
    yi: usize,
    h_tot: usize,
    xi: usize,
    w_tot: usize,
) -> f32 {
    if mask.data_f32.is_empty() || mask.frames == 0 || mask.height == 0 || mask.width == 0 {
        return 1.0;
    }
    let mf = if mask.frames == 1 || f_tot <= 1 {
        0
    } else {
        ((fi * mask.frames) / f_tot).min(mask.frames - 1)
    };
    let my = (((yi as f32 + 0.5) * (mask.height as f32) / (h_tot.max(1) as f32)).floor() as usize)
        .min(mask.height - 1);
    let mx = (((xi as f32 + 0.5) * (mask.width as f32) / (w_tot.max(1) as f32)).floor() as usize)
        .min(mask.width - 1);
    mask.data_f32[(mf * mask.height + my) * mask.width + mx]
}

/// Builds ComfyUI's `nodes_wan.py` `0.0 = pinned, 1.0 = free` expanded `[4 * t_lat, h_lat, w_lat]`
/// sub-frame mask from `start_pixel_frames` and `end_pixel_frames`:
/// - `start_pixel_frames > 0`: pins `[0 .. (start_pixel_frames + 3).min(4 * t_lat)]` to `0.0`
///   (`nodes_wan.py:165, 229`), or when `i2v_whole_latent_frame_mask == true`, pins
///   `[0 .. (((start_pixel_frames - 1) / 4) + 1) * 4]` (`nodes_wan.py:57`).
/// - `end_pixel_frames > 0`: pins `[4 * t_lat - end_pixel_frames .. 4 * t_lat]` to `0.0`
///   (`nodes_wan.py:233`).
pub fn build_wan_start_end_subframe_mask_f32(
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    start_pixel_frames: usize,
    end_pixel_frames: usize,
    i2v_whole_latent_frame_mask: bool,
) -> Vec<f32> {
    let sub_t = t_lat * 4;
    let hw = h_lat * w_lat;
    let mut mask = vec![1.0f32; sub_t * hw];
    if start_pixel_frames > 0 {
        let end_pin = if i2v_whole_latent_frame_mask {
            (((start_pixel_frames - 1) / 4) + 1) * 4
        } else {
            start_pixel_frames + 3
        }
        .min(sub_t);
        for f in 0..end_pin {
            mask[f * hw..(f + 1) * hw].fill(0.0);
        }
    }
    if end_pixel_frames > 0 {
        let take = end_pixel_frames.min(sub_t);
        let start_pin = sub_t - take;
        for f in start_pin..sub_t {
            mask[f * hw..(f + 1) * hw].fill(0.0);
        }
    }
    mask
}

/// Builds `WanVaceToVideo`'s 96-channel `[B, 96, T_lat, H_lat, W_lat]` VACE conditioning tensor
/// (`[inactive_norm(16), reactive_norm(16), unshuffled_8x8_mask(64)]`, `nodes_wan.py:345-371` +
/// `model_base.py:WAN21_VACE.extra_conds`).
#[allow(clippy::too_many_arguments)]
pub fn build_wan_vace_context_f32(
    inactive_latent_f32: &[f32],
    reactive_latent_f32: &[f32],
    apply_wan21_process_in: bool,
    pixel_mask_1_reactive_f32: Option<&[f32]>,
    pixel_mask_frames: usize,
    b: usize,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
) -> Result<Vec<f32>> {
    let hw = h_lat * w_lat;
    let thw = t_lat * hw;
    if inactive_latent_f32.len() != b * 16 * thw || reactive_latent_f32.len() != b * 16 * thw {
        bail!(
            "build_wan_vace_context_f32: expected inactive & reactive len {}, got {} and {}",
            b * 16 * thw,
            inactive_latent_f32.len(),
            reactive_latent_f32.len()
        );
    }
    let mut inact = inactive_latent_f32.to_vec();
    let mut react = reactive_latent_f32.to_vec();
    if apply_wan21_process_in {
        wan_process_latent_in_inplace(&mut inact, b, 16, thw)?;
        wan_process_latent_in_inplace(&mut react, b, 16, thw)?;
    }

    // Build `[64, T_lat, H_lat, W_lat]` unshuffled `8x8` VACE mask (`nearest-exact` temporal downsample from `pixel_mask_frames` -> `t_lat`)
    let mut mask64 = vec![1.0f32; 64 * thw];
    if let Some(pm) = pixel_mask_1_reactive_f32 {
        let h_pix = h_lat * 8;
        let w_pix = w_lat * 8;
        if pm.len() == pixel_mask_frames * h_pix * w_pix && pixel_mask_frames > 0 {
            for ti in 0..t_lat {
                // PyTorch `interpolate(mode='nearest-exact')`: `src_t = floor((ti + 0.5) * F_in / T_lat)`
                let src_t = ((((ti as f64) + 0.5) * (pixel_mask_frames as f64) / (t_lat as f64))
                    .floor() as usize)
                    .min(pixel_mask_frames - 1);
                for yh in 0..h_lat {
                    for dy in 0..8 {
                        for xw in 0..w_lat {
                            for dx in 0..8 {
                                let mc = dy * 8 + dx;
                                let mv = pm[(src_t * h_pix + yh * 8 + dy) * w_pix + xw * 8 + dx];
                                mask64[((mc * t_lat + ti) * h_lat + yh) * w_lat + xw] = mv;
                            }
                        }
                    }
                }
            }
        } else if pm.len() == pixel_mask_frames * hw && pixel_mask_frames > 0 {
            for ti in 0..t_lat {
                let src_t = ((((ti as f64) + 0.5) * (pixel_mask_frames as f64) / (t_lat as f64))
                    .floor() as usize)
                    .min(pixel_mask_frames - 1);
                for p in 0..hw {
                    let mv = pm[src_t * hw + p];
                    for mc in 0..64 {
                        mask64[(mc * t_lat + ti) * hw + p] = mv;
                    }
                }
            }
        } else {
            bail!(
                "build_wan_vace_context_f32: invalid mask len {} for F_mask={pixel_mask_frames}, H_lat={h_lat}, W_lat={w_lat}",
                pm.len()
            );
        }
    }

    let mut out = vec![0.0f32; b * 96 * thw];
    for bi in 0..b {
        let d_base = bi * 96 * thw;
        out[d_base..d_base + 16 * thw].copy_from_slice(&inact[bi * 16 * thw..(bi + 1) * 16 * thw]);
        out[d_base + 16 * thw..d_base + 32 * thw]
            .copy_from_slice(&react[bi * 16 * thw..(bi + 1) * 16 * thw]);
        out[d_base + 32 * thw..d_base + 96 * thw].copy_from_slice(&mask64);
    }
    Ok(out)
}

/// Pre-packed, schedule-aware `Wan 2.1 / 2.2` structural channel-concat runner.
#[derive(Debug, Clone)]
pub struct WanStructuralConcatRunner {
    /// Base packed `[B_cond, C_extra, T_lat, H_lat, W_lat]` at `step_scale = 1.0`.
    base_extra_f32: Vec<f32>,
    b_cond: usize,
    c_extra: usize,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    pub envelope: ControlSlotEnvelope,
}

impl WanStructuralConcatRunner {
    /// Constructs a `WanStructuralConcatRunner` matching `comfy/model_base.py:WAN21.concat_cond`:
    /// - `latent_dim`: `16` (`Wan 2.1` / `Wan 2.2 14B`) or `48` (`Wan 2.2 5B`).
    /// - `extra_channels`: `model.in_dim() - model.out_dim()` (e.g. `20` I2V/FLF2V/Inpaint, `32` Wan 2.1 Fun Control,
    ///   `36` Wan 2.2 14B Fun Control, `52` Wan 2.2 5B Fun Inpaint, `100` Wan 2.2 5B Fun Control).
    /// - `concat_latent_f32`: `[B_cond, C_img, T_lat, H_lat, W_lat]` (`C_img` = `latent_dim` or `2 * latent_dim`).
    ///   If `apply_wan_process_in == true`, normalizes each `latent_dim` block via `Wan21/22.process_in`.
    /// - `pixel_or_subframe_mask_0_pinned`: optional `[F_mask, H_lat, W_lat]` (`0.0` = pinned, `1.0` = free).
    ///   (When `mask_already_inverted_4ch == true`, `pixel_or_subframe_mask_0_pinned` is `[B_cond or 1, 4, T_lat, H_lat, W_lat]`
    ///   already in `1.0` = pinned form)
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        latent_dim: usize,
        extra_channels: usize,
        concat_latent_f32: &[f32],
        apply_wan_process_in: bool,
        b_cond: usize,
        c_img: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        pixel_or_subframe_mask_0_pinned: Option<(&[f32], usize)>,
        concat_mask_index: usize,
        envelope: ControlSlotEnvelope,
    ) -> Result<Self> {
        let thw = t_lat * h_lat * w_lat;
        if c_img == 0 || c_img % latent_dim != 0 {
            bail!(
                "WanStructuralConcatRunner: c_img={c_img} must be a positive multiple of latent_dim={latent_dim}"
            );
        }
        if concat_latent_f32.len() != b_cond * c_img * thw {
            bail!(
                "WanStructuralConcatRunner: concat_latent len {} != B({b_cond})*C({c_img})*THW({thw})",
                concat_latent_f32.len()
            );
        }
        let mut norm_lat = concat_latent_f32.to_vec();
        if apply_wan_process_in {
            let chunks = c_img / latent_dim;
            if chunks == 1 {
                wan_process_latent_in_inplace(&mut norm_lat, b_cond, latent_dim, thw)?;
            } else {
                let mut tmp = vec![0.0f32; latent_dim * thw];
                for bi in 0..b_cond {
                    for ck in 0..chunks {
                        let off = (bi * c_img + ck * latent_dim) * thw;
                        tmp.copy_from_slice(&norm_lat[off..off + latent_dim * thw]);
                        wan_process_latent_in_inplace(&mut tmp, 1, latent_dim, thw)?;
                        norm_lat[off..off + latent_dim * thw].copy_from_slice(&tmp);
                    }
                }
            }
        }

        // `WAN21.concat_cond` (`model_base.py:1717-1723`):
        // Include 4-channel causal mask when `extra_channels == c_img + 4` (or truncate `c_img` to `extra_channels - 4` if `c_img > extra_channels`)
        let (eff_lat, eff_c_img, include_mask) = if extra_channels == c_img {
            (norm_lat, c_img, false)
        } else if extra_channels == c_img + 4 {
            (norm_lat, c_img, true)
        } else if extra_channels > 4 && c_img > extra_channels - 4 {
            let keep = extra_channels - 4;
            let mut trimmed = vec![0.0f32; b_cond * keep * thw];
            for bi in 0..b_cond {
                trimmed[bi * keep * thw..(bi + 1) * keep * thw]
                    .copy_from_slice(&norm_lat[bi * c_img * thw..(bi * c_img + keep) * thw]);
            }
            (trimmed, keep, true)
        } else {
            bail!(
                "WanStructuralConcatRunner: checkpoint expects {extra_channels} extra channels, got c_img={c_img} (expected {extra_channels} or {})",
                extra_channels.saturating_sub(4)
            );
        };

        let (mask_opt, mask_f) = match pixel_or_subframe_mask_0_pinned {
            Some((m, mf)) => (Some(m), mf),
            None => (None, 0),
        };
        let (base_extra_f32, c_extra) = pack_wan_structural_concat_f32(
            &eff_lat,
            b_cond,
            eff_c_img,
            t_lat,
            h_lat,
            w_lat,
            mask_opt,
            mask_f,
            include_mask,
            concat_mask_index,
            1.0,
        )?;
        Ok(Self {
            base_extra_f32,
            b_cond,
            c_extra,
            t_lat,
            h_lat,
            w_lat,
            envelope,
        })
    }

    /// Convenience constructor for `WanFunControlToVideo` (`2.1`, `extra_channels = 32`) &
    /// `Wan22FunControlToVideo` (`2.2`, `extra_channels = 36` or `100`):
    /// Packs `[control_video_latent (latent_dim), (optional 4ch mask), start_image_latent (latent_dim)]`
    /// where absent `control_video_latent` or `start_image_latent` defaults to Zero-VAE (`0.0` post-`process_in`)
    #[allow(clippy::too_many_arguments)]
    pub fn from_fun_control_latents(
        latent_dim: usize,
        extra_channels: usize,
        control_latent_f32: Option<(&[f32], bool)>, // `(data, needs_process_in)`
        start_latent_f32: Option<(&[f32], usize, usize, bool)>, // `(data, start_t_lat, start_pixel_frames, needs_process_in)`
        b_cond: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        envelope: ControlSlotEnvelope,
    ) -> Result<Self> {
        let hw = h_lat * w_lat;
        let thw = t_lat * hw;
        let c2 = 2 * latent_dim;
        // Post-`process_in`, `Wan21/22().process_in(Wan21/22().process_out(zeros))` == exact `0.0`.
        let mut combined_norm = vec![0.0f32; b_cond * c2 * thw];

        if let Some((ctrl_raw, needs_norm)) = control_latent_f32 {
            let ctrl_t = (ctrl_raw.len() / (b_cond * latent_dim * hw)).min(t_lat);
            let mut ctrl_buf = ctrl_raw[..b_cond * latent_dim * ctrl_t * hw].to_vec();
            if needs_norm {
                wan_process_latent_in_inplace(&mut ctrl_buf, b_cond, latent_dim, ctrl_t * hw)?;
            }
            for bi in 0..b_cond {
                for ci in 0..latent_dim {
                    let s_off = (bi * latent_dim + ci) * ctrl_t * hw;
                    let d_off = (bi * c2 + ci) * thw;
                    combined_norm[d_off..d_off + ctrl_t * hw]
                        .copy_from_slice(&ctrl_buf[s_off..s_off + ctrl_t * hw]);
                }
            }
        }

        let mut start_pix_frames = 0usize;
        if let Some((st_raw, st_t_lat, st_pix, needs_norm)) = start_latent_f32 {
            let take_t = st_t_lat.min(t_lat);
            let mut st_buf = st_raw[..b_cond * latent_dim * st_t_lat * hw].to_vec();
            if needs_norm {
                wan_process_latent_in_inplace(&mut st_buf, b_cond, latent_dim, st_t_lat * hw)?;
            }
            for bi in 0..b_cond {
                for ci in 0..latent_dim {
                    let s_off = (bi * latent_dim + ci) * st_t_lat * hw;
                    let d_off = (bi * c2 + latent_dim + ci) * thw;
                    combined_norm[d_off..d_off + take_t * hw]
                        .copy_from_slice(&st_buf[s_off..s_off + take_t * hw]);
                }
            }
            start_pix_frames = st_pix;
        }

        let include_mask = extra_channels == c2 + 4;
        let sub_mask = if include_mask {
            Some(build_wan_start_end_subframe_mask_f32(
                t_lat,
                h_lat,
                w_lat,
                start_pix_frames,
                0,
                false,
            ))
        } else {
            None
        };
        let mask_arg = sub_mask.as_ref().map(|m| (m.as_slice(), t_lat * 4));
        Self::new(
            latent_dim,
            extra_channels,
            &combined_norm,
            false, // already normalized above!
            b_cond,
            c2,
            t_lat,
            h_lat,
            w_lat,
            mask_arg,
            latent_dim, // `Wan22FunControlToVideo` puts `concat_mask_index = latent_channels`!
            envelope,
        )
    }

    pub fn extra_channels(&self) -> usize {
        self.c_extra
    }

    pub fn latent_dims(&self) -> (usize, usize, usize) {
        (self.t_lat, self.h_lat, self.w_lat)
    }

    /// Evaluates `[x_noisy (c_noisy), extra_cond_modulated (c_extra)]` -> `[b_lanes, c_noisy + c_extra, sub_f, sub_h, sub_w]`
    /// at denoising progress `percent` (`0.0` = start, `1.0` = end), honoring 2D `(Timestep x LatentFrame)`
    /// schedules, per-lane `ConditioningScope`, optional `weight_mask`, and optional `CompositeWindowPlan` sub-window!
    #[allow(clippy::too_many_arguments)]
    pub fn concat_with_noisy_x(
        &self,
        x_noisy_f32: &[f32],
        b_lanes: usize,
        c_noisy: usize,
        sub_f: usize,
        sub_h: usize,
        sub_w: usize,
        percent: f32,
        t_indices: Option<&[usize]>,
        y_norm: (f32, f32),
        x_norm: (f32, f32),
    ) -> Result<Vec<f32>> {
        let sub_thw = sub_f * sub_h * sub_w;
        if x_noisy_f32.len() != b_lanes * c_noisy * sub_thw {
            bail!(
                "WanStructuralConcatRunner::concat_with_noisy_x: x len {} != B({b_lanes})*C({c_noisy})*FHW({sub_thw})",
                x_noisy_f32.len()
            );
        }

        let is_full_vol = t_indices.is_none()
            && sub_f == self.t_lat
            && sub_h == self.h_lat
            && sub_w == self.w_lat
            && (y_norm.0).abs() < 1e-6
            && (y_norm.1 - 1.0).abs() < 1e-6
            && (x_norm.0).abs() < 1e-6
            && (x_norm.1 - 1.0).abs() < 1e-6;
        let sliced_buf: Vec<f32>;
        let extra_ref: &[f32] = if is_full_vol {
            &self.base_extra_f32
        } else {
            let (sl, sf, sh, sw) = slice_cond_volume_f32(
                &self.base_extra_f32,
                self.b_cond,
                self.c_extra,
                self.t_lat,
                self.h_lat,
                self.w_lat,
                t_indices,
                y_norm,
                x_norm,
            )?;
            if (sf, sh, sw) != (sub_f, sub_h, sub_w) {
                bail!(
                    "WanStructuralConcatRunner slice shape ({sf}, {sh}, {sw}) != x sub-window ({sub_f}, {sub_h}, {sub_w})"
                );
            }
            sliced_buf = sl;
            &sliced_buf
        };

        let default_frames: Vec<usize>;
        let frame_idx_slice: &[usize] = match t_indices {
            Some(ts) if ts.len() == sub_f => ts,
            _ => {
                default_frames = (0..sub_f).collect();
                &default_frames
            }
        };
        let (lane_frame_scales, block_weights, active) = self.envelope.evaluate_step_grid(
            percent,
            b_lanes,
            self.t_lat,
            frame_idx_slice,
            1,
            None,
        );
        let bw0 = block_weights.first().copied().unwrap_or(1.0);
        let c_tot = c_noisy + self.c_extra;
        let mut out = vec![0.0f32; b_lanes * c_tot * sub_thw];
        let sub_hw = sub_h * sub_w;

        for lane in 0..b_lanes {
            let d_lane = lane * c_tot * sub_thw;
            let x_lane = lane * c_noisy * sub_thw;
            out[d_lane..d_lane + c_noisy * sub_thw]
                .copy_from_slice(&x_noisy_f32[x_lane..x_lane + c_noisy * sub_thw]);

            if !active {
                continue;
            }
            let src_b = lane % self.b_cond;
            for ci in 0..self.c_extra {
                let s_ch_base = (src_b * self.c_extra + ci) * sub_thw;
                let d_ch_base = d_lane + (c_noisy + ci) * sub_thw;
                for fi in 0..sub_f {
                    let sc = lane_frame_scales[lane * sub_f + fi] * bw0;
                    if sc.abs() < 1e-12 {
                        continue;
                    }
                    let s_f = s_ch_base + fi * sub_hw;
                    let d_f = d_ch_base + fi * sub_hw;
                    if let Some(ref wm) = self.envelope.weight_mask {
                        let g_f = frame_idx_slice[fi].min(self.t_lat - 1);
                        for yi in 0..sub_h {
                            for xi in 0..sub_w {
                                let p = yi * sub_w + xi;
                                let m = sample_mask_3d(wm, g_f, self.t_lat, yi, sub_h, xi, sub_w);
                                out[d_f + p] = extra_ref[s_f + p] * (sc * m);
                            }
                        }
                    } else if (sc - 1.0).abs() < 1e-7 {
                        out[d_f..d_f + sub_hw].copy_from_slice(&extra_ref[s_f..s_f + sub_hw]);
                    } else {
                        for p in 0..sub_hw {
                            out[d_f + p] = extra_ref[s_f + p] * sc;
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Pre-packed, schedule-aware `Flux.1-Fill` (`16+16+64=96`ch) & `Flux.1-Depth/Canny` (`16+16=32`ch)
/// structural channel-concat runner.
#[derive(Debug, Clone)]
pub struct FluxStructuralConcatRunner {
    base_extra_f32: Vec<f32>,
    b_cond: usize,
    c_extra: usize,
    h_lat: usize,
    w_lat: usize,
    pub envelope: ControlSlotEnvelope,
}

impl FluxStructuralConcatRunner {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        extra_channels: usize,
        cond_latent_f32: &[f32],
        apply_flux_process_in: bool,
        b_cond: usize,
        c_cond: usize,
        h_lat: usize,
        w_lat: usize,
        pixel_inpaint_mask_8x: Option<&[f32]>,
        envelope: ControlSlotEnvelope,
    ) -> Result<Self> {
        let hw = h_lat * w_lat;
        if cond_latent_f32.len() != b_cond * c_cond * hw {
            bail!(
                "FluxStructuralConcatRunner: cond_latent len {} != B({b_cond})*C({c_cond})*HW({hw})",
                cond_latent_f32.len()
            );
        }
        let mut norm_cond = cond_latent_f32.to_vec();
        if apply_flux_process_in {
            flux_process_latent_in_inplace(&mut norm_cond);
        }
        let include_64ch_mask = if extra_channels == c_cond {
            false
        } else if extra_channels == c_cond + 64 {
            true
        } else {
            bail!(
                "FluxStructuralConcatRunner: checkpoint expects {extra_channels} extra channels, got c_cond={c_cond} (expected {c_cond} or {})",
                c_cond + 64
            );
        };
        let (base_extra_f32, c_extra) = pack_flux_structural_concat_f32(
            &norm_cond,
            b_cond,
            c_cond,
            h_lat,
            w_lat,
            pixel_inpaint_mask_8x,
            include_64ch_mask,
            1.0,
        )?;
        Ok(Self {
            base_extra_f32,
            b_cond,
            c_extra,
            h_lat,
            w_lat,
            envelope,
        })
    }

    pub fn extra_channels(&self) -> usize {
        self.c_extra
    }

    #[allow(clippy::too_many_arguments)]
    pub fn concat_with_noisy_x(
        &self,
        x_noisy_f32: &[f32],
        b_lanes: usize,
        c_noisy: usize,
        sub_h: usize,
        sub_w: usize,
        percent: f32,
        y_norm: (f32, f32),
        x_norm: (f32, f32),
    ) -> Result<Vec<f32>> {
        let sub_hw = sub_h * sub_w;
        if x_noisy_f32.len() != b_lanes * c_noisy * sub_hw {
            bail!(
                "FluxStructuralConcatRunner::concat_with_noisy_x: x len {} != B({b_lanes})*C({c_noisy})*HW({sub_hw})",
                x_noisy_f32.len()
            );
        }
        let is_full = sub_h == self.h_lat
            && sub_w == self.w_lat
            && (y_norm.0).abs() < 1e-6
            && (y_norm.1 - 1.0).abs() < 1e-6
            && (x_norm.0).abs() < 1e-6
            && (x_norm.1 - 1.0).abs() < 1e-6;
        let sliced_buf: Vec<f32>;
        let extra_ref: &[f32] = if is_full {
            &self.base_extra_f32
        } else {
            let (sl, _, sh, sw) = slice_cond_volume_f32(
                &self.base_extra_f32,
                self.b_cond,
                self.c_extra,
                1,
                self.h_lat,
                self.w_lat,
                None,
                y_norm,
                x_norm,
            )?;
            if (sh, sw) != (sub_h, sub_w) {
                bail!("FluxStructuralConcatRunner slice ({sh}, {sw}) != ({sub_h}, {sub_w})");
            }
            sliced_buf = sl;
            &sliced_buf
        };

        let (lane_scales, block_weights, active) =
            self.envelope
                .evaluate_step_grid(percent, b_lanes, 1, &[0], 1, None);
        let bw0 = block_weights.first().copied().unwrap_or(1.0);
        let c_tot = c_noisy + self.c_extra;
        let mut out = vec![0.0f32; b_lanes * c_tot * sub_hw];

        for lane in 0..b_lanes {
            let d_lane = lane * c_tot * sub_hw;
            let x_lane = lane * c_noisy * sub_hw;
            out[d_lane..d_lane + c_noisy * sub_hw]
                .copy_from_slice(&x_noisy_f32[x_lane..x_lane + c_noisy * sub_hw]);
            if !active {
                continue;
            }
            let sc = lane_scales[lane] * bw0;
            if sc.abs() < 1e-12 {
                continue;
            }
            let src_b = lane % self.b_cond;
            for ci in 0..self.c_extra {
                let s_off = (src_b * self.c_extra + ci) * sub_hw;
                let d_off = d_lane + (c_noisy + ci) * sub_hw;
                if let Some(ref wm) = self.envelope.weight_mask {
                    for yi in 0..sub_h {
                        for xi in 0..sub_w {
                            let p = yi * sub_w + xi;
                            let m = sample_mask_3d(wm, 0, 1, yi, sub_h, xi, sub_w);
                            out[d_off + p] = extra_ref[s_off + p] * (sc * m);
                        }
                    }
                } else if (sc - 1.0).abs() < 1e-7 {
                    out[d_off..d_off + sub_hw].copy_from_slice(&extra_ref[s_off..s_off + sub_hw]);
                } else {
                    for p in 0..sub_hw {
                        out[d_off + p] = extra_ref[s_off + p] * sc;
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dinkster_nn::adapter_hooks::ConditioningScope;
    use dinkster_nn::control_slots::{WAN21_LATENTS_MEAN, WAN22_LATENTS_MEAN};

    #[test]
    fn test_wan_fun_control_21_and_22_and_scheduled_cutoff() {
        // 1. Wan 2.2 Fun Control 14B (`latent_dim = 16`, `extra_channels = 36` = `[ctrl(16), mask(4), start(16)]`):
        // Pass unnormalized Zero-VAE (`WAN21_LATENTS_MEAN`) for control & non-zero start frame -> post `process_in`, control is exact 0.0!
        let (t_lat, h_lat, w_lat) = (3usize, 2usize, 2usize);
        let hw = h_lat * w_lat;
        let thw = t_lat * hw;
        let mut zero_vae_ctrl = vec![0.0f32; 16 * thw];
        for c in 0..16 {
            zero_vae_ctrl[c * thw..(c + 1) * thw].fill(WAN21_LATENTS_MEAN[c]);
        }
        let mut start_1f = vec![0.0f32; 16 * hw];
        for c in 0..16 {
            start_1f[c * hw..(c + 1) * hw].fill(WAN21_LATENTS_MEAN[c] + 1.0);
        }

        let mut env = ControlSlotEnvelope::default();
        env.end_percent = 0.6;
        env.scope = ConditioningScope::LaneBitmask(0b01); // PositiveOnly!

        let runner = WanStructuralConcatRunner::from_fun_control_latents(
            16,
            36,
            Some((&zero_vae_ctrl, true)),
            Some((&start_1f, 1, 1, true)),
            1,
            t_lat,
            h_lat,
            w_lat,
            env,
        )
        .unwrap();
        assert_eq!(runner.extra_channels(), 36);

        // Two CFG lanes (`b_lanes = 2`, `c_noisy = 16` -> output `[2, 52, 3, 2, 2]`):
        let x_noisy = vec![0.25f32; 2 * 16 * thw];
        let cat_active = runner
            .concat_with_noisy_x(
                &x_noisy,
                2,
                16,
                t_lat,
                h_lat,
                w_lat,
                0.3,
                None,
                (0.0, 1.0),
                (0.0, 1.0),
            )
            .unwrap();
        assert_eq!(cat_active.len(), 2 * 52 * thw);
        // Lane 0: channels 0..16 = 0.25 (`x_noisy`), channels 16..32 = 0.0 (`Zero-VAE` control),
        // channels 32..36 = 4ch causal mask (`1.0` at t=0, `0.0` at t=1,2), channels 36..52 = normalized start_1f at t=0!
        assert!((cat_active[0] - 0.25).abs() < 1e-6);
        assert!(cat_active[16 * thw].abs() < 1e-6);
        for sub in 0..4 {
            assert!((cat_active[(32 + sub) * thw + 0] - 1.0).abs() < 1e-6);
            assert!(cat_active[(32 + sub) * thw + hw].abs() < 1e-6);
        }
        assert!(cat_active[36 * thw] > 0.3);
        // Lane 1 (`uncond` disabled by `PositiveOnly`): extra channels 16..52 are exact `0.0`.
        let lane1_base = 52 * thw;
        assert!((cat_active[lane1_base] - 0.25).abs() < 1e-6);
        assert!(cat_active[lane1_base + 32 * thw].abs() < 1e-6);
        assert!(cat_active[lane1_base + 36 * thw].abs() < 1e-6);

        // Past `end_percent = 0.6` (`percent = 0.8`): both lanes release extra conditioning cleanly to `0.0`.
        let cat_past = runner
            .concat_with_noisy_x(
                &x_noisy,
                2,
                16,
                t_lat,
                h_lat,
                w_lat,
                0.8,
                None,
                (0.0, 1.0),
                (0.0, 1.0),
            )
            .unwrap();
        assert!(cat_past[32 * thw].abs() < 1e-6);
        assert!(cat_past[36 * thw].abs() < 1e-6);

        // 2. Wan 2.2 5B (`latent_dim = 48`, `extra_channels = 52`): Zero-VAE check
        let mut z48 = vec![0.0f32; 48 * thw];
        for c in 0..48 {
            z48[c * thw..(c + 1) * thw].fill(WAN22_LATENTS_MEAN[c]);
        }
        let r5b = WanStructuralConcatRunner::new(
            48,
            52,
            &z48,
            true,
            1,
            48,
            t_lat,
            h_lat,
            w_lat,
            None,
            0,
            ControlSlotEnvelope::default(),
        )
        .unwrap();
        assert_eq!(r5b.extra_channels(), 52);
    }

    #[test]
    fn test_flux_fill_96ch_and_tile_slicing() {
        let (h_lat, w_lat) = (4usize, 4usize);
        let cond = vec![FLUX_LATENT_SHIFT + 1.0 / FLUX_LATENT_SCALE; 16 * h_lat * w_lat]; // normalizes to `1.0`!
        let mask_pix = vec![0.5f32; (h_lat * 8) * (w_lat * 8)];
        let runner = FluxStructuralConcatRunner::new(
            80,
            &cond,
            true,
            1,
            16,
            h_lat,
            w_lat,
            Some(&mask_pix),
            ControlSlotEnvelope::default(),
        )
        .unwrap();
        assert_eq!(runner.extra_channels(), 80);

        // Right-half spatial tile (`x_norm = (0.5, 1.0)`, `sub_w = 2`):
        let x_tile = vec![-0.5f32; 16 * h_lat * 2];
        let cat = runner
            .concat_with_noisy_x(&x_tile, 1, 16, h_lat, 2, 0.25, (0.0, 1.0), (0.5, 1.0))
            .unwrap();
        assert_eq!(cat.len(), 96 * h_lat * 2);
        assert!((cat[0] - (-0.5)).abs() < 1e-6);
        assert!((cat[16 * h_lat * 2] - 1.0).abs() < 1e-6);
        assert!((cat[32 * h_lat * 2] - 0.5).abs() < 1e-6);
    }
}
