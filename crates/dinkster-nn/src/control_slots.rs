//! Unified Control & Conditioning Schedule Envelope (`dinkster-nn::control_slots`).
//.
//! Brings `Advanced-ControlNet`'s full 2D `(TimestepKeyframe x LatentKeyframe)` modulation grid,
//! architecture-agnostic `ControlWeights` (Soft exponential decay, Custom per-block/per-stream
//! weights, `ScaledSoftMaskedUniversalWeights`), per-CFG-lane scoping (`ConditioningScope` +
//! `uncond_multiplier`), spatial/temporal soft residual masks, `CompositeWindowPlan` coordinate
//! slicing, and `Wan` / `Flux` structural channel-concat & causal `4x` sub-frame mask packing
//! into one `CUgraph`-safe GPU primitive shared across all UNet, MMDiT, and Video DiT families.

use crate::adapter_hooks::{ConditioningScope, HookInterpolation};
use anyhow::{bail, Result};
use dinkster_hal::{CudaBackend, ManagedWorkspace};
use dinkster_kernels::dk_accum_modulated_control_bf16;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;

pub const WAN21_LATENTS_MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];

pub const WAN21_LATENTS_STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
];

pub const WAN22_LATENTS_MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813,
    0.0891, 0.1570, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108,
    -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313,
    -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944,
    0.3573, -0.0548, -0.1681, -0.0667,
];

pub const WAN22_LATENTS_STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
    0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];

/// Normalizes unnormalized `Wan 2.1` (`C=16`) or `Wan 2.2` (`C=48`) VAE latents `[B, C, T, H, W]` in-place
/// via `(z - latents_mean) / latents_std` (`comfy.latent_formats.Wan21/Wan22.process_in`).
pub fn wan_process_latent_in_inplace(
    latents: &mut [f32],
    b: usize,
    c: usize,
    thw: usize,
) -> Result<()> {
    let (mean, std): (&[f32], &[f32]) = match c {
        16 => (&WAN21_LATENTS_MEAN, &WAN21_LATENTS_STD),
        48 => (&WAN22_LATENTS_MEAN, &WAN22_LATENTS_STD),
        other => bail!("Unsupported Wan latent_channels={other} (expected 16 or 48)"),
    };
    if latents.len() != b * c * thw {
        bail!(
            "wan_process_latent_in_inplace: len {} != B({b})*C({c})*THW({thw})",
            latents.len()
        );
    }
    for bi in 0..b {
        for ci in 0..c {
            let m = mean[ci];
            let inv_s = 1.0f32 / std[ci];
            let base = (bi * c + ci) * thw;
            for i in 0..thw {
                latents[base + i] = (latents[base + i] - m) * inv_s;
            }
        }
    }
    Ok(())
}

/// Returns one sampled `Wan 2.1` (`channels == 16`) or `Wan 2.2` (`channels == 48`) latent
/// `[C, T, H, W]` to the space its VAE decodes, in place, via `z * latents_std + latents_mean`
/// (`comfy.latent_formats.Wan21/Wan22.process_out`).
pub fn wan_process_latent_out_inplace(latent: &mut [f32], channels: usize) -> Result<()> {
    let (mean, std): (&[f32], &[f32]) = match channels {
        16 => (&WAN21_LATENTS_MEAN, &WAN21_LATENTS_STD),
        48 => (&WAN22_LATENTS_MEAN, &WAN22_LATENTS_STD),
        other => bail!("Unsupported Wan latent_channels={other} (expected 16 or 48)"),
    };
    if latent.is_empty() || latent.len() % channels != 0 {
        bail!("Expected a nonempty latent of {channels} channels");
    }
    let thw = latent.len() / channels;
    for (values, (&mean, &std)) in latent.chunks_exact_mut(thw).zip(mean.iter().zip(std)) {
        for value in values {
            *value = *value * std + mean;
        }
    }
    Ok(())
}

/// Architecture-agnostic structural `ControlWeights` generalizing `Advanced-ControlNet`:
/// - `Default`: `1.0` across all blocks.
/// - `ScaledSoftUniversal { base_multiplier, flip_weights }`:
///   On `N` blocks, `weight[i] = base_multiplier^((N - 1 - i))` (when `flip_weights == false`,
///   reproducing `SoftControlNetWeightsSD15` `0.825^(12 - i)` on 13-slot SD1.5 UNets where
///   `output_0..11` + `middle_0` = 13 slots, while working seamlessly on 57-block `Flux`,
///   30-block `NextDiT`, 60-block `Qwen-Image`, 40-block `Wan`, and 50-block `MiniMax-H3`).
/// - `CustomBlocks(Vec<f32>)`: Explicit per-block weights (interpolated or broadcast if length differs).
#[derive(Debug, Clone)]
pub enum ControlWeightCurve {
    Default,
    ScaledSoftUniversal {
        base_multiplier: f32,
        flip_weights: bool,
    },
    CustomBlocks(Vec<f32>),
}

impl Default for ControlWeightCurve {
    fn default() -> Self {
        Self::Default
    }
}

#[derive(Debug, Clone)]
pub struct ControlWeights {
    pub curve: ControlWeightCurve,
    /// Multiplier applied on negative / unconditional CFG lanes (`lane >= 1` when `scope == AllConditioning`).
    /// `1.0` = apply equally to cond & uncond; `0.0` = `PositiveOnly` (`control_apply_to_uncond = false`).
    pub uncond_multiplier: f32,
    /// Optional `[stream_a_mult, stream_b_mult]` for dual-stage backbones:
    /// - `ConvUNet`: `[output_blocks_mult, middle_block_mult]`
    /// - `Flux`: `[double_blocks_mult, single_blocks_mult]`
    /// - `NextDiT`: `[refiner_mult, main_layers_mult]`
    pub stream_multipliers: Option<[f32; 2]>,
}

impl Default for ControlWeights {
    fn default() -> Self {
        Self {
            curve: ControlWeightCurve::Default,
            uncond_multiplier: 1.0,
            stream_multipliers: None,
        }
    }
}

impl ControlWeights {
    pub fn soft_sd15() -> Self {
        Self {
            curve: ControlWeightCurve::ScaledSoftUniversal {
                base_multiplier: 0.825,
                flip_weights: false,
            },
            uncond_multiplier: 1.0,
            stream_multipliers: None,
        }
    }

    /// Evaluates `num_blocks` structural weights (`split_idx` separates stream 0 vs stream 1 when `stream_multipliers` is set).
    pub fn resolve_block_weights(&self, num_blocks: usize, split_idx: Option<usize>) -> Vec<f32> {
        if num_blocks == 0 {
            return Vec::new();
        }
        let mut out = match &self.curve {
            ControlWeightCurve::Default => vec![1.0f32; num_blocks],
            ControlWeightCurve::ScaledSoftUniversal {
                base_multiplier,
                flip_weights,
            } => {
                let mut v = Vec::with_capacity(num_blocks);
                for i in 0..num_blocks {
                    let exp = if *flip_weights {
                        i as i32
                    } else {
                        (num_blocks - 1 - i) as i32
                    };
                    v.push(base_multiplier.powi(exp));
                }
                v
            }
            ControlWeightCurve::CustomBlocks(w) => {
                if w.is_empty() {
                    vec![1.0f32; num_blocks]
                } else if w.len() == num_blocks {
                    w.clone()
                } else if w.len() == 1 {
                    vec![w[0]; num_blocks]
                } else {
                    // Linearly resample custom block curve to target depth:
                    let mut v = Vec::with_capacity(num_blocks);
                    for i in 0..num_blocks {
                        let pos =
                            (i as f32) * ((w.len() - 1) as f32) / ((num_blocks - 1).max(1) as f32);
                        let i0 = (pos.floor() as usize).min(w.len() - 1);
                        let i1 = (i0 + 1).min(w.len() - 1);
                        let frac = pos - (i0 as f32);
                        v.push(w[i0] + frac * (w[i1] - w[i0]));
                    }
                    v
                }
            }
        };
        if let Some([m0, m1]) = self.stream_multipliers {
            let sp = split_idx.unwrap_or(num_blocks).min(num_blocks);
            for w in &mut out[..sp] {
                *w *= m0;
            }
            for w in &mut out[sp..] {
                *w *= m1;
            }
        }
        out
    }
}

/// Per-frame / per-batch `LatentKeyframeGroup` (`Advanced-ControlNet` `LATENT_KEYFRAME`).
#[derive(Debug, Clone, Default)]
pub struct ControlLatentKeyframeGroup {
    /// Maps signed frame/batch index (`-1` = last frame) -> strength multiplier.
    pub index_strengths: BTreeMap<i32, f32>,
    /// Fallback multiplier for frame indices not listed in `index_strengths` (`default = 1.0`, or `0.0` when sparse).
    pub default_strength: f32,
}

impl ControlLatentKeyframeGroup {
    pub fn uniform(val: f32) -> Self {
        Self {
            index_strengths: BTreeMap::new(),
            default_strength: val,
        }
    }

    pub fn from_pairs(pairs: &[(i32, f32)], default_strength: f32) -> Self {
        let mut m = BTreeMap::new();
        for &(idx, s) in pairs {
            m.insert(idx, s);
        }
        Self {
            index_strengths: m,
            default_strength,
        }
    }

    /// Evaluates per-frame multipliers for `active_frame_indices` inside a full sequence of length `total_frames`.
    pub fn evaluate_for_frames(
        &self,
        total_frames: usize,
        active_frame_indices: &[usize],
    ) -> Vec<f32> {
        if self.index_strengths.is_empty() {
            return vec![self.default_strength; active_frame_indices.len()];
        }
        let mut resolved = vec![self.default_strength; total_frames.max(1)];
        for (&raw_idx, &s) in &self.index_strengths {
            let idx_opt = if raw_idx >= 0 {
                let u = raw_idx as usize;
                (u < total_frames).then_some(u)
            } else {
                let back = (-raw_idx) as usize;
                (back <= total_frames).then_some(total_frames - back)
            };
            if let Some(u) = idx_opt {
                resolved[u] = s;
            }
        }
        active_frame_indices
            .iter()
            .map(|&fi| resolved[fi.min(resolved.len() - 1)])
            .collect()
    }
}

/// Continuous or stepped `TimestepKeyframe` along normalized trajectory progress `percent in [0.0, 1.0]`.
#[derive(Debug, Clone)]
pub struct ControlTimestepKeyframe {
    pub start_percent: f32,
    pub strength: f32,
    /// Optional interpolation toward the *next* keyframe (`None` = hold constant `Step` like `Advanced-ControlNet` default).
    pub interpolation: Option<HookInterpolation>,
    /// Optional per-keyframe `ControlWeights` override.
    pub control_weights: Option<ControlWeights>,
    /// Optional per-keyframe `LatentKeyframeGroup` override.
    pub latent_keyframes: Option<ControlLatentKeyframeGroup>,
}

#[derive(Debug, Clone)]
pub struct ControlTimestepKeyframeGroup {
    pub keyframes: Vec<ControlTimestepKeyframe>,
}

impl Default for ControlTimestepKeyframeGroup {
    fn default() -> Self {
        Self {
            keyframes: Vec::new(),
        }
    }
}

impl ControlTimestepKeyframeGroup {
    pub fn window(start_percent: f32, end_percent: f32, strength: f32) -> Self {
        let mut kfs = Vec::new();
        if start_percent > 0.0 {
            kfs.push(ControlTimestepKeyframe {
                start_percent: 0.0,
                strength: 0.0,
                interpolation: None,
                control_weights: None,
                latent_keyframes: None,
            });
        }
        kfs.push(ControlTimestepKeyframe {
            start_percent: start_percent.clamp(0.0, 1.0),
            strength,
            interpolation: None,
            control_weights: None,
            latent_keyframes: None,
        });
        if end_percent < 1.0 {
            kfs.push(ControlTimestepKeyframe {
                start_percent: end_percent.clamp(0.0, 1.0),
                strength: 0.0,
                interpolation: None,
                control_weights: None,
                latent_keyframes: None,
            });
        }
        Self::from_keyframes(kfs)
    }

    pub fn ramp(
        start_percent: f32,
        end_percent: f32,
        strength_start: f32,
        strength_end: f32,
        interp: HookInterpolation,
    ) -> Self {
        let mut kfs = Vec::new();
        if start_percent > 0.0 {
            kfs.push(ControlTimestepKeyframe {
                start_percent: 0.0,
                strength: 0.0,
                interpolation: None,
                control_weights: None,
                latent_keyframes: None,
            });
        }
        kfs.push(ControlTimestepKeyframe {
            start_percent: start_percent.clamp(0.0, 1.0),
            strength: strength_start,
            interpolation: Some(interp),
            control_weights: None,
            latent_keyframes: None,
        });
        kfs.push(ControlTimestepKeyframe {
            start_percent: end_percent.clamp(0.0, 1.0),
            strength: strength_end,
            interpolation: None,
            control_weights: None,
            latent_keyframes: None,
        });
        if end_percent < 1.0 {
            kfs.push(ControlTimestepKeyframe {
                start_percent: (end_percent + 1e-5).min(1.0),
                strength: 0.0,
                interpolation: None,
                control_weights: None,
                latent_keyframes: None,
            });
        }
        Self::from_keyframes(kfs)
    }

    pub fn from_keyframes(mut keyframes: Vec<ControlTimestepKeyframe>) -> Self {
        keyframes.sort_by(|a, b| {
            a.start_percent
                .partial_cmp(&b.start_percent)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Self { keyframes }
    }

    /// Evaluates `(step_multiplier, active_weights_override, active_latent_kf_override)` at `percent in [0.0, 1.0]`.
    pub fn evaluate_at_percent(
        &self,
        percent: f32,
    ) -> (
        f32,
        Option<&ControlWeights>,
        Option<&ControlLatentKeyframeGroup>,
    ) {
        if self.keyframes.is_empty() {
            return (1.0, None, None);
        }
        let p = percent.clamp(0.0, 1.0);
        if p + 1e-7 < self.keyframes[0].start_percent {
            return (0.0, None, None);
        }
        let mut idx = 0usize;
        for (i, kf) in self.keyframes.iter().enumerate() {
            if p + 1e-7 >= kf.start_percent {
                idx = i;
            } else {
                break;
            }
        }
        let cur = &self.keyframes[idx];
        let strength =
            if let (Some(interp), Some(nxt)) = (cur.interpolation, self.keyframes.get(idx + 1)) {
                let span = (nxt.start_percent - cur.start_percent).max(1e-6);
                let t = ((p - cur.start_percent) / span).clamp(0.0, 1.0) as f64;
                let u = match interp {
                    HookInterpolation::Linear => t,
                    HookInterpolation::EaseIn => t * t,
                    HookInterpolation::EaseOut => {
                        let v = 1.0 - t;
                        1.0 - v * v
                    }
                    HookInterpolation::EaseInOut => (1.0 - (t * std::f64::consts::PI).cos()) * 0.5,
                } as f32;
                cur.strength + u * (nxt.strength - cur.strength)
            } else {
                cur.strength
            };
        (
            strength,
            cur.control_weights.as_ref(),
            cur.latent_keyframes.as_ref(),
        )
    }
}

/// Optional soft spatial/temporal residual weight mask `[F_mask, H_mask, W_mask]`
/// (including `ScaledSoftMaskedUniversalWeights` `[min_mult, max_mult]` affine remapping).
#[derive(Debug, Clone)]
pub struct ControlMaskVolume {
    pub data_f32: Vec<f32>,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
}

impl ControlMaskVolume {
    pub fn new(mut data_f32: Vec<f32>, frames: usize, height: usize, width: usize) -> Result<Self> {
        if frames == 0 || height == 0 || width == 0 || data_f32.len() != frames * height * width {
            bail!(
                "ControlMaskVolume shape [{frames}, {height}, {width}] does not match len {}",
                data_f32.len()
            );
        }
        for v in &mut data_f32 {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        Ok(Self {
            data_f32,
            frames,
            height,
            width,
        })
    }

    /// Matches `Advanced-ControlNet` `ScaledSoftMaskedUniversalWeights` (`linear_conversion` into `[min_mult, max_mult]`).
    pub fn remap_soft_universal(&mut self, min_mult: f32, max_mult: f32, lock_01: bool) {
        let (x_min, x_max) = if lock_01 {
            (0.0f32, 1.0f32)
        } else {
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in &self.data_f32 {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            (mn, mx)
        };
        if (x_max - x_min).abs() < 1e-8 {
            self.data_f32.fill(max_mult);
        } else {
            let scale = (max_mult - min_mult) / (x_max - x_min);
            for v in &mut self.data_f32 {
                *v = min_mult + (*v - x_min) * scale;
            }
        }
    }

    /// Slices the mask volume to the active `(t_indices, y_range_norm, x_range_norm)` of a `CompositeWindowPlan` tile!
    pub fn slice_for_window(
        &self,
        t_indices: Option<&[usize]>,
        y_norm: (f32, f32),
        x_norm: (f32, f32),
    ) -> Self {
        let y0 = ((y_norm.0 * (self.height as f32)).round() as usize).min(self.height - 1);
        let y1 = ((y_norm.1 * (self.height as f32)).round() as usize)
            .max(y0 + 1)
            .min(self.height);
        let x0 = ((x_norm.0 * (self.width as f32)).round() as usize).min(self.width - 1);
        let x1 = ((x_norm.1 * (self.width as f32)).round() as usize)
            .max(x0 + 1)
            .min(self.width);
        let sub_h = y1 - y0;
        let sub_w = x1 - x0;

        let default_t: Vec<usize>;
        let t_slice: &[usize] = match t_indices {
            Some(ts) if !ts.is_empty() => ts,
            _ => {
                default_t = (0..self.frames).collect();
                &default_t
            }
        };
        let sub_f = if self.frames == 1 { 1 } else { t_slice.len() };
        let mut out = Vec::with_capacity(sub_f * sub_h * sub_w);
        for fi_local in 0..sub_f {
            let src_f = if self.frames == 1 {
                0
            } else {
                t_slice[fi_local].min(self.frames - 1)
            };
            for y in y0..y1 {
                let row_off = (src_f * self.height + y) * self.width;
                out.extend_from_slice(&self.data_f32[row_off + x0..row_off + x1]);
            }
        }
        Self {
            data_f32: out,
            frames: sub_f,
            height: sub_h,
            width: sub_w,
        }
    }
}

/// Unified per-slot modulation envelope shared across every ControlNet, `MODEL_PATCH`, LLLite,
/// `StructuralConcat`, `IP-Adapter`, `Redux`/`USO`, and `Reference-Only` slot!
#[derive(Debug, Clone)]
pub struct ControlSlotEnvelope {
    pub strength: f32,
    pub start_percent: f32,
    pub end_percent: f32,
    pub scope: ConditioningScope,
    pub weights: ControlWeights,
    pub timestep_keyframes: Option<ControlTimestepKeyframeGroup>,
    pub latent_keyframes: Option<ControlLatentKeyframeGroup>,
    pub weight_mask: Option<ControlMaskVolume>,
}

impl Default for ControlSlotEnvelope {
    fn default() -> Self {
        Self {
            strength: 1.0,
            start_percent: 0.0,
            end_percent: 1.0,
            scope: ConditioningScope::AllConditioning,
            weights: ControlWeights::default(),
            timestep_keyframes: None,
            latent_keyframes: None,
            weight_mask: None,
        }
    }
}

impl ControlSlotEnvelope {
    /// Computes `(lane_frame_scales [b_lanes * sub_f], block_weights [num_blocks], is_active)`
    /// at normalized trajectory progress `percent in [0.0, 1.0]`.
    pub fn evaluate_step_grid(
        &self,
        percent: f32,
        b_lanes: usize,
        total_frames: usize,
        active_frame_indices: &[usize],
        num_blocks: usize,
        split_idx: Option<usize>,
    ) -> (Vec<f32>, Vec<f32>, bool) {
        let p = percent.clamp(0.0, 1.0);
        if p + 1e-7 < self.start_percent || p - 1e-7 > self.end_percent {
            return (
                vec![0.0; b_lanes * active_frame_indices.len().max(1)],
                vec![0.0; num_blocks.max(1)],
                false,
            );
        }
        let (tk_mult, w_override, lkf_override) = match &self.timestep_keyframes {
            Some(tk) => tk.evaluate_at_percent(p),
            None => (1.0, None, None),
        };
        let eff_strength = self.strength * tk_mult;
        if eff_strength.abs() < 1e-8 {
            return (
                vec![0.0; b_lanes * active_frame_indices.len().max(1)],
                vec![0.0; num_blocks.max(1)],
                false,
            );
        }
        let active_w = w_override.unwrap_or(&self.weights);
        let block_weights = active_w.resolve_block_weights(num_blocks.max(1), split_idx);
        let max_bw = block_weights
            .iter()
            .fold(0.0f32, |acc, &v| acc.max(v.abs()));
        if max_bw < 1e-8 {
            return (
                vec![0.0; b_lanes * active_frame_indices.len().max(1)],
                block_weights,
                false,
            );
        }

        let sub_f = active_frame_indices.len().max(1);
        let frame_mults: Vec<f32> =
            if let Some(lkf) = lkf_override.or(self.latent_keyframes.as_ref()) {
                if active_frame_indices.is_empty() {
                    lkf.evaluate_for_frames(total_frames.max(1), &[0])
                } else {
                    lkf.evaluate_for_frames(total_frames.max(1), active_frame_indices)
                }
            } else {
                vec![1.0f32; sub_f]
            };

        let mut lane_frame = Vec::with_capacity(b_lanes * sub_f);
        let mut any_nonzero = false;
        for lane in 0..b_lanes {
            let lane_mult = if !self.scope.applies_to_lane(lane) {
                0.0
            } else if lane >= 1 {
                active_w.uncond_multiplier
            } else {
                1.0
            };
            for &fm in &frame_mults {
                let v = eff_strength * lane_mult * fm;
                if v.abs() > 1e-8 {
                    any_nonzero = true;
                }
                lane_frame.push(v);
            }
        }
        (lane_frame, block_weights, any_nonzero)
    }
}

/// `CUgraph`-safe GPU buffer holding `[d_lane_frame_scales | d_block_weights | optional d_mask_f32]`.
/// Updating scales/weights across steps writes in-place to stable device addresses without reallocating!
pub struct ControlScheduleDeviceTable {
    backend: Arc<CudaBackend>,
    vmm: ManagedWorkspace,
    off_lane_frame: usize,
    off_block_weights: usize,
    off_mask: Option<usize>,
    mask_dims: (usize, usize, usize),
    host_lane_frame: Vec<f32>,
    host_block_weights: Vec<f32>,
    host_b_lanes: usize,
}

impl ControlScheduleDeviceTable {
    pub fn new(backend: &Arc<CudaBackend>, initial_cap_bytes: usize) -> Result<Self> {
        let mut vmm = ManagedWorkspace::new(backend);
        vmm.fit(initial_cap_bytes.max(16 << 10))?;
        Ok(Self {
            backend: Arc::clone(backend),
            vmm,
            off_lane_frame: 0,
            off_block_weights: 4096,
            off_mask: None,
            mask_dims: (0, 0, 0),
            host_lane_frame: Vec::new(),
            host_block_weights: Vec::new(),
            host_b_lanes: 1,
        })
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.vmm.mapped_bytes()
    }

    /// Uploads `(lane_frame_scales, block_weights, optional_mask)` into stable VMM offsets via async H2D.
    pub fn upload(
        &mut self,
        lane_frame_scales: &[f32],
        block_weights: &[f32],
        mask: Option<&ControlMaskVolume>,
    ) -> Result<()> {
        let align = |n: usize| (n + 255) & !255;
        let lf_bytes = align((lane_frame_scales.len() * 4).max(256));
        let bw_bytes = align((block_weights.len() * 4).max(256));
        let mask_bytes = mask
            .map(|m| align((m.data_f32.len() * 4).max(256)))
            .unwrap_or(0);
        let total = lf_bytes + bw_bytes + mask_bytes + 512;
        if total > self.vmm.mapped_bytes() {
            self.vmm.fit(total)?;
        }
        self.off_lane_frame = 0;
        self.off_block_weights = lf_bytes;
        let stream = self.backend.compute_stream();
        if !lane_frame_scales.is_empty() {
            self.vmm.copy_from_host_async(
                self.off_lane_frame,
                bytemuck::cast_slice(lane_frame_scales),
                stream,
            )?;
        }
        if !block_weights.is_empty() {
            self.vmm.copy_from_host_async(
                self.off_block_weights,
                bytemuck::cast_slice(block_weights),
                stream,
            )?;
        }
        if let Some(m) = mask {
            let m_off = lf_bytes + bw_bytes;
            self.vmm
                .copy_from_host_async(m_off, bytemuck::cast_slice(&m.data_f32), stream)?;
            self.off_mask = Some(m_off);
            self.mask_dims = (m.frames, m.height, m.width);
        } else {
            self.off_mask = None;
            self.mask_dims = (0, 0, 0);
        }
        self.host_lane_frame.clear();
        self.host_lane_frame.extend_from_slice(lane_frame_scales);
        self.host_block_weights.clear();
        self.host_block_weights.extend_from_slice(block_weights);
        Ok(())
    }

    pub fn set_host_b_lanes(&mut self, b_lanes: usize) {
        self.host_b_lanes = b_lanes.max(1);
    }

    /// Instant O(1) host lookup of `lane_frame_scales[lane_idx, frame=0] * block_weights[block_idx]`
    /// (used for non-spatial prefix rows such as `MiniMaxH3FunControl` text/ref prefix tokens).
    #[inline]
    pub fn read_slot_lane_scale_host(&self, block_idx: usize, lane_idx: usize) -> f32 {
        if self.host_lane_frame.is_empty() || self.host_block_weights.is_empty() {
            return 0.0;
        }
        let bl = self.host_b_lanes.max(1);
        let f = (self.host_lane_frame.len() / bl).max(1);
        let li = lane_idx.min(bl - 1);
        let lf = self
            .host_lane_frame
            .get(li * f)
            .copied()
            .unwrap_or(self.host_lane_frame[0]);
        let bw = self
            .host_block_weights
            .get(block_idx.min(self.host_block_weights.len() - 1))
            .copied()
            .unwrap_or(1.0);
        lf * bw
    }

    #[inline]
    pub fn d_lane_frame_scales(&self) -> *const f32 {
        self.vmm.ptr_offset(self.off_lane_frame) as *const f32
    }

    #[inline]
    pub fn d_block_weights(&self) -> *const f32 {
        self.vmm.ptr_offset(self.off_block_weights) as *const f32
    }

    #[inline]
    pub fn d_mask_f32(&self) -> (*const f32, usize, usize, usize) {
        if let Some(off) = self.off_mask {
            (
                self.vmm.ptr_offset(off) as *const f32,
                self.mask_dims.0,
                self.mask_dims.1,
                self.mask_dims.2,
            )
        } else {
            (std::ptr::null(), 0, 0, 0)
        }
    }

    /// Modulates & accumulates `src_bf16` (`[src_b, f * h_dst * w_dst, c]`) into `dst_bf16`
    /// (`[b_lanes, dst_b_stride_elems]`, starting at `dst_tok_offset`) using the uploaded schedule grid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn accumulate_into_bf16(
        &self,
        src_bf16: *const c_void,
        src_b_stride_elems: usize,
        dst_bf16: *mut c_void,
        dst_b_stride_elems: usize,
        dst_tok_offset: usize,
        block_idx: usize,
        b_lanes: usize,
        src_b: usize,
        f: usize,
        h_dst: usize,
        w_dst: usize,
        c: usize,
        accumulate: bool,
    ) {
        let (mask_ptr, mf, mh, mw) = self.d_mask_f32();
        dk_accum_modulated_control_bf16(
            src_bf16,
            src_b_stride_elems as i64,
            dst_bf16,
            dst_b_stride_elems as i64,
            dst_tok_offset as i64,
            self.d_lane_frame_scales(),
            self.d_block_weights(),
            block_idx as i32,
            1.0,
            mask_ptr,
            b_lanes as i32,
            src_b as i32,
            f as i32,
            h_dst as i32,
            w_dst as i32,
            c as i32,
            mf as i32,
            mh as i32,
            mw as i32,
            i32::from(accumulate),
            self.backend.compute_stream(),
        );
    }
}

/// Slices a 4D `[B, C, H, W]` or 5D `[B, C, F, H, W]` float32 conditioning tensor to a
/// `CompositeWindowPlan` sub-window (`t_indices` + normalized spatial box `y_norm, x_norm`).
pub fn slice_cond_volume_f32(
    src: &[f32],
    b: usize,
    c: usize,
    f: usize,
    h: usize,
    w: usize,
    t_indices: Option<&[usize]>,
    y_norm: (f32, f32),
    x_norm: (f32, f32),
) -> Result<(Vec<f32>, usize, usize, usize)> {
    if src.len() != b * c * f * h * w {
        bail!(
            "slice_cond_volume_f32: len {} != B({b})*C({c})*F({f})*H({h})*W({w})",
            src.len()
        );
    }
    let y0 = ((y_norm.0 * (h as f32)).round() as usize).min(h - 1);
    let y1 = ((y_norm.1 * (h as f32)).round() as usize)
        .max(y0 + 1)
        .min(h);
    let x0 = ((x_norm.0 * (w as f32)).round() as usize).min(w - 1);
    let x1 = ((x_norm.1 * (w as f32)).round() as usize)
        .max(x0 + 1)
        .min(w);
    let sub_h = y1 - y0;
    let sub_w = x1 - x0;

    let default_t: Vec<usize>;
    let t_slice: &[usize] = match t_indices {
        Some(ts) if !ts.is_empty() => ts,
        _ => {
            default_t = (0..f).collect();
            &default_t
        }
    };
    let sub_f = if f == 1 { 1 } else { t_slice.len() };
    let mut out = Vec::with_capacity(b * c * sub_f * sub_h * sub_w);
    for bi in 0..b {
        for ci in 0..c {
            for fi_local in 0..sub_f {
                let src_f = if f == 1 {
                    0
                } else {
                    t_slice[fi_local].min(f - 1)
                };
                for yi in y0..y1 {
                    let off = (((bi * c + ci) * f + src_f) * h + yi) * w;
                    out.extend_from_slice(&src[off + x0..off + x1]);
                }
            }
        }
    }
    Ok((out, sub_f, sub_h, sub_w))
}

/// Packs Wan `I2V` / `FirstLastFrame` / `Fun Control` (`2.1` & `2.2`) / `Fun Inpaint` causal `4x`
/// sub-frame mask + normalized `concat_latent` into `[B, C_extra, T_lat, H_lat, W_lat]`.
///
/// Matches `comfy/model_base.py:WAN21.concat_cond` + `comfy_extras/nodes_wan.py`:
/// - `concat_latent_norm`: `[B, C_img, T_lat, H_lat, W_lat]` already normalized via `Wan21/22.process_in`
///   (where neutral unconditioned / Zero-VAE / `ref_pad` regions are `0.0` or `process_in(ref_pad_z)`).
/// - `pixel_or_subframe_mask`: optional `[1 or B, F_pix_or_4T, H_lat, W_lat]` mask where `0.0` = pinned
///   frame (e.g. `start_image` / `end_image`) and `1.0` = free to denoise (matching `nodes_wan.py:57,165,229`),
///   which `WAN21.concat_cond` inverts (`1.0 - mask` -> `1.0` = pinned, `0.0` = free) and packs into
///   4 causal sub-frame channels `[B, 4, T_lat, H_lat, W_lat]` inserted at `concat_mask_index`.
/// - `step_scale`: from `ControlSlotEnvelope` (`1.0` inside active `[start_percent, end_percent]` window,
///   smoothly decaying toward neutral `0.0` unconditioned extra channels outside the scheduled window).
#[allow(clippy::too_many_arguments)]
pub fn pack_wan_structural_concat_f32(
    concat_latent_norm: &[f32],
    b: usize,
    c_img: usize,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    pixel_mask_0_pinned: Option<&[f32]>,
    pixel_mask_frames: usize,
    include_4ch_mask: bool,
    concat_mask_index: usize,
    step_scale: f32,
) -> Result<(Vec<f32>, usize)> {
    let hw = h_lat * w_lat;
    let thw = t_lat * hw;
    if concat_latent_norm.len() != b * c_img * thw {
        bail!(
            "pack_wan_structural_concat_f32: latent len {} != B({b})*C({c_img})*T({t_lat})*HW({hw})",
            concat_latent_norm.len()
        );
    }
    if !include_4ch_mask {
        let out: Vec<f32> = concat_latent_norm.iter().map(|&v| v * step_scale).collect();
        return Ok((out, c_img));
    }

    let c_out = c_img + 4;
    let ins = concat_mask_index.min(c_img);
    let mut mask_4ch = vec![0.0f32; 4 * thw];
    if let Some(pm) = pixel_mask_0_pinned {
        if pm.len() != pixel_mask_frames * hw {
            bail!(
                "pack_wan_structural_concat_f32: mask len {} != F_mask({pixel_mask_frames})*HW({hw})",
                pm.len()
            );
        }
        // Causal 4-subframe mapping (`nodes_wan.py:177,236` + `model_base.py:1730` `1.0 - mask`):
        // Sub-frame `(ti, sub)` corresponds to expanded frame `ti * 4 + sub`:
        // Note: in `nodes_wan.py:165,229`, a 1-frame start_image sets `mask[:, :, :1 + 3] = 0.0` (all 4 subframes of ti=0),
        // while `WanImageToVideo` sets `mask [1, 1, T_lat, H, W]` (`pixel_mask_frames == t_lat`) repeated 4x!
        for ti in 0..t_lat {
            for sub in 0..4 {
                let src_f = if pixel_mask_frames == t_lat {
                    ti
                } else {
                    (ti * 4 + sub).min(pixel_mask_frames - 1)
                };
                let dst_base = (sub * t_lat + ti) * hw;
                let src_base = src_f * hw;
                for i in 0..hw {
                    // `1.0 - pm`: `1.0` where pinned, `0.0` where unpinned, scaled by `step_scale`
                    mask_4ch[dst_base + i] =
                        (1.0f32 - pm[src_base + i]).clamp(0.0, 1.0) * step_scale;
                }
            }
        }
    }

    let mut out = vec![0.0f32; b * c_out * thw];
    for bi in 0..b {
        // 1. Channels `[0..ins]`
        for ci in 0..ins {
            let s_off = (bi * c_img + ci) * thw;
            let d_off = (bi * c_out + ci) * thw;
            for i in 0..thw {
                out[d_off + i] = concat_latent_norm[s_off + i] * step_scale;
            }
        }
        // 2. 4-channel causal mask at `[ins..ins + 4]`
        for sub in 0..4 {
            let s_off = sub * thw;
            let d_off = (bi * c_out + ins + sub) * thw;
            out[d_off..d_off + thw].copy_from_slice(&mask_4ch[s_off..s_off + thw]);
        }
        // 3. Trailing channels `[ins..c_img]` -> `[ins + 4..c_out]`
        for ci in ins..c_img {
            let s_off = (bi * c_img + ci) * thw;
            let d_off = (bi * c_out + ci + 4) * thw;
            for i in 0..thw {
                out[d_off + i] = concat_latent_norm[s_off + i] * step_scale;
            }
        }
    }
    Ok((out, c_out))
}

/// Packs `Flux.1-Fill` (`16_noisy + 16_cond_latent + 64_unshuffled_8x8_mask = 96` latent channels -> `384` patch features)
/// or `Flux.1-Depth / Canny` (`16_noisy + 16_cond_latent = 32` latent channels -> `128` patch features)
/// matching `comfy/model_base.py:Flux.concat_cond` (`1007-1043`).
pub fn pack_flux_structural_concat_f32(
    cond_latent: &[f32],
    b: usize,
    c_cond: usize,
    h_lat: usize,
    w_lat: usize,
    pixel_inpaint_mask_8x: Option<&[f32]>,
    include_64ch_mask: bool,
    step_scale: f32,
) -> Result<(Vec<f32>, usize)> {
    let hw = h_lat * w_lat;
    if cond_latent.len() != b * c_cond * hw {
        bail!(
            "pack_flux_structural_concat_f32: cond_latent len {} != B({b})*C({c_cond})*HW({hw})",
            cond_latent.len()
        );
    }
    if !include_64ch_mask {
        let out: Vec<f32> = cond_latent.iter().map(|&v| v * step_scale).collect();
        return Ok((out, c_cond));
    }
    // `Flux.1-Fill`: `[B, c_cond + 64, H_lat, W_lat]` where mask `[H_lat*8, W_lat*8]` is viewed as
    // `[H_lat, 8, W_lat, 8] -> permute(1, 3, 0, 2) -> reshape(64, H_lat, W_lat)` (`model_base.py:1040`).
    let c_out = c_cond + 64;
    let mut mask_64 = vec![1.0f32 * step_scale; 64 * hw];
    if let Some(pm) = pixel_inpaint_mask_8x {
        let h_pix = h_lat * 8;
        let w_pix = w_lat * 8;
        if pm.len() == h_pix * w_pix {
            for yh in 0..h_lat {
                for dy in 0..8 {
                    for xw in 0..w_lat {
                        for dx in 0..8 {
                            let mc = dy * 8 + dx;
                            let mv = pm[(yh * 8 + dy) * w_pix + (xw * 8 + dx)];
                            mask_64[(mc * h_lat + yh) * w_lat + xw] = mv * step_scale;
                        }
                    }
                }
            }
        } else if pm.len() == hw {
            for yh in 0..h_lat {
                for xw in 0..w_lat {
                    let mv = pm[yh * w_lat + xw] * step_scale;
                    for mc in 0..64 {
                        mask_64[(mc * h_lat + yh) * w_lat + xw] = mv;
                    }
                }
            }
        } else {
            bail!(
                "pack_flux_structural_concat_f32: expected mask len {} (8x pixel) or {} (latent), got {}",
                h_pix * w_pix,
                hw,
                pm.len()
            );
        }
    }
    let mut out = vec![0.0f32; b * c_out * hw];
    for bi in 0..b {
        for ci in 0..c_cond {
            let s_off = (bi * c_cond + ci) * hw;
            let d_off = (bi * c_out + ci) * hw;
            for i in 0..hw {
                out[d_off + i] = cond_latent[s_off + i] * step_scale;
            }
        }
        let d_m = (bi * c_out + c_cond) * hw;
        out[d_m..d_m + 64 * hw].copy_from_slice(&mask_64);
    }
    Ok((out, c_out))
}

/// Auto-detected unified control checkpoint / slot kind across `controlnet/`, `model_patches/`,
/// `ipadapter/`, `style_models/`, `Reference-Only`, and `StructuralConcat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedControlKind {
    UnetControlNet,
    T2IAdapter,
    SparseCtrl,
    ControlLLLiteUnet,
    ControlLLLiteAnima,
    FluxControlNet,
    QwenImageInstantXControlNet,
    QwenImageDiffSynthBlockWise,
    QwenImage21FunControlNet,
    NextDiTZImageFunControlNet,
    MiniMaxH3FunControlNet,
    WanUni3CControlNet,
    IpAdapter,
    FluxReduxProjector,
    UsoStyleProjector,
}

impl DetectedControlKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UnetControlNet => "unet_controlnet",
            Self::T2IAdapter => "t2i_adapter",
            Self::SparseCtrl => "sparsectrl",
            Self::ControlLLLiteUnet => "controllllite_unet",
            Self::ControlLLLiteAnima => "controllllite_anima",
            Self::FluxControlNet => "flux_controlnet",
            Self::QwenImageInstantXControlNet => "qwen_image_instantx_controlnet",
            Self::QwenImageDiffSynthBlockWise => "qwen_image_diffsynth_blockwise",
            Self::QwenImage21FunControlNet => "qwen_image_fun_controlnet",
            Self::NextDiTZImageFunControlNet => "nextdit_zimage_fun_controlnet",
            Self::MiniMaxH3FunControlNet => "minimax_h3_fun_controlnet",
            Self::WanUni3CControlNet => "wan_uni3c_controlnet",
            Self::IpAdapter => "ip_adapter",
            Self::FluxReduxProjector => "flux_redux_projector",
            Self::UsoStyleProjector => "uso_style_projector",
        }
    }
}

/// Inspects any `.safetensors` / `.ckpt` / `.pth` / `.gguf` archive and classifies which unified
/// control / `MODEL_PATCH` / style / adapter engine owns it!
pub fn detect_control_archive_kind(
    st: &dinkster_safetensors::SafetensorsFile,
) -> Result<DetectedControlKind> {
    let has_any = |keys: &[&str]| keys.iter().any(|k| st.contains(k));
    if st.contains("redux_up.weight") && st.contains("redux_down.weight") {
        return Ok(DetectedControlKind::FluxReduxProjector);
    }
    if has_any(&[
        "feature_embedder.mid_layer_norm.bias",
        "mid_embedding_linear.0.weight",
        "feature_embedder.mid_embedding_linear.0.weight",
    ]) {
        return Ok(DetectedControlKind::UsoStyleProjector);
    }
    if st.contains("lllite_conditioning1.conv1.weight") {
        return Ok(DetectedControlKind::ControlLLLiteAnima);
    }
    if st
        .tensor_names()
        .any(|k| k.starts_with("lllite_unet_") && k.ends_with(".conditioning1.0.weight"))
    {
        return Ok(DetectedControlKind::ControlLLLiteUnet);
    }
    if st.contains("controlnet_blocks.0.y_rms.weight")
        || st.contains("model.diffusion_model.controlnet_blocks.0.y_rms.weight")
    {
        return Ok(DetectedControlKind::QwenImageDiffSynthBlockWise);
    }
    if st.contains("control_all_x_embedder.2-1.weight")
        || st.contains("control_layers.0.adaLN_modulation.0.weight")
    {
        return Ok(DetectedControlKind::NextDiTZImageFunControlNet);
    }
    if st.contains("control_img_in.weight")
        && (st.contains("control_blocks.0.img_mod.1.weight")
            || st.contains("control_blocks.0.img_mlp.out.weight")
            || st.contains("control_blocks.0.img_mlp.gate_up.weight")
            || st.contains("control_blocks.0.img_mlp.proj.weight"))
    {
        return Ok(DetectedControlKind::QwenImage21FunControlNet);
    }
    if st.contains("control_proj_in.weight") && st.contains("control_blocks.0.attn.qkv_proj.weight")
    {
        return Ok(DetectedControlKind::MiniMaxH3FunControlNet);
    }
    if st.contains("controlnet_patch_embedding.weight") && st.contains("proj_out.0.weight") {
        return Ok(DetectedControlKind::WanUni3CControlNet);
    }
    if has_any(&[
        "ip_adapter.1.to_k_ip.weight",
        "ip_adapter.0.to_k_ip.weight",
        "image_proj.norm.weight",
        "image_proj.proj.weight",
        "image_proj.latents",
    ]) {
        return Ok(DetectedControlKind::IpAdapter);
    }
    if has_any(&[
        "adapter.body.0.in_conv.weight",
        "adapter.body.0.block1.weight",
        "body.0.in_conv.weight",
        "body.0.block1.weight",
        "adapter.conv_in.weight",
        "conv_in.weight",
    ]) && st
        .tensor_names()
        .any(|k| k.contains("body.0.") && !k.contains("zero_convs"))
    {
        return Ok(DetectedControlKind::T2IAdapter);
    }
    if has_any(&[
        "controlnet_x_embedder.weight",
        "model.diffusion_model.controlnet_x_embedder.weight",
    ]) && has_any(&[
        "transformer_blocks.0.attn.to_q.weight",
        "model.diffusion_model.transformer_blocks.0.attn.to_q.weight",
    ]) && !has_any(&[
        "transformer_blocks.0.attn.add_q_proj.weight",
        "double_blocks.0.img_attn.qkv.weight",
    ]) {
        return Ok(DetectedControlKind::QwenImageInstantXControlNet);
    }
    if has_any(&[
        "double_blocks.0.img_attn.qkv.weight",
        "model.diffusion_model.double_blocks.0.img_attn.qkv.weight",
        "transformer_blocks.0.attn.add_q_proj.weight",
    ]) {
        return Ok(DetectedControlKind::FluxControlNet);
    }
    if st.tensor_names().any(|k| {
        k.contains("motion_modules.") && (k.contains("input_blocks") || k.contains("down_blocks"))
    }) {
        return Ok(DetectedControlKind::SparseCtrl);
    }
    if has_any(&[
        "control_model.zero_convs.0.0.weight",
        "zero_convs.0.0.weight",
        "controlnet_down_blocks.0.weight",
    ]) {
        return Ok(DetectedControlKind::UnetControlNet);
    }
    bail!(
        "Unrecognized control/adapter checkpoint architecture in {}",
        st.path().display()
    )
}

/// High-level declarative `ControlSlotSpec` accepted by `DiffusionModel` & `dinkster-cli serve`.
#[derive(Debug, Clone)]
pub struct ControlSlotSpec {
    pub ckpt_path: Option<PathBuf>,
    pub kind_override: Option<String>,
    pub union_control_type: Option<usize>,
    pub envelope: ControlSlotEnvelope,
    /// Primary hint image/latent `[B, C, (F), H, W]` in `f32`.
    pub hint_f32: Option<(Vec<usize>, Vec<f32>)>,
    /// Optional secondary inpaint image/latent or mask `[B, C, (F), H, W]` in `f32`.
    pub inpaint_f32: Option<(Vec<usize>, Vec<f32>)>,
    pub inpaint_mask_f32: Option<(Vec<usize>, Vec<f32>)>,
    /// Optional `CLIPVision` / `SigLIP` checkpoint path when encoding vision features inline.
    pub vision_ckpt_path: Option<PathBuf>,
    /// `Reference-Only` options (`"attn"`, `"adain"`, `"attn_adain"`, `style_fidelity`).
    pub reference_mode: Option<String>,
    pub style_fidelity: f32,
    pub attn_strength: f32,
    pub adain_strength: f32,
    /// `Wan` / `Flux` structural concat options (`concat_mask_index`, `include_mask`).
    pub concat_mask_index: usize,
    pub include_concat_mask: bool,
}

impl Default for ControlSlotSpec {
    fn default() -> Self {
        Self {
            ckpt_path: None,
            kind_override: None,
            union_control_type: None,
            envelope: ControlSlotEnvelope::default(),
            hint_f32: None,
            inpaint_f32: None,
            inpaint_mask_f32: None,
            vision_ckpt_path: None,
            reference_mode: None,
            style_fidelity: 0.5,
            attn_strength: 1.0,
            adain_strength: 1.0,
            concat_mask_index: 0,
            include_concat_mask: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dinkster_hal::VmmAllocation;
    use half::bf16;

    #[test]
    fn test_soft_controlnet_weights_sd15_exact_parity_and_2d_schedule() {
        // Exact Advanced-ControlNet `SoftControlNetWeightsSD15` constants (`0.825^(12 - i)` for i=0..=12):
        let w = ControlWeights::soft_sd15().resolve_block_weights(13, Some(12));
        assert!((w[0] - 0.09941396).abs() < 1e-6);
        assert!((w[6] - 0.31529980).abs() < 1e-6);
        assert!((w[11] - 0.825).abs() < 1e-6);
        assert!((w[12] - 1.0).abs() < 1e-6);

        // 2D TimestepKeyframe (ease_in_out ramp) x LatentKeyframe (per-frame) x PositiveOnly lane scope:
        let mut env = ControlSlotEnvelope {
            strength: 1.2,
            start_percent: 0.1,
            end_percent: 0.8,
            scope: ConditioningScope::AllConditioning,
            weights: ControlWeights {
                curve: ControlWeightCurve::ScaledSoftUniversal {
                    base_multiplier: 0.85,
                    flip_weights: false,
                },
                uncond_multiplier: 0.25,
                stream_multipliers: Some([1.0, 0.5]),
            },
            timestep_keyframes: Some(ControlTimestepKeyframeGroup::ramp(
                0.2,
                0.6,
                1.0,
                0.0,
                HookInterpolation::EaseInOut,
            )),
            latent_keyframes: Some(ControlLatentKeyframeGroup::from_pairs(
                &[(0, 1.0), (2, 0.5), (-1, 0.75)],
                0.0,
            )),
            weight_mask: None,
        };

        // Before start_percent -> inactive
        let (_, _, active0) = env.evaluate_step_grid(0.05, 2, 4, &[0, 1, 2, 3], 10, Some(5));
        assert!(!active0);

        // Mid-ramp at p=0.4 (`t = 0.5`, `ease_in_out(0.5) = 0.5` -> `tk_mult = 0.5`, `eff = 0.6`)
        let (lf, bw, active_mid) = env.evaluate_step_grid(0.4, 2, 4, &[0, 1, 2, 3], 10, Some(5));
        assert!(active_mid);
        assert_eq!(lf.len(), 8);
        assert_eq!(bw.len(), 10);
        // Lane 0 (cond): frames [0, 1, 2, 3] -> [0.6*1.0, 0.6*0.0, 0.6*0.5, 0.6*0.75]
        assert!((lf[0] - 0.6).abs() < 1e-5);
        assert!((lf[1] - 0.0).abs() < 1e-5);
        assert!((lf[2] - 0.3).abs() < 1e-5);
        assert!((lf[3] - 0.45).abs() < 1e-5);
        // Lane 1 (uncond): multiplied by `uncond_multiplier = 0.25`
        assert!((lf[4] - 0.15).abs() < 1e-5);
        assert!((lf[6] - 0.075).abs() < 1e-5);

        // PositiveOnly bitmask disables lane 1 completely:
        env.scope = ConditioningScope::LaneBitmask(0b01);
        let (lf_pos, _, _) = env.evaluate_step_grid(0.4, 2, 4, &[0, 1, 2, 3], 10, Some(5));
        assert_eq!(lf_pos[4], 0.0);
        assert_eq!(lf_pos[7], 0.0);
    }

    #[test]
    fn test_wan_4x_causal_mask_packing_and_window_slicing() {
        // 9 pixel frames -> T_lat = (9 - 1)/4 + 1 = 3 latent frames, C=16, H=2, W=2
        let (b, c, t_lat, h, w) = (1usize, 16usize, 3usize, 2usize, 2usize);
        let lat = vec![0.5f32; b * c * t_lat * h * w];
        // Start image pins pixel frame 0 (`mask[:1+3] = 0.0`), end image pins last pixel frame (`mask[-1:] = 0.0`)
        // Total expanded subframes = 3 * 4 = 12 (`nodes_wan.py:225`)
        let mut pmask = vec![1.0f32; 12 * h * w];
        for f in 0..4 {
            for i in 0..(h * w) {
                pmask[f * h * w + i] = 0.0;
            }
        }
        for i in 0..(h * w) {
            pmask[11 * h * w + i] = 0.0;
        }
        let (packed, c_out) = pack_wan_structural_concat_f32(
            &lat,
            b,
            c,
            t_lat,
            h,
            w,
            Some(&pmask),
            12,
            true,
            0, // Wan 2.1 I2V / FLF2V puts 4-ch mask at channel 0!
            1.0,
        )
        .unwrap();
        assert_eq!(c_out, 20);
        // ti=0: all 4 subframes were 0.0 -> inverted `1.0 - 0.0 = 1.0`
        for sub in 0..4 {
            assert!((packed[(sub * t_lat + 0) * h * w] - 1.0).abs() < 1e-6);
            assert!((packed[(sub * t_lat + 1) * h * w] - 0.0).abs() < 1e-6);
        }
        // ti=2 (last latent frame): subframes 0..2 unpinned (0.0), subframe 3 pinned (1.0)
        assert!((packed[(2 * t_lat + 2) * h * w] - 0.0).abs() < 1e-6);
        assert!((packed[(3 * t_lat + 2) * h * w] - 1.0).abs() < 1e-6);

        // Window slicing test (spatial right half + temporal frames [1, 2]):
        let (sliced, sf, sh, sw) = slice_cond_volume_f32(
            &packed,
            1,
            c_out,
            t_lat,
            h,
            w,
            Some(&[1, 2]),
            (0.0, 1.0),
            (0.5, 1.0),
        )
        .unwrap();
        assert_eq!((sf, sh, sw), (2, 2, 1));
        assert_eq!(sliced.len(), c_out * 2 * 2 * 1);
    }

    #[test]
    fn managed_control_schedule_grows_and_reuses_its_device_address() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2 << 30).unwrap();
        be.require_host_grants();
        assert!(be.open_managed_grant());
        let mut table = ControlScheduleDeviceTable::new(&be, 64 << 10).unwrap();
        let initial = table.mapped_vmm_bytes();
        let scales = vec![0.5f32; initial / 4 + 1];
        table.upload(&scales, &[1.0], None).unwrap();
        assert!(table.mapped_vmm_bytes() > initial);
        let address = table.d_lane_frame_scales();
        table.upload(&[0.25], &[1.0], None).unwrap();
        assert_eq!(table.d_lane_frame_scales(), address);
        be.sync_compute().unwrap();
        be.close_managed_grant();
    }

    #[test]
    fn test_gpu_modulated_control_accumulation_and_adain_blend() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2 << 30).unwrap();
        let mut table = ControlScheduleDeviceTable::new(&be, 32 << 10).unwrap();

        // 2 CFG lanes, 2 frames, H=2, W=2, C=16 (triggers uint4 vec8 fast path)
        let (b_lanes, src_b, f, h, w, c) = (2usize, 1usize, 2usize, 2usize, 2usize, 16usize);
        let mask = ControlMaskVolume::new(
            vec![
                1.0, 0.0, 0.5, 0.25, // frame 0
                0.0, 1.0, 0.5, 0.75, // frame 1
            ],
            2,
            2,
            2,
        )
        .unwrap();
        // lane 0: [1.0, 0.5], lane 1 (uncond): [0.0, 0.0]; block_weights: [2.0, 0.5]
        table
            .upload(&[1.0, 0.5, 0.0, 0.0], &[2.0, 0.5], Some(&mask))
            .unwrap();

        let src_elems = src_b * f * h * w * c;
        let dst_elems = b_lanes * f * h * w * c;
        let src_host: Vec<bf16> = (0..src_elems).map(|_| bf16::from_f32(3.0)).collect();
        let dst_init: Vec<bf16> = (0..dst_elems).map(|_| bf16::from_f32(10.0)).collect();
        let src_vmm = VmmAllocation::alloc(&be, src_elems * 2).unwrap();
        let dst_vmm = VmmAllocation::alloc(&be, dst_elems * 2).unwrap();
        src_vmm
            .copy_from_host_async(0, bytemuck::cast_slice(&src_host), be.compute_stream())
            .unwrap();
        dst_vmm
            .copy_from_host_async(0, bytemuck::cast_slice(&dst_init), be.compute_stream())
            .unwrap();

        unsafe {
            table.accumulate_into_bf16(
                src_vmm.as_ptr(),
                f * h * w * c,
                dst_vmm.ptr_offset(0),
                f * h * w * c,
                0,
                0, // block_idx=0 -> bw=2.0
                b_lanes,
                src_b,
                f,
                h,
                w,
                c,
                true, // accumulate onto 10.0!
            );
        }
        be.sync_compute().unwrap();
        let out = dst_vmm.download_vec::<bf16>(0, dst_elems).unwrap();
        // Lane 0, frame 0, pixel (0,0): 10.0 + (1.0 * 2.0 * 1.0) * 3.0 = 16.0
        assert!((out[0].to_f32() - 16.0).abs() < 1e-2);
        // Lane 0, frame 0, pixel (0,1): mask=0.0 -> 10.0
        assert!((out[c].to_f32() - 10.0).abs() < 1e-2);
        // Lane 0, frame 1, pixel (0,1): 10.0 + (0.5 * 2.0 * 1.0) * 3.0 = 13.0
        assert!((out[(4 + 1) * c].to_f32() - 13.0).abs() < 1e-2);
        // Lane 1 (uncond = 0.0): untouched 10.0 everywhere!
        for v in &out[f * h * w * c..] {
            assert!((v.to_f32() - 10.0).abs() < 1e-2);
        }

        // Verify GPU `dk_adain_spatial_blend_bf16` shifts lane 0 mean/std to match reference while keeping lane 1 untouched:
        let s_tok = 64usize;
        let x_ad: Vec<bf16> = (0..(2 * s_tok * c))
            .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.25))
            .collect();
        let ref_ad: Vec<bf16> = (0..(s_tok * c))
            .map(|i| bf16::from_f32(5.0 + ((i % 11) as f32 - 5.0) * 0.5))
            .collect();
        let xv = VmmAllocation::alloc(&be, x_ad.len() * 2).unwrap();
        let rv = VmmAllocation::alloc(&be, ref_ad.len() * 2).unwrap();
        xv.copy_from_host_async(0, bytemuck::cast_slice(&x_ad), be.compute_stream())
            .unwrap();
        rv.copy_from_host_async(0, bytemuck::cast_slice(&ref_ad), be.compute_stream())
            .unwrap();
        table.upload(&[1.0, 0.0], &[1.0], None).unwrap();
        unsafe {
            dinkster_kernels::dk_adain_spatial_blend_bf16(
                xv.ptr_offset(0),
                (s_tok * c) as i64,
                rv.as_ptr(),
                (s_tok * c) as i64,
                table.d_lane_frame_scales(),
                table.d_block_weights(),
                0,
                1.0,
                std::ptr::null(),
                2,
                1,
                8,
                8,
                s_tok as i32,
                c as i32,
                0,
                0,
                1e-5,
                be.compute_stream(),
            );
        }
        be.sync_compute().unwrap();
        let x_after = xv.download_vec::<bf16>(0, x_ad.len()).unwrap();
        let mean_ch0_lane0: f32 =
            (0..s_tok).map(|s| x_after[s * c].to_f32()).sum::<f32>() / (s_tok as f32);
        let ref_mean_ch0: f32 =
            (0..s_tok).map(|s| ref_ad[s * c].to_f32()).sum::<f32>() / (s_tok as f32);
        assert!(
            (mean_ch0_lane0 - ref_mean_ch0).abs() < 0.05,
            "AdaIN mean mismatch: got {mean_ch0_lane0} vs {ref_mean_ch0}"
        );
        // Lane 1 untouched (`d_lane_scales[1] == 0.0`):
        assert_eq!(x_after[s_tok * c], x_ad[s_tok * c]);
    }
}
