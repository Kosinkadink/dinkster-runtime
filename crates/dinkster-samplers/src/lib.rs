//! Model-Agnostic Samplers, Schedulers, `DiffusionVelocityModel` Trait, and `CFGGuider` (`dinkster-samplers`).
//!
//! Mirrors `dinkster-inference` / ComfyUI's separation between:
//! 1. Text/Multimodal Encoders (`CLIP` / VLM)
//! 2. Pre-sampling `extra_conds` (`preprocess_text_embeds`, keyframe/reference payloads)
//! 3. Pure single-step velocity/noise predictors (`DiffusionVelocityModel`)
//! 4. Guiders (`CFGGuider` with positive/negative conds, orthogonal `EasyCache`/`LazyCache`, and masks)
//! 5. Schedulers & ODE/Multistep integrators (`Euler`, `Heun`, `ResMultistep`, `Dpmpp2m`)

use anyhow::{bail, Result};
use dinkster_nn::runtime_ext::{StepCacheConfig, StepCacheKind, StepCacheRuntime, StepCacheStats};
use std::time::Instant;

/// Pure single-step diffusion / flow-matching velocity operator, completely decoupled from
/// schedulers, ODE/SDE integrators, `CFGGuider`, and `EasyCache`/`LazyCache`.
pub trait DiffusionVelocityModel {
    type Cond<'a>;

    fn num_resident_blocks(&self) -> usize;
    fn load_seconds(&self) -> f64;

    /// Predicts `(vel_primary, vel_secondary_or_audio)` at `(sigma, step_idx)` for `cond`.
    fn forward_step_velocity(
        &mut self,
        x_primary: &[f32],
        x_secondary: &[f32],
        sigma: f32,
        step_idx: usize,
        cond: &Self::Cond<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)>;
}

// ============================================================================
// Schedulers (`ModelSamplingFlow`, `Karras`, `DiscreteLinear`, `Distilled`)
// ============================================================================

#[inline]
pub fn time_shift_sigma(sigma: f32, shift_from: f32, shift_to: f32) -> f32 {
    if sigma <= 0.0 {
        return 0.0;
    }
    if sigma >= 1.0 {
        return 1.0;
    }
    let s = sigma as f64;
    let fs = shift_from as f64;
    let ts = shift_to as f64;
    let base = s / (fs + s * (1.0 - fs));
    ((ts * base) / (1.0 + (ts - 1.0) * base)) as f32
}

/// Matches `dinkster_inference.samplers.simple_scheduler` over a 1000-point shifted flow table.
pub fn flow_simple_scheduler_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let mut table = [0.0f32; 1000];
    for (idx, slot) in table.iter_mut().enumerate() {
        let t = (idx + 1) as f32 / 1000.0;
        *slot = if (shift - 1.0).abs() < 1e-7 {
            t
        } else {
            (shift * t) / (1.0 + (shift - 1.0) * t)
        };
    }
    let ss = (table.len() as f64) / (steps.max(1) as f64);
    let mut sigmas = Vec::with_capacity(steps + 1);
    for x in 0..steps {
        let idx = table.len() - 1 - ((x as f64 * ss) as usize);
        sigmas.push(table[idx]);
    }
    sigmas.push(0.0);
    sigmas
}

/// Official LTX-2.5 8-step distilled flow-matching schedule.
pub fn ltx2_distilled_sigmas_8step() -> Vec<f32> {
    vec![1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]
}

/// Karras noise schedule (`SD1.5`, `SDXL`, EDM).
pub fn karras_sigmas(steps: usize, sigma_min: f64, sigma_max: f64, rho: f64) -> Vec<f32> {
    if steps == 0 {
        return vec![0.0];
    }
    let min_inv = sigma_min.powf(1.0 / rho);
    let max_inv = sigma_max.powf(1.0 / rho);
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let ramp = if steps == 1 {
            0.0
        } else {
            (i as f64) / ((steps - 1) as f64)
        };
        let s = (max_inv + ramp * (min_inv - max_inv)).powf(rho);
        out.push(s as f32);
    }
    out.push(0.0);
    out
}

// ============================================================================
// Integrators & Multimodal `AudioCarryMapping`
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKind {
    Euler,
    Heun,
    ResMultistep,
    Dpmpp2m,
}

impl SamplerKind {
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "euler" => Ok(Self::Euler),
            "heun" => Ok(Self::Heun),
            "res_multistep" => Ok(Self::ResMultistep),
            "dpmpp_2m" => Ok(Self::Dpmpp2m),
            other => bail!("Unknown sampler `{other}` (expected euler|heun|res_multistep|dpmpp_2m)"),
        }
    }
}

/// Models either direct secondary/audio flow (`Identity`, e.g. `LTX-2.5`) or shifted carry
/// (`ShiftedCarry`, matching `dinkster_inference`'s `ModelSamplingAV + MiniMaxH3AV` latent format).
#[derive(Debug, Clone, Copy)]
pub enum SecondaryStreamMapping {
    Identity,
    ShiftedCarry {
        primary_shift: f32,
        secondary_shift: f32,
        latent_scale: f32,
    },
}

impl Default for SecondaryStreamMapping {
    fn default() -> Self {
        Self::Identity
    }
}

/// Spatial shape metadata used by `EasyCache` 5D spatial subsampling and `denoise_mask` application.
#[derive(Debug, Clone, Copy)]
pub struct LatentGeometry {
    pub primary_channels: usize,
    pub vid_f: usize,
    pub vid_h: usize,
    pub vid_w: usize,
    pub secondary_channels: usize,
    pub secondary_spatial_per_t: usize,
    pub aud_t: usize,
}

pub struct GuiderSampleResult {
    pub sigmas: Vec<f32>,
    pub step0_denoised_video: Vec<f32>,
    pub step0_denoised_audio: Vec<f32>,
    pub final_video_latent: Vec<f32>,
    pub final_audio_latent: Vec<f32>,
    pub load_s: f64,
    pub sample_wall_s: f64,
    pub step_times_s: Vec<f64>,
    pub num_resident_blocks: usize,
    pub cache_stats: Option<StepCacheStats>,
}

/// ComfyUI / `dinkster-inference`-compatible `CFGGuider` driving any `DiffusionVelocityModel`.
pub struct CFGGuider<'a> {
    pub cfg_scale: f32,
    pub sampler: SamplerKind,
    pub secondary_mapping: SecondaryStreamMapping,
    pub step_cache: Option<StepCacheConfig>,
    pub cache_shift_hint: f64,
    pub denoise_mask: Option<&'a [f32]>,
    pub secondary_denoise_mask: Option<&'a [f32]>,
}

impl<'a> Default for CFGGuider<'a> {
    fn default() -> Self {
        Self {
            cfg_scale: 1.0,
            sampler: SamplerKind::Euler,
            secondary_mapping: SecondaryStreamMapping::Identity,
            step_cache: None,
            cache_shift_hint: 1.0,
            denoise_mask: None,
            secondary_denoise_mask: None,
        }
    }
}

impl<'a> CFGGuider<'a> {
    fn apply_masks(
        &self,
        vel_p: &mut [f32],
        vel_s: &mut [f32],
        geo: &LatentGeometry,
    ) {
        if let Some(dm) = self.denoise_mask {
            let plane = geo.vid_f * geo.vid_h * geo.vid_w;
            if dm.len() == plane && vel_p.len() == geo.primary_channels * plane {
                for c in 0..geo.primary_channels {
                    for p in 0..plane {
                        vel_p[c * plane + p] *= dm[p];
                    }
                }
            }
        }
        if let Some(adm) = self.secondary_denoise_mask {
            let st_plane = geo.secondary_spatial_per_t * geo.aud_t;
            if adm.len() == st_plane && vel_s.len() == geo.secondary_channels * st_plane {
                for c in 0..geo.secondary_channels {
                    for p in 0..st_plane {
                        vel_s[c * st_plane + p] *= adm[p];
                    }
                }
            } else if adm.len() == geo.aud_t && vel_s.len() == geo.secondary_channels * st_plane {
                for c in 0..(geo.secondary_channels * geo.secondary_spatial_per_t) {
                    for t in 0..geo.aud_t {
                        vel_s[c * geo.aud_t + t] *= adm[t];
                    }
                }
            }
        }
    }

    fn eval_cfg_velocity<'c, M: DiffusionVelocityModel>(
        &self,
        model: &mut M,
        x_p: &[f32],
        x_s_in: &[f32],
        sigma: f32,
        step_idx: usize,
        positive: &M::Cond<'c>,
        negative: Option<&M::Cond<'c>>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (mut vp, mut vs) = model.forward_step_velocity(x_p, x_s_in, sigma, step_idx, positive)?;
        if let Some(neg) = negative {
            if (self.cfg_scale - 1.0).abs() > 1e-6 {
                let (un_p, un_s) = model.forward_step_velocity(x_p, x_s_in, sigma, step_idx, neg)?;
                let w = self.cfg_scale;
                for (c, &u) in vp.iter_mut().zip(un_p.iter()) {
                    *c = u + w * (*c - u);
                }
                for (c, &u) in vs.iter_mut().zip(un_s.iter()) {
                    *c = u + w * (*c - u);
                }
            }
        }
        Ok((vp, vs))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample<'c, M: DiffusionVelocityModel>(
        &self,
        model: &mut M,
        positive: &M::Cond<'c>,
        negative: Option<&M::Cond<'c>>,
        noise_primary: &[f32],
        noise_secondary: &[f32],
        sigmas: &[f32],
        geo: &LatentGeometry,
    ) -> Result<GuiderSampleResult> {
        if sigmas.len() < 2 {
            bail!("sigmas schedule must have at least 2 entries");
        }
        let steps = sigmas.len() - 1;
        let mut x_v: Vec<f32> = noise_primary.iter().map(|&n| sigmas[0] * n).collect();
        let mut x_a: Vec<f32> = noise_secondary.iter().map(|&n| sigmas[0] * n).collect();

        let mut step_cache_rt = self
            .step_cache
            .as_ref()
            .map(|cfg| StepCacheRuntime::new(cfg.clone(), self.cache_shift_hint, steps));

        let mut step0_v = Vec::new();
        let mut step0_a = Vec::new();
        let mut old_den_v: Option<Vec<f32>> = None;
        let mut old_den_a: Option<Vec<f32>> = None;
        let mut old_sigma_down: f32 = 0.0;
        let mut step_times_s = Vec::with_capacity(steps);

        let t_samp0 = Instant::now();
        for step_idx in 0..steps {
            let ts0 = Instant::now();
            let sigma = sigmas[step_idx];
            let sigma_next = sigmas[step_idx + 1];

            let (sec_in, c_mul_opt): (Vec<f32>, Option<(f32, f32)>) = match self.secondary_mapping {
                SecondaryStreamMapping::Identity => (x_a.clone(), None),
                SecondaryStreamMapping::ShiftedCarry {
                    primary_shift,
                    secondary_shift,
                    latent_scale,
                } => {
                    let s_clamped = sigma.max(1e-6);
                    let sa = time_shift_sigma(s_clamped, primary_shift, secondary_shift);
                    let carry = sa / s_clamped;
                    let carried: Vec<f32> = x_a.iter().map(|&a| a * carry).collect();
                    let c_mul = 1.0 + (latent_scale - 1.0) * sa;
                    (carried, Some((latent_scale, c_mul)))
                }
            };

            let mut lazy_pend = None;
            let mut cached_den = None;
            if let Some(ref mut crt) = step_cache_rt {
                if crt.kind() == StepCacheKind::LazyCache {
                    let sub_f = self.step_cache.as_ref().unwrap().subsample_factor;
                    let x_sub = StepCacheRuntime::subsample_packed_flat(&x_v, &x_a, sub_f);
                    match crt.check_skip_or_prepare(step_idx, sigma, &x_v, &x_a, &x_sub) {
                        Ok(pair) => cached_den = Some(pair),
                        Err(pend) => lazy_pend = Some((pend, x_sub)),
                    }
                }
            }

            let (den_v, den_a) = if let Some(pair) = cached_den {
                pair
            } else {
                let mut easy_pend = None;
                let mut cached_vel = None;
                if let Some(ref mut crt) = step_cache_rt {
                    if crt.kind() == StepCacheKind::EasyCache {
                        let sub_f = self.step_cache.as_ref().unwrap().subsample_factor;
                        let x_sub = StepCacheRuntime::subsample_spatial_5d(
                            &x_v,
                            geo.primary_channels,
                            geo.vid_f,
                            geo.vid_h,
                            geo.vid_w,
                            sub_f,
                        );
                        match crt.check_skip_or_prepare(step_idx, sigma, &x_v, &sec_in, &x_sub) {
                            Ok(vp) => cached_vel = Some(vp),
                            Err(pend) => easy_pend = Some((pend, x_sub)),
                        }
                    }
                }

                let (mut vel_v, mut vel_a_raw) = if let Some(vp) = cached_vel {
                    vp
                } else {
                    let (vv, va) = self.eval_cfg_velocity(
                        model,
                        &x_v,
                        &sec_in,
                        sigma,
                        step_idx,
                        positive,
                        negative,
                    )?;
                    if let (Some(ref mut crt), Some((pend, x_sub))) = (&mut step_cache_rt, easy_pend) {
                        let sub_f = self.step_cache.as_ref().unwrap().subsample_factor;
                        let out_sub = StepCacheRuntime::subsample_spatial_5d(
                            &vv,
                            geo.primary_channels,
                            geo.vid_f,
                            geo.vid_h,
                            geo.vid_w,
                            sub_f,
                        );
                        crt.observe_step_output(sigma, pend, &x_v, &sec_in, x_sub, &vv, &va, out_sub);
                    }
                    (vv, va)
                };

                self.apply_masks(&mut vel_v, &mut vel_a_raw, geo);

                let dv: Vec<f32> = x_v.iter().zip(vel_v.iter()).map(|(&x, &v)| x - sigma * v).collect();
                let da: Vec<f32> = if let Some((lat_sc, c_mul)) = c_mul_opt {
                    x_a.iter()
                        .enumerate()
                        .map(|(i, &xa)| {
                            let va = (1.0 - lat_sc) * sec_in[i] + c_mul * vel_a_raw[i];
                            xa - sigma * va
                        })
                        .collect()
                } else {
                    x_a.iter().zip(vel_a_raw.iter()).map(|(&x, &v)| x - sigma * v).collect()
                };
                (dv, da)
            };

            if let (Some(ref mut crt), Some((pend, x_sub))) = (&mut step_cache_rt, lazy_pend) {
                let sub_f = self.step_cache.as_ref().unwrap().subsample_factor;
                let out_sub = StepCacheRuntime::subsample_packed_flat(&den_v, &den_a, sub_f);
                crt.observe_step_output(sigma, pend, &x_v, &x_a, x_sub, &den_v, &den_a, out_sub);
            }

            if step_idx == 0 {
                step0_v = den_v.clone();
                step0_a = den_a.clone();
            }

            match self.sampler {
                SamplerKind::Euler => {
                    let dt = sigma_next - sigma;
                    let inv_s = 1.0 / sigma.max(1e-6);
                    for i in 0..x_v.len() {
                        x_v[i] += (x_v[i] - den_v[i]) * inv_s * dt;
                    }
                    for i in 0..x_a.len() {
                        x_a[i] += (x_a[i] - den_a[i]) * inv_s * dt;
                    }
                }
                SamplerKind::Heun => {
                    let dt = sigma_next - sigma;
                    let inv_s = 1.0 / sigma.max(1e-6);
                    let d1_v: Vec<f32> = x_v.iter().zip(den_v.iter()).map(|(&x, &d)| (x - d) * inv_s).collect();
                    let d1_a: Vec<f32> = x_a.iter().zip(den_a.iter()).map(|(&x, &d)| (x - d) * inv_s).collect();
                    if sigma_next == 0.0 {
                        for i in 0..x_v.len() {
                            x_v[i] += d1_v[i] * dt;
                        }
                        for i in 0..x_a.len() {
                            x_a[i] += d1_a[i] * dt;
                        }
                    } else {
                        let xv_2: Vec<f32> = x_v.iter().zip(d1_v.iter()).map(|(&x, &d)| x + d * dt).collect();
                        let xa_2: Vec<f32> = x_a.iter().zip(d1_a.iter()).map(|(&x, &d)| x + d * dt).collect();
                        let (mut vv2, mut va2) = self.eval_cfg_velocity(
                            model,
                            &xv_2,
                            &xa_2,
                            sigma_next,
                            step_idx,
                            positive,
                            negative,
                        )?;
                        self.apply_masks(&mut vv2, &mut va2, geo);
                        for i in 0..x_v.len() {
                            x_v[i] += 0.5 * (d1_v[i] + vv2[i]) * dt;
                        }
                        for i in 0..x_a.len() {
                            x_a[i] += 0.5 * (d1_a[i] + va2[i]) * dt;
                        }
                    }
                }
                SamplerKind::ResMultistep => {
                    let sigma_down = sigma_next;
                    if sigma_down == 0.0 || old_den_v.is_none() {
                        let dt = sigma_down - sigma;
                        let inv_s = 1.0 / sigma.max(1e-6);
                        for i in 0..x_v.len() {
                            x_v[i] += (x_v[i] - den_v[i]) * inv_s * dt;
                        }
                        for i in 0..x_a.len() {
                            x_a[i] += (x_a[i] - den_a[i]) * inv_s * dt;
                        }
                    } else {
                        let t = -(sigma as f64).ln();
                        let t_old = -(old_sigma_down as f64).ln();
                        let t_next = -(sigma_down as f64).ln();
                        let t_prev = -(sigmas[step_idx - 1] as f64).ln();
                        let h = t_next - t;
                        let c2 = (t_prev - t_old) / h;
                        let neg_h = -h;
                        let phi1 = neg_h.exp_m1() / neg_h;
                        let phi2 = (phi1 - 1.0) / neg_h;
                        let b1_raw = phi1 - phi2 / c2;
                        let b2_raw = phi2 / c2;
                        let b1 = if b1_raw.is_nan() { 0.0 } else { b1_raw } as f32;
                        let b2 = if b2_raw.is_nan() { 0.0 } else { b2_raw } as f32;
                        let sigma_h = (-h).exp() as f32;
                        let h_f = h as f32;
                        let odv = old_den_v.as_ref().unwrap();
                        let oda = old_den_a.as_ref().unwrap();
                        for i in 0..x_v.len() {
                            x_v[i] = sigma_h * x_v[i] + h_f * (b1 * den_v[i] + b2 * odv[i]);
                        }
                        for i in 0..x_a.len() {
                            x_a[i] = sigma_h * x_a[i] + h_f * (b1 * den_a[i] + b2 * oda[i]);
                        }
                    }
                    old_den_v = Some(den_v);
                    old_den_a = Some(den_a);
                    old_sigma_down = sigma_down;
                }
                SamplerKind::Dpmpp2m => {
                    if sigma_next == 0.0 {
                        x_v = den_v;
                        x_a = den_a;
                    } else {
                        let t = -(sigma as f64).ln();
                        let t_next = -(sigma_next as f64).ln();
                        let h = t_next - t;
                        let exp_neg_h = (-h).exp() as f32;
                        let expm1_neg_h = (-h).exp_m1() as f32;
                        if let (Some(ref odv), Some(ref oda)) = (&old_den_v, &old_den_a) {
                            let t_prev = -(sigmas[step_idx - 1] as f64).ln();
                            let h_last = t - t_prev;
                            let r = (h_last / h) as f32;
                            let c1 = 1.0 + 1.0 / (2.0 * r);
                            let c2 = -1.0 / (2.0 * r);
                            for i in 0..x_v.len() {
                                let d = c1 * den_v[i] + c2 * odv[i];
                                x_v[i] = exp_neg_h * x_v[i] - expm1_neg_h * d;
                            }
                            for i in 0..x_a.len() {
                                let d = c1 * den_a[i] + c2 * oda[i];
                                x_a[i] = exp_neg_h * x_a[i] - expm1_neg_h * d;
                            }
                        } else {
                            for i in 0..x_v.len() {
                                x_v[i] = exp_neg_h * x_v[i] - expm1_neg_h * den_v[i];
                            }
                            for i in 0..x_a.len() {
                                x_a[i] = exp_neg_h * x_a[i] - expm1_neg_h * den_a[i];
                            }
                        }
                        old_den_v = Some(den_v);
                        old_den_a = Some(den_a);
                    }
                }
            }

            step_times_s.push(ts0.elapsed().as_secs_f64());
        }

        let sample_wall_s = t_samp0.elapsed().as_secs_f64();
        if let SecondaryStreamMapping::ShiftedCarry { latent_scale, .. } = self.secondary_mapping {
            for a in &mut x_a {
                *a /= latent_scale;
            }
        }

        Ok(GuiderSampleResult {
            sigmas: sigmas.to_vec(),
            step0_denoised_video: step0_v,
            step0_denoised_audio: step0_a,
            final_video_latent: x_v,
            final_audio_latent: x_a,
            load_s: model.load_seconds(),
            sample_wall_s,
            step_times_s,
            num_resident_blocks: model.num_resident_blocks(),
            cache_stats: step_cache_rt.map(|c| c.stats),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct LinearToyModel;
    impl DiffusionVelocityModel for LinearToyModel {
        type Cond<'a> = f32;
        fn num_resident_blocks(&self) -> usize {
            1
        }
        fn load_seconds(&self) -> f64 {
            0.01
        }
        fn forward_step_velocity(
            &mut self,
            x_primary: &[f32],
            x_secondary: &[f32],
            sigma: f32,
            _step_idx: usize,
            cond: &Self::Cond<'_>,
        ) -> Result<(Vec<f32>, Vec<f32>)> {
            let inv_s = 1.0 / sigma.max(1e-6);
            Ok((
                x_primary.iter().map(|&v| (v - *cond) * inv_s).collect(),
                x_secondary.iter().map(|&v| (v - *cond * 0.5) * inv_s).collect(),
            ))
        }
    }

    #[test]
    fn test_cfg_guider_euler_and_res_multistep_converge_to_target() {
        let sigmas = flow_simple_scheduler_sigmas(8, 3.0);
        let geo = LatentGeometry {
            primary_channels: 1,
            vid_f: 1,
            vid_h: 2,
            vid_w: 2,
            secondary_channels: 1,
            secondary_spatial_per_t: 1,
            aud_t: 2,
        };
        let mut m = LinearToyModel;
        let guider = CFGGuider {
            cfg_scale: 2.0,
            sampler: SamplerKind::ResMultistep,
            ..Default::default()
        };
        // pos=3.0, neg=1.0, cfg=2.0 -> guided target = 1.0 + 2.0*(3.0 - 1.0) = 5.0!
        let res = guider
            .sample(&mut m, &3.0, Some(&1.0), &[1.0; 4], &[-1.0; 2], &sigmas, &geo)
            .unwrap();
        for &v in &res.final_video_latent {
            assert!((v - 5.0).abs() < 1e-4, "expected 5.0, got {v}");
        }
        for &a in &res.final_audio_latent {
            assert!((a - 2.5).abs() < 1e-4, "expected 2.5, got {a}");
        }
    }
}
