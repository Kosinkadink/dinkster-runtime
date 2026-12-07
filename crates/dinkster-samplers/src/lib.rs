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
use dinkster_nn::window_plan::{
    compute_core761_sequential_window_mask, CompositeWindowPlan, JointWindow,
};
use std::time::Instant;

/// Optional per-window carry payload passed during `CORE-761` sequential warmup (`sequential_steps > 0`).
pub struct SequentialWindowCarry<'a> {
    /// 1D temporal mask (`1.0` = denoise, `0.0` = hold previous window's clean `x0`) of length `win.t_indices.len()`.
    pub primary_mask_1d: Option<&'a [f32]>,
    /// 1D secondary temporal mask (`1.0` = denoise, `0.0` = hold) of length `win.secondary_t_indices.len()`.
    pub secondary_mask_1d: Option<&'a [f32]>,
    /// Window-sliced clean (`x0`) primary latent from earlier windows (same shape as `x_win_primary`).
    pub clean_primary: &'a [f32],
    /// Window-sliced initial noise for primary latent (same shape as `x_win_primary`).
    pub noise_primary: &'a [f32],
    /// Window-sliced clean (`x0`, scaled if `ShiftedCarry`) secondary latent from earlier windows.
    pub clean_secondary: &'a [f32],
}

/// Evaluates a single `JointWindow` of a `CompositeWindowPlan` (for both positive and negative CFG branches).
pub trait WindowedVelocityEvaluator {
    fn num_resident_blocks(&self) -> usize;
    fn load_seconds(&self) -> f64;
    fn has_negative_cond(&self) -> bool;

    fn forward_window_velocity(
        &mut self,
        x_win_primary: &[f32],
        x_win_secondary: &[f32],
        sigma: f32,
        step_idx: usize,
        is_negative: bool,
        window: &JointWindow,
        warmup_carry: Option<&SequentialWindowCarry<'_>>,
    ) -> Result<(Vec<f32>, Vec<f32>)>;

    /// Optional fast-path override for evaluating all joint windows of `step_idx` in a single
    /// block-fused PCIe pass (e.g. `MiniMaxH3Model::forward_windowed_velocity` during the
    /// joint finish phase after `CORE-761` sequential warmup).
    fn forward_joint_windows_override(
        &mut self,
        _x_primary: &[f32],
        _x_secondary: &[f32],
        _sigma: f32,
        _step_idx: usize,
        _is_negative: bool,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        Ok(None)
    }
}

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
        let init_v: Vec<f32> = noise_primary.iter().map(|&n| sigmas[0] * n).collect();
        let init_a: Vec<f32> = noise_secondary.iter().map(|&n| sigmas[0] * n).collect();
        self.sample_from_state(model, positive, negative, init_v, init_a, sigmas, geo, 0, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_from_state<'c, M: DiffusionVelocityModel>(
        &self,
        model: &mut M,
        positive: &M::Cond<'c>,
        negative: Option<&M::Cond<'c>>,
        mut x_v: Vec<f32>,
        mut x_a: Vec<f32>,
        sigmas: &[f32],
        geo: &LatentGeometry,
        step_idx_offset: usize,
        apply_final_unscale: bool,
    ) -> Result<GuiderSampleResult> {
        if sigmas.len() < 2 {
            bail!("sigmas schedule must have at least 2 entries");
        }
        let steps = sigmas.len() - 1;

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
                        step_idx + step_idx_offset,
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
                            step_idx + step_idx_offset,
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
        if apply_final_unscale {
            if let SecondaryStreamMapping::ShiftedCarry { latent_scale, .. } = self.secondary_mapping {
                for a in &mut x_a {
                    *a /= latent_scale;
                }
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

    /// Generalized N-D `CompositeWindowPlan` sampler supporting:
    /// 1. Within-step N-D joint window evaluation (`Temporal`, `Spatial2D` MultiDiffusion, `Temporal x Spatial2D`,
    ///    and seamless wrap-around tiling) with duplicate-occurrence-safe `FP32` accumulate-then-normalize.
    /// 2. Upstream ComfyUI `CORE-761` (`4fecde5`) `sequential_steps` + `sequential_carry` window-by-window warmup
    ///    followed by joint multi-window finish!
    pub fn sample_windowed<E: WindowedVelocityEvaluator>(
        &self,
        eval: &mut E,
        plan: &CompositeWindowPlan,
        noise_primary: &[f32],
        noise_secondary: &[f32],
        sigmas: &[f32],
        geo: &LatentGeometry,
    ) -> Result<GuiderSampleResult> {
        if sigmas.len() < 2 {
            bail!("sigmas schedule must have at least 2 entries");
        }
        let total_steps = sigmas.len() - 1;
        let sh = plan.primary_shape;
        if noise_primary.len() != sh.total_elems() {
            bail!(
                "sample_windowed: noise_primary len {} != plan.primary_shape.total_elems() {}",
                noise_primary.len(),
                sh.total_elems()
            );
        }
        let sec_outer = geo.secondary_channels * geo.secondary_spatial_per_t;

        struct JointPlanModel<'m, E: WindowedVelocityEvaluator> {
            eval: &'m mut E,
            plan: &'m CompositeWindowPlan,
            sec_outer: usize,
        }
        impl<'m, E: WindowedVelocityEvaluator> DiffusionVelocityModel for JointPlanModel<'m, E> {
            type Cond<'a> = bool; // false = positive, true = negative
            fn num_resident_blocks(&self) -> usize {
                self.eval.num_resident_blocks()
            }
            fn load_seconds(&self) -> f64 {
                self.eval.load_seconds()
            }
            fn forward_step_velocity(
                &mut self,
                x_primary: &[f32],
                x_secondary: &[f32],
                sigma: f32,
                step_idx: usize,
                is_neg: &Self::Cond<'_>,
            ) -> Result<(Vec<f32>, Vec<f32>)> {
                if let Some(res) = self.eval.forward_joint_windows_override(
                    x_primary,
                    x_secondary,
                    sigma,
                    step_idx,
                    *is_neg,
                )? {
                    return Ok(res);
                }
                let windows = self.plan.windows_for_step(step_idx)?;
                let mut p_outs: Vec<Vec<f32>> = Vec::with_capacity(windows.len());
                let mut s_outs: Vec<Vec<f32>> = Vec::with_capacity(windows.len());
                for jw in &windows {
                    let sub_p = self.plan.gather_cpu_f32(x_primary, jw)?;
                    let sub_s = self
                        .plan
                        .gather_secondary_cpu_f32(x_secondary, self.sec_outer, jw)?;
                    let (vp, vs) = self.eval.forward_window_velocity(
                        &sub_p, &sub_s, sigma, step_idx, *is_neg, jw, None,
                    )?;
                    p_outs.push(vp);
                    s_outs.push(vs);
                }
                let p_refs: Vec<&[f32]> = p_outs.iter().map(|v| v.as_slice()).collect();
                let fused_p = self.plan.fuse_cpu_f32(&windows, &p_refs)?;
                let fused_s = if self.plan.secondary_t_extent > 0 && !x_secondary.is_empty() {
                    let s_refs: Vec<&[f32]> = s_outs.iter().map(|v| v.as_slice()).collect();
                    self.plan
                        .fuse_secondary_cpu_f32(self.sec_outer, &windows, &s_refs)?
                } else {
                    Vec::new()
                };
                Ok((fused_p, fused_s))
            }
        }

        let warmup_cfg = plan.warmup_config();
        let warm_steps = warmup_cfg.sequential_steps.min(total_steps);
        let has_neg = eval.has_negative_cond() && (self.cfg_scale - 1.0).abs() > 1e-6;
        let neg_flag = true;
        let pos_flag = false;

        if warm_steps == 0 {
            let mut jm = JointPlanModel {
                eval,
                plan,
                sec_outer,
            };
            return self.sample(
                &mut jm,
                &pos_flag,
                if has_neg { Some(&neg_flag) } else { None },
                noise_primary,
                noise_secondary,
                sigmas,
                geo,
            );
        }

        // CORE-761 (`4fecde5`) Window-by-Window Sequential Warmup on `sigmas[0 ..= warm_steps]`!
        let t_all = Instant::now();
        let carry_lat = warmup_cfg.sequential_carry;
        let windows = plan.windows_for_step(0)?;
        let warm_sigmas = &sigmas[..=warm_steps];

        let mut clean_p = vec![0.0f32; noise_primary.len()];
        let mut clean_s = vec![0.0f32; noise_secondary.len()];
        let mut state_p = vec![0.0f32; noise_primary.len()];
        let mut state_s = vec![0.0f32; noise_secondary.len()];
        let mut step0_p = vec![0.0f32; noise_primary.len()];
        let mut step0_s = vec![0.0f32; noise_secondary.len()];
        let mut owned_p = 0usize;
        let mut owned_s = 0usize;
        let mut all_step_times = Vec::new();

        for jw in &windows {
            let (p_mask, next_owned_p, (loc_p, cnt_p)) = compute_core761_sequential_window_mask(
                &jw.t_indices,
                owned_p,
                carry_lat,
                true,
            );
            let (s_mask, next_owned_s, (loc_s, cnt_s)) = compute_core761_sequential_window_mask(
                &jw.secondary_t_indices,
                owned_s,
                0,
                false,
            );

            let sub_noise_p = plan.gather_cpu_f32(noise_primary, jw)?;
            let sub_clean_p = plan.gather_cpu_f32(&clean_p, jw)?;
            let sub_noise_s = plan.gather_secondary_cpu_f32(noise_secondary, sec_outer, jw)?;
            let sub_clean_s = plan.gather_secondary_cpu_f32(&clean_s, sec_outer, jw)?;

            let sub_t = jw.t_indices.len();
            let sub_h = jw.h_indices.len();
            let sub_w = jw.w_indices.len();
            let sub_sec_t = jw.secondary_t_indices.len();

            // Flow initial state at `warm_sigmas[0]` blending held rows toward `sub_clean`:
            // `x(sigma0) = sigma0 * noise + (1 - sigma0) * clean` on held rows (and `sigma0 * noise` on free rows).
            let s0 = warm_sigmas[0];
            let mut init_p = vec![0.0f32; sub_noise_p.len()];
            for o in 0..sh.outer {
                for ti in 0..sub_t {
                    let m = p_mask.as_ref().map(|v| v[ti]).unwrap_or(1.0);
                    for mc in 0..sh.mid_c {
                        for hw in 0..(sub_h * sub_w) {
                            let idx = (((o * sub_t + ti) * sh.mid_c + mc) * (sub_h * sub_w)) + hw;
                            let base_c = if m < 0.5 { sub_clean_p[idx] } else { 0.0 };
                            init_p[idx] = s0 * sub_noise_p[idx] + (1.0 - s0) * base_c;
                        }
                    }
                }
            }
            let mut init_s = vec![0.0f32; sub_noise_s.len()];
            for o in 0..sec_outer {
                for ti in 0..sub_sec_t {
                    let m = s_mask.as_ref().map(|v| v[ti]).unwrap_or(1.0);
                    let idx = o * sub_sec_t + ti;
                    let base_c = if m < 0.5 { sub_clean_s[idx] } else { 0.0 };
                    init_s[idx] = s0 * sub_noise_s[idx] + (1.0 - s0) * base_c;
                }
            }

            struct SingleWarmWindowModel<'m, E: WindowedVelocityEvaluator> {
                eval: &'m mut E,
                jw: &'m JointWindow,
                p_mask: Option<&'m [f32]>,
                s_mask: Option<&'m [f32]>,
                clean_p: &'m [f32],
                noise_p: &'m [f32],
                clean_s: &'m [f32],
                outer: usize,
                mid_c: usize,
                sub_t: usize,
                sub_hw: usize,
                sec_outer: usize,
                sub_sec_t: usize,
                sec_map: SecondaryStreamMapping,
            }
            impl<'m, E: WindowedVelocityEvaluator> DiffusionVelocityModel for SingleWarmWindowModel<'m, E> {
                type Cond<'a> = bool;
                fn num_resident_blocks(&self) -> usize {
                    self.eval.num_resident_blocks()
                }
                fn load_seconds(&self) -> f64 {
                    self.eval.load_seconds()
                }
                fn forward_step_velocity(
                    &mut self,
                    x_p: &[f32],
                    x_s: &[f32],
                    sigma: f32,
                    step_idx: usize,
                    is_neg: &Self::Cond<'_>,
                ) -> Result<(Vec<f32>, Vec<f32>)> {
                    let carry = SequentialWindowCarry {
                        primary_mask_1d: self.p_mask,
                        secondary_mask_1d: self.s_mask,
                        clean_primary: self.clean_p,
                        noise_primary: self.noise_p,
                        clean_secondary: self.clean_s,
                    };
                    let (mut vp, mut vs) = self.eval.forward_window_velocity(
                        x_p,
                        x_s,
                        sigma,
                        step_idx,
                        *is_neg,
                        self.jw,
                        Some(&carry),
                    )?;
                    let inv_s = 1.0 / sigma.max(1e-6);
                    // Anchor held (`mask == 0`) rows so their denoised `x0 = x - sigma * v` equals `clean`!
                    if let Some(pm) = self.p_mask {
                        for o in 0..self.outer {
                            for (ti, &m) in pm.iter().enumerate() {
                                if m < 0.5 {
                                    for mc in 0..self.mid_c {
                                        for hw in 0..self.sub_hw {
                                            let idx = (((o * self.sub_t + ti) * self.mid_c + mc)
                                                * self.sub_hw)
                                                + hw;
                                            vp[idx] = (x_p[idx] - self.clean_p[idx]) * inv_s;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(sm) = self.s_mask {
                        for o in 0..self.sec_outer {
                            for (ti, &m) in sm.iter().enumerate() {
                                if m < 0.5 {
                                    let idx = o * self.sub_sec_t + ti;
                                    match self.sec_map {
                                        SecondaryStreamMapping::Identity => {
                                            vs[idx] = (x_s[idx] - self.clean_s[idx]) * inv_s;
                                        }
                                        SecondaryStreamMapping::ShiftedCarry {
                                            primary_shift,
                                            secondary_shift,
                                            latent_scale,
                                        } => {
                                            let s_c = sigma.max(1e-6);
                                            let sa = time_shift_sigma(
                                                s_c,
                                                primary_shift,
                                                secondary_shift,
                                            );
                                            let xa = x_s[idx] * (s_c / sa.max(1e-6));
                                            let c_mul = (1.0 + (latent_scale - 1.0) * sa).max(1e-6);
                                            let target_va = (xa - self.clean_s[idx]) * inv_s;
                                            vs[idx] = (target_va - (1.0 - latent_scale) * x_s[idx])
                                                / c_mul;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok((vp, vs))
                }
            }

            let sub_geo = LatentGeometry {
                primary_channels: geo.primary_channels,
                vid_f: sub_t,
                vid_h: sub_h,
                vid_w: sub_w,
                secondary_channels: geo.secondary_channels,
                secondary_spatial_per_t: geo.secondary_spatial_per_t,
                aud_t: sub_sec_t,
            };
            // Warmup runs without EasyCache/LazyCache (each window is a fresh sub-trajectory)
            let warm_guider = CFGGuider {
                cfg_scale: self.cfg_scale,
                sampler: self.sampler,
                secondary_mapping: self.secondary_mapping,
                step_cache: None,
                cache_shift_hint: self.cache_shift_hint,
                denoise_mask: None,
                secondary_denoise_mask: None,
            };
            let mut wm = SingleWarmWindowModel {
                eval,
                jw,
                p_mask: p_mask.as_deref(),
                s_mask: s_mask.as_deref(),
                clean_p: &sub_clean_p,
                noise_p: &sub_noise_p,
                clean_s: &sub_clean_s,
                outer: sh.outer,
                mid_c: sh.mid_c,
                sub_t,
                sub_hw: sub_h * sub_w,
                sec_outer,
                sub_sec_t,
                sec_map: self.secondary_mapping,
            };
            let w_res = warm_guider.sample_from_state(
                &mut wm,
                &pos_flag,
                if has_neg { Some(&neg_flag) } else { None },
                init_p,
                init_s,
                warm_sigmas,
                &sub_geo,
                0,
                false, // keep scaled state if ShiftedCarry until final unscale!
            )?;
            all_step_times.extend_from_slice(&w_res.step_times_s);

            // Estimate latest `clean` (`x0`) at end of warmup for next window's carry:
            // If `warm_sigmas.last() == 0.0`, `final_video_latent` IS `x0`; otherwise approximate `x0`
            // by projecting `x(s_end) - s_end * noise` (`(x(s_end) - s_end * noise) / (1 - s_end)`).
            let s_end = *warm_sigmas.last().unwrap();
            let one_m_s = (1.0 - s_end).max(1e-4);
            for o in 0..sh.outer {
                for (ti, &ft) in jw.t_indices.iter().enumerate() {
                    for mc in 0..sh.mid_c {
                        for (hi, &fh) in jw.h_indices.iter().enumerate() {
                            for (wi, &fw) in jw.w_indices.iter().enumerate() {
                                let src_i =
                                    ((((o * sub_t + ti) * sh.mid_c + mc) * sub_h + hi) * sub_w)
                                        + wi;
                                let dst_i = ((((o * sh.full_t + ft) * sh.mid_c + mc) * sh.full_h
                                    + fh)
                                    * sh.full_w)
                                    + fw;
                                let est_x0 = if s_end == 0.0 {
                                    w_res.final_video_latent[src_i]
                                } else {
                                    (w_res.final_video_latent[src_i] - s_end * sub_noise_p[src_i])
                                        / one_m_s
                                };
                                clean_p[dst_i] = est_x0;
                                if ti >= loc_p && ti < loc_p + cnt_p {
                                    state_p[dst_i] = w_res.final_video_latent[src_i];
                                    step0_p[dst_i] = w_res.step0_denoised_video[src_i];
                                }
                            }
                        }
                    }
                }
            }
            for o in 0..sec_outer {
                for (ti, &ft) in jw.secondary_t_indices.iter().enumerate() {
                    let src_i = o * sub_sec_t + ti;
                    let dst_i = o * plan.secondary_t_extent + ft;
                    let est_a0 = if s_end == 0.0 {
                        w_res.final_audio_latent[src_i]
                    } else {
                        (w_res.final_audio_latent[src_i] - s_end * sub_noise_s[src_i]) / one_m_s
                    };
                    clean_s[dst_i] = est_a0;
                    if ti >= loc_s && ti < loc_s + cnt_s {
                        state_s[dst_i] = w_res.final_audio_latent[src_i];
                        step0_s[dst_i] = w_res.step0_denoised_audio[src_i];
                    }
                }
            }

            owned_p = next_owned_p;
            owned_s = next_owned_s;
        }

        if warm_steps >= total_steps {
            if let SecondaryStreamMapping::ShiftedCarry { latent_scale, .. } =
                self.secondary_mapping
            {
                for a in &mut state_s {
                    *a /= latent_scale;
                }
            }
            return Ok(GuiderSampleResult {
                sigmas: sigmas.to_vec(),
                step0_denoised_video: step0_p,
                step0_denoised_audio: step0_s,
                final_video_latent: state_p,
                final_audio_latent: state_s,
                load_s: eval.load_seconds(),
                sample_wall_s: t_all.elapsed().as_secs_f64(),
                step_times_s: all_step_times,
                num_resident_blocks: eval.num_resident_blocks(),
                cache_stats: None,
            });
        }

        // Joint Finish across all windows on `sigmas[warm_steps ..]` starting from `(state_p, state_s)`!
        let joint_sigmas = &sigmas[warm_steps..];
        let mut jm = JointPlanModel {
            eval,
            plan,
            sec_outer,
        };
        let mut fin = self.sample_from_state(
            &mut jm,
            &pos_flag,
            if has_neg { Some(&neg_flag) } else { None },
            state_p,
            state_s,
            joint_sigmas,
            geo,
            warm_steps,
            true,
        )?;
        fin.sigmas = sigmas.to_vec();
        fin.step0_denoised_video = step0_p;
        fin.step0_denoised_audio = step0_s;
        all_step_times.extend_from_slice(&fin.step_times_s);
        fin.step_times_s = all_step_times;
        fin.sample_wall_s = t_all.elapsed().as_secs_f64();
        Ok(fin)
    }
}

pub mod multigpu;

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

    #[test]
    fn test_sample_windowed_nd_multidiffusion_and_core761_sequential_warmup() {
        use dinkster_nn::runtime_ext::ContextFuseKind;
        use dinkster_nn::window_plan::{
            Canonical5DShape, CompositeWindowPlan, FamilyMediaDescriptor, WindowPlanLayer,
        };

        struct ToyWindowEval {
            calls: usize,
        }
        impl WindowedVelocityEvaluator for ToyWindowEval {
            fn num_resident_blocks(&self) -> usize {
                1
            }
            fn load_seconds(&self) -> f64 {
                0.01
            }
            fn has_negative_cond(&self) -> bool {
                true
            }
            fn forward_window_velocity(
                &mut self,
                x_win_primary: &[f32],
                x_win_secondary: &[f32],
                sigma: f32,
                _step_idx: usize,
                is_negative: bool,
                _window: &JointWindow,
                _warmup_carry: Option<&SequentialWindowCarry<'_>>,
            ) -> Result<(Vec<f32>, Vec<f32>)> {
                self.calls += 1;
                let target = if is_negative { 1.0f32 } else { 3.0f32 };
                let inv_s = 1.0 / sigma.max(1e-6);
                Ok((
                    x_win_primary.iter().map(|&v| (v - target) * inv_s).collect(),
                    x_win_secondary
                        .iter()
                        .map(|&v| (v - target * 0.5) * inv_s)
                        .collect(),
                ))
            }
        }

        // 1. 2D Spatial MultiDiffusion (`8x8` tiled by `6x6` overlap `4` -> 4 tiles) converges to exact CFG=2 target 5.0!
        let spatial_plan = CompositeWindowPlan::compile(
            FamilyMediaDescriptor::flux_mmdit(),
            Canonical5DShape::bchw(1, 2, 8, 8),
            0,
            vec![WindowPlanLayer::spatial_multidiffusion(
                6,
                6,
                4,
                4,
                ContextFuseKind::Pyramid,
            )],
        )
        .unwrap();
        let sigmas = flow_simple_scheduler_sigmas(6, 1.0);
        let geo2d = LatentGeometry {
            primary_channels: 2,
            vid_f: 1,
            vid_h: 8,
            vid_w: 8,
            secondary_channels: 0,
            secondary_spatial_per_t: 0,
            aud_t: 0,
        };
        let guider = CFGGuider {
            cfg_scale: 2.0,
            sampler: SamplerKind::Euler,
            ..Default::default()
        };
        let mut ev1 = ToyWindowEval { calls: 0 };
        let res2d = guider
            .sample_windowed(
                &mut ev1,
                &spatial_plan,
                &vec![0.5f32; 2 * 8 * 8],
                &[],
                &sigmas,
                &geo2d,
            )
            .unwrap();
        assert_eq!(ev1.calls, 6 * 4 * 2); // 6 steps * 4 spatial tiles * 2 CFG branches
        for &v in &res2d.final_video_latent {
            assert!((v - 5.0).abs() < 1e-4, "expected 5.0, got {v}");
        }

        // 2. CORE-761 MiniMax-H3 chunk-aligned (17n+5 -> 5n+2) sequential warmup (3 steps) + joint finish (3 steps)!
        // Total video_latent_t = 17 (real frames = 56), audio_t = 92; window = 39 real frames (12 lat), overlap = 22 (7 lat), carry = 5 (2 lat)
        let h3_plan = CompositeWindowPlan::compile(
            FamilyMediaDescriptor::minimax_h3_av(),
            Canonical5DShape::bcthw(1, 2, 17, 2, 2),
            92,
            vec![WindowPlanLayer::minimax_h3_real_frames(
                39,
                22,
                ContextFuseKind::Pyramid,
                3,
                5,
            )],
        )
        .unwrap();
        let geo_h3 = LatentGeometry {
            primary_channels: 2,
            vid_f: 17,
            vid_h: 2,
            vid_w: 2,
            secondary_channels: 2,
            secondary_spatial_per_t: 1,
            aud_t: 92,
        };
        let mut ev2 = ToyWindowEval { calls: 0 };
        let res_h3 = guider
            .sample_windowed(
                &mut ev2,
                &h3_plan,
                &vec![-0.25f32; 2 * 17 * 2 * 2],
                &vec![0.75f32; 2 * 92],
                &sigmas,
                &geo_h3,
            )
            .unwrap();
        for &v in &res_h3.final_video_latent {
            assert!((v - 5.0).abs() < 1e-3, "CORE-761 video expected 5.0, got {v}");
        }
        for &a in &res_h3.final_audio_latent {
            assert!((a - 2.5).abs() < 1e-3, "CORE-761 audio expected 2.5, got {a}");
        }
    }
}
