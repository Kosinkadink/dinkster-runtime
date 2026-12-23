//! Model-Agnostic Samplers, Schedulers, `DiffusionVelocityModel` Trait, and `CFGGuider` (`dinkster-samplers`).
//.
//! Unifies:
//! 1. Pure single-step velocity predictors (`DiffusionVelocityModel`) across `CONST` rectified-flow,
//!    `DiscreteFlow`, `DiscreteEPS`, and dual-stream shifted AV (`MiniMax-H3`, `LTX-2.5`).
//! 2. Unified `CFGGuider` supporting stock ComfyUI solvers (`Euler`, `Heun`, `ResMultistep`, `Dpmpp2m`,
//!    `Dpmpp2mSde`, `Dpmpp3mSde`, `UniPc`) AND `RES4LYF` exponential integrators (`Res2s`, `Res2m`,
//!    `Res3s`, `Res3m`, `Deis2m`, `Deis3m`) + `bongmath` flow/EDM SDE noise injection with zero separate
//!    monkey-patched sampler path.
//! 3. Unified `SchedulerKind` (`Simple`, `Normal`, `Karras`, `Exponential`, `SgmUniform`, `DdimUniform`,
//!    `LinearQuadratic`, `Beta`, `Beta57`, and `BongTangent`).
//! 4. `MVEx` Soft Differential Diffusion (`DifferentialDiffusionConfig`) & causal `17k+5` / `4k+1` /
//!    `8k+1` + `2x2`-patch-exact pixel-to-latent mask pooling.
//! 5. Zero-overhead inter-step & intra-step `cancel_flag` checking and streaming `progress_cb` hooks.

use anyhow::{bail, Result};
use dinkster_hal::RequestCancelledError;
use dinkster_nn::runtime_ext::{StepCacheConfig, StepCacheKind, StepCacheRuntime, StepCacheStats};
use dinkster_nn::window_plan::{
    compute_core761_sequential_window_mask, CompositeWindowPlan, JointWindow,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub mod torch_cpu_rng;
mod unipc;
pub use torch_cpu_rng::*;

/// Optional per-window carry payload passed during sequential window warmup (`sequential_steps > 0`).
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
    /// joint finish phase after sequential warmup).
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
// Deterministic PyTorch-Compatible MT19937 Box-Muller RNG (for SDE / Ancestral)
// ============================================================================

struct SamplerMt19937 {
    mt: [u32; 624],
    idx: usize,
    has_cached: bool,
    cached: f32,
}

impl SamplerMt19937 {
    fn new(seed: u64) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = (seed & 0xFFFF_FFFF) as u32;
        for i in 1..624 {
            let prev = mt[i - 1] ^ (mt[i - 1] >> 30);
            mt[i] = prev.wrapping_mul(1812433253).wrapping_add(i as u32);
        }
        Self {
            mt,
            idx: 624,
            has_cached: false,
            cached: 0.0,
        }
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            for kk in 0..227 {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7FFF_FFFF);
                self.mt[kk] =
                    self.mt[kk + 397] ^ (y >> 1) ^ if (y & 1) != 0 { 0x9908_B0DF } else { 0 };
            }
            for kk in 227..623 {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7FFF_FFFF);
                self.mt[kk] =
                    self.mt[kk - 227] ^ (y >> 1) ^ if (y & 1) != 0 { 0x9908_B0DF } else { 0 };
            }
            let y = (self.mt[623] & 0x8000_0000) | (self.mt[0] & 0x7FFF_FFFF);
            self.mt[623] = self.mt[396] ^ (y >> 1) ^ if (y & 1) != 0 { 0x9908_B0DF } else { 0 };
            self.idx = 0;
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }

    #[inline]
    fn next_f32_uniform(&mut self) -> f32 {
        ((self.next_u32() & 0x00FF_FFFF) as f32) * (1.0f32 / 16777216.0f32)
    }

    fn next_normal(&mut self) -> f32 {
        if self.has_cached {
            self.has_cached = false;
            return self.cached;
        }
        let u1 = (1.0f32 - self.next_f32_uniform()).max(1e-7);
        let u2 = self.next_f32_uniform();
        let r = (-2.0f32 * u1.ln()).sqrt();
        let th = 2.0f32 * std::f32::consts::PI * u2;
        self.cached = r * th.sin();
        self.has_cached = true;
        r * th.cos()
    }

    fn fill_normal(&mut self, dst: &mut [f32]) {
        for v in dst.iter_mut() {
            *v = self.next_normal();
        }
    }
}

// ============================================================================
// Pure-Rust Regularized Incomplete Beta & Inverse (`Beta` / `Beta57` Scheduler)
// ============================================================================

fn ln_gamma_lanczos(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let pi = std::f64::consts::PI;
        return pi.ln() - (pi * z).sin().ln() - ln_gamma_lanczos(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + (i as f64));
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma_lanczos(a) + ln_gamma_lanczos(b) - ln_gamma_lanczos(a + b)
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 3.0e-14;
    const FPMIN: f64 = 1.0e-30;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa1 = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa1 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa1 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta `I_x(a, b)` (`scipy.special.betainc`).
pub fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let lnb = ln_beta(a, b);
    let bt = (a * x.ln() + b * (1.0 - x).ln() - lnb).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Inverse regularized incomplete beta `I_x^{-1}(a, b, p)` (`scipy.stats.beta.ppf(p, a, b)`).
pub fn inverse_regularized_incomplete_beta(a: f64, b: f64, p: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let lnb = ln_beta(a, b);
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    let mut x = (a / (a + b)).clamp(1e-6, 1.0 - 1e-6);
    for _ in 0..64 {
        let fx = regularized_incomplete_beta(a, b, x) - p;
        if fx.abs() < 1e-13 {
            break;
        }
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let pdf = ((a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln() - lnb).exp();
        let next = if pdf > 1e-18 { x - fx / pdf } else { 0.5 * (lo + hi) };
        x = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
    }
    x.clamp(0.0, 1.0)
}

// ============================================================================
// Schedulers (`Simple`, `Normal`, `Karras`, `Exponential`, `Beta`, `Beta57`, `BongTangent`, ...)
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

#[inline]
pub fn apply_flow_shift(t: f64, shift: f32) -> f32 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    let sh = shift as f64;
    if (sh - 1.0).abs() < 1e-7 {
        t as f32
    } else {
        ((sh * t) / (1.0 + (sh - 1.0) * t)) as f32
    }
}

/// Matches `dinkster_inference.samplers.simple_scheduler` over a 1000-point shifted flow table.
pub fn flow_simple_scheduler_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let mut table = [0.0f32; 1000];
    for (idx, slot) in table.iter_mut().enumerate() {
        let t = (idx + 1) as f64 / 1000.0;
        *slot = apply_flow_shift(t, shift);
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

/// ComfyUI `normal` / `sgm_uniform` linear-timestep flow schedule `[1.0 .. >0.0, 0.0]`.
pub fn flow_normal_scheduler_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    if steps == 0 {
        return vec![0.0];
    }
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let t = 1.0 - (i as f64) / (steps as f64);
        out.push(apply_flow_shift(t, shift));
    }
    out.push(0.0);
    out
}

/// ComfyUI / `RES4LYF` `beta` schedule (`alpha`, `beta`) mapped onto shifted flow `[0, 1]`.
/// `beta57` uses `(alpha = 0.5, beta = 0.7)`.
pub fn flow_beta_scheduler_sigmas(steps: usize, shift: f32, alpha: f64, beta: f64) -> Vec<f32> {
    if steps == 0 {
        return vec![0.0];
    }
    let a = alpha.max(1e-3);
    let b = beta.max(1e-3);
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        // Matches `ts = 1 - np.linspace(0, 1, steps, endpoint=False)` -> `beta.ppf(ts, alpha, beta)`
        let p = 1.0 - (i as f64) / (steps as f64);
        let raw_t = if (p - 1.0).abs() < 1e-12 {
            1.0
        } else {
            inverse_regularized_incomplete_beta(a, b, p)
        };
        out.push(apply_flow_shift(raw_t, shift));
    }
    out.push(0.0);
    out
}

/// `RES4LYF` `bong_tangent` arctangent flow schedule: concentrates step density smoothly
/// around structural onset and fine-detail convergence without hard linear-quadratic kinks.
pub fn flow_bong_tangent_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    if steps == 0 {
        return vec![0.0];
    }
    // Standard `bong_tangent` slope/pivot parameterization mapped onto `(0, 1]` + flow `shift`:
    const SLOPE: f64 = 4.5;
    let norm = (0.5 * SLOPE).atan();
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let u = (i as f64) / (steps as f64); // u in [0, (N-1)/N]
        let t = if i == 0 {
            1.0
        } else {
            (0.5 - (SLOPE * (u - 0.5)).atan() / (2.0 * norm)).clamp(1e-5, 1.0)
        };
        out.push(apply_flow_shift(t, shift));
    }
    out.push(0.0);
    out
}

/// ComfyUI `linear_quadratic` schedule (Mochi / LTX / Wan): first half linear, second half quadratic.
pub fn flow_linear_quadratic_sigmas(steps: usize, threshold_noise: f32, shift: f32) -> Vec<f32> {
    if steps == 0 {
        return vec![0.0];
    }
    if steps == 1 {
        return vec![apply_flow_shift(1.0, shift), 0.0];
    }
    let linear_steps = steps / 2;
    let thresh = (threshold_noise as f64).clamp(0.01, 0.99);
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..linear_steps {
        let t = 1.0 - (i as f64) * (1.0 - thresh) / (linear_steps.max(1) as f64);
        out.push(apply_flow_shift(t, shift));
    }
    let quad_steps = steps - linear_steps;
    let linear_end_slope = (1.0 - thresh) / (linear_steps.max(1) as f64);
    for i in 0..quad_steps {
        let rem = (quad_steps - i) as f64 / (quad_steps as f64);
        // Smooth C1 blend from `thresh` down toward `0`:
        let lin_part = thresh * rem;
        let quad_part = thresh * rem * rem;
        let w = (linear_end_slope * (quad_steps as f64) / thresh.max(1e-6)).clamp(0.0, 1.0);
        let t = (0.5 * (1.0 - w) * lin_part + (0.5 + 0.5 * w) * quad_part).clamp(1e-5, 1.0);
        out.push(apply_flow_shift(t, shift));
    }
    out.push(0.0);
    out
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

/// Exponential noise schedule (`sigma_max * (sigma_min / sigma_max)^(i / (steps - 1))`).
pub fn exponential_sigmas(steps: usize, sigma_min: f64, sigma_max: f64) -> Vec<f32> {
    if steps == 0 {
        return vec![0.0];
    }
    let lo = sigma_min.max(1e-5);
    let hi = sigma_max.max(lo);
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let u = if steps == 1 {
            0.0
        } else {
            (i as f64) / ((steps - 1) as f64)
        };
        out.push((hi * (lo / hi).powf(u)) as f32);
    }
    out.push(0.0);
    out
}

/// Unified scheduler selector across both `[0, 1]` shifted rectified-flow and `[sigma_min, sigma_max]` EDM models.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SchedulerKind {
    Simple,
    Normal,
    Karras,
    Exponential,
    SgmUniform,
    DdimUniform,
    LinearQuadratic,
    Beta { alpha: f64, beta: f64 },
    Beta57,
    BongTangent,
}

impl SchedulerKind {
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "simple" => Ok(Self::Simple),
            "normal" => Ok(Self::Normal),
            "karras" => Ok(Self::Karras),
            "exponential" => Ok(Self::Exponential),
            "sgm_uniform" => Ok(Self::SgmUniform),
            "ddim_uniform" => Ok(Self::DdimUniform),
            "linear_quadratic" => Ok(Self::LinearQuadratic),
            "beta" => Ok(Self::Beta {
                alpha: 0.6,
                beta: 0.6,
            }),
            "beta57" | "beta_57" => Ok(Self::Beta57),
            "bong_tangent" | "bongtangent" => Ok(Self::BongTangent),
            other => bail!(
                "Unknown scheduler `{other}` (expected simple|normal|karras|exponential|sgm_uniform|ddim_uniform|linear_quadratic|beta|beta57|bong_tangent)"
            ),
        }
    }

    pub fn build_flow_sigmas(self, steps: usize, shift: f32) -> Vec<f32> {
        match self {
            Self::Simple | Self::DdimUniform => flow_simple_scheduler_sigmas(steps, shift),
            Self::Normal | Self::SgmUniform => flow_normal_scheduler_sigmas(steps, shift),
            Self::Karras => {
                let raw = karras_sigmas(steps, 1.0 / (steps.max(2) as f64 * 4.0), 1.0, 7.0);
                let mut out: Vec<f32> = raw[..steps]
                    .iter()
                    .map(|&t| apply_flow_shift(t as f64, shift))
                    .collect();
                out.push(0.0);
                out
            }
            Self::Exponential => {
                let raw = exponential_sigmas(steps, 0.01, 1.0);
                let mut out: Vec<f32> = raw[..steps]
                    .iter()
                    .map(|&t| apply_flow_shift(t as f64, shift))
                    .collect();
                out.push(0.0);
                out
            }
            Self::LinearQuadratic => flow_linear_quadratic_sigmas(steps, 0.025, shift),
            Self::Beta { alpha, beta } => flow_beta_scheduler_sigmas(steps, shift, alpha, beta),
            Self::Beta57 => flow_beta_scheduler_sigmas(steps, shift, 0.5, 0.7),
            Self::BongTangent => flow_bong_tangent_sigmas(steps, shift),
        }
    }

    pub fn build_edm_sigmas(self, steps: usize, sigma_min: f64, sigma_max: f64) -> Vec<f32> {
        match self {
            Self::Karras => karras_sigmas(steps, sigma_min, sigma_max, 7.0),
            Self::Exponential => exponential_sigmas(steps, sigma_min, sigma_max),
            _ => {
                // Map flow `t in (0, 1]` onto log-sigma `[ln(sigma_min), ln(sigma_max)]`:
                let flow = self.build_flow_sigmas(steps, 1.0);
                let lmin = sigma_min.max(1e-4).ln();
                let lmax = sigma_max.max(sigma_min + 1e-4).ln();
                let mut out = Vec::with_capacity(flow.len());
                for &t in &flow[..flow.len().saturating_sub(1)] {
                    let ls = lmin + (t as f64) * (lmax - lmin);
                    out.push(ls.exp() as f32);
                }
                out.push(0.0);
                out
            }
        }
    }
}

// ============================================================================
// Exponential Integrator `phi_k` Functions & `bongmath` Flow/EDM Ancestral SDE
// ============================================================================

/// `phi_1(z) = (exp(z) - 1) / z` with 6th-order Taylor series near `z = 0`.
#[inline]
pub fn exp_phi1(z: f64) -> f64 {
    if z.abs() < 1e-4 {
        1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0)))
    } else {
        z.exp_m1() / z
    }
}

/// `phi_2(z) = (phi_1(z) - 1) / z` with Taylor series near `z = 0`.
#[inline]
pub fn exp_phi2(z: f64) -> f64 {
    if z.abs() < 1e-3 {
        0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z * (1.0 / 120.0 + z / 720.0)))
    } else {
        (exp_phi1(z) - 1.0) / z
    }
}

/// `phi_3(z) = (phi_2(z) - 1/2) / z` with Taylor series near `z = 0`.
#[inline]
pub fn exp_phi3(z: f64) -> f64 {
    if z.abs() < 1e-2 {
        (1.0 / 6.0) + z * (1.0 / 24.0 + z * (1.0 / 120.0 + z * (1.0 / 720.0 + z / 5040.0)))
    } else {
        (exp_phi2(z) - 0.5) / z
    }
}

/// Optional ancestral / `RES4LYF` `bongmath` SDE step & sub-stage noise options.
#[derive(Debug, Clone, Copy)]
pub struct SdeOptions {
    pub eta: f32,
    pub s_noise: f32,
    pub seed: u64,
    /// When `true` on multi-stage RK solvers (`Res2s`, `Res3s`), injects variance-matched sub-stage SDE noise too.
    pub sub_stage_noise: bool,
}

impl Default for SdeOptions {
    fn default() -> Self {
        Self {
            eta: 0.0,
            s_noise: 1.0,
            seed: 42,
            sub_stage_noise: false,
        }
    }
}

/// Computes `(sigma_down, alpha_state, noise_std)` for stepping `sigma_from -> sigma_to` with `eta`:
/// - For **Rectified Flow (`is_rectified_flow == true`, `sigma in [0, 1]`)**: uses exact `RES4LYF` `bongmath`
///   mean-and-variance-preserving decomposition `x(sigma_to) = alpha_state * x_det(sigma_down) + noise_std * z`
///   where `alpha_state = (1 - sigma_to) / (1 - sigma_down)` and `(alpha_state * sigma_down)^2 + noise_std^2 = sigma_to^2`,
///   preventing EDM-ancestral contrast burn!
/// - For **Classical EDM (`is_rectified_flow == false`)**: `alpha_state = 1.0` and `sigma_down^2 + noise_std^2 = sigma_to^2`.
#[inline]
pub fn compute_sde_step_params(
    sigma_from: f32,
    sigma_to: f32,
    eta: f32,
    is_rectified_flow: bool,
) -> (f32, f32, f32) {
    if eta <= 1e-7 || sigma_to <= 0.0 || sigma_from <= sigma_to {
        return (sigma_to, 1.0, 0.0);
    }
    let sf = sigma_from as f64;
    let st = sigma_to as f64;
    let e = (eta as f64).clamp(0.0, 1.0);
    let raw_up = (st * ((sf * sf - st * st).max(0.0) / (sf * sf).max(1e-12)).sqrt() * e)
        .min(st * 0.999);
    let s_down = (st * st - raw_up * raw_up).max(1e-12).sqrt();
    if is_rectified_flow {
        let alpha = ((1.0 - st) / (1.0 - s_down).max(1e-6)).max(0.0);
        let carried_noise = alpha * s_down;
        let s_up = (st * st - carried_noise * carried_noise).max(0.0).sqrt();
        (s_down as f32, alpha as f32, s_up as f32)
    } else {
        (s_down as f32, 1.0f32, raw_up as f32)
    }
}

// ============================================================================
// `MVEx` Causal & `2x2`-Patch-Exact Mask Pooling + Soft Differential Diffusion
// ============================================================================

/// Causal VAE temporal chunk scheme used when pooling pixel-space masks `[T_px, H_px, W_px]`
/// down to latent/token space without off-by-1..3 frame trilinear misalignment (`MaskVidExperiments`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CausalTemporalMaskRule {
    /// Identity 1:1 temporal frames (`T_lat == T_px`, e.g. 2D images or pre-pooled latent masks).
    Identity,
    /// `MiniMax-H3` `[1, 4, 4, 4, 4]` repeating 5-token chunk (`17` pixel frames per `5` latent frames).
    MiniMaxH3Chunk17To5,
    /// `Wan 2.1/2.2` `[1, 4, 4, ...]` causal VAE (`1` initial frame, then `4` pixel frames per latent frame).
    WanCausal4kPlus1,
    /// `LTX-2.5` `[1, 8, 8, ...]` causal VAE (`1` initial frame, then `8` pixel frames per latent frame).
    Ltx2Causal8kPlus1,
}

/// Pools a pixel- or latent-resolution `[in_t, in_h, in_w]` mask onto exact `(lat_t, lat_h, lat_w)`
/// respecting causal VAE frame boundaries AND snapping spatial energy cleanly across `patch_size x patch_size`
/// DiT token blocks (`patch_align_2x2` when `patch_size >= 2`).
pub fn pool_causal_patch_mask_3d(
    mask: &[f32],
    in_t: usize,
    in_h: usize,
    in_w: usize,
    lat_t: usize,
    lat_h: usize,
    lat_w: usize,
    rule: CausalTemporalMaskRule,
    patch_size: usize,
) -> Result<Vec<f32>> {
    if in_t == 0 || in_h == 0 || in_w == 0 || mask.len() != in_t * in_h * in_w {
        bail!(
            "pool_causal_patch_mask_3d: invalid input mask len {} for [{in_t}, {in_h}, {in_w}]",
            mask.len()
        );
    }
    if lat_t == 0 || lat_h == 0 || lat_w == 0 {
        bail!("pool_causal_patch_mask_3d: zero target latent shape [{lat_t}, {lat_h}, {lat_w}]");
    }

    let t_range_for = |lt: usize| -> (usize, usize) {
        if in_t == lat_t {
            return (lt, lt + 1);
        }
        match rule {
            CausalTemporalMaskRule::Identity => {
                let a = (lt * in_t) / lat_t;
                let b = (((lt + 1) * in_t) / lat_t).max(a + 1).min(in_t);
                (a.min(in_t - 1), b)
            }
            CausalTemporalMaskRule::MiniMaxH3Chunk17To5 => {
                // Chunk of 5 latent frames covers [0..1], [1..5], [5..9], [9..13], [13..17] (+ 17 * chunk)
                let chunk = lt / 5;
                let rem = lt % 5;
                let base = chunk * 17;
                let (rel_a, rel_b) = if rem == 0 {
                    (0, 1)
                } else {
                    (1 + (rem - 1) * 4, 1 + rem * 4)
                };
                let a = (base + rel_a).min(in_t - 1);
                let b = (base + rel_b).max(a + 1).min(in_t);
                (a, b)
            }
            CausalTemporalMaskRule::WanCausal4kPlus1 => {
                let (a, b) = if lt == 0 {
                    (0, 1)
                } else {
                    (1 + (lt - 1) * 4, 1 + lt * 4)
                };
                let a_c = a.min(in_t - 1);
                (a_c, b.max(a_c + 1).min(in_t))
            }
            CausalTemporalMaskRule::Ltx2Causal8kPlus1 => {
                let (a, b) = if lt == 0 {
                    (0, 1)
                } else {
                    (1 + (lt - 1) * 8, 1 + lt * 8)
                };
                let a_c = a.min(in_t - 1);
                (a_c, b.max(a_c + 1).min(in_t))
            }
        }
    };

    let mut out = vec![0.0f32; lat_t * lat_h * lat_w];
    for lt in 0..lat_t {
        let (ta, tb) = t_range_for(lt);
        for lh in 0..lat_h {
            let ha = (lh * in_h) / lat_h;
            let hb = (((lh + 1) * in_h) / lat_h).max(ha + 1).min(in_h);
            for lw in 0..lat_w {
                let wa = (lw * in_w) / lat_w;
                let wb = (((lw + 1) * in_w) / lat_w).max(wa + 1).min(in_w);
                let mut sum = 0.0f32;
                let mut cnt = 0usize;
                for ti in ta..tb {
                    for hi in ha..hb {
                        let row = (ti * in_h + hi) * in_w;
                        for wi in wa..wb {
                            sum += mask[row + wi];
                            cnt += 1;
                        }
                    }
                }
                out[(lt * lat_h + lh) * lat_w + lw] = (sum / (cnt.max(1) as f32)).clamp(0.0, 1.0);
            }
        }
    }

    // Optional 2x2 DiT token-patch coherence snap (`patch_size >= 2`): averages within aligned `p x p`
    // latent blocks when `lat_h` and `lat_w` are multiples of `patch_size` so all sub-channels of one
    // 2x2 DiT patch token agree on an exact mask value!
    if patch_size >= 2 && lat_h % patch_size == 0 && lat_w % patch_size == 0 {
        let ph = lat_h / patch_size;
        let pw = lat_w / patch_size;
        let area = (patch_size * patch_size) as f32;
        for lt in 0..lat_t {
            let plane_off = lt * lat_h * lat_w;
            for py in 0..ph {
                for px in 0..pw {
                    let mut s = 0.0f32;
                    for dy in 0..patch_size {
                        for dx in 0..patch_size {
                            s += out[plane_off + (py * patch_size + dy) * lat_w + (px * patch_size + dx)];
                        }
                    }
                    let avg = s / area;
                    for dy in 0..patch_size {
                        for dx in 0..patch_size {
                            out[plane_off + (py * patch_size + dy) * lat_w + (px * patch_size + dx)] = avg;
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Configuration for ComfyUI / `MVEx` Differential Diffusion (`softness == 0.0` = hard binary threshold;
/// `softness > 0.0` = smooth `C1` smoothstep feather ramp eliminating contour stair-step rings).
#[derive(Clone, Copy)]
pub struct DifferentialDiffusionConfig<'a> {
    pub softness: f32,
    pub orig_clean_primary: Option<&'a [f32]>,
    pub orig_clean_secondary: Option<&'a [f32]>,
}

impl<'a> Default for DifferentialDiffusionConfig<'a> {
    fn default() -> Self {
        Self {
            softness: 0.0,
            orig_clean_primary: None,
            orig_clean_secondary: None,
        }
    }
}

/// Evaluates Differential Diffusion mask weight `w in [0, 1]` for voxel strength `m in [0, 1]`
/// at step progress threshold `threshold in [0, 1]` (`(sigma_max - sigma_next) / sigma_max`).
#[inline]
pub fn eval_differential_mask_weight(m: f32, threshold: f32, softness: f32) -> f32 {
    if m >= 1.0 - 1e-6 {
        return 1.0;
    }
    if m <= 1e-6 {
        return 0.0;
    }
    if softness <= 1e-6 {
        return if m >= threshold { 1.0 } else { 0.0 };
    }
    let half = 0.5 * softness;
    let u = ((m - (threshold - half)) / softness).clamp(0.0, 1.0);
    // C1 cubic smoothstep `3u^2 - 2u^3`:
    u * u * (3.0 - 2.0 * u)
}

// ============================================================================
// Integrators, Progress Events & Multimodal `SecondaryStreamMapping`
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKind {
    Euler,
    Heun,
    ResMultistep,
    Res2m,
    Res2s,
    Res3s,
    Res3m,
    Deis2m,
    Deis3m,
    Dpmpp2m,
    Dpmpp2mSde,
    Dpmpp3mSde,
    UniPc,
    UniPcBh2,
}

impl SamplerKind {
    /// KSampler requests one extra interval for UniPC and drops the last
    /// nonzero sigma. Explicit schedules passed to the guider are already final.
    pub fn schedule(self, steps: usize, build: impl FnOnce(usize) -> Vec<f32>) -> Vec<f32> {
        if matches!(self, Self::UniPc | Self::UniPcBh2) {
            let mut sigmas = build(steps + 1);
            sigmas.remove(sigmas.len() - 2);
            sigmas
        } else {
            build(steps)
        }
    }

    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "euler" | "euler_ancestral" | "euler_a" => Ok(Self::Euler),
            "heun" => Ok(Self::Heun),
            "res_multistep" => Ok(Self::ResMultistep),
            "res_2m" | "res_multistep_ancestral" => Ok(Self::Res2m),
            "res_2s" | "2res" => Ok(Self::Res2s),
            "res_3s" => Ok(Self::Res3s),
            "res_3m" => Ok(Self::Res3m),
            "deis_2m" | "deis" => Ok(Self::Deis2m),
            "deis_3m" => Ok(Self::Deis3m),
            "dpmpp_2m" | "dpm++_2m" => Ok(Self::Dpmpp2m),
            "dpmpp_2m_sde" | "dpmpp_2m_sde_gpu" => Ok(Self::Dpmpp2mSde),
            "dpmpp_3m_sde" | "dpmpp_3m_sde_gpu" => Ok(Self::Dpmpp3mSde),
            "uni_pc" | "unipc" => Ok(Self::UniPc),
            "uni_pc_bh2" => Ok(Self::UniPcBh2),
            other => bail!(
                "Unknown sampler `{other}` (expected euler|euler_ancestral|heun|res_multistep|res_2m|res_2s|res_3s|res_3m|deis_2m|deis_3m|dpmpp_2m|dpmpp_2m_sde|dpmpp_3m_sde|uni_pc|uni_pc_bh2)"
            ),
        }
    }

    #[inline]
    pub fn default_sde_eta(name: &str) -> f32 {
        match name.trim().to_ascii_lowercase().as_str() {
            "euler_ancestral" | "euler_a" | "res_multistep_ancestral" | "dpmpp_2m_sde"
            | "dpmpp_2m_sde_gpu" | "dpmpp_3m_sde" | "dpmpp_3m_sde_gpu" => 1.0,
            _ => 0.0,
        }
    }

    #[inline]
    pub fn is_multi_stage_rk(self) -> bool {
        matches!(self, Self::Heun | Self::Res2s | Self::Res3s)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SamplerProgressEvent {
    pub step_idx: usize,
    pub total_steps: usize,
    pub sigma: f32,
    pub sigma_next: f32,
    pub percent: f32,
    pub step_elapsed_s: f64,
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

/// Universal Skip-Layer Guidance (`SLG`) schedule & block mask (`SD3.5`, `Wan`, `LTX`, `Flux`, `NextDiT`, etc.).
#[derive(Debug, Clone, Copy)]
pub struct SkipLayerGuidanceConfig {
    pub scale: f32,
    pub skip_block_mask: u128,
    pub sigma_start: f32,
    pub sigma_end: f32,
}

impl SkipLayerGuidanceConfig {
    pub fn from_blocks(scale: f32, blocks: &[usize], sigma_start: f32, sigma_end: f32) -> Self {
        let mut mask = 0u128;
        for &b in blocks {
            if b < 128 {
                mask |= 1u128 << b;
            }
        }
        Self {
            scale,
            skip_block_mask: mask,
            sigma_start,
            sigma_end,
        }
    }

    #[inline]
    pub fn is_active_at(&self, sigma: f32) -> bool {
        self.scale.abs() > 1e-6
            && self.skip_block_mask != 0
            && sigma >= self.sigma_end - 1e-6
            && sigma <= self.sigma_start + 1e-6
    }
}

/// Universal Perturbed-Attention Guidance (`PAG`) / `LTX-STG` (`out = V` identity self-attention on selected blocks).
#[derive(Debug, Clone, Copy)]
pub struct PerturbedAttentionGuidanceConfig {
    pub scale: f32,
    pub identity_self_attn_mask: u128,
    pub sigma_start: f32,
    pub sigma_end: f32,
}

impl PerturbedAttentionGuidanceConfig {
    pub fn from_blocks(scale: f32, blocks: &[usize], sigma_start: f32, sigma_end: f32) -> Self {
        let mut mask = 0u128;
        for &b in blocks {
            if b < 128 {
                mask |= 1u128 << b;
            }
        }
        Self {
            scale,
            identity_self_attn_mask: mask,
            sigma_start,
            sigma_end,
        }
    }

    #[inline]
    pub fn is_active_at(&self, sigma: f32) -> bool {
        self.scale.abs() > 1e-6
            && self.identity_self_attn_mask != 0
            && sigma >= self.sigma_end - 1e-6
            && sigma <= self.sigma_start + 1e-6
    }
}

/// Cross-Modality Guidance (`LTXVModalityGuidance`: skips `a2v_attn` & `v2a_attn` on decoupled branch).
#[derive(Debug, Clone, Copy)]
pub struct ModalityGuidanceConfig {
    pub scale: f32,
    pub sigma_start: f32,
    pub sigma_end: f32,
}

impl ModalityGuidanceConfig {
    #[inline]
    pub fn is_active_at(&self, sigma: f32) -> bool {
        (self.scale - 1.0).abs() > 1e-6
            && sigma >= self.sigma_end - 1e-6
            && sigma <= self.sigma_start + 1e-6
    }
}

/// Channel-major prefixes. The model sees the conditioned input at every evaluation,
/// while the solver receives the clean prediction in its own latent scale.
#[derive(Clone, Copy)]
pub struct FixedPrefix<'a> {
    pub primary_input: &'a [f32],
    pub primary_clean: &'a [f32],
    pub secondary_clean: &'a [f32],
    pub primary_lanes: usize,
    pub secondary_lanes: usize,
}

impl FixedPrefix<'_> {
    fn apply(
        &self,
        primary: &mut [f32],
        secondary: &mut [f32],
        model_input: bool,
        scale: f32,
    ) -> Result<()> {
        if self.primary_input.len() != self.primary_clean.len() {
            bail!("Conditioned and clean prefix lengths differ");
        }
        let source = if model_input {
            self.primary_input
        } else {
            self.primary_clean
        };
        for (dst, src, lanes, factor) in [
            (primary, source, self.primary_lanes, 1.0),
            (secondary, self.secondary_clean, self.secondary_lanes, scale),
        ] {
            if src.is_empty() {
                continue;
            }
            if lanes == 0 || dst.len() % lanes != 0 || src.len() % lanes != 0 || src.len() > dst.len()
            {
                bail!("Invalid fixed prefix geometry");
            }
            for (row, prefix) in dst
                .chunks_exact_mut(dst.len() / lanes)
                .zip(src.chunks_exact(src.len() / lanes))
            {
                for (out, value) in row.iter_mut().zip(prefix) {
                    *out = value * factor;
                }
            }
        }
        Ok(())
    }
}

/// ComfyUI / `dinkster-inference`-compatible `CFGGuider` driving any `DiffusionVelocityModel`.
pub struct CFGGuider<'a> {
    pub cfg_scale: f32,
    /// Optional separate CFG scale for the secondary/audio stream (`LTXVDualCFGGuider`, e.g. `video_cfg = 3.0, audio_cfg = 7.0`).
    pub secondary_cfg_scale: Option<f32>,
    /// Optional std-matching CFG Rescale (`0.0` = disabled; `0.7` = standard rescale).
    pub cfg_rescale: f32,
    pub slg: Option<SkipLayerGuidanceConfig>,
    pub pag_or_stg: Option<PerturbedAttentionGuidanceConfig>,
    pub modality_guidance: Option<ModalityGuidanceConfig>,
    /// Default seed/noise RNG mode (`SeedNoiseMode::ComfyCpuTorch` by default!).
    pub seed_mode: SeedNoiseMode,
    pub sampler: SamplerKind,
    pub attention_policy: dinkster_nn::AttentionPrecisionPolicy,
    pub attention_options: Option<dinkster_nn::AttentionOptions>,
    pub secondary_mapping: SecondaryStreamMapping,
    pub step_cache: Option<StepCacheConfig>,
    pub cache_shift_hint: f64,
    pub denoise_mask: Option<&'a [f32]>,
    pub secondary_denoise_mask: Option<&'a [f32]>,
    pub fixed_prefix: Option<FixedPrefix<'a>>,
    pub sde: Option<SdeOptions>,
    pub differential_diffusion: Option<DifferentialDiffusionConfig<'a>>,
    pub cancel_flag: Option<&'a AtomicBool>,
    pub progress_cb: Option<&'a (dyn Fn(SamplerProgressEvent) -> Result<()> + Send + Sync)>,
}

impl<'a> Default for CFGGuider<'a> {
    fn default() -> Self {
        Self {
            cfg_scale: 1.0,
            secondary_cfg_scale: None,
            cfg_rescale: 0.0,
            slg: None,
            pag_or_stg: None,
            modality_guidance: None,
            seed_mode: SeedNoiseMode::ComfyCpuTorch,
            sampler: SamplerKind::Euler,
            attention_policy: dinkster_nn::AttentionPrecisionPolicy::default(),
            attention_options: None,
            secondary_mapping: SecondaryStreamMapping::Identity,
            step_cache: None,
            cache_shift_hint: 1.0,
            denoise_mask: None,
            secondary_denoise_mask: None,
            fixed_prefix: None,
            sde: None,
            differential_diffusion: None,
            cancel_flag: None,
            progress_cb: None,
        }
    }
}

const RES2S_STAGES: [f64; 1] = [0.5];
const RES3S_STAGES: [f64; 2] = [1.0 / 3.0, 2.0 / 3.0];

fn res_stages<const N: usize>(sigma: f32, down: f32, stages: [f64; N]) -> (f64, [f32; N]) {
    let h = (-(down as f64).ln() + (sigma as f64).ln()).max(1e-8);
    (h, stages.map(|c| (sigma as f64 * (-c * h).exp()) as f32))
}

impl<'a> CFGGuider<'a> {
    /// Additional model evaluations for precomputing timestep embeddings. These
    /// do not advance the scheduler, window plan or progress counter.
    pub fn substep_sigmas(&self, sigmas: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        if !matches!(self.sampler, SamplerKind::Res2s | SamplerKind::Res3s) {
            return out;
        }
        let eta = self.sde.unwrap_or_default().eta;
        for pair in sigmas.windows(2) {
            let (sigma, next) = (pair[0], pair[1]);
            if next == 0.0 {
                continue;
            }
            let (down, _, _) = compute_sde_step_params(sigma, next, eta, sigmas[0] <= 1.0001);
            if self.sampler == SamplerKind::Res2s {
                out.extend(res_stages(sigma, down, RES2S_STAGES).1);
            } else {
                out.extend(res_stages(sigma, down, RES3S_STAGES).1);
            }
        }
        out
    }

    pub fn with_attention_policy(
        mut self,
        policy: dinkster_nn::AttentionPrecisionPolicy,
    ) -> Self {
        self.attention_policy = policy;
        self
    }

    pub fn with_attention_options(mut self, options: dinkster_nn::AttentionOptions) -> Self {
        self.attention_policy = options.policy;
        self.attention_options = Some(options);
        self
    }

    #[inline]
    pub fn resolved_attention_options(&self) -> dinkster_nn::AttentionOptions {
        match self.attention_options {
            Some(mut opts) => {
                opts.policy = self.attention_policy;
                opts
            }
            None => dinkster_nn::AttentionOptions::from_policy(self.attention_policy),
        }
    }

    pub fn clone_with_cfg_scale(&self, cfg_scale: f32) -> Self {
        Self {
            cfg_scale,
            secondary_cfg_scale: self.secondary_cfg_scale,
            cfg_rescale: self.cfg_rescale,
            slg: self.slg,
            pag_or_stg: self.pag_or_stg,
            modality_guidance: self.modality_guidance,
            seed_mode: self.seed_mode,
            sampler: self.sampler,
            attention_policy: self.attention_policy,
            attention_options: self.attention_options,
            secondary_mapping: self.secondary_mapping,
            step_cache: self.step_cache.clone(),
            cache_shift_hint: self.cache_shift_hint,
            denoise_mask: self.denoise_mask,
            secondary_denoise_mask: self.secondary_denoise_mask,
            fixed_prefix: self.fixed_prefix,
            sde: self.sde,
            differential_diffusion: self.differential_diffusion,
            cancel_flag: self.cancel_flag,
            progress_cb: self.progress_cb,
        }
    }

    #[inline(always)]
    fn check_cancel(&self) -> Result<()> {
        if let Some(flag) = self.cancel_flag {
            if flag.load(Ordering::Relaxed) {
                return Err(RequestCancelledError.into());
            }
        }
        Ok(())
    }

    fn apply_masks(
        &self,
        vel_p: &mut [f32],
        vel_s: &mut [f32],
        geo: &LatentGeometry,
        diff_threshold_opt: Option<(f32, f32)>,
    ) {
        if let Some(dm) = self.denoise_mask {
            let plane = geo.vid_f * geo.vid_h * geo.vid_w;
            if dm.len() == plane && vel_p.len() == geo.primary_channels * plane {
                if let Some((thresh, softness)) = diff_threshold_opt {
                    for p in 0..plane {
                        let w = eval_differential_mask_weight(dm[p], thresh, softness);
                        for c in 0..geo.primary_channels {
                            vel_p[c * plane + p] *= w;
                        }
                    }
                } else {
                    for c in 0..geo.primary_channels {
                        for p in 0..plane {
                            vel_p[c * plane + p] *= dm[p];
                        }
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

    fn apply_differential_clean_blend(
        &self,
        x_v: &mut [f32],
        x_a: &mut [f32],
        init_scaled_v: &[f32],
        init_scaled_a: &[f32],
        sigma0: f32,
        sigma_target: f32,
        sigma_max: f32,
        is_rectified_flow: bool,
        geo: &LatentGeometry,
    ) {
        let Some(dd) = self.differential_diffusion else {
            return;
        };
        let thresh = ((sigma_max - sigma_target) / sigma_max.max(1e-6)).clamp(0.0, 1.0);
        if let (Some(orig_p), Some(dm)) = (dd.orig_clean_primary, self.denoise_mask) {
            let plane = geo.vid_f * geo.vid_h * geo.vid_w;
            if dm.len() == plane
                && orig_p.len() == x_v.len()
                && init_scaled_v.len() == x_v.len()
                && x_v.len() == geo.primary_channels * plane
            {
                let inv_s0 = 1.0 / sigma0.max(1e-6);
                for p in 0..plane {
                    let w = eval_differential_mask_weight(dm[p], thresh, dd.softness);
                    if w < 1.0 - 1e-6 {
                        for c in 0..geo.primary_channels {
                            let idx = c * plane + p;
                            let eps = init_scaled_v[idx] * inv_s0;
                            let ref_at_target = if is_rectified_flow {
                                (1.0 - sigma_target) * orig_p[idx] + sigma_target * eps
                            } else {
                                orig_p[idx] + sigma_target * eps
                            };
                            x_v[idx] = w * x_v[idx] + (1.0 - w) * ref_at_target;
                        }
                    }
                }
            }
        }
        if let (Some(orig_s), Some(adm)) = (dd.orig_clean_secondary, self.secondary_denoise_mask) {
            if orig_s.len() == x_a.len() && init_scaled_a.len() == x_a.len() && adm.len() == geo.aud_t && geo.aud_t > 0 {
                let outer = x_a.len() / geo.aud_t;
                let inv_s0 = 1.0 / sigma0.max(1e-6);
                for t in 0..geo.aud_t {
                    let w = eval_differential_mask_weight(adm[t], thresh, dd.softness);
                    if w < 1.0 - 1e-6 {
                        for c in 0..outer {
                            let idx = c * geo.aud_t + t;
                            let eps = init_scaled_a[idx] * inv_s0;
                            let ref_at_target = if is_rectified_flow {
                                (1.0 - sigma_target) * orig_s[idx] + sigma_target * eps
                            } else {
                                orig_s[idx] + sigma_target * eps
                            };
                            x_a[idx] = w * x_a[idx] + (1.0 - w) * ref_at_target;
                        }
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
        self.check_cancel()?;
        let mut inputs;
        let (x_p, x_s_in) = if let Some(prefix) = self.fixed_prefix {
            inputs = (x_p.to_vec(), x_s_in.to_vec());
            prefix.apply(&mut inputs.0, &mut inputs.1, true, 1.0)?;
            (inputs.0.as_slice(), inputs.1.as_slice())
        } else {
            (x_p, x_s_in)
        };
        let (cond_p, cond_s) = model.forward_step_velocity(x_p, x_s_in, sigma, step_idx, positive)?;
        let mut vp = cond_p.clone();
        let mut vs = cond_s.clone();

        let wp = self.cfg_scale;
        let ws = self.secondary_cfg_scale.unwrap_or(self.cfg_scale);
        if let Some(neg) = negative {
            if (wp - 1.0).abs() > 1e-6 || (!vs.is_empty() && (ws - 1.0).abs() > 1e-6) {
                self.check_cancel()?;
                let (un_p, un_s) = model.forward_step_velocity(x_p, x_s_in, sigma, step_idx, neg)?;
                for (c, &u) in vp.iter_mut().zip(un_p.iter()) {
                    *c = u + wp * (*c - u);
                }
                for (c, &u) in vs.iter_mut().zip(un_s.iter()) {
                    *c = u + ws * (*c - u);
                }
            }
        }

        // Universal Skip-Layer Guidance (`SLG`)
        if let Some(slg) = self.slg {
            if slg.is_active_at(sigma) {
                self.check_cancel()?;
                let _g = dinkster_nn::runtime_ext::GuidancePerturbationGuard::new(
                    dinkster_nn::runtime_ext::GuidancePerturbation {
                        skip_block_mask: slg.skip_block_mask,
                        identity_self_attn_mask: 0,
                        skip_cross_modality_attn: false,
                    },
                );
                let (slg_p, slg_s) =
                    model.forward_step_velocity(x_p, x_s_in, sigma, step_idx, positive)?;
                for (dst, (&cp, &sp)) in vp.iter_mut().zip(cond_p.iter().zip(slg_p.iter())) {
                    *dst += slg.scale * (cp - sp);
                }
                for (dst, (&cs, &ss)) in vs.iter_mut().zip(cond_s.iter().zip(slg_s.iter())) {
                    *dst += slg.scale * (cs - ss);
                }
            }
        }

        // Universal Perturbed-Attention Guidance (`PAG`) / `LTX-STG` (`out = V` on selected self-attn blocks)
        if let Some(pag) = self.pag_or_stg {
            if pag.is_active_at(sigma) {
                self.check_cancel()?;
                let _g = dinkster_nn::runtime_ext::GuidancePerturbationGuard::new(
                    dinkster_nn::runtime_ext::GuidancePerturbation {
                        skip_block_mask: 0,
                        identity_self_attn_mask: pag.identity_self_attn_mask,
                        skip_cross_modality_attn: false,
                    },
                );
                let (pt_p, pt_s) =
                    model.forward_step_velocity(x_p, x_s_in, sigma, step_idx, positive)?;
                for (dst, (&cp, &pp)) in vp.iter_mut().zip(cond_p.iter().zip(pt_p.iter())) {
                    *dst += pag.scale * (cp - pp);
                }
                for (dst, (&cs, &ps)) in vs.iter_mut().zip(cond_s.iter().zip(pt_s.iter())) {
                    *dst += pag.scale * (cs - ps);
                }
            }
        }

        // Cross-Modality Guidance (`LTXVModalityGuidance`: skips `a2v_attn` & `v2a_attn`)
        if let Some(mg) = self.modality_guidance {
            if mg.is_active_at(sigma) {
                self.check_cancel()?;
                let _g = dinkster_nn::runtime_ext::GuidancePerturbationGuard::new(
                    dinkster_nn::runtime_ext::GuidancePerturbation {
                        skip_block_mask: 0,
                        identity_self_attn_mask: 0,
                        skip_cross_modality_attn: true,
                    },
                );
                let (dc_p, dc_s) =
                    model.forward_step_velocity(x_p, x_s_in, sigma, step_idx, positive)?;
                let w_mod = mg.scale - 1.0;
                for (dst, (&cp, &dp)) in vp.iter_mut().zip(cond_p.iter().zip(dc_p.iter())) {
                    *dst += w_mod * (cp - dp);
                }
                for (dst, (&cs, &ds)) in vs.iter_mut().zip(cond_s.iter().zip(dc_s.iter())) {
                    *dst += w_mod * (cs - ds);
                }
            }
        }

        // Optional CFG Rescale (`rescale > 0.0` on denoised `x - sigma * v` std)
        if self.cfg_rescale > 1e-6 && sigma > 1e-6 {
            let rescale_stream = |x: &[f32], cond_v: &[f32], gui_v: &mut [f32], r: f32| {
                if x.len() < 2 || x.len() != cond_v.len() || x.len() != gui_v.len() {
                    return;
                }
                let n = x.len() as f64;
                let mut m_c = 0.0f64;
                let mut m_g = 0.0f64;
                for i in 0..x.len() {
                    m_c += (x[i] - sigma * cond_v[i]) as f64;
                    m_g += (x[i] - sigma * gui_v[i]) as f64;
                }
                m_c /= n;
                m_g /= n;
                let mut var_c = 0.0f64;
                let mut var_g = 0.0f64;
                for i in 0..x.len() {
                    let dc = ((x[i] - sigma * cond_v[i]) as f64) - m_c;
                    let dg = ((x[i] - sigma * gui_v[i]) as f64) - m_g;
                    var_c += dc * dc;
                    var_g += dg * dg;
                }
                let std_c = (var_c / (n - 1.0)).sqrt();
                let std_g = (var_g / (n - 1.0)).sqrt();
                if std_g > 1e-8 {
                    let factor = (std_c / std_g) as f32;
                    let inv_s = 1.0f32 / sigma;
                    for i in 0..x.len() {
                        let den = x[i] - sigma * gui_v[i];
                        let den_rescaled = r * (den * factor) + (1.0 - r) * den;
                        gui_v[i] = (x[i] - den_rescaled) * inv_s;
                    }
                }
            };
            rescale_stream(x_p, &cond_p, &mut vp, self.cfg_rescale);
            rescale_stream(x_s_in, &cond_s, &mut vs, self.cfg_rescale);
        }

        self.check_cancel()?;
        Ok((vp, vs))
    }

    /// Evaluates `(den_v, den_a)` at any step or sub-stage `sigma_eval`, handling `ShiftedCarry`
    /// audio time-shifting and velocity/differential masks uniformly across primary & sub-stages.
    #[allow(clippy::too_many_arguments)]
    fn eval_substage_denoised<'c, M: DiffusionVelocityModel>(
        &self,
        model: &mut M,
        x_v: &[f32],
        x_a: &[f32],
        sigma_eval: f32,
        step_idx: usize,
        positive: &M::Cond<'c>,
        negative: Option<&M::Cond<'c>>,
        geo: &LatentGeometry,
        diff_vel_thresh: Option<(f32, f32)>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let (sec_in, c_mul_opt): (Vec<f32>, Option<(f32, f32)>) = match self.secondary_mapping {
            SecondaryStreamMapping::Identity => (x_a.to_vec(), None),
            SecondaryStreamMapping::ShiftedCarry {
                primary_shift,
                secondary_shift,
                latent_scale,
            } => {
                let s_clamped = sigma_eval.max(1e-6);
                let sa = time_shift_sigma(s_clamped, primary_shift, secondary_shift);
                let carry = sa / s_clamped;
                let carried: Vec<f32> = x_a.iter().map(|&a| a * carry).collect();
                let c_mul = 1.0 + (latent_scale - 1.0) * sa;
                (carried, Some((latent_scale, c_mul)))
            }
        };
        let (mut vel_v, mut vel_a_raw) = self.eval_cfg_velocity(
            model,
            x_v,
            &sec_in,
            sigma_eval,
            step_idx,
            positive,
            negative,
        )?;
        self.apply_masks(&mut vel_v, &mut vel_a_raw, geo, diff_vel_thresh);
        let dv: Vec<f32> = x_v
            .iter()
            .zip(vel_v.iter())
            .map(|(&x, &v)| x - sigma_eval * v)
            .collect();
        let da: Vec<f32> = if let Some((lat_sc, c_mul)) = c_mul_opt {
            x_a.iter()
                .enumerate()
                .map(|(i, &xa)| {
                    let va = (1.0 - lat_sc) * sec_in[i] + c_mul * vel_a_raw[i];
                    xa - sigma_eval * va
                })
                .collect()
        } else {
            x_a.iter()
                .zip(vel_a_raw.iter())
                .map(|(&x, &v)| x - sigma_eval * v)
                .collect()
        };
        self.restore_prediction(dv, da)
    }

    fn restore_prediction(&self, mut video: Vec<f32>, mut audio: Vec<f32>) -> Result<(Vec<f32>, Vec<f32>)> {
        if let Some(prefix) = self.fixed_prefix {
            let scale = match self.secondary_mapping {
                SecondaryStreamMapping::ShiftedCarry { latent_scale, .. } => latent_scale,
                SecondaryStreamMapping::Identity => 1.0,
            };
            prefix.apply(&mut video, &mut audio, false, scale)?;
        }
        Ok((video, audio))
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
        self.sample_from_state(model, positive, negative, init_v, init_a, sigmas, geo, 0, None)
    }

    fn finish_latents(&self, video: &mut [f32], audio: &mut [f32], sigmas: &[f32]) -> Result<()> {
        // ComfyUI's UniPC replaces zero in the schedule before the flow model
        // applies inverse_noise_scaling. Keep the caller's schedule intact.
        if matches!(self.sampler, SamplerKind::UniPc | SamplerKind::UniPcBh2)
            && sigmas[0] <= 1.0001 && sigmas.last() == Some(&0.0)
        {
            for x in video.iter_mut().chain(audio.iter_mut()) {
                *x /= 1.0 - unipc::TERMINAL_SIGMA;
            }
        }
        if let SecondaryStreamMapping::ShiftedCarry { latent_scale, .. } = self.secondary_mapping {
            for a in audio.iter_mut() {
                *a /= latent_scale;
            }
        }
        if let Some(prefix) = self.fixed_prefix {
            prefix.apply(video, audio, false, 1.0)?;
        }
        Ok(())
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
        mut warmup_prediction: Option<&mut (Vec<f32>, Vec<f32>)>,
    ) -> Result<GuiderSampleResult> {
        if sigmas.len() < 2 {
            bail!("sigmas schedule must have at least 2 entries");
        }
        self.check_cancel()?;
        let steps = sigmas.len() - 1;
        let sigma0 = sigmas[0];
        let is_rectified_flow = sigma0 <= 1.0001;

        let init_scaled_v = if self
            .differential_diffusion
            .and_then(|d| d.orig_clean_primary)
            .is_some()
        {
            x_v.clone()
        } else {
            Vec::new()
        };
        let init_scaled_a = if self
            .differential_diffusion
            .and_then(|d| d.orig_clean_secondary)
            .is_some()
        {
            x_a.clone()
        } else {
            Vec::new()
        };

        let sde_cfg = self.sde.unwrap_or_else(|| {
            if matches!(self.sampler, SamplerKind::Dpmpp2mSde | SamplerKind::Dpmpp3mSde) {
                SdeOptions {
                    eta: 1.0,
                    s_noise: 1.0,
                    seed: 42,
                    sub_stage_noise: false,
                }
            } else {
                SdeOptions::default()
            }
        });
        enum SdeNoiseSource {
            ComfyCpuTorch(TorchCpuGenerator),
            FastScalar(SamplerMt19937),
        }
        impl SdeNoiseSource {
            fn fill_normal(&mut self, dst: &mut [f32]) {
                match self {
                    Self::ComfyCpuTorch(g) => g.fill_randn_f32(dst),
                    Self::FastScalar(g) => g.fill_normal(dst),
                }
            }
        }
        let mut sde_rng = (sde_cfg.eta > 1e-7 && sde_cfg.s_noise > 1e-7).then(|| {
            match self.seed_mode {
                SeedNoiseMode::ComfyCpuTorch => {
                    SdeNoiseSource::ComfyCpuTorch(TorchCpuGenerator::manual_seed(sde_cfg.seed))
                }
                SeedNoiseMode::GpuPhilox => {
                    SdeNoiseSource::FastScalar(SamplerMt19937::new(sde_cfg.seed))
                }
            }
        });
        let mut sde_buf_v: Vec<f32> = Vec::new();
        let mut sde_buf_a: Vec<f32> = Vec::new();

        let apply_sde_kick = |xv: &mut [f32],
                              xa: &mut [f32],
                              alpha_state: f32,
                              s_up: f32,
                              rng_opt: &mut Option<SdeNoiseSource>,
                              bv: &mut Vec<f32>,
                              ba: &mut Vec<f32>| {
            if (alpha_state - 1.0).abs() > 1e-7 {
                for v in xv.iter_mut() {
                    *v *= alpha_state;
                }
                for a in xa.iter_mut() {
                    *a *= alpha_state;
                }
            }
            if s_up > 1e-8 && sde_cfg.s_noise > 1e-8 {
                if let Some(ref mut rng) = rng_opt {
                    let scale = s_up * sde_cfg.s_noise;
                    if !xv.is_empty() {
                        bv.resize(xv.len(), 0.0);
                        rng.fill_normal(bv);
                        for (v, &z) in xv.iter_mut().zip(bv.iter()) {
                            *v += scale * z;
                        }
                    }
                    if !xa.is_empty() {
                        ba.resize(xa.len(), 0.0);
                        rng.fill_normal(ba);
                        for (a, &z) in xa.iter_mut().zip(ba.iter()) {
                            *a += scale * z;
                        }
                    }
                }
            }
        };

        // Disable StepCache skip on multi-stage RK (`Res2s`, `Res3s`, `Heun`) sub-stage drift only if needed,
        // while keeping primary-stage EasyCache/LazyCache active cleanly:
        let mut step_cache_rt = self
            .step_cache
            .as_ref()
            .map(|cfg| StepCacheRuntime::new_with_sigmas(cfg.clone(), self.cache_shift_hint, steps, sigmas));

        let mut step0_v = Vec::new();
        let mut step0_a = Vec::new();
        // Multistep history buffers (`n-1` and `n-2`):
        let mut hist1_den_v: Option<Vec<f32>> = None;
        let mut hist1_den_a: Option<Vec<f32>> = None;
        let mut hist1_sigma: f32 = 0.0;
        let mut hist1_sigma_down: f32 = 0.0;
        let mut hist2_den_v: Option<Vec<f32>> = None;
        let mut hist2_den_a: Option<Vec<f32>> = None;
        let mut hist2_sigma: f32 = 0.0;
        // DEIS velocity history (`v = (x - den) / sigma`):
        let mut hist1_vel_v: Option<Vec<f32>> = None;
        let mut hist1_vel_a: Option<Vec<f32>> = None;
        let mut hist2_vel_v: Option<Vec<f32>> = None;
        let mut hist2_vel_a: Option<Vec<f32>> = None;
        let mut unipc_v = unipc::Stream::default();
        let mut unipc_a = unipc::Stream::default();

        let mut step_times_s = Vec::with_capacity(steps);
        let t_samp0 = Instant::now();

        for step_idx in 0..steps {
            self.check_cancel()?;
            let _attn_step_guard = dinkster_nn::AttentionStepGuard::with_options(
                self.resolved_attention_options(),
                step_idx + step_idx_offset,
                steps + step_idx_offset,
            );
            let ts0 = Instant::now();
            let sigma = sigmas[step_idx];
            let sigma_next = sigmas[step_idx + 1];
            lane_trace::write("x", step_idx + step_idx_offset, sigma, sigma_next, &x_v, &x_a);

            // When DifferentialDiffusion runs without `orig_clean_primary` (pure velocity-masking mode),
            // apply the smoothstep per-step mask ramp directly to `apply_masks`.
            let diff_vel_thresh = match self.differential_diffusion {
                Some(dd) if dd.orig_clean_primary.is_none() => {
                    let th = ((sigma0 - sigma_next) / sigma0.max(1e-6)).clamp(0.0, 1.0);
                    Some((th, dd.softness))
                }
                _ => None,
            };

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

            let edm_c_in = if is_rectified_flow {
                1.0f32
            } else {
                1.0f32 / (1.0f32 + sigma * sigma).sqrt()
            };
            let cache_xv_owned: Option<Vec<f32>> = if is_rectified_flow || step_cache_rt.is_none() {
                None
            } else {
                Some(x_v.iter().map(|&v| v * edm_c_in).collect())
            };
            let cache_xv: &[f32] = cache_xv_owned.as_deref().unwrap_or(&x_v);

            let mut lazy_pend = None;
            let mut cached_den = None;
            if let Some(ref mut crt) = step_cache_rt {
                if crt.kind() == StepCacheKind::LazyCache {
                    let sub_f = self.step_cache.as_ref().unwrap().subsample_factor;
                    let x_sub = StepCacheRuntime::subsample_packed_flat(cache_xv, &x_a, sub_f);
                    match crt.check_skip_or_prepare(step_idx, sigma, cache_xv, &x_a, &x_sub) {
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
                            cache_xv,
                            geo.primary_channels,
                            geo.vid_f,
                            geo.vid_h,
                            geo.vid_w,
                            sub_f,
                        );
                        match crt.check_skip_or_prepare(step_idx, sigma, cache_xv, &sec_in, &x_sub) {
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
                    if let (Some(ref mut crt), Some((pend, x_sub))) = (&mut step_cache_rt, easy_pend)
                    {
                        let sub_f = self.step_cache.as_ref().unwrap().subsample_factor;
                        let out_sub = StepCacheRuntime::subsample_spatial_5d(
                            &vv,
                            geo.primary_channels,
                            geo.vid_f,
                            geo.vid_h,
                            geo.vid_w,
                            sub_f,
                        );
                        crt.observe_step_output(
                            sigma, pend, cache_xv, &sec_in, x_sub, &vv, &va, out_sub,
                        );
                    }
                    (vv, va)
                };

                self.apply_masks(&mut vel_v, &mut vel_a_raw, geo, diff_vel_thresh);

                let dv: Vec<f32> = x_v
                    .iter()
                    .zip(vel_v.iter())
                    .map(|(&x, &v)| x - sigma * v)
                    .collect();
                let da: Vec<f32> = if let Some((lat_sc, c_mul)) = c_mul_opt {
                    x_a.iter()
                        .enumerate()
                        .map(|(i, &xa)| {
                            let va = (1.0 - lat_sc) * sec_in[i] + c_mul * vel_a_raw[i];
                            xa - sigma * va
                        })
                        .collect()
                } else {
                    x_a.iter()
                        .zip(vel_a_raw.iter())
                        .map(|(&x, &v)| x - sigma * v)
                        .collect()
                };
                self.restore_prediction(dv, da)?
            };

            if let (Some(ref mut crt), Some((pend, x_sub))) = (&mut step_cache_rt, lazy_pend) {
                let sub_f = self.step_cache.as_ref().unwrap().subsample_factor;
                let out_sub = StepCacheRuntime::subsample_packed_flat(&den_v, &den_a, sub_f);
                crt.observe_step_output(sigma, pend, cache_xv, &x_a, x_sub, &den_v, &den_a, out_sub);
            }

            lane_trace::write("denoised", step_idx + step_idx_offset, sigma, sigma_next, &den_v, &den_a);
            // Lane-only: beside this step, the same model at the same sigma and conditioning
            // on a recorded state, then once more on this run's own state. Neither result is
            // used by the solver.
            if let Some((r_v, r_a)) = lane_trace::replay_state(step_idx + step_idx_offset, x_v.len(), x_a.len()) {
                let at = step_idx + step_idx_offset;
                let (p_v, p_a) = self.eval_substage_denoised(
                    model, &r_v, &r_a, sigma, at, positive, negative, geo, diff_vel_thresh,
                )?;
                lane_trace::write("replay_in", at, sigma, sigma_next, &r_v, &r_a);
                lane_trace::write("replay", at, sigma, sigma_next, &p_v, &p_a);
                let (s_v, s_a) = self.eval_substage_denoised(
                    model, &x_v, &x_a, sigma, at, positive, negative, geo, diff_vel_thresh,
                )?;
                lane_trace::write("repeat", at, sigma, sigma_next, &s_v, &s_a);
            }
            if step_idx == 0 {
                step0_v = den_v.clone();
                step0_a = den_a.clone();
            }
            // The next window uses the last clean prediction. The solver state alone
            // cannot recover it after several steps with different predictions.
            if step_idx + 1 == steps {
                if let Some(last) = warmup_prediction.as_deref_mut() {
                    last.0.clone_from(&den_v);
                    last.1.clone_from(&den_a);
                }
            }

            let push_den_history = |d_v: Vec<f32>,
                                    d_a: Vec<f32>,
                                    s_curr: f32,
                                    s_down: f32,
                                    h1_v: &mut Option<Vec<f32>>,
                                    h1_a: &mut Option<Vec<f32>>,
                                    h1_s: &mut f32,
                                    h1_sd: &mut f32,
                                    h2_v: &mut Option<Vec<f32>>,
                                    h2_a: &mut Option<Vec<f32>>,
                                    h2_s: &mut f32| {
                *h2_v = h1_v.take();
                *h2_a = h1_a.take();
                *h2_s = *h1_s;
                *h1_v = Some(d_v);
                *h1_a = Some(d_a);
                *h1_s = s_curr;
                *h1_sd = s_down;
            };

            match self.sampler {
                SamplerKind::Euler => {
                    let (s_down, alpha_st, s_up) =
                        compute_sde_step_params(sigma, sigma_next, sde_cfg.eta, is_rectified_flow);
                    let dt = s_down - sigma;
                    let inv_s = 1.0 / sigma.max(1e-6);
                    for i in 0..x_v.len() {
                        x_v[i] += (x_v[i] - den_v[i]) * inv_s * dt;
                    }
                    for i in 0..x_a.len() {
                        x_a[i] += (x_a[i] - den_a[i]) * inv_s * dt;
                    }
                    apply_sde_kick(
                        &mut x_v,
                        &mut x_a,
                        alpha_st,
                        s_up,
                        &mut sde_rng,
                        &mut sde_buf_v,
                        &mut sde_buf_a,
                    );
                }
                SamplerKind::Heun => {
                    let dt = sigma_next - sigma;
                    let inv_s = 1.0 / sigma.max(1e-6);
                    let d1_v: Vec<f32> = x_v
                        .iter()
                        .zip(den_v.iter())
                        .map(|(&x, &d)| (x - d) * inv_s)
                        .collect();
                    let d1_a: Vec<f32> = x_a
                        .iter()
                        .zip(den_a.iter())
                        .map(|(&x, &d)| (x - d) * inv_s)
                        .collect();
                    if sigma_next == 0.0 {
                        for i in 0..x_v.len() {
                            x_v[i] += d1_v[i] * dt;
                        }
                        for i in 0..x_a.len() {
                            x_a[i] += d1_a[i] * dt;
                        }
                    } else {
                        let xv_2: Vec<f32> = x_v
                            .iter()
                            .zip(d1_v.iter())
                            .map(|(&x, &d)| x + d * dt)
                            .collect();
                        let xa_2: Vec<f32> = x_a
                            .iter()
                            .zip(d1_a.iter())
                            .map(|(&x, &d)| x + d * dt)
                            .collect();
                        let (den2_v, den2_a) = self.eval_substage_denoised(
                            model,
                            &xv_2,
                            &xa_2,
                            sigma_next,
                            step_idx + step_idx_offset,
                            positive,
                            negative,
                            geo,
                            diff_vel_thresh,
                        )?;
                        let inv_sn = 1.0 / sigma_next.max(1e-6);
                        for i in 0..x_v.len() {
                            let d2 = (xv_2[i] - den2_v[i]) * inv_sn;
                            x_v[i] += 0.5 * (d1_v[i] + d2) * dt;
                        }
                        for i in 0..x_a.len() {
                            let d2 = (xa_2[i] - den2_a[i]) * inv_sn;
                            x_a[i] += 0.5 * (d1_a[i] + d2) * dt;
                        }
                    }
                }
                SamplerKind::Res2s => {
                    // `RES4LYF` 2-Stage Explicit Runge-Kutta Exponential Integrator (`c2 = 0.5`):
                    if sigma_next == 0.0 {
                        x_v = den_v;
                        x_a = den_a;
                    } else {
                        let (s_down, alpha_st, s_up) = compute_sde_step_params(
                            sigma,
                            sigma_next,
                            sde_cfg.eta,
                            is_rectified_flow,
                        );
                        let t = -(sigma as f64).ln();
                        let [c2] = RES2S_STAGES;
                        let (h, [sigma_mid_target]) = res_stages(sigma, s_down, RES2S_STAGES);
                        let (s_mid_down, alpha_mid, s_mid_up) = if sde_cfg.sub_stage_noise {
                            compute_sde_step_params(
                                sigma,
                                sigma_mid_target,
                                sde_cfg.eta,
                                is_rectified_flow,
                            )
                        } else {
                            (sigma_mid_target, 1.0, 0.0)
                        };
                        let h_mid = (-(s_mid_down as f64).ln() - t).max(1e-8);
                        let e_mid = (-h_mid).exp() as f32;
                        let w_mid = (h_mid * exp_phi1(-h_mid)) as f32;
                        let mut xv_2: Vec<f32> = x_v
                            .iter()
                            .zip(den_v.iter())
                            .map(|(&x, &d)| e_mid * x + w_mid * d)
                            .collect();
                        let mut xa_2: Vec<f32> = x_a
                            .iter()
                            .zip(den_a.iter())
                            .map(|(&x, &d)| e_mid * x + w_mid * d)
                            .collect();
                        apply_sde_kick(
                            &mut xv_2,
                            &mut xa_2,
                            alpha_mid,
                            s_mid_up,
                            &mut sde_rng,
                            &mut sde_buf_v,
                            &mut sde_buf_a,
                        );

                        let (den2_v, den2_a) = self.eval_substage_denoised(
                            model,
                            &xv_2,
                            &xa_2,
                            sigma_mid_target,
                            step_idx + step_idx_offset,
                            positive,
                            negative,
                            geo,
                            diff_vel_thresh,
                        )?;

                        let p1 = exp_phi1(-h);
                        let p2 = exp_phi2(-h);
                        let b2 = p2 / c2;
                        let b1 = p1 - b2;
                        let e_h = (-h).exp() as f32;
                        let w1 = (h * b1) as f32;
                        let w2 = (h * b2) as f32;
                        for i in 0..x_v.len() {
                            x_v[i] = e_h * x_v[i] + w1 * den_v[i] + w2 * den2_v[i];
                        }
                        for i in 0..x_a.len() {
                            x_a[i] = e_h * x_a[i] + w1 * den_a[i] + w2 * den2_a[i];
                        }
                        apply_sde_kick(
                            &mut x_v,
                            &mut x_a,
                            alpha_st,
                            s_up,
                            &mut sde_rng,
                            &mut sde_buf_v,
                            &mut sde_buf_a,
                        );
                    }
                }
                SamplerKind::Res3s => {
                    // `RES4LYF` 3-Stage Hochbruck-Ostermann Explicit RK Exponential Integrator (`c2 = 1/3, c3 = 2/3`):
                    if sigma_next == 0.0 {
                        x_v = den_v;
                        x_a = den_a;
                    } else {
                        let (s_down, alpha_st, s_up) = compute_sde_step_params(
                            sigma,
                            sigma_next,
                            sde_cfg.eta,
                            is_rectified_flow,
                        );
                        let [c2, c3] = RES3S_STAGES;
                        let (h, [sigma_2, sigma_3]) = res_stages(sigma, s_down, RES3S_STAGES);

                        // Stage 2 at `c2 = 1/3`:
                        let e_c2 = (-c2 * h).exp() as f32;
                        let w_21 = (h * c2 * exp_phi1(-c2 * h)) as f32;
                        let xv_2: Vec<f32> = x_v
                            .iter()
                            .zip(den_v.iter())
                            .map(|(&x, &d)| e_c2 * x + w_21 * d)
                            .collect();
                        let xa_2: Vec<f32> = x_a
                            .iter()
                            .zip(den_a.iter())
                            .map(|(&x, &d)| e_c2 * x + w_21 * d)
                            .collect();
                        let (den2_v, den2_a) = self.eval_substage_denoised(
                            model,
                            &xv_2,
                            &xa_2,
                            sigma_2,
                            step_idx + step_idx_offset,
                            positive,
                            negative,
                            geo,
                            diff_vel_thresh,
                        )?;

                        // Stage 3 at `c3 = 2/3`:
                        let e_c3 = (-c3 * h).exp() as f32;
                        let a32 = (c3 * c3 / c2) * exp_phi2(-c3 * h);
                        let a31 = c3 * exp_phi1(-c3 * h) - a32;
                        let w_31 = (h * a31) as f32;
                        let w_32 = (h * a32) as f32;
                        let xv_3: Vec<f32> = (0..x_v.len())
                            .map(|i| e_c3 * x_v[i] + w_31 * den_v[i] + w_32 * den2_v[i])
                            .collect();
                        let xa_3: Vec<f32> = (0..x_a.len())
                            .map(|i| e_c3 * x_a[i] + w_31 * den_a[i] + w_32 * den2_a[i])
                            .collect();
                        let (den3_v, den3_a) = self.eval_substage_denoised(
                            model,
                            &xv_3,
                            &xa_3,
                            sigma_3,
                            step_idx + step_idx_offset,
                            positive,
                            negative,
                            geo,
                            diff_vel_thresh,
                        )?;

                        // 3rd-order combination weights:
                        let p1 = exp_phi1(-h);
                        let p2 = exp_phi2(-h);
                        let p3 = exp_phi3(-h);
                        let b3 = 9.0 * p3 - 1.5 * p2;
                        let b2 = 6.0 * p2 - 18.0 * p3;
                        let b1 = p1 - b2 - b3;
                        let e_h = (-h).exp() as f32;
                        let w1 = (h * b1) as f32;
                        let w2 = (h * b2) as f32;
                        let w3 = (h * b3) as f32;
                        for i in 0..x_v.len() {
                            x_v[i] = e_h * x_v[i] + w1 * den_v[i] + w2 * den2_v[i] + w3 * den3_v[i];
                        }
                        for i in 0..x_a.len() {
                            x_a[i] = e_h * x_a[i] + w1 * den_a[i] + w2 * den2_a[i] + w3 * den3_a[i];
                        }
                        apply_sde_kick(
                            &mut x_v,
                            &mut x_a,
                            alpha_st,
                            s_up,
                            &mut sde_rng,
                            &mut sde_buf_v,
                            &mut sde_buf_a,
                        );
                    }
                }
                SamplerKind::ResMultistep | SamplerKind::Res2m => {
                    let (sigma_down, alpha_st, s_up) = compute_sde_step_params(
                        sigma,
                        sigma_next,
                        sde_cfg.eta,
                        is_rectified_flow,
                    );
                    if sigma_down == 0.0 || hist1_den_v.is_none() {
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
                        let t_old = -(hist1_sigma_down.max(1e-8) as f64).ln();
                        let t_next = -(sigma_down as f64).ln();
                        let t_prev = -(hist1_sigma.max(1e-8) as f64).ln();
                        let h = t_next - t;
                        let c2 = if self.sampler == SamplerKind::Res2m {
                            (t_prev - t) / h
                        } else {
                            (t_prev - t_old) / h
                        };
                        let phi1 = exp_phi1(-h);
                        let phi2 = exp_phi2(-h);
                        let (b1, b2) = if c2.abs() > 1e-8 && c2.is_finite() {
                            (phi1 - phi2 / c2, phi2 / c2)
                        } else {
                            (phi1, 0.0)
                        };
                        let sigma_h = (-h).exp() as f32;
                        let w1 = (h * b1) as f32;
                        let w2 = (h * b2) as f32;
                        let odv = hist1_den_v.as_ref().unwrap();
                        let oda = hist1_den_a.as_ref().unwrap();
                        for i in 0..x_v.len() {
                            x_v[i] = sigma_h * x_v[i] + w1 * den_v[i] + w2 * odv[i];
                        }
                        for i in 0..x_a.len() {
                            x_a[i] = sigma_h * x_a[i] + w1 * den_a[i] + w2 * oda[i];
                        }
                    }
                    apply_sde_kick(
                        &mut x_v,
                        &mut x_a,
                        alpha_st,
                        s_up,
                        &mut sde_rng,
                        &mut sde_buf_v,
                        &mut sde_buf_a,
                    );
                    push_den_history(
                        den_v,
                        den_a,
                        sigma,
                        sigma_down,
                        &mut hist1_den_v,
                        &mut hist1_den_a,
                        &mut hist1_sigma,
                        &mut hist1_sigma_down,
                        &mut hist2_den_v,
                        &mut hist2_den_a,
                        &mut hist2_sigma,
                    );
                }
                SamplerKind::Res3m | SamplerKind::Dpmpp3mSde => {
                    let (sigma_down, alpha_st, s_up) = compute_sde_step_params(
                        sigma,
                        sigma_next,
                        sde_cfg.eta,
                        is_rectified_flow,
                    );
                    if sigma_down == 0.0 {
                        x_v = den_v.clone();
                        x_a = den_a.clone();
                    } else {
                        let t = -(sigma as f64).ln();
                        let t_next = -(sigma_down as f64).ln();
                        let h = (t_next - t).max(1e-8);
                        let p1 = exp_phi1(-h);
                        let p2 = exp_phi2(-h);
                        let p3 = exp_phi3(-h);
                        let sigma_h = (-h).exp() as f32;

                        if let (Some(ref d1v), Some(ref d1a), Some(ref d2v), Some(ref d2a)) =
                            (&hist1_den_v, &hist1_den_a, &hist2_den_v, &hist2_den_a)
                        {
                            let t1 = -(hist1_sigma.max(1e-8) as f64).ln();
                            let t2 = -(hist2_sigma.max(1e-8) as f64).ln();
                            let r1 = (t1 - t) / h;
                            let r2 = (t2 - t) / h;
                            let denom1 = r1 * (r1 - r2);
                            let denom2 = r2 * (r2 - r1);
                            let (b1, b2, b3) = if denom1.abs() > 1e-10 && denom2.abs() > 1e-10 {
                                let b2_v = (2.0 * p3 - r2 * p2) / denom1;
                                let b3_v = (2.0 * p3 - r1 * p2) / denom2;
                                (p1 - b2_v - b3_v, b2_v, b3_v)
                            } else {
                                (p1, 0.0, 0.0)
                            };
                            let w1 = (h * b1) as f32;
                            let w2 = (h * b2) as f32;
                            let w3 = (h * b3) as f32;
                            for i in 0..x_v.len() {
                                x_v[i] = sigma_h * x_v[i] + w1 * den_v[i] + w2 * d1v[i] + w3 * d2v[i];
                            }
                            for i in 0..x_a.len() {
                                x_a[i] = sigma_h * x_a[i] + w1 * den_a[i] + w2 * d1a[i] + w3 * d2a[i];
                            }
                        } else if let (Some(ref d1v), Some(ref d1a)) = (&hist1_den_v, &hist1_den_a) {
                            let t1 = -(hist1_sigma.max(1e-8) as f64).ln();
                            let r1 = (t1 - t) / h;
                            let (b1, b2) = if r1.abs() > 1e-8 {
                                (p1 - p2 / r1, p2 / r1)
                            } else {
                                (p1, 0.0)
                            };
                            let w1 = (h * b1) as f32;
                            let w2 = (h * b2) as f32;
                            for i in 0..x_v.len() {
                                x_v[i] = sigma_h * x_v[i] + w1 * den_v[i] + w2 * d1v[i];
                            }
                            for i in 0..x_a.len() {
                                x_a[i] = sigma_h * x_a[i] + w1 * den_a[i] + w2 * d1a[i];
                            }
                        } else {
                            let w1 = (h * p1) as f32;
                            for i in 0..x_v.len() {
                                x_v[i] = sigma_h * x_v[i] + w1 * den_v[i];
                            }
                            for i in 0..x_a.len() {
                                x_a[i] = sigma_h * x_a[i] + w1 * den_a[i];
                            }
                        }
                        apply_sde_kick(
                            &mut x_v,
                            &mut x_a,
                            alpha_st,
                            s_up,
                            &mut sde_rng,
                            &mut sde_buf_v,
                            &mut sde_buf_a,
                        );
                    }
                    push_den_history(
                        den_v,
                        den_a,
                        sigma,
                        sigma_down,
                        &mut hist1_den_v,
                        &mut hist1_den_a,
                        &mut hist1_sigma,
                        &mut hist1_sigma_down,
                        &mut hist2_den_v,
                        &mut hist2_den_a,
                        &mut hist2_sigma,
                    );
                }
                SamplerKind::Deis2m | SamplerKind::Deis3m => {
                    // DEIS `rho_ab` Adams-Bashforth directly in `sigma` coordinates over `v(sigma) = (x - den) / sigma`:
                    let inv_s = 1.0 / sigma.max(1e-6);
                    let cur_vv: Vec<f32> = x_v
                        .iter()
                        .zip(den_v.iter())
                        .map(|(&x, &d)| (x - d) * inv_s)
                        .collect();
                    let cur_va: Vec<f32> = x_a
                        .iter()
                        .zip(den_a.iter())
                        .map(|(&x, &d)| (x - d) * inv_s)
                        .collect();
                    let (sigma_down, alpha_st, s_up) = compute_sde_step_params(
                        sigma,
                        sigma_next,
                        sde_cfg.eta,
                        is_rectified_flow,
                    );
                    let ds = (sigma_down - sigma) as f64;
                    if self.sampler == SamplerKind::Deis3m
                        && hist1_vel_v.is_some()
                        && hist2_vel_v.is_some()
                    {
                        let s0 = sigma as f64;
                        let s1 = hist1_sigma as f64;
                        let s2 = hist2_sigma as f64;
                        let d1 = s1 - s0;
                        let d2 = s2 - s0;
                        let den1 = d1 * (d1 - d2);
                        let den2 = d2 * (d2 - d1);
                        // Exact integral of Lagrange basis over `[s0, s0 + ds]` (`u = s - s0 in [0, ds]`):
                        // int_0^ds u^2 du = ds^3 / 3, int_0^ds u du = ds^2 / 2
                        let m1 = 0.5 * ds * ds;
                        let m2 = ds * ds * ds / 3.0;
                        let (w0, w1, w2) = if den1.abs() > 1e-12 && den2.abs() > 1e-12 {
                            let iw1 = (m2 - d2 * m1) / den1;
                            let iw2 = (m2 - d1 * m1) / den2;
                            ((ds - iw1 - iw2) as f32, iw1 as f32, iw2 as f32)
                        } else {
                            (ds as f32, 0.0, 0.0)
                        };
                        let v1 = hist1_vel_v.as_ref().unwrap();
                        let v2 = hist2_vel_v.as_ref().unwrap();
                        let a1 = hist1_vel_a.as_ref().unwrap();
                        let a2 = hist2_vel_a.as_ref().unwrap();
                        for i in 0..x_v.len() {
                            x_v[i] += w0 * cur_vv[i] + w1 * v1[i] + w2 * v2[i];
                        }
                        for i in 0..x_a.len() {
                            x_a[i] += w0 * cur_va[i] + w1 * a1[i] + w2 * a2[i];
                        }
                    } else if let (Some(ref v1), Some(ref a1)) = (&hist1_vel_v, &hist1_vel_a) {
                        let ds_prev = (sigma as f64) - (hist1_sigma as f64); // < 0
                        let omega = if ds_prev.abs() > 1e-9 {
                            (ds / ds_prev).clamp(0.0, 4.0)
                        } else {
                            0.0
                        };
                        let w0 = (ds * (1.0 + 0.5 * omega)) as f32;
                        let w1 = (ds * (-0.5 * omega)) as f32;
                        for i in 0..x_v.len() {
                            x_v[i] += w0 * cur_vv[i] + w1 * v1[i];
                        }
                        for i in 0..x_a.len() {
                            x_a[i] += w0 * cur_va[i] + w1 * a1[i];
                        }
                    } else {
                        let dsf = ds as f32;
                        for i in 0..x_v.len() {
                            x_v[i] += dsf * cur_vv[i];
                        }
                        for i in 0..x_a.len() {
                            x_a[i] += dsf * cur_va[i];
                        }
                    }
                    apply_sde_kick(
                        &mut x_v,
                        &mut x_a,
                        alpha_st,
                        s_up,
                        &mut sde_rng,
                        &mut sde_buf_v,
                        &mut sde_buf_a,
                    );
                    hist2_vel_v = hist1_vel_v.take();
                    hist2_vel_a = hist1_vel_a.take();
                    hist2_sigma = hist1_sigma;
                    hist1_vel_v = Some(cur_vv);
                    hist1_vel_a = Some(cur_va);
                    hist1_sigma = sigma;
                }
                SamplerKind::UniPc | SamplerKind::UniPcBh2 => {
                    let step = unipc::Step::new(
                        sigmas, step_idx, self.sampler == SamplerKind::UniPcBh2,
                    )?;
                    unipc_v.advance(
                        &step, &mut x_v, &den_v, hist1_den_v.as_deref(), hist2_den_v.as_deref(),
                    );
                    unipc_a.advance(
                        &step, &mut x_a, &den_a, hist1_den_a.as_deref(), hist2_den_a.as_deref(),
                    );
                    hist2_den_v = hist1_den_v.replace(den_v);
                    hist2_den_a = hist1_den_a.replace(den_a);
                }
                SamplerKind::Dpmpp2m | SamplerKind::Dpmpp2mSde => {
                    let (sigma_down, alpha_st, s_up) = compute_sde_step_params(
                        sigma,
                        sigma_next,
                        sde_cfg.eta,
                        is_rectified_flow,
                    );
                    if sigma_down == 0.0 {
                        x_v = den_v;
                        x_a = den_a;
                    } else {
                        let t = -(sigma as f64).ln();
                        let t_next = -(sigma_down as f64).ln();
                        let h = t_next - t;
                        let exp_neg_h = (-h).exp() as f32;
                        let expm1_neg_h = (-h).exp_m1() as f32;
                        if let (Some(ref odv), Some(ref oda)) = (&hist1_den_v, &hist1_den_a) {
                            let t_prev = -(hist1_sigma.max(1e-8) as f64).ln();
                            let h_last = t - t_prev;
                            let r = (h_last / h.max(1e-8)) as f32;
                            let (c1, c2) = if r.abs() > 1e-6 && r.is_finite() {
                                (1.0 + 1.0 / (2.0 * r), -1.0 / (2.0 * r))
                            } else {
                                (1.0, 0.0)
                            };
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
                        apply_sde_kick(
                            &mut x_v,
                            &mut x_a,
                            alpha_st,
                            s_up,
                            &mut sde_rng,
                            &mut sde_buf_v,
                            &mut sde_buf_a,
                        );
                        push_den_history(
                            den_v,
                            den_a,
                            sigma,
                            sigma_down,
                            &mut hist1_den_v,
                            &mut hist1_den_a,
                            &mut hist1_sigma,
                            &mut hist1_sigma_down,
                            &mut hist2_den_v,
                            &mut hist2_den_a,
                            &mut hist2_sigma,
                        );
                    }
                }
            }

            // Optional `MVEx` Soft/Hard Differential Diffusion original-reference clean blend at `sigma_next`:
            self.apply_differential_clean_blend(
                &mut x_v,
                &mut x_a,
                &init_scaled_v,
                &init_scaled_a,
                sigma0,
                sigma_next,
                sigma0,
                is_rectified_flow,
                geo,
            );

            let step_dt_s = ts0.elapsed().as_secs_f64();
            step_times_s.push(step_dt_s);

            if let Some(cb) = self.progress_cb {
                let pct = ((step_idx + 1) as f32 / (steps.max(1) as f32)).clamp(0.0, 1.0);
                cb(SamplerProgressEvent {
                    step_idx: step_idx + step_idx_offset,
                    total_steps: steps + step_idx_offset,
                    sigma,
                    sigma_next,
                    percent: pct,
                    step_elapsed_s: step_dt_s,
                })?;
            }
        }

        let sample_wall_s = t_samp0.elapsed().as_secs_f64();
        lane_trace::write("x_end", steps + step_idx_offset, sigmas[steps], sigmas[steps], &x_v, &x_a);
        if warmup_prediction.is_none() {
            self.finish_latents(&mut x_v, &mut x_a, sigmas)?;
        }
        lane_trace::write("x_return", steps + step_idx_offset, sigmas[steps], sigmas[steps], &x_v, &x_a);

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
    /// 2. `sequential_steps` + `sequential_carry` window-by-window warmup followed by joint multi-window
    ///    finish, with `Geiru` `Keystone` / `Capstone` / `Late Lock` persistent global anchors.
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
        self.check_cancel()?;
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
            cancel_flag: Option<&'m AtomicBool>,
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
                if let Some(f) = self.cancel_flag {
                    if f.load(Ordering::Relaxed) {
                        return Err(RequestCancelledError.into());
                    }
                }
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
                    if let Some(f) = self.cancel_flag {
                        if f.load(Ordering::Relaxed) {
                            return Err(RequestCancelledError.into());
                        }
                    }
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
        let has_neg = eval.has_negative_cond()
            && ((self.cfg_scale - 1.0).abs() > 1e-6
                || self
                    .secondary_cfg_scale
                    .map(|s| (s - 1.0).abs() > 1e-6)
                    .unwrap_or(false));
        let neg_flag = true;
        let pos_flag = false;

        if warm_steps == 0 {
            let mut jm = JointPlanModel {
                eval,
                plan,
                sec_outer,
                cancel_flag: self.cancel_flag,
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

        // Window-by-window sequential warmup with `Geiru` (`Keystone` / `Capstone` / `Late Lock`) anchors.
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
        let prefix_plan = if let Some(prefix) = self.fixed_prefix {
            let mut compact = plan.clone();
            let stride = sh.outer * sh.mid_c * sh.full_h * sh.full_w;
            if prefix.primary_lanes != sh.outer || prefix.secondary_lanes != sec_outer
                || prefix.primary_clean.len() % stride != 0
                || prefix.primary_input.len() != prefix.primary_clean.len()
                || prefix.secondary_clean.len() % sec_outer.max(1) != 0
            {
                bail!("Incompatible saved prefix and warmup geometry");
            }
            compact.primary_shape.full_t = prefix.primary_clean.len() / stride;
            compact.secondary_t_extent = prefix.secondary_clean.len() / sec_outer.max(1);
            Some((compact, prefix))
        } else {
            None
        };

        let mut prediction = (Vec::new(), Vec::new());
        for jw in &windows {
            self.check_cancel()?;
            let (mut p_mask, next_owned_p, (loc_p, cnt_p)) = compute_core761_sequential_window_mask(
                &jw.t_indices,
                owned_p,
                carry_lat,
                true,
            );
            // Any pinned `Keystone` / `Capstone` global indices already owned (`ft < owned_p`)
            // are marked `0.0` (held anchor) inside `p_mask`.
            if owned_p > 0 {
                let mut mask_vec = p_mask.unwrap_or_else(|| vec![1.0f32; jw.t_indices.len()]);
                let mut any_held = false;
                for (ti, &ft) in jw.t_indices.iter().enumerate() {
                    if ft < owned_p && warmup_cfg.is_pinned_global_t(ft) {
                        mask_vec[ti] = 0.0;
                    }
                    if mask_vec[ti] < 0.5 {
                        any_held = true;
                    }
                }
                p_mask = if any_held { Some(mask_vec) } else { None };
            }

            let (mut s_mask, next_owned_s, (loc_s, cnt_s)) = compute_core761_sequential_window_mask(
                &jw.secondary_t_indices,
                owned_s,
                0,
                false,
            );
            if owned_s > 0 && (!warmup_cfg.keystone_indices.is_empty() || !warmup_cfg.capstone_indices.is_empty()) {
                let mut sm_vec = s_mask.unwrap_or_else(|| vec![1.0f32; jw.secondary_t_indices.len()]);
                let mut any_held = false;
                for (ti, &ft) in jw.secondary_t_indices.iter().enumerate() {
                    if ft < owned_s {
                        sm_vec[ti] = 0.0;
                    }
                    if sm_vec[ti] < 0.5 {
                        any_held = true;
                    }
                }
                s_mask = if any_held { Some(sm_vec) } else { None };
            }

            // Saved frames stay fixed even outside the carry's lock interval. Gather them
            // in window order and exclude them from the previous window's predictions.
            let (input, video, audio);
            let fixed_prefix = if let Some((compact, prefix)) = &prefix_plan {
                let leading = |indices: &[usize], end: usize, mask: &mut Option<Vec<f32>>| -> Result<usize> {
                    let n = indices.iter().take_while(|&&i| i < end).count();
                    if indices[n..].iter().any(|&i| i < end) {
                        bail!("Saved frames must precede generated frames in a warmup window");
                    }
                    if let Some(m) = mask {
                        m[..n].fill(1.0);
                    }
                    Ok(n)
                };
                if jw.t_skip_front != 0 {
                    bail!("Saved prefixes require warmup windows without causal padding");
                }
                let nv = leading(&jw.t_indices, compact.primary_shape.full_t, &mut p_mask)?;
                let na = leading(&jw.secondary_t_indices, compact.secondary_t_extent, &mut s_mask)?;
                let mut cut = jw.clone();
                cut.eval_t_indices.truncate(nv);
                cut.secondary_t_indices.truncate(na);
                input = compact.gather_cpu_f32(prefix.primary_input, &cut)?;
                video = compact.gather_cpu_f32(prefix.primary_clean, &cut)?;
                audio = compact.gather_secondary_cpu_f32(prefix.secondary_clean, sec_outer, &cut)?;
                (nv + na > 0).then_some(FixedPrefix {
                    primary_input: &input,
                    primary_clean: &video,
                    secondary_clean: &audio,
                    ..*prefix
                })
            } else {
                None
            };
            let sub_noise_p = plan.gather_cpu_f32(noise_primary, jw)?;
            let sub_clean_p = plan.gather_cpu_f32(&clean_p, jw)?;
            let sub_noise_s = plan.gather_secondary_cpu_f32(noise_secondary, sec_outer, jw)?;
            let sub_clean_s = plan.gather_secondary_cpu_f32(&clean_s, sec_outer, jw)?;

            let sub_t = jw.t_indices.len();
            let sub_h = jw.h_indices.len();
            let sub_w = jw.w_indices.len();
            let sub_sec_t = jw.secondary_t_indices.len();

            let late_lock_start = warmup_cfg.late_lock_start_percent;
            let late_lock_end = warmup_cfg.late_lock_end_percent;

            let s0 = warm_sigmas[0];
            let mut init_p = vec![0.0f32; sub_noise_p.len()];
            // When `Late Lock` delays anchor locking (`late_lock_start > 0.0`), start from free noise at step 0
            // and blend anchor pull smoothly once `step_percent` enters `[late_lock_start, late_lock_end]`.
            let lock_at_s0 = late_lock_start <= 1e-6;
            for o in 0..sh.outer {
                for ti in 0..sub_t {
                    let m = p_mask.as_ref().map(|v| v[ti]).unwrap_or(1.0);
                    for mc in 0..sh.mid_c {
                        for hw in 0..(sub_h * sub_w) {
                            let idx = (((o * sub_t + ti) * sh.mid_c + mc) * (sub_h * sub_w)) + hw;
                            let base_c = if lock_at_s0 && m < 0.5 {
                                sub_clean_p[idx]
                            } else {
                                0.0
                            };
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
                    let base_c = if lock_at_s0 && m < 0.5 {
                        sub_clean_s[idx]
                    } else {
                        0.0
                    };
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
                total_steps: usize,
                late_lock_range: (f32, f32),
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
                    let pct = (step_idx as f32) / (self.total_steps.max(1) as f32);
                    let lock_active =
                        pct + 1e-6 >= self.late_lock_range.0 && pct <= self.late_lock_range.1 + 1e-6;

                    let carry = SequentialWindowCarry {
                        primary_mask_1d: if lock_active { self.p_mask } else { None },
                        secondary_mask_1d: if lock_active { self.s_mask } else { None },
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
                    if !lock_active {
                        return Ok((vp, vs));
                    }
                    let inv_s = 1.0 / sigma.max(1e-6);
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
            let warm_guider = CFGGuider {
                cfg_scale: self.cfg_scale,
                secondary_cfg_scale: self.secondary_cfg_scale,
                cfg_rescale: self.cfg_rescale,
                slg: self.slg,
                pag_or_stg: self.pag_or_stg,
                modality_guidance: self.modality_guidance,
                seed_mode: self.seed_mode,
                sampler: self.sampler,
                attention_policy: self.attention_policy,
                attention_options: self.attention_options,
                secondary_mapping: self.secondary_mapping,
                step_cache: None,
                cache_shift_hint: self.cache_shift_hint,
                denoise_mask: None,
                secondary_denoise_mask: None,
                fixed_prefix,
                sde: self.sde,
                differential_diffusion: None,
                cancel_flag: self.cancel_flag,
                progress_cb: None,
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
                total_steps,
                late_lock_range: (late_lock_start, late_lock_end),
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
                Some(&mut prediction),
            )?;
            all_step_times.extend_from_slice(&w_res.step_times_s);

            for o in 0..sh.outer {
                for (ti, &ft) in jw.t_indices.iter().enumerate() {
                    // Never overwrite an already-established pristine `Keystone` clean anchor!
                    let preserve_keystone =
                        ft < owned_p && warmup_cfg.keystone_indices.contains(&ft);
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
                                if !preserve_keystone {
                                    clean_p[dst_i] = prediction.0[src_i];
                                }
                                if !preserve_keystone && ti >= loc_p && ti < loc_p + cnt_p {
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
                    clean_s[dst_i] = prediction.1[src_i];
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
            self.finish_latents(&mut state_p, &mut state_s, sigmas)?;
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

        let joint_sigmas = &sigmas[warm_steps..];
        let mut jm = JointPlanModel {
            eval,
            plan,
            sec_outer,
            cancel_flag: self.cancel_flag,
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
            None,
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
                x_secondary
                    .iter()
                    .map(|&v| (v - *cond * 0.5) * inv_s)
                    .collect(),
            ))
        }
    }

    #[test]
    fn fixed_prefix_reaches_cfg_and_substeps_in_model_scale() {
        struct Probe(usize);
        impl DiffusionVelocityModel for Probe {
            type Cond<'a> = ();
            fn num_resident_blocks(&self) -> usize { 0 }
            fn load_seconds(&self) -> f64 { 0.0 }
            fn forward_step_velocity(
                &mut self, v: &[f32], a: &[f32], _: f32, _: usize, _: &(),
            ) -> Result<(Vec<f32>, Vec<f32>)> {
                self.0 += 1;
                assert_eq!([v[0], v[3]], [1.25, 2.25]);
                assert_eq!(&a[..2], &[3.0, -4.0]);
                Ok((vec![0.0; v.len()], vec![0.0; a.len()]))
            }
        }
        let guider = CFGGuider {
            cfg_scale: 2.0,
            sampler: SamplerKind::Heun,
            secondary_mapping: SecondaryStreamMapping::ShiftedCarry {
                primary_shift: 12.0,
                secondary_shift: 3.0,
                latent_scale: 4.0,
            },
            fixed_prefix: Some(FixedPrefix {
                primary_input: &[1.25, 2.25],
                primary_clean: &[1.0, 2.0],
                secondary_clean: &[3.0, -4.0],
                primary_lanes: 2,
                secondary_lanes: 1,
            }),
            ..Default::default()
        };
        let geo = LatentGeometry {
            primary_channels: 2, vid_f: 3, vid_h: 1, vid_w: 1,
            secondary_channels: 1, secondary_spatial_per_t: 1, aud_t: 4,
        };
        let mut model = Probe(0);
        let out = guider.sample(&mut model, &(), Some(&()), &[0.5; 6], &[0.0; 4],
            &[1.0, 0.5, 0.0], &geo).unwrap();
        assert_eq!(model.0, 6);
        assert_eq!(out.final_video_latent, [1.0, 0.5, 0.5, 2.0, 0.5, 0.5]);
        assert_eq!(out.step0_denoised_audio, [12.0, -16.0, 0.0, 0.0]);
        assert_eq!(out.final_audio_latent, [3.0, -4.0, 0.0, 0.0]);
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
    fn unipc_matches_comfy_model_inputs_and_final_latents() {
        struct Probe(Vec<[f32; 2]>);
        impl DiffusionVelocityModel for Probe {
            type Cond<'a> = ();
            fn num_resident_blocks(&self) -> usize { 0 }
            fn load_seconds(&self) -> f64 { 0.0 }
            fn forward_step_velocity(
                &mut self, v: &[f32], a: &[f32], sigma: f32, _: usize, _: &(),
            ) -> Result<(Vec<f32>, Vec<f32>)> {
                self.0.push([v[0], a[0]]);
                let velocity = |x: f32| x * x * 0.2 + sigma * 0.3 - 0.05;
                Ok((vec![velocity(v[0])], vec![velocity(a[0])]))
            }
        }
        let geo = LatentGeometry {
            primary_channels: 1, vid_f: 1, vid_h: 1, vid_w: 1,
            secondary_channels: 1, secondary_spatial_per_t: 1, aud_t: 1,
        };
        // ComfyUI 05a9c9af, sample_unipc with x - sigma * velocity and flow inverse scaling.
        for (name, expected) in [
            ("uni_pc", [[0.85, -0.55], [0.8223851, -0.57173514], [0.76410556, -0.62183774],
                [0.706805, -0.67096657], [0.6475758, -0.7195644], [0.6438977, -0.7302739],
                [0.6363162, -0.7420688]]),
            ("uni_pc_bh2", [[0.85, -0.55], [0.8223851, -0.57173514], [0.7630039, -0.6224254],
                [0.70595235, -0.6716568], [0.6479398, -0.7195675], [0.64160264, -0.73291844],
                [0.63410354, -0.7447934]]),
        ] {
            let sampler = SamplerKind::from_name(name).unwrap();
            let sigmas = sampler.schedule(6, |n| {
                assert_eq!(n, 7);
                vec![1.0, 0.93, 0.74, 0.52, 0.28, 0.12, 0.04, 0.0]
            });
            let guider = CFGGuider { sampler, ..Default::default() };
            let mut model = Probe(Vec::new());
            let out = guider.sample(&mut model, &(), None, &[0.85], &[-0.55], &sigmas, &geo).unwrap();
            model.0.push([out.final_video_latent[0], out.final_audio_latent[0]]);
            assert_eq!(model.0.len(), expected.len());
            for (actual, reference) in model.0.iter().flatten().zip(expected.iter().flatten()) {
                assert!((actual - reference).abs() < 1e-6, "{name}: {actual} vs {reference}");
            }
            let mut model = Probe(Vec::new());
            let one = guider.sample(&mut model, &(), None, &[0.85], &[-0.55], &[1.0, 0.0], &geo).unwrap();
            assert_eq!(model.0.len(), 1);
            assert!((one.final_video_latent[0] - 0.6016427).abs() < 1e-6);
            assert!((one.final_audio_latent[0] + 0.38929823).abs() < 1e-6);
        }
    }

    #[test]
    fn test_res4lyf_and_unipc_solvers_and_schedulers_converge_across_dual_stream() {
        let schedulers = [
            SchedulerKind::Simple,
            SchedulerKind::Normal,
            SchedulerKind::Beta57,
            SchedulerKind::BongTangent,
            SchedulerKind::LinearQuadratic,
            SchedulerKind::Karras,
            SchedulerKind::Exponential,
        ];
        for sched in schedulers {
            let sigs = sched.build_flow_sigmas(8, 2.5);
            assert_eq!(sigs.len(), 9);
            assert!((sigs[0] - 1.0).abs() < 1e-4, "{sched:?} start={}", sigs[0]);
            assert_eq!(sigs[8], 0.0);
            for w in sigs.windows(2) {
                assert!(w[0] > w[1], "Non-monotonic sigmas in {sched:?}: {sigs:?}");
            }
        }

        // Verify `beta.ppf(0.5, 0.5, 0.7)` accuracy against symmetric `beta(0.6, 0.6)` midpoint `0.5`:
        let mid_sym = inverse_regularized_incomplete_beta(0.6, 0.6, 0.5);
        assert!((mid_sym - 0.5).abs() < 1e-12);
        let p_check = regularized_incomplete_beta(
            0.5,
            0.7,
            inverse_regularized_incomplete_beta(0.5, 0.7, 0.37),
        );
        assert!((p_check - 0.37).abs() < 1e-11);

        let sigmas = SchedulerKind::Beta57.build_flow_sigmas(6, 3.0);
        let geo = LatentGeometry {
            primary_channels: 1,
            vid_f: 1,
            vid_h: 2,
            vid_w: 2,
            secondary_channels: 1,
            secondary_spatial_per_t: 1,
            aud_t: 2,
        };
        let solvers = [
            SamplerKind::Heun,
            SamplerKind::Res2s,
            SamplerKind::Res2m,
            SamplerKind::Res3s,
            SamplerKind::Res3m,
            SamplerKind::Deis2m,
            SamplerKind::Deis3m,
            SamplerKind::Dpmpp2m,
            SamplerKind::UniPc,
        ];
        struct ShiftedLinearToyModel;
        impl DiffusionVelocityModel for ShiftedLinearToyModel {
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
                let inv_sv = 1.0 / sigma.max(1e-6);
                let inv_sa = 1.0 / time_shift_sigma(sigma.max(1e-6), 6.0, 1.0).max(1e-6);
                Ok((
                    x_primary.iter().map(|&v| (v - *cond) * inv_sv).collect(),
                    x_secondary
                        .iter()
                        .map(|&v| (v - *cond * 0.5) * inv_sa)
                        .collect(),
                ))
            }
        }

        for solver in solvers {
            let mut m = ShiftedLinearToyModel;
            let guider = CFGGuider {
                cfg_scale: 2.0,
                sampler: solver,
                secondary_mapping: SecondaryStreamMapping::ShiftedCarry {
                    primary_shift: 6.0,
                    secondary_shift: 1.0,
                    latent_scale: 6.0,
                },
                ..Default::default()
            };
            let res = guider
                .sample(&mut m, &3.0, Some(&1.0), &[0.8; 4], &[-0.6; 2], &sigmas, &geo)
                .unwrap();
            // UniPC stops at sigma 0.001, retaining a fraction of the input noise.
            let residual = if solver == SamplerKind::UniPc { 0.001 } else { 0.0 };
            let video = 5.0 + residual * 0.8 / (1.0 - residual);
            let audio = 2.5 + residual * (-0.6 / 6.0) / (1.0 - residual);
            for &v in &res.final_video_latent {
                assert!(
                    (v - video).abs() < 1e-3,
                    "solver {solver:?} video expected {video}, got {v}"
                );
            }
            for &a in &res.final_audio_latent {
                assert!(
                    (a - audio).abs() < 1e-3,
                    "solver {solver:?} audio expected {audio}, got {a}"
                );
            }
        }

        // Verify `bongmath` flow SDE mean preservation (`eta = 1.0, s_noise = 0.0` must still converge to exact 5.0):
        let mut m = LinearToyModel;
        let sde_guider = CFGGuider {
            cfg_scale: 2.0,
            sampler: SamplerKind::Res2s,
            sde: Some(SdeOptions {
                eta: 1.0,
                s_noise: 0.0,
                seed: 123,
                sub_stage_noise: true,
            }),
            ..Default::default()
        };
        let sde_res = sde_guider
            .sample(&mut m, &3.0, Some(&1.0), &[0.5; 4], &[-0.5; 2], &sigmas, &geo)
            .unwrap();
        for &v in &sde_res.final_video_latent {
            assert!((v - 5.0).abs() < 1e-4, "bongmath mean drifted: {v}");
        }
    }

    #[test]
    fn test_mvex_soft_differential_diffusion_and_causal_mask_pooling_and_cancel() {
        // 1. Causal `17 -> 5` (`MiniMax-H3`) + `2x2` patch-aligned mask pooling:
        let mut px_mask = vec![0.0f32; 17 * 8 * 8];
        // Frame 0 = 0.0; Frames 1..5 (latent frame 1) = 1.0!
        for t in 1..5 {
            for hw in 0..64 {
                px_mask[t * 64 + hw] = 1.0;
            }
        }
        let pooled = pool_causal_patch_mask_3d(
            &px_mask,
            17,
            8,
            8,
            5,
            4,
            4,
            CausalTemporalMaskRule::MiniMaxH3Chunk17To5,
            2,
        )
        .unwrap();
        assert_eq!(pooled.len(), 5 * 4 * 4);
        assert!(pooled[0..16].iter().all(|&v| v == 0.0));
        assert!(pooled[16..32].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!(pooled[32..].iter().all(|&v| v == 0.0));

        // 2. Soft Differential Diffusion smoothstep avoids hard jump around threshold:
        let w_hard_lo = eval_differential_mask_weight(0.49, 0.50, 0.0);
        let w_hard_hi = eval_differential_mask_weight(0.51, 0.50, 0.0);
        assert_eq!(w_hard_lo, 0.0);
        assert_eq!(w_hard_hi, 1.0);
        let w_soft_lo = eval_differential_mask_weight(0.49, 0.50, 0.20);
        let w_soft_hi = eval_differential_mask_weight(0.51, 0.50, 0.20);
        assert!(w_soft_lo > 0.40 && w_soft_lo < 0.50);
        assert!(w_soft_hi > 0.50 && w_soft_hi < 0.60);
        assert!((w_soft_hi - w_soft_lo) < 0.16);

        // 3. Intra-step cancellation aborts immediately between CFG lanes / sub-stages:
        let flag = AtomicBool::new(false);
        struct TripOnSecondCallModel<'f> {
            calls: usize,
            flag: &'f AtomicBool,
        }
        impl<'f> DiffusionVelocityModel for TripOnSecondCallModel<'f> {
            type Cond<'a> = f32;
            fn num_resident_blocks(&self) -> usize {
                1
            }
            fn load_seconds(&self) -> f64 {
                0.0
            }
            fn forward_step_velocity(
                &mut self,
                x_primary: &[f32],
                x_secondary: &[f32],
                _sigma: f32,
                _step_idx: usize,
                _cond: &Self::Cond<'_>,
            ) -> Result<(Vec<f32>, Vec<f32>)> {
                self.calls += 1;
                if self.calls == 1 {
                    self.flag.store(true, Ordering::Release);
                }
                Ok((vec![0.0; x_primary.len()], vec![0.0; x_secondary.len()]))
            }
        }
        let mut tm = TripOnSecondCallModel {
            calls: 0,
            flag: &flag,
        };
        let sigs = flow_simple_scheduler_sigmas(10, 1.0);
        let geo = LatentGeometry {
            primary_channels: 1,
            vid_f: 1,
            vid_h: 2,
            vid_w: 2,
            secondary_channels: 0,
            secondary_spatial_per_t: 0,
            aud_t: 0,
        };
        let cg = CFGGuider {
            cfg_scale: 2.0,
            sampler: SamplerKind::Res2s,
            cancel_flag: Some(&flag),
            ..Default::default()
        };
        let err = cg
            .sample(&mut tm, &1.0, Some(&0.0), &[0.5; 4], &[], &sigs, &geo)
            .err()
            .expect("expected intra-step cancel");
        assert!(dinkster_hal::is_cancelled_error(&err));
        assert_eq!(tm.calls, 1, "must abort intra-step before neg CFG lane!");
    }

    #[test]
    fn test_sample_windowed_nd_multidiffusion_and_core761_sequential_warmup() {
        use dinkster_nn::runtime_ext::ContextFuseKind;
        use dinkster_nn::window_plan::{
            Canonical5DShape, CompositeWindowPlan, FamilyMediaDescriptor, WindowPlanLayer,
        };

        #[derive(Default)]
        struct ToyWindowEval {
            calls: Vec<(usize, f32, bool, usize)>,
            vary_prediction: bool,
            carry: Option<(f32, f32)>,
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
                step_idx: usize,
                is_negative: bool,
                window: &JointWindow,
                warmup_carry: Option<&SequentialWindowCarry<'_>>,
            ) -> Result<(Vec<f32>, Vec<f32>)> {
                self.calls
                    .push((step_idx, sigma, is_negative, window.joint_idx));
                let mut target = if is_negative { 1.0f32 } else { 3.0f32 };
                if self.vary_prediction {
                    target += step_idx as f32;
                    if let Some(c) = warmup_carry.filter(|_| window.joint_idx == 1) {
                        self.carry = Some((c.clean_primary[0], c.clean_secondary[0]));
                    }
                }
                let inv_s = 1.0 / sigma.max(1e-6);
                Ok((
                    x_win_primary
                        .iter()
                        .map(|&v| (v - target) * inv_s)
                        .collect(),
                    x_win_secondary
                        .iter()
                        .map(|&v| (v - target * 0.5) * inv_s)
                        .collect(),
                ))
            }
        }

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
        let mut ev1 = ToyWindowEval::default();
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
        assert_eq!(ev1.calls.len(), 6 * 4 * 2);
        for &v in &res2d.final_video_latent {
            assert!((v - 5.0).abs() < 1e-4, "expected 5.0, got {v}");
        }

        // At equal log-sigma intervals from 1 to 1/8, the two substages are 1/2 and 1/4.
        let mut staged = guider.clone_with_cfg_scale(2.0);
        staged.sampler = SamplerKind::Res3s;
        assert_eq!(staged.substep_sigmas(&[1.0, 0.125, 0.0]), [0.5, 0.25]);
        let mut tiles = ToyWindowEval::default();
        staged
            .sample_windowed(
                &mut tiles,
                &spatial_plan,
                &[0.5; 128],
                &[],
                &[1.0, 0.125, 0.0],
                &geo2d,
            )
            .unwrap();
        assert_eq!(tiles.calls.len(), 4 * 4 * 2);
        for (step, sigma) in [(0, 1.0), (0, 0.5), (0, 0.25), (1, 0.125)] {
            for negative in [false, true] {
                for tile in 0..4 {
                    assert!(tiles.calls.contains(&(step, sigma, negative, tile)));
                }
            }
        }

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
        let mut ev2 = ToyWindowEval::default();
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
            assert!((v - 5.0).abs() < 1e-3, "sequential warmup video expected 5.0, got {v}");
        }
        for &a in &res_h3.final_audio_latent {
            assert!((a - 2.5).abs() < 1e-3, "sequential warmup audio expected 2.5, got {a}");
        }
        let mut varying = ToyWindowEval { vary_prediction: true, ..Default::default() };
        guider.sample_windowed(
            &mut varying, &h3_plan, &[-0.25; 2 * 17 * 4], &[0.75; 2 * 92], &sigmas, &geo_h3,
        ).unwrap();
        // The third guided prediction is 7, not the average of 5, 6 and 7.
        let (v, a) = varying.carry.unwrap();
        assert!((v - 7.).abs() < 1e-5 && (a - 3.5).abs() < 1e-5, "carry: {v}, {a}");
        let mut saved = guider.clone_with_cfg_scale(2.0);
        saved.fixed_prefix = Some(FixedPrefix {
            primary_input: &[7.; 2 * 12 * 4],
            primary_clean: &[6.; 2 * 12 * 4],
            secondary_clean: &[8.; 2 * 65],
            primary_lanes: 2,
            secondary_lanes: 2,
        });
        for steps in [3, 6] {
            let out = saved.sample_windowed(
                &mut ev2, &h3_plan, &[-0.25; 2 * 17 * 4], &[0.75; 2 * 92],
                &flow_simple_scheduler_sigmas(steps, 1.0), &geo_h3,
            ).unwrap();
            for row in out.final_video_latent.chunks_exact(17 * 4) {
                assert_eq!(&row[..48], &[6.; 48]);
                assert!(row[48..].iter().all(|x| (x - 5.).abs() < 1e-3));
            }
            for row in out.final_audio_latent.chunks_exact(92) {
                assert_eq!(&row[..65], &[8.; 65]);
                assert!(row[65..].iter().all(|x| (x - 2.5).abs() < 1e-3));
            }
        }
    }
}

/// Lane-only diagnostic, not product code: when `<temp dir>/lane-h3-trace` exists,
/// `CFGGuider::sample_from_state` writes the solver state and the model's prediction of
/// every step there as raw little-endian `f32`, with one line per write in `steps.jsonl`.
/// Values are copied and none is changed; a write error is printed and ignored.
mod lane_trace {
    use std::io::Write;

    pub fn write(name: &str, step: usize, sigma: f32, sigma_next: f32, video: &[f32], audio: &[f32]) {
        let dir = std::env::temp_dir().join("lane-h3-trace");
        if !dir.is_dir() {
            return;
        }
        let put = |role: &str, values: &[f32]| -> std::io::Result<()> {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for value in values {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            std::fs::write(dir.join(format!("{name}-{step:02}.{role}.f32")), bytes)
        };
        let result = put("video", video).and_then(|_| put("audio", audio)).and_then(|_| {
            let mut log = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("steps.jsonl"))?;
            writeln!(
                log,
                "{{\"name\":\"{name}\",\"step\":{step},\"sigma_bits\":{},\"sigma_next_bits\":{},\"video_len\":{},\"audio_len\":{},\"pid\":{}}}",
                sigma.to_bits(),
                sigma_next.to_bits(),
                video.len(),
                audio.len(),
                std::process::id(),
            )
        });
        if let Err(error) = result {
            eprintln!("lane_trace: {error}");
        }
    }

    /// A recorded state to evaluate beside step `step`:
    /// `<temp dir>/lane-h3-replay/x-NN.video.f32` and `x-NN.audio.f32`, raw little-endian
    /// `f32` in the solver's own layout and scale. `None` when either file is absent. A
    /// file of another length is refused, with a line in `replay-refused.txt`.
    pub fn replay_state(step: usize, video_len: usize, audio_len: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        let dir = std::env::temp_dir().join("lane-h3-replay");
        let read = |role: &str, len: usize| -> Option<Vec<f32>> {
            let bytes = std::fs::read(dir.join(format!("x-{step:02}.{role}.f32"))).ok()?;
            if bytes.len() != len * 4 {
                let line = format!("step {step} {role}: {} bytes, expected {}\n", bytes.len(), len * 4);
                eprint!("lane_trace: replay refused, {line}");
                if let Ok(mut log) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("replay-refused.txt")) {
                    let _ = log.write_all(line.as_bytes());
                }
                return None;
            }
            Some(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
        };
        Some((read("video", video_len)?, read("audio", audio_len)?))
    }
}
