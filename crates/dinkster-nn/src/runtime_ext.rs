//! Composable Model-Agnostic Execution Primitives (`dinkster-nn::runtime_ext`):
//! 1. `SequenceLayout` & `DiTBlockRecipe` -- Declarative ~200-line model contract so every DiT
//!    automatically inherits `BlockStreamer`, `ScheduleHoister`, `comfy_kitchen_int8` + `sol_attn`,
//!    `EasyCache` / `LazyCache`, and multi-GPU sequence sharding.
//! 2. `AttentionMode` -- Stackable `DenseFlash` -> `ComfyKitchenInt8` -> `SolAttnStacked`.
//! 3. `StepCacheConfig` & `StepCache` -- Orthogonal `EasyCache` and `LazyCache` step caches matching
//!    `dinkster-nodes` (`cache.py`) across both unquantized (`BF16`/`FP16`) and quantized (`INT8`/`FP8`) runs.
//! 4. `TrainableBlock` & `AdapterGradSlot` -- Native Rust LoRA/DoRA training backward interface over
//!    bidirectional `BlockStreamer` (`0 -> N` forward, `N -> 0` backward) + pinned activation rings.

use anyhow::Result;
use dinkster_hal::{CudaBackend, PinnedHostBuffer, VmmAllocation};
use half::bf16;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::Arc;

// ============================================================================
// 1. Declarative Sequence Layout & Canonical DiT Recipe
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SegmentKind {
    /// Text / conditioning sink tokens (kept exact in `sol_attn` when sink conditioning is active).
    TextSink,
    /// Reference / keyframe conditioning tokens.
    ConditioningRef,
    /// 1D temporal stream (e.g. audio latent frames).
    Audio1D { frames: usize },
    /// 2D spatial image patch grid `(H_p, W_p)`.
    Image2D { h: usize, w: usize },
    /// 3D spatio-temporal video patch grid `(T_p, H_p, W_p)` enabling `VSA` `(4, 4, 4)` cube routing.
    Video3D { t: usize, h: usize, w: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SequenceSegment {
    pub start: usize,
    pub end: usize,
    pub mod_id: i32,
    pub kind: SegmentKind,
}

#[derive(Debug, Clone)]
pub struct SequenceLayout {
    pub seq_len: usize,
    pub segments: Vec<SequenceSegment>,
}

impl SequenceLayout {
    /// Computes `(sink_blocks, sink_q_blocks)` in 64-token `sol_attn` blocks matching `SparseAttnPatch.sinks`.
    pub fn sol_sinks(&self, mode: SinkConditioning) -> ((usize, usize), (usize, usize)) {
        const BLOCK: usize = 64;
        if mode == SinkConditioning::Off {
            return ((0, 0), (0, 0));
        }
        let Some(vid) = self.segments.iter().find(|s| {
            matches!(
                s.kind,
                SegmentKind::Video3D { .. } | SegmentKind::Image2D { .. }
            )
        }) else {
            return ((0, 0), (0, 0));
        };
        if vid.start == 0 {
            return ((0, 0), (0, 0));
        }
        let kv_sinks = (0, (vid.start + BLOCK - 1) / BLOCK);
        if mode != SinkConditioning::ExactKvAndRows {
            return (kv_sinks, (0, 0));
        }
        let aud = self
            .segments
            .iter()
            .find(|s| matches!(s.kind, SegmentKind::Audio1D { .. }));
        let q_sinks = match aud {
            Some(a) => (a.start / BLOCK, kv_sinks.1),
            None => kv_sinks,
        };
        (kv_sinks, q_sinks)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormRecipe {
    Rms { eps: u32, zero_centered: bool },
    LayerNorm { eps: u32, elementwise_affine: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModulationRecipe {
    None,
    AdaLnSingle {
        num_params: usize,
    },
    AdaLnSegmented {
        num_segments: usize,
        hoisted_proj: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeRecipe {
    AxialSplitHalf { head_dim: usize, rot_dim: usize },
    InterleavedMRope { head_dim: usize, rot_dim: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlpRecipe {
    SwiGlu { hidden_dim: usize },
    GeluTanh { hidden_dim: usize },
}

/// Declarative recipe describing a homogeneous DiT block family (~50 lines per model).
#[derive(Debug, Clone)]
pub struct DiTBlockRecipe {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub norm: NormRecipe,
    pub modulation: ModulationRecipe,
    pub rope: RopeRecipe,
    pub mlp: MlpRecipe,
}

// ============================================================================
// 2. Stackable Attention Modes (`SDPA` / `comfy_kitchen_int8` / `sol_attn`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinkConditioning {
    Off,
    ExactKv,
    ExactKvAndRows,
}

#[derive(Debug, Clone)]
pub struct SolSparseConfig {
    pub tau: f32,
    pub topk_ratio: f32, // <= 0.0 uses dynamic `tau` routing; > 0.0 uses top-k ratio in (0, 1)
    pub start_percent: f32,
    pub end_percent: f32,
    pub min_tokens: usize,
    pub dense_blocks: BTreeSet<usize>,
    pub sink_conditioning: SinkConditioning,
    pub extra_tokens: usize, // multiple of 64
    pub tail_mode: i32,      // 0 = none, 1 = centroid approx (default in comfy_kitchen)
}

impl Default for SolSparseConfig {
    fn default() -> Self {
        Self {
            tau: 1.0,
            topk_ratio: 0.0,
            start_percent: 0.0,
            end_percent: 1.0,
            min_tokens: 1024,
            dense_blocks: BTreeSet::new(),
            sink_conditioning: SinkConditioning::ExactKvAndRows,
            extra_tokens: 0,
            tail_mode: 1,
        }
    }
}

impl SolSparseConfig {
    /// Parses a block range string like `"0,1,48-49"` into `BTreeSet<usize>`.
    pub fn parse_dense_blocks(spec: &str) -> BTreeSet<usize> {
        let mut out = BTreeSet::new();
        for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if let Some((a, b)) = part.split_once('-') {
                if let (Ok(sa), Ok(sb)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                    let lo = sa.min(sb);
                    let hi = sa.max(sb);
                    out.extend(lo..=hi);
                }
            } else if let Ok(v) = part.parse::<usize>() {
                out.insert(v);
            }
        }
        out
    }

    pub fn is_sparse_eligible(
        &self,
        sigma: f32,
        sigma_start: f32,
        sigma_end: f32,
        seq_len: usize,
        block_idx: usize,
        head_dim: usize,
    ) -> bool {
        if head_dim != 128 {
            return false;
        }
        if sigma > sigma_start + 1e-6 || sigma < sigma_end - 1e-6 {
            return false;
        }
        if seq_len < self.min_tokens {
            return false;
        }
        if self.dense_blocks.contains(&block_idx) {
            return false;
        }
        true
    }
}

/// Base dense attention kernel (which `SolSparseConfig` also falls back to on ineligible blocks/steps).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseAttentionKind {
    /// Exact BF16/FP16 FlashAttention-2 (`dk_flash_attn_bf16`).
    FlashBf16,
    /// `comfy-kitchen` pure INT8 Tensor-Core attention (`ck_int8_sdpa_strided`).
    ComfyKitchenInt8,
}

#[derive(Debug, Clone)]
pub struct AttentionConfig {
    pub dense: DenseAttentionKind,
    /// Optional `sol_attn` sparse layer stacked on top of `self.dense`.
    pub sol_sparse: Option<SolSparseConfig>,
}

impl Default for AttentionConfig {
    fn default() -> Self {
        Self {
            dense: DenseAttentionKind::FlashBf16,
            sol_sparse: None,
        }
    }
}

impl AttentionConfig {
    /// Translates legacy `AttentionConfig` (`ComfyKitchenInt8` / `SolSparseConfig`) into universal
    /// per-workflow `AttentionOptions` whenever non-default settings were requested.
    pub fn to_attention_options(&self) -> Option<dinkster_kernels::AttentionOptions> {
        let base_pol = match self.dense {
            DenseAttentionKind::FlashBf16 => dinkster_kernels::AttentionPrecisionPolicy::AutoExact,
            DenseAttentionKind::ComfyKitchenInt8 => {
                dinkster_kernels::AttentionPrecisionPolicy::CkInt8
            }
        };
        if let Some(ref sol) = self.sol_sparse {
            let mut opts = dinkster_kernels::AttentionOptions::from_policy(
                dinkster_kernels::AttentionPrecisionPolicy::SolSparse,
            );
            opts.fallback_policy = base_pol;
            opts.start_permille = (sol.start_percent.clamp(0.0, 1.0) * 1000.0).round() as u16;
            opts.end_permille = (sol.end_percent.clamp(0.0, 1.0) * 1000.0).round() as u16;
            opts.topk_permille = if sol.topk_ratio > 0.0 {
                (sol.topk_ratio.clamp(0.0, 1.0) * 1000.0).round() as u16
            } else {
                0
            };
            opts.tau_milli = (sol.tau.max(0.0) * 1000.0).round() as u16;
            opts.min_tokens = sol.min_tokens as u32;
            let mut mask = 0u64;
            for &bi in &sol.dense_blocks {
                if bi < 64 {
                    mask |= 1u64 << bi;
                }
            }
            opts.dense_blocks_mask = mask;
            opts.spark_reblock = false;
            opts.spark_reweight = sol.tail_mode != 0;
            Some(opts)
        } else if base_pol != dinkster_kernels::AttentionPrecisionPolicy::AutoExact {
            Some(dinkster_kernels::AttentionOptions::from_policy(base_pol))
        } else {
            None
        }
    }

    /// Installs a thread-local `AttentionStepGuard` for direct CLI/FFI callers that pass a non-default
    /// `AttentionConfig` when no universal workflow `AttentionStepGuard` is already active on the thread.
    pub fn install_fallback_guard_if_unset(&self) -> Option<dinkster_kernels::AttentionStepGuard> {
        if dinkster_kernels::current_attention_step_context().options
            != dinkster_kernels::AttentionOptions::default()
        {
            return None;
        }
        self.to_attention_options()
            .map(|opts| dinkster_kernels::AttentionStepGuard::with_options(opts, 0, 1))
    }
}

/// Time-SNR shift helper matching `dinkster_inference.model_sampling.time_snr_shift`.
#[inline]
pub fn percent_to_sigma_shifted(shift: f64, percent: f64) -> f32 {
    if percent <= 0.0 {
        return 1.0;
    }
    if percent >= 1.0 {
        return 0.0;
    }
    let t = 1.0 - percent;
    ((shift * t) / (1.0 + (shift - 1.0) * t)) as f32
}

// ============================================================================
// 3. Orthogonal `EasyCache` & `LazyCache` Step Caches (Works on BF16 & INT8)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepCacheKind {
    /// `EasyCache` (`DIFFUSION_MODEL` level): caches velocity delta `(vel - xc)` per stream.
    EasyCache,
    /// `LazyCache` (`PREDICT_NOISE` level): caches denoised delta `(denoised - x)` over packed latents.
    LazyCache,
}

#[derive(Debug, Clone)]
pub struct StepCacheConfig {
    pub kind: StepCacheKind,
    pub reuse_threshold: f64,
    pub start_percent: f64,
    pub end_percent: f64,
    pub subsample_factor: usize,
}

impl StepCacheConfig {
    pub fn easy_default(reuse_threshold: f64) -> Self {
        Self {
            kind: StepCacheKind::EasyCache,
            reuse_threshold,
            start_percent: 0.15,
            end_percent: 0.95,
            subsample_factor: 8,
        }
    }

    pub fn lazy_default(reuse_threshold: f64) -> Self {
        Self {
            kind: StepCacheKind::LazyCache,
            reuse_threshold,
            start_percent: 0.15,
            end_percent: 0.95,
            subsample_factor: 8,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StepCacheStats {
    pub total_steps: usize,
    pub total_steps_skipped: usize,
    pub skipped_step_indices: Vec<usize>,
    pub output_change_rates: Vec<f64>,
    pub approx_output_change_rates: Vec<f64>,
}

/// Stateful runtime evaluator for `EasyCache` and `LazyCache` matching `dinkster_models/cache.py`.
pub struct StepCacheRuntime {
    cfg: StepCacheConfig,
    start_t: f32,
    end_t: f32,
    has_rel_rate: bool,
    relative_transformation_rate: f64,
    cumulative_change_rate: f64,
    x_prev_sub: Option<Vec<f32>>,
    out_prev_sub: Option<Vec<f32>>,
    out_prev_norm: Option<f64>,
    cache_diff_primary: Option<Vec<f32>>,
    cache_diff_secondary: Option<Vec<f32>>,
    pub stats: StepCacheStats,
}

impl StepCacheRuntime {
    pub fn new(cfg: StepCacheConfig, model_shift: f64, total_steps: usize) -> Self {
        Self::new_with_sigmas(cfg, model_shift, total_steps, &[])
    }

    pub fn new_with_sigmas(
        cfg: StepCacheConfig,
        model_shift: f64,
        total_steps: usize,
        sigmas: &[f32],
    ) -> Self {
        let sigma0 = sigmas.first().copied().unwrap_or(1.0);
        let (start_t, end_t) = if sigma0 > 1.001 && sigmas.len() >= 2 {
            // Non-[0,1] schedules (e.g. SD1.5 / SDXL EDM sigmas 14.6146 -> 0.0):
            // interpolate directly along the active `sigmas` trajectory.
            let n = (sigmas.len() - 1) as f64;
            let interp = |pct: f64| -> f32 {
                let pos = (pct.clamp(0.0, 1.0) * n).clamp(0.0, n);
                let i0 = (pos.floor() as usize).min(sigmas.len() - 1);
                let i1 = (i0 + 1).min(sigmas.len() - 1);
                let frac = (pos - i0 as f64) as f32;
                sigmas[i0] + frac * (sigmas[i1] - sigmas[i0])
            };
            (interp(cfg.start_percent), interp(cfg.end_percent))
        } else {
            (
                percent_to_sigma_shifted(model_shift, cfg.start_percent),
                percent_to_sigma_shifted(model_shift, cfg.end_percent),
            )
        };
        Self {
            cfg,
            start_t,
            end_t,
            has_rel_rate: false,
            relative_transformation_rate: 0.0,
            cumulative_change_rate: 0.0,
            x_prev_sub: None,
            out_prev_sub: None,
            out_prev_norm: None,
            cache_diff_primary: None,
            cache_diff_secondary: None,
            stats: StepCacheStats {
                total_steps,
                ..Default::default()
            },
        }
    }

    pub fn kind(&self) -> StepCacheKind {
        self.cfg.kind
    }

    #[inline]
    fn is_past_end(&self, sigma: f32) -> bool {
        !(sigma > self.end_t)
    }

    #[inline]
    fn should_do_cache(&self, sigma: f32) -> bool {
        sigma <= self.start_t
    }

    /// Subsamples a 5D video tensor `[1, C, T, H, W]` as `[..., ::S, ::S]` along `(H, W)` (`EasyCache`).
    pub fn subsample_spatial_5d(
        x: &[f32],
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        sub: usize,
    ) -> Vec<f32> {
        if sub <= 1 {
            return x.to_vec();
        }
        let hs = (h + sub - 1) / sub;
        let ws = (w + sub - 1) / sub;
        let mut out = Vec::with_capacity(c * t * hs * ws);
        for ci in 0..c {
            for ti in 0..t {
                let base = (ci * t + ti) * h * w;
                let mut hi = 0;
                while hi < h {
                    let row = base + hi * w;
                    let mut wi = 0;
                    while wi < w {
                        out.push(x[row + wi]);
                        wi += sub;
                    }
                    hi += sub;
                }
            }
        }
        out
    }

    /// Subsamples a flat packed 3D tensor `[1, 1, N]` as `[..., ::S, ::S]` (`LazyCache` on packed AV latents).
    pub fn subsample_packed_flat(x_primary: &[f32], x_secondary: &[f32], sub: usize) -> Vec<f32> {
        let total = x_primary.len() + x_secondary.len();
        if sub <= 1 {
            let mut v = Vec::with_capacity(total);
            v.extend_from_slice(x_primary);
            v.extend_from_slice(x_secondary);
            return v;
        }
        let mut out = Vec::with_capacity((total + sub - 1) / sub);
        let mut idx = 0usize;
        let p_len = x_primary.len();
        while idx < total {
            let val = if idx < p_len {
                x_primary[idx]
            } else {
                x_secondary[idx - p_len]
            };
            out.push(val);
            idx += sub;
        }
        out
    }

    #[inline]
    fn mean_abs_diff(a: &[f32], b: &[f32]) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        if a.is_empty() {
            return 0.0;
        }
        let sum: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x as f64 - y as f64).abs())
            .sum();
        sum / (a.len() as f64)
    }

    #[inline]
    fn mean_abs_single(a: &[f32]) -> f64 {
        if a.is_empty() {
            return 0.0;
        }
        let sum: f64 = a.iter().map(|&x| (x as f64).abs()).sum();
        sum / (a.len() as f64)
    }

    #[inline]
    fn mean_abs_pair(a: &[f32], b: &[f32]) -> f64 {
        let n = a.len() + b.len();
        if n == 0 {
            return 0.0;
        }
        let s1: f64 = a.iter().map(|&x| (x as f64).abs()).sum();
        let s2: f64 = b.iter().map(|&x| (x as f64).abs()).sum();
        (s1 + s2) / (n as f64)
    }

    /// Checks whether the current step `step_idx` at `sigma` should skip the full DiT forward pass!
    /// If `Some((out_primary, out_secondary))` is returned, the caller skips all 50 DiT blocks (and all PCIe weight streaming).
    /// Otherwise returns `Option<f64>` (`pending_input_change`) to pass to `observe_step_output` after the DiT runs.
    pub fn check_skip_or_prepare(
        &mut self,
        step_idx: usize,
        sigma: f32,
        x_primary: &[f32],
        x_secondary: &[f32],
        x_sub: &[f32],
    ) -> std::result::Result<(Vec<f32>, Vec<f32>), Option<f64>> {
        if self.is_past_end(sigma) {
            return Err(None);
        }
        let mut input_change = None;
        if self.should_do_cache(sigma) {
            // Note: in `dinkster_inference`, `EasyCache` casts `xc` to BF16 before `subsample`.
            let x_sub_eff: Vec<f32> = if self.cfg.kind == StepCacheKind::EasyCache {
                x_sub.iter().map(|&v| bf16::from_f32(v).to_f32()).collect()
            } else {
                x_sub.to_vec()
            };
            if let Some(ref prev_x) = self.x_prev_sub {
                input_change = Some(Self::mean_abs_diff(&x_sub_eff, prev_x));
            }
            if let (Some(ic), Some(prev_norm), true, Some(ref dp), Some(ref ds)) = (
                input_change,
                self.out_prev_norm,
                self.has_rel_rate,
                &self.cache_diff_primary,
                &self.cache_diff_secondary,
            ) {
                if prev_norm > 0.0 {
                    self.cumulative_change_rate +=
                        self.relative_transformation_rate * ic / prev_norm;
                    if self.cumulative_change_rate < self.cfg.reuse_threshold {
                        self.stats.total_steps_skipped += 1;
                        self.stats.skipped_step_indices.push(step_idx);
                        let out_p: Vec<f32> = if self.cfg.kind == StepCacheKind::EasyCache {
                            x_primary
                                .iter()
                                .zip(dp.iter())
                                .map(|(&xv, &dv)| bf16::from_f32(xv).to_f32() + dv)
                                .collect()
                        } else {
                            x_primary
                                .iter()
                                .zip(dp.iter())
                                .map(|(&xv, &dv)| xv + dv)
                                .collect()
                        };
                        let out_s: Vec<f32> = if self.cfg.kind == StepCacheKind::EasyCache {
                            x_secondary
                                .iter()
                                .zip(ds.iter())
                                .map(|(&xa, &da)| bf16::from_f32(xa).to_f32() + da)
                                .collect()
                        } else {
                            x_secondary
                                .iter()
                                .zip(ds.iter())
                                .map(|(&xa, &da)| xa + da)
                                .collect()
                        };
                        return Ok((out_p, out_s));
                    } else {
                        self.cumulative_change_rate = 0.0;
                    }
                }
            }
        }
        Err(input_change)
    }

    /// Updates cache state after a non-skipped DiT step completes.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_step_output(
        &mut self,
        sigma: f32,
        pending_input_change: Option<f64>,
        x_primary: &[f32],
        x_secondary: &[f32],
        x_sub: Vec<f32>,
        out_primary: &[f32],
        out_secondary: &[f32],
        out_sub: Vec<f32>,
    ) {
        if self.is_past_end(sigma) {
            return;
        }
        if let (Some(ref prev_out_sub), Some(prev_norm)) = (&self.out_prev_sub, self.out_prev_norm)
        {
            let output_change = Self::mean_abs_diff(&out_sub, prev_out_sub);
            if prev_norm > 0.0 {
                self.stats
                    .output_change_rates
                    .push(output_change / prev_norm);
                if self.has_rel_rate {
                    if let Some(ic) = pending_input_change {
                        self.stats
                            .approx_output_change_rates
                            .push((self.relative_transformation_rate * ic) / prev_norm);
                    }
                }
            }
            if let Some(ic) = pending_input_change {
                if ic > 0.0 {
                    self.relative_transformation_rate = output_change / ic;
                    self.has_rel_rate = true;
                }
            }
        }

        let dp: Vec<f32> = if self.cfg.kind == StepCacheKind::EasyCache {
            out_primary
                .iter()
                .zip(x_primary.iter())
                .map(|(&o, &x)| o - bf16::from_f32(x).to_f32())
                .collect()
        } else {
            out_primary
                .iter()
                .zip(x_primary.iter())
                .map(|(&o, &x)| o - x)
                .collect()
        };
        let ds: Vec<f32> = if self.cfg.kind == StepCacheKind::EasyCache {
            out_secondary
                .iter()
                .zip(x_secondary.iter())
                .map(|(&o, &x)| o - bf16::from_f32(x).to_f32())
                .collect()
        } else {
            out_secondary
                .iter()
                .zip(x_secondary.iter())
                .map(|(&o, &x)| o - x)
                .collect()
        };

        self.cache_diff_primary = Some(dp);
        self.cache_diff_secondary = Some(ds);
        self.x_prev_sub = Some(if self.cfg.kind == StepCacheKind::EasyCache {
            x_sub
                .into_iter()
                .map(|v| bf16::from_f32(v).to_f32())
                .collect()
        } else {
            x_sub
        });
        self.out_prev_sub = Some(out_sub);
        self.out_prev_norm = Some(if self.cfg.kind == StepCacheKind::EasyCache {
            Self::mean_abs_single(out_primary)
        } else {
            Self::mean_abs_pair(out_primary, out_secondary)
        });
    }
}

// ============================================================================
// 4. Native Rust Training Foundation (`TrainableBlock` & Pinned Activation Ring)
// ============================================================================

/// Trainable low-rank / adapter gradient slot attached to any `LinearSpec` in `BlockIR`
/// (zero memory or runtime overhead during inference when `None`).
pub struct AdapterGradSlot {
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub scale: f32,
    /// Resident VMM allocation holding `[lora_A_bf16 | lora_B_bf16 | grad_A_f32 | grad_B_f32 | adam_state]`.
    pub state_vmm: VmmAllocation,
}

/// Asynchronous pinned-host activation checkpoint ring for `0 -> N` forward / `N -> 0` backward
/// LoRA & DoRA training on 8 GB - 24 GB GPUs without PyTorch autograd overhead.
pub struct ActivationCheckpointRing {
    backend: Arc<CudaBackend>,
    /// One pinned host buffer per block (`~66 MiB` BF16 or `~33 MiB` FP8 per block = `1.65 GiB` host RAM for 50L).
    host_checkpoints: Vec<PinnedHostBuffer>,
    /// Two device VMM staging slots to overlap `H2D` activation prefetch during `N -> 0` backward walk.
    dev_slots: [VmmAllocation; 2],
    bytes_per_block: usize,
}

impl ActivationCheckpointRing {
    pub fn alloc(
        backend: &Arc<CudaBackend>,
        num_blocks: usize,
        bytes_per_block: usize,
    ) -> Result<Self> {
        let aligned = (bytes_per_block + 255) & !255;
        let mut host_checkpoints = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            host_checkpoints.push(PinnedHostBuffer::alloc(aligned)?);
        }
        let dev_slots = [
            VmmAllocation::alloc(backend, aligned)?,
            VmmAllocation::alloc(backend, aligned)?,
        ];
        Ok(Self {
            backend: Arc::clone(backend),
            host_checkpoints,
            dev_slots,
            bytes_per_block: aligned,
        })
    }

    /// Asynchronously offloads block `block_idx`'s input activation `[seq_len, hidden]` on `dma_stream` during forward.
    pub unsafe fn save_forward_async(
        &mut self,
        block_idx: usize,
        dev_act_ptr: *const c_void,
    ) -> Result<()> {
        let dma = self.backend.dma_stream();
        dinkster_hal::d2d_copy_async(
            self.dev_slots[block_idx % 2].as_mut_ptr(),
            dev_act_ptr,
            self.bytes_per_block,
            self.backend.compute_stream(),
        )?;
        self.dev_slots[block_idx % 2].copy_to_host_async(
            0,
            &mut self.host_checkpoints[block_idx].as_mut_slice()[0..self.bytes_per_block],
            dma,
        )
    }

    /// Prefetches saved input activation for `block_idx` back into `dev_slots[block_idx % 2]` during `N -> 0` backward.
    pub fn prefetch_backward_async(&self, block_idx: usize) -> Result<*const c_void> {
        let slot = &self.dev_slots[block_idx % 2];
        slot.copy_from_host_async(
            0,
            &self.host_checkpoints[block_idx].as_slice()[0..self.bytes_per_block],
            self.backend.dma_stream(),
        )?;
        Ok(slot.as_ptr())
    }
}

/// Canonical forward + backward block contract for `dinkster-runtime` models.
/// Inference-only models implement `forward_block`; implementing `backward_block` unlocks
/// `CUgraph`-accelerated low-VRAM Rust LoRA/DoRA training over the exact same `BlockStreamer`.
pub trait TrainableBlock: Send + Sync {
    fn forward_block(
        &self,
        backend: &CudaBackend,
        block_idx: usize,
        weight_blob_ptr: *const c_void,
        hidden_in_out: *mut c_void,
        seq_len: usize,
    ) -> Result<()>;

    #[allow(unused_variables)]
    fn backward_block(
        &self,
        backend: &CudaBackend,
        block_idx: usize,
        weight_blob_ptr: *const c_void,
        saved_hidden_in: *const c_void,
        grad_hidden_in_out: *mut c_void,
        seq_len: usize,
        adapters: &mut [Option<AdapterGradSlot>],
    ) -> Result<()> {
        anyhow::bail!("backward_block not yet implemented for this block recipe")
    }
}

// ============================================================================
// 5. Multimodal Context Window Scheduler & Fusion (`dinkster_inference/context_windows.py`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextScheduleKind {
    StandardStatic,
    StandardUniform,
    LoopedUniform,
    Batched,
}

impl ContextScheduleKind {
    pub fn from_name(s: &str) -> anyhow::Result<Self> {
        match s {
            "standard_static" | "static_standard" => Ok(Self::StandardStatic),
            "standard_uniform" | "uniform_standard" => Ok(Self::StandardUniform),
            "looped_uniform" | "uniform_looped" => Ok(Self::LoopedUniform),
            "batched" => Ok(Self::Batched),
            other => anyhow::bail!("Unknown context_schedule '{other}'"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextFuseKind {
    Pyramid,
    OverlapLinear,
    Flat,
    Relative,
}

impl ContextFuseKind {
    pub fn from_name(s: &str) -> anyhow::Result<Self> {
        match s {
            "pyramid" => Ok(Self::Pyramid),
            "overlap-linear" | "overlap_linear" => Ok(Self::OverlapLinear),
            "flat" => Ok(Self::Flat),
            "relative" => Ok(Self::Relative),
            other => anyhow::bail!("Unknown fuse_method '{other}'"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ContextWindowConfig {
    pub schedule: ContextScheduleKind,
    pub fuse_method: ContextFuseKind,
    pub context_length: usize,
    pub context_overlap: usize,
    pub context_stride: usize,
    pub closed_loop: bool,
    pub causal_window_fix: bool,
}

impl Default for ContextWindowConfig {
    fn default() -> Self {
        Self {
            schedule: ContextScheduleKind::StandardStatic,
            fuse_method: ContextFuseKind::Pyramid,
            context_length: 17,
            context_overlap: 5,
            context_stride: 1,
            closed_loop: false,
            causal_window_fix: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PreparedMultimodalWindow {
    /// Output primary frame indices `[W_v]` (without causal anchor).
    pub video_indices: Vec<usize>,
    /// Input primary frame indices fed to the DiT (`[causal_anchor] + video_indices` if `causal_anchor.is_some()`).
    pub eval_video_indices: Vec<usize>,
    /// Optional prepended frame `video_indices[0] - 1` stripped from DiT output before fusion (`causal_window_fix`).
    pub causal_anchor: Option<usize>,
    /// Secondary (audio) frame indices `[W_a]` derived via `map_context_window_to_modalities`.
    pub audio_indices: Vec<usize>,
    pub audio_overlap: usize,
}

/// Exact 64-bit bit-reversal fraction matching `dinkster_inference.context_windows.ordered_halving`.
#[inline]
pub fn ordered_halving(step: usize) -> f64 {
    let rev = (step as u64).reverse_bits();
    (rev as f64) / 18446744073709551616.0 // 2^64
}

#[inline]
fn round_ties_even_f64(x: f64) -> isize {
    // Python `round(float)` uses round-half-to-even!
    let fl = x.floor();
    let diff = x - fl;
    if diff < 0.5 {
        fl as isize
    } else if diff > 0.5 {
        (fl + 1.0) as isize
    } else {
        let i = fl as isize;
        if i % 2 == 0 {
            i
        } else {
            i + 1
        }
    }
}

fn does_window_roll_over(window: &[usize], num_frames: usize) -> Option<usize> {
    let mut prev: isize = -1;
    for (i, &val) in window.iter().enumerate() {
        let v = (val % num_frames) as isize;
        if v < prev {
            return Some(i);
        }
        prev = v;
    }
    None
}

fn shift_window_to_end(window: &mut [usize], num_frames: usize) {
    if window.is_empty() {
        return;
    }
    let start_val = window[0];
    for x in window.iter_mut() {
        *x = ((*x + num_frames) - (start_val % num_frames)) % num_frames;
    }
    let end_val = window[window.len() - 1];
    let end_delta = num_frames - end_val - 1;
    for x in window.iter_mut() {
        *x += end_delta;
    }
}

pub struct ContextWindowScheduler;

impl ContextWindowScheduler {
    pub fn should_use_context(cfg: &ContextWindowConfig, total_frames: usize) -> bool {
        total_frames > cfg.context_length
    }

    /// Generates primary modality window index lists for `step_idx` (`0-based`) matching `context_windows.py`.
    pub fn create_windows(
        cfg: &ContextWindowConfig,
        num_frames: usize,
        step_idx: usize,
    ) -> Vec<Vec<usize>> {
        if num_frames <= cfg.context_length {
            if cfg.schedule == ContextScheduleKind::LoopedUniform
                && num_frames == cfg.context_length
            {
                // `create_windows_uniform_looped` checks `num_frames < context_length`
            } else {
                return vec![(0..num_frames).collect()];
            }
        }
        match cfg.schedule {
            ContextScheduleKind::StandardStatic => {
                let delta = cfg
                    .context_length
                    .saturating_sub(cfg.context_overlap)
                    .max(1);
                let mut windows = Vec::new();
                let mut start_idx = 0usize;
                while start_idx < num_frames {
                    let ending = start_idx + cfg.context_length;
                    if ending >= num_frames {
                        let final_start = num_frames - cfg.context_length;
                        windows.push((final_start..final_start + cfg.context_length).collect());
                        break;
                    }
                    windows.push((start_idx..ending).collect());
                    start_idx += delta;
                }
                windows
            }
            ContextScheduleKind::Batched => {
                let mut windows = Vec::new();
                let mut start_idx = 0usize;
                while start_idx < num_frames {
                    let end = (start_idx + cfg.context_length).min(num_frames);
                    windows.push((start_idx..end).collect());
                    start_idx += cfg.context_length.max(1);
                }
                windows
            }
            ContextScheduleKind::LoopedUniform => {
                if num_frames < cfg.context_length {
                    return vec![(0..num_frames).collect()];
                }
                let max_stride = ((num_frames as f64 / cfg.context_length as f64)
                    .log2()
                    .ceil() as usize)
                    + 1;
                let stride_limit = cfg.context_stride.min(max_stride);
                let oh = ordered_halving(step_idx);
                let mut windows = Vec::new();
                for s_pow in 0..stride_limit {
                    let context_step = 1usize << s_pow;
                    let pad = round_ties_even_f64((num_frames as f64) * oh).max(0) as usize;
                    let j_start = ((oh * (context_step as f64)) as usize) + pad;
                    let j_end = if cfg.closed_loop {
                        num_frames + pad
                    } else {
                        (num_frames + pad).saturating_sub(cfg.context_overlap)
                    };
                    let step_by = (cfg.context_length * context_step)
                        .saturating_sub(cfg.context_overlap)
                        .max(1);
                    let mut j = j_start;
                    while j < j_end {
                        let w: Vec<usize> = (0..cfg.context_length)
                            .map(|k| (j + k * context_step) % num_frames)
                            .collect();
                        windows.push(w);
                        j += step_by;
                    }
                }
                windows
            }
            ContextScheduleKind::StandardUniform => {
                let max_stride = ((num_frames as f64 / cfg.context_length as f64)
                    .log2()
                    .ceil() as usize)
                    + 1;
                let stride_limit = cfg.context_stride.min(max_stride);
                let oh = ordered_halving(step_idx);
                let mut windows = Vec::new();
                for s_pow in 0..stride_limit {
                    let context_step = 1usize << s_pow;
                    let pad = round_ties_even_f64((num_frames as f64) * oh).max(0) as usize;
                    let j_start = ((oh * (context_step as f64)) as usize) + pad;
                    let j_end = (num_frames + pad).saturating_sub(cfg.context_overlap);
                    let step_by = (cfg.context_length * context_step)
                        .saturating_sub(cfg.context_overlap)
                        .max(1);
                    let mut j = j_start;
                    while j < j_end {
                        let w: Vec<usize> = (0..cfg.context_length)
                            .map(|k| (j + k * context_step) % num_frames)
                            .collect();
                        windows.push(w);
                        j += step_by;
                    }
                }
                let mut delete_idxs = Vec::new();
                let mut win_i = 0usize;
                while win_i < windows.len() {
                    if let Some(roll_idx) = does_window_roll_over(&windows[win_i], num_frames) {
                        let roll_val = windows[win_i][roll_idx];
                        shift_window_to_end(&mut windows[win_i], num_frames);
                        let next_i = (win_i + 1) % windows.len();
                        if !windows[next_i].contains(&roll_val)
                            && roll_val + cfg.context_length <= num_frames
                        {
                            windows.insert(
                                win_i + 1,
                                (roll_val..roll_val + cfg.context_length).collect(),
                            );
                        }
                    }
                    for pre_i in 0..win_i {
                        if windows[win_i] == windows[pre_i] {
                            delete_idxs.push(win_i);
                            break;
                        }
                    }
                    win_i += 1;
                }
                for &idx in delete_idxs.iter().rev() {
                    windows.remove(idx);
                }
                windows
            }
        }
    }

    /// Maps MiniMax H3 video window indices (`FRAME_PER_TOKEN = (1, 4, 4, 4, 4)`) to audio latent indices,
    /// matching `MiniMaxH3Model.map_context_window_to_modalities` (`model_base.py:2384-2392`).
    pub fn map_h3_window_to_audio(
        video_indices: &[usize],
        vid_total: usize,
        aud_total: usize,
    ) -> Vec<usize> {
        if vid_total == 0 || aud_total == 0 {
            return Vec::new();
        }
        const FPT: [usize; 5] = [1, 4, 4, 4, 4];
        let mut starts = Vec::with_capacity(vid_total + 1);
        starts.push(0usize);
        let mut acc = 0usize;
        for k in 0..vid_total {
            acc += FPT[k % 5];
            starts.push(acc);
        }
        let total_px = *starts.last().unwrap() as f64;
        let edges: Vec<usize> = starts
            .iter()
            .map(|&s| {
                round_ties_even_f64((s as f64) * (aud_total as f64) / total_px)
                    .clamp(0, aud_total as isize) as usize
            })
            .collect();
        let mut aud_idx = Vec::new();
        for &k in video_indices {
            if k < vid_total {
                for a in edges[k]..edges[k + 1] {
                    aud_idx.push(a);
                }
            }
        }
        aud_idx
    }

    /// Maps proportional multimodal window indices (e.g. LTX-2.5 video -> audio) via rounded linear edges.
    pub fn map_proportional_window_to_audio(
        video_indices: &[usize],
        vid_total: usize,
        aud_total: usize,
    ) -> Vec<usize> {
        if vid_total == 0 || aud_total == 0 {
            return Vec::new();
        }
        let edges: Vec<usize> = (0..=vid_total)
            .map(|k| {
                round_ties_even_f64((k as f64) * (aud_total as f64) / (vid_total as f64))
                    .clamp(0, aud_total as isize) as usize
            })
            .collect();
        let mut aud_idx = Vec::new();
        for &k in video_indices {
            if k < vid_total {
                for a in edges[k]..edges[k + 1] {
                    aud_idx.push(a);
                }
            }
        }
        aud_idx
    }

    /// Prepares all multimodal windows for `step_idx`, applying `causal_window_fix` and audio index mapping.
    pub fn prepare_multimodal_windows<MapFn>(
        cfg: &ContextWindowConfig,
        vid_total: usize,
        aud_total: usize,
        step_idx: usize,
        map_audio: MapFn,
    ) -> Vec<PreparedMultimodalWindow>
    where
        MapFn: Fn(&[usize], usize, usize) -> Vec<usize>,
    {
        let raw_windows = Self::create_windows(cfg, vid_total, step_idx);
        let ratio = if vid_total > 0 {
            (aud_total as f64) / (vid_total as f64)
        } else {
            1.0
        };
        let audio_overlap =
            round_ties_even_f64((cfg.context_overlap as f64) * ratio).max(0) as usize;
        raw_windows
            .into_iter()
            .map(|video_indices| {
                let causal_anchor =
                    if cfg.causal_window_fix && !video_indices.is_empty() && video_indices[0] > 0 {
                        Some(video_indices[0] - 1)
                    } else {
                        None
                    };
                let mut eval_video_indices =
                    Vec::with_capacity(video_indices.len() + usize::from(causal_anchor.is_some()));
                if let Some(anc) = causal_anchor {
                    eval_video_indices.push(anc);
                }
                eval_video_indices.extend_from_slice(&video_indices);
                let audio_indices = map_audio(&video_indices, vid_total, aud_total);
                PreparedMultimodalWindow {
                    video_indices,
                    eval_video_indices,
                    causal_anchor,
                    audio_indices,
                    audio_overlap,
                }
            })
            .collect()
    }

    /// Computes per-frame fusion weights matching `create_weights_{flat,pyramid,overlap_linear}` in `context_windows.py`.
    pub fn compute_weights(
        fuse_method: ContextFuseKind,
        idxs: &[usize],
        full_length: usize,
        context_overlap: usize,
    ) -> Vec<f32> {
        let length = idxs.len();
        if length == 0 {
            return Vec::new();
        }
        match fuse_method {
            ContextFuseKind::Flat => vec![1.0f32; length],
            ContextFuseKind::Pyramid | ContextFuseKind::Relative => {
                if length % 2 == 0 {
                    let max_w = length / 2;
                    let mut w = Vec::with_capacity(length);
                    for i in 1..=max_w {
                        w.push(i as f32);
                    }
                    for i in (1..=max_w).rev() {
                        w.push(i as f32);
                    }
                    w
                } else {
                    let max_w = (length + 1) / 2;
                    let mut w = Vec::with_capacity(length);
                    for i in 1..max_w {
                        w.push(i as f32);
                    }
                    w.push(max_w as f32);
                    for i in (1..max_w).rev() {
                        w.push(i as f32);
                    }
                    w
                }
            }
            ContextFuseKind::OverlapLinear => {
                let mut w = vec![1.0f32; length];
                let ov = context_overlap.min(length);
                if ov > 0 {
                    let min_i = *idxs.iter().min().unwrap();
                    let max_i = *idxs.iter().max().unwrap();
                    if min_i > 0 {
                        if ov == 1 {
                            w[0] = 1e-37;
                        } else {
                            for k in 0..ov {
                                w[k] = 1e-37 + (1.0 - 1e-37) * (k as f32) / ((ov - 1) as f32);
                            }
                        }
                    }
                    if max_i + 1 < full_length {
                        if ov == 1 {
                            w[length - 1] = 1e-37;
                        } else {
                            for k in 0..ov {
                                w[length - ov + k] =
                                    1.0 + (1e-37 - 1.0) * (k as f32) / ((ov - 1) as f32);
                            }
                        }
                    }
                }
                w
            }
        }
    }

    /// Slices `[1, C, T_full, H, W]` along `dim = 2` (`T`) at `indices` into `[1, C, indices.len(), H, W]`.
    pub fn slice_5d_temporal(
        src: &[f32],
        c: usize,
        t_full: usize,
        hw: usize,
        indices: &[usize],
    ) -> Vec<f32> {
        let wt = indices.len();
        let mut out = vec![0.0f32; c * wt * hw];
        for ci in 0..c {
            for (wi, &ti) in indices.iter().enumerate() {
                let src_off = (ci * t_full + ti) * hw;
                let dst_off = (ci * wt + wi) * hw;
                out[dst_off..dst_off + hw].copy_from_slice(&src[src_off..src_off + hw]);
            }
        }
        out
    }

    /// Slices `[1, C, M, T_full]` along `dim = 3` (`T`, e.g. H3 audio `[1, 32, 2, aud_t]`) at `indices`.
    pub fn slice_4d_last(src: &[f32], cm: usize, t_full: usize, indices: &[usize]) -> Vec<f32> {
        let wt = indices.len();
        let mut out = vec![0.0f32; cm * wt];
        for r in 0..cm {
            let src_row = r * t_full;
            let dst_row = r * wt;
            for (wi, &ti) in indices.iter().enumerate() {
                out[dst_row + wi] = src[src_row + ti];
            }
        }
        out
    }

    /// Fuses per-window `[1, C, W_t, H, W]` outputs (stripping `skip_front` causal anchor frames if `> 0`)
    /// into `[1, C, T_full, H, W]` matching `combine_context_window_results` + `conds_final / counts_final`.
    pub fn fuse_5d_temporal(
        fuse_method: ContextFuseKind,
        c: usize,
        t_full: usize,
        hw: usize,
        context_overlap: usize,
        window_outputs: &[(&[usize], usize, &[f32])], // (video_indices, skip_front_frames, raw_out)
    ) -> Vec<f32> {
        let mut accum = vec![0.0f32; c * t_full * hw];
        let mut counts = vec![0.0f32; t_full];
        for &(idxs, skip_front, raw_out) in window_outputs {
            let raw_t = idxs.len() + skip_front;
            let weights = Self::compute_weights(fuse_method, idxs, t_full, context_overlap);
            for (wi, &ti) in idxs.iter().enumerate() {
                let w = weights[wi];
                counts[ti] += w;
                let src_wi = wi + skip_front;
                for ci in 0..c {
                    let src_off = (ci * raw_t + src_wi) * hw;
                    let dst_off = (ci * t_full + ti) * hw;
                    for p in 0..hw {
                        accum[dst_off + p] += raw_out[src_off + p] * w;
                    }
                }
            }
        }
        for ci in 0..c {
            for ti in 0..t_full {
                let inv = if counts[ti] > 0.0 {
                    1.0 / counts[ti]
                } else {
                    0.0
                };
                let dst_off = (ci * t_full + ti) * hw;
                for p in 0..hw {
                    accum[dst_off + p] *= inv;
                }
            }
        }
        accum
    }

    /// Fuses per-window `[1, C, M, W_a]` outputs along the last axis into `[1, C, M, T_full]`.
    pub fn fuse_4d_last(
        fuse_method: ContextFuseKind,
        cm: usize,
        t_full: usize,
        context_overlap: usize,
        window_outputs: &[(&[usize], &[f32])],
    ) -> Vec<f32> {
        let mut accum = vec![0.0f32; cm * t_full];
        let mut counts = vec![0.0f32; t_full];
        for &(idxs, raw_out) in window_outputs {
            let wt = idxs.len();
            let weights = Self::compute_weights(fuse_method, idxs, t_full, context_overlap);
            for (wi, &ti) in idxs.iter().enumerate() {
                let w = weights[wi];
                counts[ti] += w;
                for r in 0..cm {
                    accum[r * t_full + ti] += raw_out[r * wt + wi] * w;
                }
            }
        }
        for r in 0..cm {
            let row = r * t_full;
            for ti in 0..t_full {
                let inv = if counts[ti] > 0.0 {
                    1.0 / counts[ti]
                } else {
                    0.0
                };
                accum[row + ti] *= inv;
            }
        }
        accum
    }
}

// ============================================================================
// 6. Universal Guidance Perturbations (`SLG`, `PAG` / `STG`, `Modality Guidance`)
// ============================================================================

/// Zero-allocation thread-local perturbation state consumed by `BlockStreamer` and SDPA wrappers
/// to evaluate `SkipLayerGuidance` (`SLG`), `PerturbedAttentionGuidance` (`PAG`), `LTX-STG`,
/// and `LTX Modality Guidance` with dedicated `CUgraph` bucket isolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GuidancePerturbation {
    /// Bitmask of transformer/UNet block indices (`0..128`) skipped completely (`SLG`).
    pub skip_block_mask: u128,
    /// Bitmask of block indices (`0..128`) whose self-attention uses identity matrix `A = I` (`O = V`) (`PAG` / `LTX-STG`).
    pub identity_self_attn_mask: u128,
    /// When `true`, skips cross-modality attention (`audio_to_video_attn` & `video_to_audio_attn`) (`LTX Modality Guidance`).
    pub skip_cross_modality_attn: bool,
}

impl GuidancePerturbation {
    pub fn from_block_indices(
        skip_blocks: &[usize],
        identity_self_attn_blocks: &[usize],
        skip_cross_modality_attn: bool,
    ) -> Self {
        let mut s_mask = 0u128;
        for &b in skip_blocks {
            if b < 128 {
                s_mask |= 1u128 << b;
            }
        }
        let mut i_mask = 0u128;
        for &b in identity_self_attn_blocks {
            if b < 128 {
                i_mask |= 1u128 << b;
            }
        }
        Self {
            skip_block_mask: s_mask,
            identity_self_attn_mask: i_mask,
            skip_cross_modality_attn,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.skip_block_mask != 0
            || self.identity_self_attn_mask != 0
            || self.skip_cross_modality_attn
    }

    #[inline]
    pub fn graph_tag(&self) -> u64 {
        if !self.is_active() {
            return 0;
        }
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut h, self.skip_block_mask as u64);
        mix(&mut h, (self.skip_block_mask >> 64) as u64);
        mix(&mut h, self.identity_self_attn_mask as u64);
        mix(&mut h, (self.identity_self_attn_mask >> 64) as u64);
        mix(&mut h, u64::from(self.skip_cross_modality_attn));
        if h == 0 {
            1
        } else {
            h
        }
    }
}

std::thread_local! {
    static TLS_GUIDANCE_PERTURBATION: std::cell::Cell<GuidancePerturbation> =
        std::cell::Cell::new(GuidancePerturbation::default());
}

pub struct GuidancePerturbationGuard {
    prev: GuidancePerturbation,
}

impl GuidancePerturbationGuard {
    pub fn new(next: GuidancePerturbation) -> Self {
        let prev = TLS_GUIDANCE_PERTURBATION.with(|c| {
            let old = c.get();
            c.set(next);
            old
        });
        Self { prev }
    }
}

impl Drop for GuidancePerturbationGuard {
    fn drop(&mut self) {
        let prev = self.prev;
        TLS_GUIDANCE_PERTURBATION.with(|c| c.set(prev));
    }
}

#[inline]
pub fn current_guidance_perturbation() -> GuidancePerturbation {
    TLS_GUIDANCE_PERTURBATION.with(|c| c.get())
}

#[inline]
pub fn current_guidance_graph_tag() -> u64 {
    current_guidance_perturbation().graph_tag()
}

#[inline]
pub fn is_block_skipped(block_idx: usize) -> bool {
    if block_idx >= 128 {
        return false;
    }
    (current_guidance_perturbation().skip_block_mask & (1u128 << block_idx)) != 0
}

#[inline]
pub fn is_current_block_identity_self_attn() -> bool {
    let m = current_guidance_perturbation().identity_self_attn_mask;
    if m == 0 {
        return false;
    }
    let Some(bi) = crate::current_attention_block_index() else {
        return false;
    };
    bi < 128 && (m & (1u128 << bi)) != 0
}

#[inline]
pub fn is_cross_modality_attn_skipped() -> bool {
    current_guidance_perturbation().skip_cross_modality_attn
}

/// `PAG`- / `STG`-aware wrapper around `flash_attn_bf16_checked`: when `lq == lk` (self-attention)
/// and `is_current_block_identity_self_attn()` is active on the current block, writes `O = V`
/// (`A = I`) via `dk_copy_2d_strided_bf16`; otherwise dispatches directly to `flash_attn_bf16_checked`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn flash_attn_bf16_pag_aware(
    q_ptr: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    k_ptr: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    v_ptr: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    out_ptr: *mut c_void,
    batch: usize,
    lq: usize,
    lk: usize,
    hq: usize,
    hkv: usize,
    dh: usize,
    causal: bool,
    stream: *mut c_void,
) -> Result<()> {
    if lq == lk && hq == hkv && is_current_block_identity_self_attn() {
        let cols = hq * dh;
        dinkster_kernels::dk_copy_2d_strided_bf16(
            v_ptr,
            v_stride_b as i64,
            v_stride_s as i64,
            out_ptr,
            (lq * cols) as i64,
            cols as i64,
            batch as i32,
            lq as i32,
            cols as i32,
            stream,
        );
        return Ok(());
    }
    dinkster_kernels::flash_attn_bf16_checked(
        q_ptr, q_stride_b, q_stride_s, k_ptr, k_stride_b, k_stride_s, v_ptr, v_stride_b,
        v_stride_s, out_ptr, batch, lq, lk, hq, hkv, dh, causal, stream,
    )
}

/// `PAG`- / `STG`-aware wrapper around `flash_attn_bf16_strided_out_checked`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn flash_attn_bf16_strided_out_pag_aware(
    q_ptr: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    k_ptr: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    v_ptr: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    out_ptr: *mut c_void,
    o_stride_b: usize,
    o_stride_s: usize,
    batch: usize,
    lq: usize,
    lk: usize,
    hq: usize,
    hkv: usize,
    dh: usize,
    causal: bool,
    stream: *mut c_void,
) -> Result<()> {
    if lq == lk && hq == hkv && is_current_block_identity_self_attn() {
        let cols = hq * dh;
        dinkster_kernels::dk_copy_2d_strided_bf16(
            v_ptr,
            v_stride_b as i64,
            v_stride_s as i64,
            out_ptr,
            o_stride_b as i64,
            o_stride_s as i64,
            batch as i32,
            lq as i32,
            cols as i32,
            stream,
        );
        return Ok(());
    }
    dinkster_kernels::flash_attn_bf16_strided_out_checked(
        q_ptr, q_stride_b, q_stride_s, k_ptr, k_stride_b, k_stride_s, v_ptr, v_stride_b,
        v_stride_s, out_ptr, o_stride_b, o_stride_s, batch, lq, lk, hq, hkv, dh, causal, stream,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sequence_layout_sol_sinks() {
        let layout = SequenceLayout {
            seq_len: 6126,
            segments: vec![
                SequenceSegment {
                    start: 0,
                    end: 196,
                    mod_id: 2,
                    kind: SegmentKind::TextSink,
                },
                SequenceSegment {
                    start: 196,
                    end: 290,
                    mod_id: 1,
                    kind: SegmentKind::Audio1D { frames: 94 },
                },
                SequenceSegment {
                    start: 290,
                    end: 6126,
                    mod_id: 0,
                    kind: SegmentKind::Video3D {
                        t: 17,
                        h: 15,
                        w: 26,
                    },
                },
            ],
        };
        assert_eq!(layout.sol_sinks(SinkConditioning::Off), ((0, 0), (0, 0)));
        // 290 / 64 ceil = 5 blocks; audio starts at 196 / 64 = 3 -> q_sinks = (3, 5)
        assert_eq!(
            layout.sol_sinks(SinkConditioning::ExactKv),
            ((0, 5), (0, 0))
        );
        assert_eq!(
            layout.sol_sinks(SinkConditioning::ExactKvAndRows),
            ((0, 5), (3, 5))
        );
    }

    #[test]
    fn test_parse_dense_blocks() {
        let set = SolSparseConfig::parse_dense_blocks("0, 1, 48-49");
        let expected: BTreeSet<usize> = [0, 1, 48, 49].into_iter().collect();
        assert_eq!(set, expected);
    }

    #[test]
    fn test_easycache_and_lazycache_orthogonal_behavior() {
        for kind in [StepCacheKind::EasyCache, StepCacheKind::LazyCache] {
            let cfg = StepCacheConfig {
                kind,
                reuse_threshold: 0.20,
                start_percent: 0.15,
                end_percent: 0.95,
                subsample_factor: 2,
            };
            let mut rt = StepCacheRuntime::new(cfg, 6.0, 20);
            let mut xv = vec![1.0f32; 16];
            let mut xa = vec![0.5f32; 8];

            for step in 0..20 {
                let pct = step as f64 / 20.0;
                let sigma = percent_to_sigma_shifted(6.0, pct);
                let x_sub = if kind == StepCacheKind::EasyCache {
                    StepCacheRuntime::subsample_spatial_5d(&xv, 1, 1, 4, 4, 2)
                } else {
                    StepCacheRuntime::subsample_packed_flat(&xv, &xa, 2)
                };
                match rt.check_skip_or_prepare(step, sigma, &xv, &xa, &x_sub) {
                    Ok((op, os)) => {
                        assert_eq!(op.len(), 16);
                        assert_eq!(os.len(), 8);
                    }
                    Err(pend_ic) => {
                        // Simulate very smooth velocity / denoised trajectory so middle steps trigger reuse!
                        let op: Vec<f32> = xv.iter().map(|&v| v * 0.98 + 0.01).collect();
                        let os: Vec<f32> = xa.iter().map(|&v| v * 0.98 + 0.005).collect();
                        let out_sub = if kind == StepCacheKind::EasyCache {
                            StepCacheRuntime::subsample_spatial_5d(&op, 1, 1, 4, 4, 2)
                        } else {
                            StepCacheRuntime::subsample_packed_flat(&op, &os, 2)
                        };
                        rt.observe_step_output(sigma, pend_ic, &xv, &xa, x_sub, &op, &os, out_sub);
                    }
                }
                for v in &mut xv {
                    *v -= 0.01;
                }
                for a in &mut xa {
                    *a -= 0.005;
                }
            }
            assert!(
                rt.stats.total_steps_skipped >= 4,
                "{kind:?} should skip smooth middle steps"
            );
            assert!(!rt.stats.skipped_step_indices.contains(&0));
            assert!(!rt.stats.skipped_step_indices.contains(&19));
        }
    }

    #[test]
    fn test_context_windows_schedules_and_multimodal_fusion() {
        assert!((ordered_halving(0) - 0.0).abs() < 1e-12);
        assert!((ordered_halving(1) - 0.5).abs() < 1e-12);
        assert!((ordered_halving(2) - 0.25).abs() < 1e-12);
        assert!((ordered_halving(3) - 0.75).abs() < 1e-12);

        let cfg = ContextWindowConfig {
            schedule: ContextScheduleKind::StandardStatic,
            fuse_method: ContextFuseKind::Pyramid,
            context_length: 17,
            context_overlap: 5,
            context_stride: 1,
            closed_loop: false,
            causal_window_fix: true,
        };
        let wins = ContextWindowScheduler::prepare_multimodal_windows(
            &cfg,
            37,
            204,
            0,
            ContextWindowScheduler::map_h3_window_to_audio,
        );
        // 0..17, 12..29, 20..37 (final shifted to end)
        assert_eq!(wins.len(), 3);
        assert_eq!(wins[0].video_indices, (0..17).collect::<Vec<_>>());
        assert_eq!(wins[0].causal_anchor, None);
        assert_eq!(wins[0].eval_video_indices.len(), 17);
        assert_eq!(wins[1].video_indices, (12..29).collect::<Vec<_>>());
        assert_eq!(wins[1].causal_anchor, Some(11));
        assert_eq!(wins[1].eval_video_indices.len(), 18);
        assert_eq!(wins[2].video_indices, (20..37).collect::<Vec<_>>());
        assert_eq!(wins[2].causal_anchor, Some(19));

        // Every audio frame 0..204 must be covered across the 3 windows!
        let mut covered_aud = vec![false; 204];
        for w in &wins {
            for &ai in &w.audio_indices {
                covered_aud[ai] = true;
            }
        }
        assert!(covered_aud.iter().all(|&b| b));

        // Verify exact identity reconstruction under Pyramid & OverlapLinear fusion!
        let orig_v: Vec<f32> = (0..(2 * 37 * 3)).map(|i| (i as f32) * 0.125).collect();
        for fm in [
            ContextFuseKind::Pyramid,
            ContextFuseKind::OverlapLinear,
            ContextFuseKind::Flat,
        ] {
            let sliced: Vec<Vec<f32>> = wins
                .iter()
                .map(|w| {
                    ContextWindowScheduler::slice_5d_temporal(
                        &orig_v,
                        2,
                        37,
                        3,
                        &w.eval_video_indices,
                    )
                })
                .collect();
            let refs: Vec<(&[usize], usize, &[f32])> = wins
                .iter()
                .zip(sliced.iter())
                .map(|(w, s)| {
                    (
                        w.video_indices.as_slice(),
                        usize::from(w.causal_anchor.is_some()),
                        s.as_slice(),
                    )
                })
                .collect();
            let fused = ContextWindowScheduler::fuse_5d_temporal(fm, 2, 37, 3, 5, &refs);
            for (a, b) in orig_v.iter().zip(fused.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "fusion mismatch for {fm:?}: {a} vs {b}"
                );
            }
        }
    }
}
