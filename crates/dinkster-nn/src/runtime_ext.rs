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
        let Some(vid) = self
            .segments
            .iter()
            .find(|s| matches!(s.kind, SegmentKind::Video3D { .. } | SegmentKind::Image2D { .. }))
        else {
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
    AdaLnSingle { num_params: usize },
    AdaLnSegmented { num_segments: usize, hoisted_proj: bool },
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

/// Base dense attention kernel (which `SolSparseConfig` also falls back to on ineligible blocks/steps!).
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
    /// Optional `sol_attn` sparse layer stacked on top of `self.dense`!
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
// 3. Orthogonal `EasyCache` & `LazyCache` Step Caches (Works on BF16 & INT8!)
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

/// Stateful runtime evaluator for `EasyCache` and `LazyCache` matching `dinkster_models/cache.py`!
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
        let start_t = percent_to_sigma_shifted(model_shift, cfg.start_percent);
        let end_t = percent_to_sigma_shifted(model_shift, cfg.end_percent);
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
    pub fn subsample_spatial_5d(x: &[f32], c: usize, t: usize, h: usize, w: usize, sub: usize) -> Vec<f32> {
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

    /// Subsamples a flat packed 3D tensor `[1, 1, N]` as `[..., ::S, ::S]` (`LazyCache` on packed AV latents!).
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
        let sum: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| (x as f64 - y as f64).abs()).sum();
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
    /// If `Some((out_primary, out_secondary))` is returned, the caller skips all 50 DiT blocks (and all PCIe weight streaming!).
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
            // Note: in `dinkster_inference`, `EasyCache` casts `xc` to BF16 before `subsample`!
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
                    self.cumulative_change_rate += self.relative_transformation_rate * ic / prev_norm;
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
                            x_primary.iter().zip(dp.iter()).map(|(&xv, &dv)| xv + dv).collect()
                        };
                        let out_s: Vec<f32> = if self.cfg.kind == StepCacheKind::EasyCache {
                            x_secondary
                                .iter()
                                .zip(ds.iter())
                                .map(|(&xa, &da)| bf16::from_f32(xa).to_f32() + da)
                                .collect()
                        } else {
                            x_secondary.iter().zip(ds.iter()).map(|(&xa, &da)| xa + da).collect()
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
        if let (Some(ref prev_out_sub), Some(prev_norm)) = (&self.out_prev_sub, self.out_prev_norm) {
            let output_change = Self::mean_abs_diff(&out_sub, prev_out_sub);
            if prev_norm > 0.0 {
                self.stats.output_change_rates.push(output_change / prev_norm);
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
            out_primary.iter().zip(x_primary.iter()).map(|(&o, &x)| o - x).collect()
        };
        let ds: Vec<f32> = if self.cfg.kind == StepCacheKind::EasyCache {
            out_secondary
                .iter()
                .zip(x_secondary.iter())
                .map(|(&o, &x)| o - bf16::from_f32(x).to_f32())
                .collect()
        } else {
            out_secondary.iter().zip(x_secondary.iter()).map(|(&o, &x)| o - x).collect()
        };

        self.cache_diff_primary = Some(dp);
        self.cache_diff_secondary = Some(ds);
        self.x_prev_sub = Some(if self.cfg.kind == StepCacheKind::EasyCache {
            x_sub.into_iter().map(|v| bf16::from_f32(v).to_f32()).collect()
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
/// (zero memory or runtime overhead during inference when `None`!).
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
    pub fn alloc(backend: &Arc<CudaBackend>, num_blocks: usize, bytes_per_block: usize) -> Result<Self> {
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
    pub unsafe fn save_forward_async(&mut self, block_idx: usize, dev_act_ptr: *const c_void) -> Result<()> {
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
                    kind: SegmentKind::Video3D { t: 17, h: 15, w: 26 },
                },
            ],
        };
        assert_eq!(layout.sol_sinks(SinkConditioning::Off), ((0, 0), (0, 0)));
        // 290 / 64 ceil = 5 blocks; audio starts at 196 / 64 = 3 -> q_sinks = (3, 5)
        assert_eq!(layout.sol_sinks(SinkConditioning::ExactKv), ((0, 5), (0, 0)));
        assert_eq!(layout.sol_sinks(SinkConditioning::ExactKvAndRows), ((0, 5), (3, 5)));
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
            assert!(rt.stats.total_steps_skipped >= 4, "{kind:?} should skip smooth middle steps");
            assert!(!rt.stats.skipped_step_indices.contains(&0));
            assert!(!rt.stats.skipped_step_indices.contains(&19));
        }
    }
}
