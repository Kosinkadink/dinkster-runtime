//! Generalized N-D Windowed Evaluation & MultiDiffusion Plan (`dinkster-nn::window_plan`).
//.
//! Unifies:
//! 1. Semantic N-D Windowed Evaluation (`MediaAxis::{Temporal, Height, Width}`,
//!    disjoint-axis Cartesian layer composition, wrap-around seamless spatial tiling, static totality
//!    verification, and per-occurrence `FP32` accumulate-then-normalize preserving duplicate indices).
//! 2. Audio-video temporal context windowing (`comfy/context_windows.py`):
//!    `MiniMaxH3` `17n + 5 -> 5n + 2` AV chunk alignment, `sequential_steps` / `sequential_carry`
//!    window-by-window warmup followed by a joint finish, and `Geiru` anti-drift anchors.
//! 3. `AnimateDiff-Evolved`, `Wan 2.1/2.2`, `LTX-2.5 22B`, and `Flux 1/2` + `SDXL` 2D Spatial MultiDiffusion,
//!    so no model ever re-invents its own sliding window or tiling loop.

use crate::runtime_ext::{
    ContextFuseKind, ContextScheduleKind, ContextWindowConfig, ContextWindowScheduler,
};
use anyhow::{bail, Result};
use dinkster_hal::{memset_async, CudaBackend, DType, ManagedWorkspace, PinnedHostBuffer};
use dinkster_kernels::{dk_window_finalize_nd, dk_window_gather_nd, dk_window_scatter_add_nd_f32};
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::Arc;

/// Semantic media axes declared by model families (never raw tensor dimension indices).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MediaAxis {
    Temporal,
    Height,
    Width,
}

/// Cross-stream index projection from primary stream axis coordinates to secondary stream coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModalityIndexProfile {
    /// Identity or affine `sec_idx = i * scale - offset` (e.g. `scale=1, offset=0`).
    IntegerAffine { scale: usize, offset: usize },
    /// Rounded proportional half-open interval `[round(i * ext2 / ext1), round((i+1) * ext2 / ext1))` (e.g. LTX-2.5 audio).
    ProportionalRange,
    /// MiniMax-H3 `FRAME_PER_TOKEN = [1, 4, 4, 4, 4]` (`17` video pixel frames per `5` video latents) -> audio latent range.
    MiniMaxH3Chunk5Audio,
    /// Replicated unchanged per window (e.g. text prompt tokens, global conditioning, or negative-`t` `Ref2VA` references).
    WindowInvariant,
}

/// Canonical 5D view `[outer, full_t, mid_c, full_h, full_w]` mapping any model tensor layout onto
/// `(Temporal, Height, Width)` with zero transpose:
/// - `[B, C, T, H, W]` (`H3`, `Wan`, `LTX-2.5`): `outer = B*C, full_t = T, mid_c = 1, full_h = H, full_w = W`
/// - `[F, C, H, W]` (`AnimateDiff` UNet batch):  `outer = 1,   full_t = F, mid_c = C, full_h = H, full_w = W`
/// - `[B, C, H, W]` (`Flux`, `SDXL`, `SD1.5`):   `outer = B*C, full_t = 1, mid_c = 1, full_h = H, full_w = W`
/// - `[B, C, M, T_a]` (`H3` 1D audio):           `outer = B*C*M, full_t = T_a, mid_c = 1, full_h = 1, full_w = 1`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Canonical5DShape {
    pub outer: usize,
    pub full_t: usize,
    pub mid_c: usize,
    pub full_h: usize,
    pub full_w: usize,
}

impl Canonical5DShape {
    pub fn bcthw(b: usize, c: usize, t: usize, h: usize, w: usize) -> Self {
        Self {
            outer: b * c,
            full_t: t,
            mid_c: 1,
            full_h: h,
            full_w: w,
        }
    }

    pub fn fchw(f: usize, c: usize, h: usize, w: usize) -> Self {
        Self {
            outer: 1,
            full_t: f,
            mid_c: c,
            full_h: h,
            full_w: w,
        }
    }

    pub fn bchw(b: usize, c: usize, h: usize, w: usize) -> Self {
        Self {
            outer: b * c,
            full_t: 1,
            mid_c: 1,
            full_h: h,
            full_w: w,
        }
    }

    pub fn bcmt_audio_1d(bcm: usize, t_aud: usize) -> Self {
        Self {
            outer: bcm,
            full_t: t_aud,
            mid_c: 1,
            full_h: 1,
            full_w: 1,
        }
    }

    pub fn total_elems(&self) -> usize {
        self.outer * self.full_t * self.mid_c * self.full_h * self.full_w
    }
}

/// Declarative geometry capabilities published by a model family (~10 lines per model).
#[derive(Debug, Clone)]
pub struct FamilyMediaDescriptor {
    pub family_name: &'static str,
    pub has_temporal: bool,
    pub temporal_wrappable: bool,
    pub spatial_wrappable: bool,
    /// Optional chunk alignment `(modulus, remainder)` on primary temporal latents (e.g. `(5, 2)` for MiniMax-H3 `5n + 2`).
    pub temporal_chunk_rule: Option<(usize, usize)>,
    /// Secondary modality temporal mapping (if joint audio-video).
    pub secondary_temporal_profile: Option<ModalityIndexProfile>,
}

impl FamilyMediaDescriptor {
    pub fn conv_unet_animatediff() -> Self {
        Self {
            family_name: "conv_unet",
            has_temporal: true,
            temporal_wrappable: true,
            spatial_wrappable: true,
            temporal_chunk_rule: None,
            secondary_temporal_profile: None,
        }
    }

    pub fn flux_mmdit() -> Self {
        Self {
            family_name: "flux_mmdit",
            has_temporal: false,
            temporal_wrappable: false,
            spatial_wrappable: true,
            temporal_chunk_rule: None,
            secondary_temporal_profile: None,
        }
    }

    pub fn qwen_image_mmdit() -> Self {
        Self {
            family_name: "qwen_image",
            has_temporal: false,
            temporal_wrappable: false,
            spatial_wrappable: true,
            temporal_chunk_rule: None,
            secondary_temporal_profile: None,
        }
    }

    pub fn wan_video_dit() -> Self {
        Self {
            family_name: "wan_dit",
            has_temporal: true,
            temporal_wrappable: true,
            spatial_wrappable: false,
            temporal_chunk_rule: None,
            secondary_temporal_profile: None,
        }
    }

    pub fn minimax_h3_av() -> Self {
        Self {
            family_name: "minimax_h3",
            has_temporal: true,
            temporal_wrappable: false,
            spatial_wrappable: false,
            temporal_chunk_rule: Some((5, 2)), // 5n + 2 video latents == 17n + 5 pixel frames
            secondary_temporal_profile: Some(ModalityIndexProfile::MiniMaxH3Chunk5Audio),
        }
    }

    pub fn ltx2_av() -> Self {
        Self {
            family_name: "ltx2_av",
            has_temporal: true,
            temporal_wrappable: true,
            spatial_wrappable: false,
            temporal_chunk_rule: None,
            secondary_temporal_profile: Some(ModalityIndexProfile::ProportionalRange),
        }
    }
}

/// Converts MiniMax-H3 real video frame count (`17n + 5`) into latent frame count (`5n + 2`),
/// matching `comfy_extras.nodes_minimax_h3.video_latent_t`.
#[inline]
pub fn minimax_h3_video_latent_t(real_frames: usize) -> usize {
    if real_frames <= 5 {
        2
    } else {
        ((real_frames - 5) / 17) * 5 + 2
    }
}

/// Sequential window warmup + joint finish configuration, including `Geiru` long-video anti-drift
/// primitives (`Keystone`, `Capstone`, `Late Lock`, and scheduled `Context Noise`).
#[derive(Debug, Clone, PartialEq)]
pub struct SequentialWarmupConfig {
    /// First `sequential_steps` steps sampled window-by-window before joint finish (`0` = all steps joint).
    pub sequential_steps: usize,
    /// Primary-stream latent frames at the end of the previous window held fixed (`denoise_mask = 0`)
    /// during sequential warmup (secondary streams hold their entire overlap fixed).
    pub sequential_carry: usize,
    /// `Geiru` Keystone global pristine anchor latent indices (e.g. `vec![0]` = Frame 0 of Window 0)
    /// pinned across subsequent sliding/continuation windows.
    pub keystone_indices: Vec<usize>,
    /// `Geiru` Capstone structural tail/target anchor latent indices pinned at the tail of non-final windows.
    pub capstone_indices: Vec<usize>,
    /// `Geiru` Late Lock activation start percent in `[0.0, 1.0]` (`0.0` = active from step 0; `0.30` = free motion first).
    pub late_lock_start_percent: f32,
    /// `Geiru` Late Lock activation end percent in `[0.0, 1.0]` (default `1.0`).
    pub late_lock_end_percent: f32,
    /// Optional `Geiru` Context Noise scheduled `(start_aug, end_aug)` conditioning noise augmentation across steps.
    pub context_noise_aug_range: Option<(f32, f32)>,
}

impl Default for SequentialWarmupConfig {
    fn default() -> Self {
        Self {
            sequential_steps: 0,
            sequential_carry: 0,
            keystone_indices: Vec::new(),
            capstone_indices: Vec::new(),
            late_lock_start_percent: 0.0,
            late_lock_end_percent: 1.0,
            context_noise_aug_range: None,
        }
    }
}

impl SequentialWarmupConfig {
    #[inline]
    pub fn is_pinned_global_t(&self, ft: usize) -> bool {
        self.keystone_indices.contains(&ft) || self.capstone_indices.contains(&ft)
    }

    #[inline]
    pub fn is_late_lock_active(&self, step_percent: f32) -> bool {
        step_percent + 1e-6 >= self.late_lock_start_percent
            && step_percent <= self.late_lock_end_percent + 1e-6
    }

    #[inline]
    pub fn eval_context_noise_aug(&self, step_percent: f32, default_aug: f32) -> f32 {
        match self.context_noise_aug_range {
            Some((a0, a1)) => {
                let u = step_percent.clamp(0.0, 1.0);
                (a0 + (a1 - a0) * u).clamp(0.0, 1.0)
            }
            None => default_aug,
        }
    }
}

/// Independently contributed window-plan layer (compose via Cartesian product over disjoint `MediaAxis` sets).
#[derive(Debug, Clone)]
pub enum WindowPlanLayer {
    Temporal {
        config: ContextWindowConfig,
        warmup: SequentialWarmupConfig,
        retain_indices: Vec<usize>,
    },
    Spatial2D {
        tile_h: usize,
        tile_w: usize,
        overlap_h: usize,
        overlap_w: usize,
        wrap_h: bool,
        wrap_w: bool,
        fuse_method: ContextFuseKind,
    },
}

impl WindowPlanLayer {
    pub fn minimax_h3_real_frames(
        real_context_frames: usize,
        real_overlap_frames: usize,
        fuse_method: ContextFuseKind,
        sequential_steps: usize,
        real_carry_frames: usize,
    ) -> Self {
        let ctx_lat = minimax_h3_video_latent_t(real_context_frames.max(22));
        let ov_lat =
            minimax_h3_video_latent_t(real_overlap_frames.max(5)).min(ctx_lat.saturating_sub(5));
        let carry_lat = minimax_h3_video_latent_t(real_carry_frames.max(5));
        Self::Temporal {
            config: ContextWindowConfig {
                schedule: ContextScheduleKind::StandardStatic,
                fuse_method,
                context_length: ctx_lat,
                context_overlap: ov_lat,
                context_stride: 1,
                closed_loop: false,
                causal_window_fix: false, // chunk-aligned 5n+2 windows start on clean causal chunk boundaries!
            },
            warmup: SequentialWarmupConfig {
                sequential_steps,
                sequential_carry: carry_lat,
                ..Default::default()
            },
            retain_indices: Vec::new(),
        }
    }

    pub fn spatial_multidiffusion(
        tile_h: usize,
        tile_w: usize,
        overlap_h: usize,
        overlap_w: usize,
        fuse_method: ContextFuseKind,
    ) -> Self {
        Self::Spatial2D {
            tile_h,
            tile_w,
            overlap_h,
            overlap_w,
            wrap_h: false,
            wrap_w: false,
            fuse_method,
        }
    }

    pub fn claimed_axes(&self) -> Vec<MediaAxis> {
        match self {
            Self::Temporal { .. } => vec![MediaAxis::Temporal],
            Self::Spatial2D { .. } => vec![MediaAxis::Height, MediaAxis::Width],
        }
    }
}

/// One concrete joint window in `CompositeWindowPlan` for a specific denoising step.
#[derive(Debug, Clone)]
pub struct JointWindow {
    pub joint_idx: usize,
    /// Semantic output indices along `Temporal` (`[0]` when `full_t == 1`).
    pub t_indices: Vec<usize>,
    /// Model-evaluated indices along `Temporal` (`[causal_anchor] + t_indices` when `t_skip_front == 1`).
    pub eval_t_indices: Vec<usize>,
    /// Number of leading structural anchor rows in `eval_t_indices` dropped before merge (`0` or `1`).
    pub t_skip_front: usize,
    pub t_weights: Vec<f32>,
    /// Semantic & evaluated indices along `Height`.
    pub h_indices: Vec<usize>,
    pub h_weights: Vec<f32>,
    /// Semantic & evaluated indices along `Width`.
    pub w_indices: Vec<usize>,
    pub w_weights: Vec<f32>,
    /// Optional secondary modality (e.g. audio) temporal indices & weights.
    pub secondary_t_indices: Vec<usize>,
    pub secondary_t_weights: Vec<f32>,
}

/// Compiled, totality-verified N-D Cartesian Window Plan for a generation invocation.
#[derive(Debug, Clone)]
pub struct CompositeWindowPlan {
    pub family: FamilyMediaDescriptor,
    pub primary_shape: Canonical5DShape,
    pub secondary_t_extent: usize,
    temporal_layer: Option<(ContextWindowConfig, SequentialWarmupConfig, Vec<usize>)>,
    spatial_layer: Option<(usize, usize, usize, usize, bool, bool, ContextFuseKind)>,
}

fn build_1d_spatial_tiles(
    full_ext: usize,
    tile: usize,
    overlap: usize,
    wrap: bool,
) -> Vec<Vec<usize>> {
    if tile == 0 || full_ext <= tile {
        return vec![(0..full_ext).collect()];
    }
    let step = tile.saturating_sub(overlap).max(1);
    let mut out = Vec::new();
    if wrap {
        // Seamless wrap-around spatial tiling: last tile wraps modulo `full_ext` across the edge seam!
        let mut start = 0usize;
        while start < full_ext {
            out.push((0..tile).map(|k| (start + k) % full_ext).collect());
            start += step;
        }
    } else {
        let mut start = 0usize;
        while start < full_ext {
            if start + tile >= full_ext {
                let s = full_ext - tile;
                out.push((s..s + tile).collect());
                break;
            }
            out.push((start..start + tile).collect());
            start += step;
        }
    }
    out
}

fn has_wrapped_order(indices: &[usize]) -> bool {
    for w in indices.windows(2) {
        if w[1] < w[0] {
            return true;
        }
    }
    false
}

impl CompositeWindowPlan {
    /// Compiles and validates an ordered set of `WindowPlanLayer`s against `family` and `primary_shape`,
    /// proving axis disjointness, wrappability rules, merge compatibility, and step-0 coordinate totality.
    pub fn compile(
        family: FamilyMediaDescriptor,
        primary_shape: Canonical5DShape,
        secondary_t_extent: usize,
        layers: Vec<WindowPlanLayer>,
    ) -> Result<Self> {
        let mut claimed = BTreeSet::new();
        let mut temporal_layer = None;
        let mut spatial_layer = None;
        let num_layers = layers.len();

        for layer in layers {
            for ax in layer.claimed_axes() {
                if !claimed.insert(ax) {
                    bail!(
                        "CompositeWindowPlan compile refusal: overlapping axis claim on {:?} for family '{}'",
                        ax,
                        family.family_name
                    );
                }
            }
            match layer {
                WindowPlanLayer::Temporal {
                    config,
                    warmup,
                    retain_indices,
                } => {
                    if !family.has_temporal && primary_shape.full_t > 1 {
                        bail!(
                            "CompositeWindowPlan compile refusal: family '{}' does not support temporal slicing",
                            family.family_name
                        );
                    }
                    if config.schedule == ContextScheduleKind::LoopedUniform
                        && !family.temporal_wrappable
                    {
                        bail!(
                            "CompositeWindowPlan compile refusal: LoopedUniform wraps temporal axis, which is non-wrappable on '{}'",
                            family.family_name
                        );
                    }
                    if num_layers > 1 && config.fuse_method == ContextFuseKind::Relative {
                        bail!(
                            "CompositeWindowPlan compile refusal: order-dependent 'relative' fuse is invalid in multi-layer composites"
                        );
                    }
                    temporal_layer = Some((config, warmup, retain_indices));
                }
                WindowPlanLayer::Spatial2D {
                    tile_h,
                    tile_w,
                    overlap_h,
                    overlap_w,
                    wrap_h,
                    wrap_w,
                    fuse_method,
                } => {
                    if (wrap_h || wrap_w) && !family.spatial_wrappable {
                        bail!(
                            "CompositeWindowPlan compile refusal: wrapped spatial tiling requested on non-wrappable family '{}'",
                            family.family_name
                        );
                    }
                    if num_layers > 1 && fuse_method == ContextFuseKind::Relative {
                        bail!(
                            "CompositeWindowPlan compile refusal: order-dependent 'relative' fuse is invalid in multi-layer composites"
                        );
                    }
                    spatial_layer = Some((
                        tile_h,
                        tile_w,
                        overlap_h,
                        overlap_w,
                        wrap_h,
                        wrap_w,
                        fuse_method,
                    ));
                }
            }
        }

        let plan = Self {
            family,
            primary_shape,
            secondary_t_extent,
            temporal_layer,
            spatial_layer,
        };
        // Static totality proof at step 0 (and verify positive finite denominator over every coordinate)
        let step0_windows = plan.windows_for_step(0)?;
        plan.verify_totality(&step0_windows)?;
        Ok(plan)
    }

    pub fn warmup_config(&self) -> SequentialWarmupConfig {
        self.temporal_layer
            .as_ref()
            .map(|(_, w, _)| w.clone())
            .unwrap_or_default()
    }

    /// Returns `true` when windowing actually subdivides the primary geometry into > 1 joint window.
    pub fn is_active(&self) -> bool {
        let t_sub = self
            .temporal_layer
            .as_ref()
            .map(|(cfg, _, _)| self.primary_shape.full_t > cfg.context_length)
            .unwrap_or(false);
        let s_sub = self
            .spatial_layer
            .as_ref()
            .map(|&(th, tw, _, _, _, _, _)| {
                (th > 0 && self.primary_shape.full_h > th)
                    || (tw > 0 && self.primary_shape.full_w > tw)
            })
            .unwrap_or(false);
        t_sub || s_sub
    }

    /// Maximum `(eval_t, sub_h, sub_w)` single-window dimensions across any step, used by
    /// `VramOrchestrator` so activation scratch is bounded to ONE window (`O(1)` flat VRAM).
    pub fn max_window_dims(&self) -> (usize, usize, usize) {
        let max_t = match &self.temporal_layer {
            Some((cfg, _, _)) => {
                let base_t = cfg.context_length.min(self.primary_shape.full_t);
                base_t + usize::from(cfg.causal_window_fix && self.primary_shape.full_t > base_t)
            }
            None => self.primary_shape.full_t,
        };
        let (max_h, max_w) = match self.spatial_layer {
            Some((th, tw, _, _, _, _, _)) => (
                if th > 0 {
                    th.min(self.primary_shape.full_h)
                } else {
                    self.primary_shape.full_h
                },
                if tw > 0 {
                    tw.min(self.primary_shape.full_w)
                } else {
                    self.primary_shape.full_w
                },
            ),
            None => (self.primary_shape.full_h, self.primary_shape.full_w),
        };
        (max_t.max(1), max_h.max(1), max_w.max(1))
    }

    /// Enumerates all Cartesian `JointWindow`s in canonical lexicographic `(Temporal, Height, Width)` order for `step_idx`.
    pub fn windows_for_step(&self, step_idx: usize) -> Result<Vec<JointWindow>> {
        let full_t = self.primary_shape.full_t;
        let full_h = self.primary_shape.full_h;
        let full_w = self.primary_shape.full_w;

        let t_specs: Vec<(
            Vec<usize>,
            Vec<usize>,
            usize,
            Vec<f32>,
            Vec<usize>,
            Vec<f32>,
        )> = if let Some((cfg, warmup, retain)) = &self.temporal_layer {
            let raw_t = ContextWindowScheduler::create_windows(cfg, full_t, step_idx);
            let mut coverage = vec![0usize; full_t.max(1)];
            for win in &raw_t {
                for &ft in win {
                    if ft < coverage.len() {
                        coverage[ft] += 1;
                    }
                }
            }
            let ratio = if full_t > 0 {
                (self.secondary_t_extent as f64) / (full_t as f64)
            } else {
                1.0
            };
            let sec_ov = ((cfg.context_overlap as f64) * ratio).round().max(0.0) as usize;
            let num_raw_wins = raw_t.len();
            let mut v = Vec::with_capacity(num_raw_wins);
            for (win_i, mut t_idx) in raw_t.into_iter().enumerate() {
                if !self.family.temporal_wrappable && has_wrapped_order(&t_idx) {
                    bail!(
                        "Wrapped temporal window generated on non-wrappable family '{}'",
                        self.family.family_name
                    );
                }
                let mut pinned_slot_flags = vec![false; t_idx.len()];
                for (pos, &r_idx) in retain.iter().enumerate() {
                    if pos < t_idx.len() && r_idx < full_t {
                        let old = t_idx[pos];
                        if old == r_idx || coverage[old] > 1 {
                            if old != r_idx {
                                coverage[old] -= 1;
                                coverage[r_idx] += 1;
                            }
                            t_idx[pos] = r_idx;
                            pinned_slot_flags[pos] = true;
                        }
                    }
                }
                // `Geiru` Keystone (front global anchors on windows `win_i >= 1`) & Capstone
                // (tail structural anchors on non-final windows `win_i + 1 < num_raw_wins`):
                // totality-preserving (`coverage[old] > 1`) & constant-window-length (`0` CUgraph miss)
                if win_i >= 1 && !warmup.keystone_indices.is_empty() {
                    let mut slot = 0usize;
                    for &ks in &warmup.keystone_indices {
                        if ks < full_t && !t_idx.contains(&ks) && slot + 2 < t_idx.len() {
                            let old = t_idx[slot];
                            if coverage[old] > 1 {
                                coverage[old] -= 1;
                                coverage[ks] += 1;
                                t_idx[slot] = ks;
                                pinned_slot_flags[slot] = true;
                                slot += 1;
                            }
                        }
                    }
                }
                if win_i + 1 < num_raw_wins && !warmup.capstone_indices.is_empty() {
                    let mut back_off = 0usize;
                    for &cs in warmup.capstone_indices.iter().rev() {
                        if cs < full_t && !t_idx.contains(&cs) && back_off + 2 < t_idx.len() {
                            let pos = t_idx.len() - 1 - back_off;
                            if !pinned_slot_flags[pos] {
                                let old = t_idx[pos];
                                if coverage[old] > 1 {
                                    coverage[old] -= 1;
                                    coverage[cs] += 1;
                                    t_idx[pos] = cs;
                                    pinned_slot_flags[pos] = true;
                                    back_off += 1;
                                }
                            }
                        }
                    }
                }
                let anchor = if cfg.causal_window_fix && !t_idx.is_empty() && t_idx[0] > 0 {
                    Some(t_idx[0] - 1)
                } else {
                    None
                };
                let mut eval_t = Vec::with_capacity(t_idx.len() + usize::from(anchor.is_some()));
                if let Some(a) = anchor {
                    eval_t.push(a);
                }
                eval_t.extend_from_slice(&t_idx);
                // Wrap-seam-aware weights: wrapped windows use Pyramid/Flat cleanly across seam;
                // remote pinned Keystone/Capstone conditioning slots contribute low non-zero fusion weight (`0.02`)
                // so Window 0 / final window dominate their native frames while every window attends to the anchor!
                let mut tw = if has_wrapped_order(&t_idx)
                    && cfg.fuse_method == ContextFuseKind::OverlapLinear
                {
                    ContextWindowScheduler::compute_weights(
                        ContextFuseKind::Pyramid,
                        &t_idx,
                        full_t,
                        cfg.context_overlap,
                    )
                } else {
                    ContextWindowScheduler::compute_weights(
                        cfg.fuse_method,
                        &t_idx,
                        full_t,
                        cfg.context_overlap,
                    )
                };
                for (pos, &is_pin) in pinned_slot_flags.iter().enumerate() {
                    if is_pin {
                        tw[pos] = tw[pos].min(0.02).max(1e-3);
                    }
                }
                let (sec_idx, sec_w) = if self.secondary_t_extent > 0 {
                    let s_idx = match self.family.secondary_temporal_profile {
                        Some(ModalityIndexProfile::MiniMaxH3Chunk5Audio) => {
                            ContextWindowScheduler::map_h3_window_to_audio(
                                &t_idx,
                                full_t,
                                self.secondary_t_extent,
                            )
                        }
                        Some(ModalityIndexProfile::ProportionalRange) => {
                            ContextWindowScheduler::map_proportional_window_to_audio(
                                &t_idx,
                                full_t,
                                self.secondary_t_extent,
                            )
                        }
                        Some(ModalityIndexProfile::IntegerAffine { scale, offset }) => t_idx
                            .iter()
                            .flat_map(|&i| {
                                let base = i.saturating_mul(scale).saturating_sub(offset);
                                base..(base + scale).min(self.secondary_t_extent)
                            })
                            .collect(),
                        _ => Vec::new(),
                    };
                    let sw = ContextWindowScheduler::compute_weights(
                        cfg.fuse_method,
                        &s_idx,
                        self.secondary_t_extent,
                        sec_ov,
                    );
                    (s_idx, sw)
                } else {
                    (Vec::new(), Vec::new())
                };
                v.push((
                    t_idx,
                    eval_t,
                    usize::from(anchor.is_some()),
                    tw,
                    sec_idx,
                    sec_w,
                ));
            }
            v
        } else {
            vec![(
                (0..full_t).collect(),
                (0..full_t).collect(),
                0usize,
                vec![1.0f32; full_t],
                (0..self.secondary_t_extent).collect(),
                vec![1.0f32; self.secondary_t_extent],
            )]
        };

        let (h_specs, w_specs) = if let Some((th, tw, ovh, ovw, wrh, wrw, fuse)) =
            self.spatial_layer
        {
            let h_tiles = build_1d_spatial_tiles(full_h, th, ovh, wrh);
            let w_tiles = build_1d_spatial_tiles(full_w, tw, ovw, wrw);
            let hs: Vec<(Vec<usize>, Vec<f32>)> = h_tiles
                .into_iter()
                .map(|hi| {
                    let eff_fuse = if wrh && fuse == ContextFuseKind::OverlapLinear {
                        ContextFuseKind::Pyramid
                    } else {
                        fuse
                    };
                    let hw = ContextWindowScheduler::compute_weights(eff_fuse, &hi, full_h, ovh);
                    (hi, hw)
                })
                .collect();
            let ws: Vec<(Vec<usize>, Vec<f32>)> = w_tiles
                .into_iter()
                .map(|wi| {
                    let eff_fuse = if wrw && fuse == ContextFuseKind::OverlapLinear {
                        ContextFuseKind::Pyramid
                    } else {
                        fuse
                    };
                    let ww = ContextWindowScheduler::compute_weights(eff_fuse, &wi, full_w, ovw);
                    (wi, ww)
                })
                .collect();
            (hs, ws)
        } else {
            (
                vec![((0..full_h).collect(), vec![1.0f32; full_h])],
                vec![((0..full_w).collect(), vec![1.0f32; full_w])],
            )
        };

        let mut joint = Vec::with_capacity(t_specs.len() * h_specs.len() * w_specs.len());
        let mut j_idx = 0usize;
        for (t_idx, eval_t, skip_f, tw, sec_idx, sec_w) in &t_specs {
            for (h_idx, hw) in &h_specs {
                for (w_idx, ww) in &w_specs {
                    joint.push(JointWindow {
                        joint_idx: j_idx,
                        t_indices: t_idx.clone(),
                        eval_t_indices: eval_t.clone(),
                        t_skip_front: *skip_f,
                        t_weights: tw.clone(),
                        h_indices: h_idx.clone(),
                        h_weights: hw.clone(),
                        w_indices: w_idx.clone(),
                        w_weights: ww.clone(),
                        secondary_t_indices: sec_idx.clone(),
                        secondary_t_weights: sec_w.clone(),
                    });
                    j_idx += 1;
                }
            }
        }
        Ok(joint)
    }

    /// Static compile-time totality check: every semantic coordinate `(t, h, w)` must
    /// receive a strictly positive, finite aggregate occurrence weight.
    pub fn verify_totality(&self, windows: &[JointWindow]) -> Result<()> {
        let ft = self.primary_shape.full_t;
        let fh = self.primary_shape.full_h;
        let fw = self.primary_shape.full_w;
        let mut denom = vec![0.0f32; ft * fh * fw];
        for jw in windows {
            for (ti, &t_out) in jw.t_indices.iter().enumerate() {
                if t_out >= ft {
                    bail!("JointWindow out-of-range temporal index {t_out} >= {ft}");
                }
                let wt = jw.t_weights[ti];
                for (hi, &h_out) in jw.h_indices.iter().enumerate() {
                    if h_out >= fh {
                        bail!("JointWindow out-of-range height index {h_out} >= {fh}");
                    }
                    let wth = wt * jw.h_weights[hi];
                    for (wi, &w_out) in jw.w_indices.iter().enumerate() {
                        if w_out >= fw {
                            bail!("JointWindow out-of-range width index {w_out} >= {fw}");
                        }
                        let prod = wth * jw.w_weights[wi];
                        denom[(t_out * fh + h_out) * fw + w_out] += prod;
                    }
                }
            }
        }
        for (coord, &w_sum) in denom.iter().enumerate() {
            if !w_sum.is_finite() || w_sum <= 0.0 {
                bail!(
                    "CompositeWindowPlan totality refusal: coordinate linear_idx={coord} received non-positive weight {w_sum}"
                );
            }
        }
        Ok(())
    }

    /// Reference deterministic CPU per-occurrence `FP32` accumulate-then-normalize over `[outer, T, mid_c, H, W]`.
    /// Every occurrence in `jw.{t,h,w}_indices` accumulates independently, fixing duplicate-index drops!
    pub fn fuse_cpu_f32(
        &self,
        windows: &[JointWindow],
        raw_outputs: &[&[f32]],
    ) -> Result<Vec<f32>> {
        if windows.len() != raw_outputs.len() {
            bail!("fuse_cpu_f32: windows.len() != raw_outputs.len()");
        }
        let sh = self.primary_shape;
        let mut acc_val = vec![0.0f32; sh.total_elems()];
        let mut acc_w = vec![0.0f32; sh.full_t * sh.full_h * sh.full_w];

        for (jw, &raw) in windows.iter().zip(raw_outputs.iter()) {
            let sub_t = jw.t_indices.len();
            let sub_h = jw.h_indices.len();
            let sub_w = jw.w_indices.len();
            let expected_min = sh.outer * (sub_t + jw.t_skip_front) * sh.mid_c * sub_h * sub_w;
            if raw.len() < expected_min {
                bail!(
                    "fuse_cpu_f32: window {} output too small ({} < {})",
                    jw.joint_idx,
                    raw.len(),
                    expected_min
                );
            }
            let sub_t_raw = raw.len() / (sh.outer * sh.mid_c * sub_h * sub_w);

            for (ti, &ft) in jw.t_indices.iter().enumerate() {
                let wt = jw.t_weights[ti];
                let raw_ti = ti + jw.t_skip_front;
                for (hi, &fh) in jw.h_indices.iter().enumerate() {
                    let wth = wt * jw.h_weights[hi];
                    for (wi, &fw) in jw.w_indices.iter().enumerate() {
                        let w_prod = wth * jw.w_weights[wi];
                        acc_w[(ft * sh.full_h + fh) * sh.full_w + fw] += w_prod;
                        for o in 0..sh.outer {
                            for mc in 0..sh.mid_c {
                                let src_i = ((((o * sub_t_raw + raw_ti) * sh.mid_c + mc) * sub_h
                                    + hi)
                                    * sub_w)
                                    + wi;
                                let dst_i = ((((o * sh.full_t + ft) * sh.mid_c + mc) * sh.full_h
                                    + fh)
                                    * sh.full_w)
                                    + fw;
                                acc_val[dst_i] += raw[src_i] * w_prod;
                            }
                        }
                    }
                }
            }
        }

        for o in 0..sh.outer {
            for ft in 0..sh.full_t {
                for mc in 0..sh.mid_c {
                    for fh in 0..sh.full_h {
                        for fw in 0..sh.full_w {
                            let denom = acc_w[(ft * sh.full_h + fh) * sh.full_w + fw];
                            let dst_i = ((((o * sh.full_t + ft) * sh.mid_c + mc) * sh.full_h + fh)
                                * sh.full_w)
                                + fw;
                            acc_val[dst_i] = if denom > 0.0 {
                                acc_val[dst_i] / denom
                            } else {
                                0.0
                            };
                        }
                    }
                }
            }
        }
        Ok(acc_val)
    }

    /// Gathers `jw.eval_t_indices x jw.h_indices x jw.w_indices` on CPU from `[outer, T, mid_c, H, W]`.
    pub fn gather_cpu_f32(&self, full: &[f32], jw: &JointWindow) -> Result<Vec<f32>> {
        let sh = self.primary_shape;
        if full.len() != sh.total_elems() {
            bail!(
                "gather_cpu_f32: expected {} elems, got {}",
                sh.total_elems(),
                full.len()
            );
        }
        let sub_t = jw.eval_t_indices.len();
        let sub_h = jw.h_indices.len();
        let sub_w = jw.w_indices.len();
        let mut out = vec![0.0f32; sh.outer * sub_t * sh.mid_c * sub_h * sub_w];
        for o in 0..sh.outer {
            for (ti, &ft) in jw.eval_t_indices.iter().enumerate() {
                for mc in 0..sh.mid_c {
                    for (hi, &fh) in jw.h_indices.iter().enumerate() {
                        for (wi, &fw) in jw.w_indices.iter().enumerate() {
                            let src_i = ((((o * sh.full_t + ft) * sh.mid_c + mc) * sh.full_h + fh)
                                * sh.full_w)
                                + fw;
                            let dst_i =
                                ((((o * sub_t + ti) * sh.mid_c + mc) * sub_h + hi) * sub_w) + wi;
                            out[dst_i] = full[src_i];
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Gathers secondary temporal stream `[sec_outer, secondary_t_extent]` for `jw.secondary_t_indices`.
    pub fn gather_secondary_cpu_f32(
        &self,
        full_sec: &[f32],
        sec_outer: usize,
        jw: &JointWindow,
    ) -> Result<Vec<f32>> {
        if self.secondary_t_extent == 0 || full_sec.is_empty() || jw.secondary_t_indices.is_empty()
        {
            return Ok(Vec::new());
        }
        if full_sec.len() != sec_outer * self.secondary_t_extent {
            bail!(
                "gather_secondary_cpu_f32: expected {} elems, got {}",
                sec_outer * self.secondary_t_extent,
                full_sec.len()
            );
        }
        let sub_t = jw.secondary_t_indices.len();
        let mut out = vec![0.0f32; sec_outer * sub_t];
        for o in 0..sec_outer {
            for (ti, &ft) in jw.secondary_t_indices.iter().enumerate() {
                out[o * sub_t + ti] = full_sec[o * self.secondary_t_extent + ft];
            }
        }
        Ok(out)
    }

    /// Per-occurrence `FP32` accumulate-then-normalize for secondary temporal stream `[sec_outer, secondary_t_extent]`.
    pub fn fuse_secondary_cpu_f32(
        &self,
        sec_outer: usize,
        windows: &[JointWindow],
        raw_sec: &[&[f32]],
    ) -> Result<Vec<f32>> {
        if self.secondary_t_extent == 0 || sec_outer == 0 {
            return Ok(Vec::new());
        }
        if windows.len() != raw_sec.len() {
            bail!("fuse_secondary_cpu_f32: windows.len() != raw_sec.len()");
        }
        let full_t = self.secondary_t_extent;
        let mut acc_val = vec![0.0f32; sec_outer * full_t];
        let mut acc_w = vec![0.0f32; full_t];
        for (jw, &raw) in windows.iter().zip(raw_sec.iter()) {
            let sub_t = jw.secondary_t_indices.len();
            if raw.len() != sec_outer * sub_t {
                bail!(
                    "fuse_secondary_cpu_f32: window {} expected {} elems, got {}",
                    jw.joint_idx,
                    sec_outer * sub_t,
                    raw.len()
                );
            }
            for (ti, &ft) in jw.secondary_t_indices.iter().enumerate() {
                let w = jw.secondary_t_weights[ti];
                acc_w[ft] += w;
                for o in 0..sec_outer {
                    acc_val[o * full_t + ft] += raw[o * sub_t + ti] * w;
                }
            }
        }
        for o in 0..sec_outer {
            for ft in 0..full_t {
                let d = acc_w[ft];
                acc_val[o * full_t + ft] = if d > 0.0 {
                    acc_val[o * full_t + ft] / d
                } else {
                    0.0
                };
            }
        }
        Ok(acc_val)
    }
}

/// Computes per-frame 1D `denoise_mask` (`1.0` = denoise, `0.0` = hold previous window's clean prediction)
/// for sequential window warmup (`context_windows.py`).
///
/// Returns `(mask_1d, new_owned_end, copy_range_local_start_and_len)`:
/// - On `is_primary_stream == true`: holds `min(held, sequential_carry)` frames at the tail of the overlap
///   (`start = max(0, held - sequential_carry)`, `len = held - start`), regenerating earlier overlap frames!
/// - On `is_primary_stream == false` (e.g. audio): holds the entire `0..held` overlap!
/// - `copy_range` (`(local_offset, count)`) tells the caller which output frames this window newly owns
///   (since the first window to sample a row owns its state at `sigmas[sequential_steps]`).
pub fn compute_core761_sequential_window_mask(
    window_indices: &[usize],
    owned_end: usize,
    sequential_carry: usize,
    is_primary_stream: bool,
) -> (Option<Vec<f32>>, usize, (usize, usize)) {
    if window_indices.is_empty() {
        return (None, owned_end, (0, 0));
    }
    let w0 = window_indices[0];
    let held = owned_end.saturating_sub(w0).min(window_indices.len());
    let mask = if held > 0 {
        let start = if is_primary_stream {
            held.saturating_sub(sequential_carry)
        } else {
            0usize
        };
        let hold_len = held.saturating_sub(start);
        if hold_len > 0 {
            let mut m = vec![1.0f32; window_indices.len()];
            for v in &mut m[start..start + hold_len] {
                *v = 0.0f32;
            }
            Some(m)
        } else {
            None
        }
    } else {
        None
    };
    let local_new_start = held;
    let new_count = window_indices.len().saturating_sub(local_new_start);
    let next_owned = (*window_indices.last().unwrap() + 1).max(owned_end);
    (mask, next_owned, (local_new_start, new_count))
}

/// GPU-resident scratch workspace for N-D `CompositeWindowPlan` gather + per-occurrence atomic FP32 scatter-fuse!
pub struct GpuWindowMergeWorkspace {
    backend: Arc<CudaBackend>,
    shape: Canonical5DShape,
    // One workspace holding, in order: f32 values [outer * full_t * mid_c * full_h * full_w],
    // f32 weights [full_t * full_h * full_w] at `off_w`, and the ring of i32 indices and f32
    // weights per window op at `off_meta`.
    mem: ManagedWorkspace,
    val_bytes: usize,
    off_w: usize,
    w_bytes: usize,
    off_meta: usize,
    meta_pin: PinnedHostBuffer,
    meta_cap: usize,
    meta_cursor: usize,
}

impl GpuWindowMergeWorkspace {
    pub fn alloc(backend: &Arc<CudaBackend>, shape: Canonical5DShape) -> Result<Self> {
        let val_bytes = (shape.total_elems() * 4).max(256);
        let w_bytes = (shape.full_t * shape.full_h * shape.full_w * 4).max(256);
        // Ring-buffered metadata arena (`>= 1 MiB`) so back-to-back async `CUgraph` window launches
        // never overwrite pinned host indices/weights while prior `cuMemcpyHtoDAsync` DMAs are in flight!
        let per_op_est = ((shape.full_t + shape.full_h + shape.full_w) * 16).max(1024);
        let meta_bytes = (per_op_est * 256).max(1 << 20);
        let align = |v: usize| (v + 255) & !255;
        let off_w = align(val_bytes);
        let off_meta = off_w + align(w_bytes);
        Ok(Self {
            backend: Arc::clone(backend),
            shape,
            mem: ManagedWorkspace::with_bytes(backend, off_meta + meta_bytes)?,
            val_bytes,
            off_w,
            w_bytes,
            off_meta,
            meta_pin: PinnedHostBuffer::alloc(meta_bytes)?,
            meta_cap: meta_bytes,
            meta_cursor: 0,
        })
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.mem.mapped_bytes()
    }

    /// Takes the memory back after `leave_idle`. The accumulators hold nothing until the
    /// next `reset_accumulators`.
    pub fn activate(&mut self) -> Result<()> {
        if self.mem.fit(self.off_meta + self.meta_cap)? {
            self.meta_cursor = 0;
        }
        Ok(())
    }

    /// Lets the pool take the memory back between passes.
    pub fn leave_idle(&mut self) {
        self.mem.leave_idle();
    }

    pub fn reset_accumulators(&self) -> Result<()> {
        let stream = self.backend.compute_stream();
        self.backend.bind_thread();
        // SAFETY: both ranges lie inside the workspace.
        unsafe {
            memset_async(self.mem.as_mut_ptr(), 0, self.val_bytes, stream)?;
            memset_async(self.mem.ptr_offset(self.off_w), 0, self.w_bytes, stream)
        }
    }

    fn upload_window_meta(
        &mut self,
        t_idxs: &[usize],
        h_idxs: &[usize],
        w_idxs: &[usize],
        t_weights: Option<&[f32]>,
        h_weights: Option<&[f32]>,
        w_weights: Option<&[f32]>,
    ) -> Result<(
        *const i32,
        *const i32,
        *const i32,
        *const f32,
        *const f32,
        *const f32,
    )> {
        let align16 = |x: usize| (x + 15) & !15;
        let needed = align16(t_idxs.len() * 4)
            + align16(h_idxs.len() * 4)
            + align16(w_idxs.len() * 4)
            + t_weights.map(|s| align16(s.len() * 4)).unwrap_or(0)
            + h_weights.map(|s| align16(s.len() * 4)).unwrap_or(0)
            + w_weights.map(|s| align16(s.len() * 4)).unwrap_or(0)
            + 64;
        if needed > self.meta_cap {
            bail!(
                "GpuWindowMergeWorkspace metadata op ({needed} B) exceeds ring capacity ({} B)",
                self.meta_cap
            );
        }
        if self.meta_cursor + needed > self.meta_cap {
            // Drain in-flight async `cuMemcpyHtoDAsync` reads before wrapping the pinned host ring!
            self.backend.sync_compute()?;
            self.meta_cursor = 0;
        }
        let base_off = self.meta_cursor;
        let mut cursor = base_off;
        let buf = self.meta_pin.as_mut_slice();

        let push_i32 = |slice: &[usize], cur: &mut usize, dst: &mut [u8]| -> usize {
            let off = *cur;
            for (k, &v) in slice.iter().enumerate() {
                let bytes = (v as i32).to_le_bytes();
                dst[off + k * 4..off + (k + 1) * 4].copy_from_slice(&bytes);
            }
            *cur = align16(off + slice.len() * 4);
            off
        };
        let push_f32 = |slice: &[f32], cur: &mut usize, dst: &mut [u8]| -> usize {
            let off = *cur;
            let raw: &[u8] = bytemuck::cast_slice(slice);
            dst[off..off + raw.len()].copy_from_slice(raw);
            *cur = align16(off + raw.len());
            off
        };

        let off_ti = push_i32(t_idxs, &mut cursor, buf);
        let off_hi = push_i32(h_idxs, &mut cursor, buf);
        let off_wi = push_i32(w_idxs, &mut cursor, buf);
        let off_tw = t_weights.map(|s| push_f32(s, &mut cursor, buf));
        let off_hw = h_weights.map(|s| push_f32(s, &mut cursor, buf));
        let off_ww = w_weights.map(|s| push_f32(s, &mut cursor, buf));

        let copy_len = cursor - base_off;
        self.mem.copy_from_host_async(
            self.off_meta + base_off,
            &self.meta_pin.as_slice()[base_off..cursor],
            self.backend.compute_stream(),
        )?;
        self.meta_cursor = (base_off + copy_len + 63) & !63;

        let base = self.mem.ptr_offset(self.off_meta) as *const u8;
        unsafe {
            Ok((
                base.add(off_ti) as *const i32,
                base.add(off_hi) as *const i32,
                base.add(off_wi) as *const i32,
                off_tw
                    .map(|o| base.add(o) as *const f32)
                    .unwrap_or(std::ptr::null()),
                off_hw
                    .map(|o| base.add(o) as *const f32)
                    .unwrap_or(std::ptr::null()),
                off_ww
                    .map(|o| base.add(o) as *const f32)
                    .unwrap_or(std::ptr::null()),
            ))
        }
    }

    fn dtype_code(dt: DType) -> Result<i32> {
        match dt {
            DType::F32 => Ok(0),
            DType::BF16 => Ok(1),
            DType::F16 => Ok(2),
            other => bail!("GpuWindowMergeWorkspace unsupported dtype {other:?}"),
        }
    }

    pub fn shape(&self) -> Canonical5DShape {
        self.shape
    }

    /// Gathers `jw.eval_t_indices x jw.h_indices x jw.w_indices` from `full_src_dev` (with custom `src_shape`,
    /// e.g. `in_channels = 36` on `Wan I2V` when workspace accumulators have `out_channels = 16`) into `sub_dst_dev`.
    pub unsafe fn gather_joint_window_shaped(
        &mut self,
        src_shape: Canonical5DShape,
        jw: &JointWindow,
        full_src_dev: *const c_void,
        sub_dst_dev: *mut c_void,
        dtype: DType,
    ) -> Result<()> {
        let code = Self::dtype_code(dtype)?;
        let (ti_p, hi_p, wi_p, _, _, _) = self.upload_window_meta(
            &jw.eval_t_indices,
            &jw.h_indices,
            &jw.w_indices,
            None,
            None,
            None,
        )?;
        dk_window_gather_nd(
            full_src_dev,
            ti_p,
            hi_p,
            wi_p,
            sub_dst_dev,
            src_shape.outer as i32,
            src_shape.full_t as i32,
            src_shape.mid_c as i32,
            src_shape.full_h as i32,
            src_shape.full_w as i32,
            jw.eval_t_indices.len() as i32,
            jw.h_indices.len() as i32,
            jw.w_indices.len() as i32,
            code,
            self.backend.compute_stream(),
        );
        Ok(())
    }

    /// Gathers `jw.eval_t_indices x jw.h_indices x jw.w_indices` from `full_src_dev` into `sub_dst_dev`.
    pub unsafe fn gather_joint_window(
        &mut self,
        jw: &JointWindow,
        full_src_dev: *const c_void,
        sub_dst_dev: *mut c_void,
        dtype: DType,
    ) -> Result<()> {
        self.gather_joint_window_shaped(self.shape, jw, full_src_dev, sub_dst_dev, dtype)
    }

    /// Scatter-accumulates a single evaluated `JointWindow` output (`sub_src_dev`) into `FP32` accumulators,
    /// stripping `jw.t_skip_front` causal anchor frames and `extra_trailing_t` guide frames!
    pub unsafe fn scatter_add_joint_window(
        &mut self,
        jw: &JointWindow,
        sub_src_dev: *const c_void,
        extra_trailing_t: usize,
        dtype: DType,
    ) -> Result<()> {
        let code = Self::dtype_code(dtype)?;
        let (ti_p, hi_p, wi_p, tw_p, hw_p, ww_p) = self.upload_window_meta(
            &jw.t_indices,
            &jw.h_indices,
            &jw.w_indices,
            Some(&jw.t_weights),
            Some(&jw.h_weights),
            Some(&jw.w_weights),
        )?;
        let sub_t = jw.t_indices.len();
        let sub_t_raw = sub_t + jw.t_skip_front + extra_trailing_t;
        dk_window_scatter_add_nd_f32(
            sub_src_dev,
            ti_p,
            hi_p,
            wi_p,
            tw_p,
            hw_p,
            ww_p,
            self.mem.as_mut_ptr() as *mut f32,
            self.mem.ptr_offset(self.off_w) as *mut f32,
            self.shape.outer as i32,
            self.shape.full_t as i32,
            self.shape.mid_c as i32,
            self.shape.full_h as i32,
            self.shape.full_w as i32,
            sub_t as i32,
            sub_t_raw as i32,
            jw.t_skip_front as i32,
            jw.h_indices.len() as i32,
            jw.w_indices.len() as i32,
            code,
            self.backend.compute_stream(),
        );
        Ok(())
    }

    /// Normalizes accumulated `FP32` window contributions into `full_dst_dev`.
    pub unsafe fn finalize_into(&self, full_dst_dev: *mut c_void, dtype: DType) -> Result<()> {
        let code = Self::dtype_code(dtype)?;
        dk_window_finalize_nd(
            self.mem.as_ptr() as *const f32,
            self.mem.ptr_offset(self.off_w) as *const f32,
            full_dst_dev,
            self.shape.outer as i32,
            self.shape.full_t as i32,
            self.shape.mid_c as i32,
            self.shape.full_h as i32,
            self.shape.full_w as i32,
            code,
            self.backend.compute_stream(),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_duplicate_index_looped_window_preserves_every_occurrence() {
        // `num_frames = 6, context_step = 2, context_length = 4` yields `[0, 2, 4, 0]` where index `0`
        // appears twice in the same window; per-occurrence accumulation preserves both writes.
        let plan = CompositeWindowPlan::compile(
            FamilyMediaDescriptor::conv_unet_animatediff(),
            Canonical5DShape::bcthw(1, 1, 6, 1, 1),
            0,
            Vec::new(),
        )
        .unwrap();

        let w0 = JointWindow {
            joint_idx: 0,
            t_indices: vec![0, 2, 4, 0],
            eval_t_indices: vec![0, 2, 4, 0],
            t_skip_front: 0,
            t_weights: vec![1.0, 1.0, 1.0, 3.0],
            h_indices: vec![0],
            h_weights: vec![1.0],
            w_indices: vec![0],
            w_weights: vec![1.0],
            secondary_t_indices: Vec::new(),
            secondary_t_weights: Vec::new(),
        };
        let w1 = JointWindow {
            joint_idx: 1,
            t_indices: vec![1, 3, 5],
            eval_t_indices: vec![1, 3, 5],
            t_skip_front: 0,
            t_weights: vec![1.0, 1.0, 1.0],
            h_indices: vec![0],
            h_weights: vec![1.0],
            w_indices: vec![0],
            w_weights: vec![1.0],
            secondary_t_indices: Vec::new(),
            secondary_t_weights: Vec::new(),
        };
        let windows = vec![w0, w1];
        plan.verify_totality(&windows).unwrap();

        // At index 0: occurrence 0 has value 10.0 * weight 1.0, occurrence 3 has value 20.0 * weight 3.0
        // True weighted average = (10*1 + 20*3) / (1 + 3) = 70 / 4 = 17.5 (NOT 20.0).
        let out0 = [10.0f32, 2.0, 4.0, 20.0];
        let out1 = [1.0f32, 3.0, 5.0];
        let fused = plan
            .fuse_cpu_f32(&windows, &[&out0, &out1])
            .expect("fuse_cpu_f32 must succeed");
        assert!((fused[0] - 17.5).abs() < 1e-6, "got {}", fused[0]);
        assert!((fused[1] - 1.0).abs() < 1e-6);
        assert!((fused[2] - 2.0).abs() < 1e-6);
        assert!((fused[3] - 3.0).abs() < 1e-6);
        assert!((fused[4] - 4.0).abs() < 1e-6);
        assert!((fused[5] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_cartesian_temporal_x_spatial_multidiffusion_and_refusals() {
        // 1. Overlapping axis claim (two Temporal layers) MUST refuse at compile time!
        let bad = CompositeWindowPlan::compile(
            FamilyMediaDescriptor::conv_unet_animatediff(),
            Canonical5DShape::fchw(24, 4, 128, 128),
            0,
            vec![
                WindowPlanLayer::Temporal {
                    config: ContextWindowConfig::default(),
                    warmup: SequentialWarmupConfig::default(),
                    retain_indices: Vec::new(),
                },
                WindowPlanLayer::Temporal {
                    config: ContextWindowConfig::default(),
                    warmup: SequentialWarmupConfig::default(),
                    retain_indices: Vec::new(),
                },
            ],
        );
        assert!(bad.is_err());

        // 2. Wrapped LoopedUniform on MiniMax-H3 (`temporal_wrappable = false`) MUST refuse!
        let bad_wrap = CompositeWindowPlan::compile(
            FamilyMediaDescriptor::minimax_h3_av(),
            Canonical5DShape::bcthw(1, 32, 37, 30, 52),
            200,
            vec![WindowPlanLayer::Temporal {
                config: ContextWindowConfig {
                    schedule: ContextScheduleKind::LoopedUniform,
                    ..ContextWindowConfig::default()
                },
                warmup: SequentialWarmupConfig::default(),
                retain_indices: Vec::new(),
            }],
        );
        assert!(bad_wrap.is_err());

        // 3. Disjoint Temporal (24 frames, ctx=16, ov=8 -> 2 windows) x Spatial2D (128x128, tile=96, ov=64 -> 2x2=4 tiles)
        //    compiles cleanly into 2 * 4 = 8 Cartesian JointWindows with flat single-window max dims (16, 96, 96)
        let plan = CompositeWindowPlan::compile(
            FamilyMediaDescriptor::conv_unet_animatediff(),
            Canonical5DShape::fchw(24, 4, 128, 128),
            0,
            vec![
                WindowPlanLayer::Temporal {
                    config: ContextWindowConfig {
                        schedule: ContextScheduleKind::StandardStatic,
                        fuse_method: ContextFuseKind::Pyramid,
                        context_length: 16,
                        context_overlap: 8,
                        context_stride: 1,
                        closed_loop: false,
                        causal_window_fix: false,
                    },
                    warmup: SequentialWarmupConfig::default(),
                    retain_indices: Vec::new(),
                },
                WindowPlanLayer::Spatial2D {
                    tile_h: 96,
                    tile_w: 96,
                    overlap_h: 64,
                    overlap_w: 64,
                    wrap_h: true, // Seamless wrap-around spatial tiling!
                    wrap_w: true,
                    fuse_method: ContextFuseKind::Pyramid,
                },
            ],
        )
        .expect("Cartesian Temporal x Wrapped Spatial2D must compile");

        assert!(plan.is_active());
        assert_eq!(plan.max_window_dims(), (16, 96, 96));
        let jws = plan.windows_for_step(0).unwrap();
        assert_eq!(jws.len(), 2 * 4 * 4); // 2 temporal * 4 wrapped-H * 4 wrapped-W = 32 joint windows
        plan.verify_totality(&jws).unwrap();
    }

    #[test]
    fn test_core761_minimax_h3_chunk_alignment_and_sequential_carry_mask() {
        assert_eq!(minimax_h3_video_latent_t(5), 2);
        assert_eq!(minimax_h3_video_latent_t(22), 7);
        assert_eq!(minimax_h3_video_latent_t(39), 12);
        assert_eq!(minimax_h3_video_latent_t(124), 37);

        let layer =
            WindowPlanLayer::minimax_h3_real_frames(124, 39, ContextFuseKind::Pyramid, 4, 5);
        match layer {
            WindowPlanLayer::Temporal { config, warmup, .. } => {
                assert_eq!(config.context_length, 37);
                assert_eq!(config.context_overlap, 12);
                assert_eq!(warmup.sequential_steps, 4);
                assert_eq!(warmup.sequential_carry, 2);
            }
            _ => panic!("expected Temporal layer"),
        }

        // Window 0: [0..10], owned_end = 0 -> no mask, newly owns 0..10 (next_owned = 10)
        let w0: Vec<usize> = (0..10).collect();
        let (m0, own1, copy0) = compute_core761_sequential_window_mask(&w0, 0, 2, true);
        assert!(m0.is_none());
        assert_eq!(own1, 10);
        assert_eq!(copy0, (0, 10));

        // Window 1: [6..16] (overlap = 4 frames: 6,7,8,9), sequential_carry = 2:
        // Primary stream holds ONLY last 2 overlapped frames (indices 2..4 -> frames 8,9), regenerating 6,7!
        let w1: Vec<usize> = (6..16).collect();
        let (m1_vid, own2, copy1) = compute_core761_sequential_window_mask(&w1, own1, 2, true);
        let mv = m1_vid.unwrap();
        assert_eq!(&mv[..], &[1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(own2, 16);
        assert_eq!(copy1, (4, 6)); // Newly owns local 4..10 (frames 10..16); frames 6..10 stay owned by Window 0!

        // Secondary (audio) stream holds ENTIRE overlap (0..4)
        let (m1_aud, _, _) = compute_core761_sequential_window_mask(&w1, own1, 2, false);
        let ma = m1_aud.unwrap();
        assert_eq!(&ma[..], &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn test_geiru_keystone_capstone_late_lock_and_context_noise() {
        let warmup = SequentialWarmupConfig {
            sequential_steps: 3,
            sequential_carry: 2,
            keystone_indices: vec![0],
            capstone_indices: vec![21],
            late_lock_start_percent: 0.25,
            late_lock_end_percent: 1.0,
            context_noise_aug_range: Some((0.80, 0.98)),
        };
        assert!(!warmup.is_late_lock_active(0.10));
        assert!(warmup.is_late_lock_active(0.30));
        assert!((warmup.eval_context_noise_aug(0.5, 1.0) - 0.89).abs() < 1e-5);

        // 22 frames, context_length=12, overlap=5 -> 3 windows: [0..12], [7..19], [10..22]
        let plan = CompositeWindowPlan::compile(
            FamilyMediaDescriptor::minimax_h3_av(),
            Canonical5DShape::bcthw(1, 4, 22, 2, 2),
            120,
            vec![WindowPlanLayer::Temporal {
                config: ContextWindowConfig {
                    schedule: ContextScheduleKind::StandardStatic,
                    fuse_method: ContextFuseKind::Pyramid,
                    context_length: 12,
                    context_overlap: 5,
                    context_stride: 1,
                    closed_loop: false,
                    causal_window_fix: false,
                },
                warmup,
                retain_indices: Vec::new(),
            }],
        )
        .expect("Geiru Keystone + Capstone plan must satisfy totality");
        let wins = plan.windows_for_step(0).unwrap();
        assert_eq!(wins.len(), 3);
        // Window 0 (first, non-final) gets Capstone 21 at tail while keeping length 12!
        assert_eq!(wins[0].t_indices.len(), 12);
        assert_eq!(wins[0].t_indices[0], 0);
        assert_eq!(*wins[0].t_indices.last().unwrap(), 21);
        // Middle Window 1 gets BOTH Keystone 0 at front AND Capstone 21 at tail while keeping length 12!
        assert_eq!(wins[1].t_indices.len(), 12);
        assert_eq!(wins[1].t_indices[0], 0);
        assert_eq!(*wins[1].t_indices.last().unwrap(), 21);
        // Final Window 2 gets Keystone 0 at front and keeps native tail 21!
        assert_eq!(wins[2].t_indices.len(), 12);
        assert_eq!(wins[2].t_indices[0], 0);
        assert_eq!(*wins[2].t_indices.last().unwrap(), 21);
        plan.verify_totality(&wins).unwrap();
    }
}
