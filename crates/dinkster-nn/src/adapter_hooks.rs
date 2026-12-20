//! Unified Zero-Recalculation Scheduled & Conditioning-Scoped Adapter Hook Runtime
//! (`dinkster-nn::adapter_hooks`).
//.
//! Unifies ComfyUI's `comfy/hooks.py` (`WeightHook`, `HookKeyframe`, `HookKeyframeGroup`,
//! `InterpolationMethod`, per-conditioning `HookGroup` scoping) with `comfy/weight_adapter/bypass.py`:
//! - Unscheduled global adapters on `BF16`/`INT8` can still fold at load time (`0` runtime FLOPs).
//! - Any adapter with a `HookKeyframeGroup` schedule, per-conditioning-lane `ConditioningScope`,
//!   spatial/temporal mask, hot-swap flag, or 4-bit base model compiles into a fused VMM low-rank
//!   bypass table (`ExactFootprint`-tracked).
//! - Per-step / per-window strength updates write a tiny `[b_lanes, num_adapters]` float table via
//!   async H2D DMA (`< 2 us`), keeping per-block & whole-model `CUgraph`s 100% valid across smooth
//!   keyframe ramps while batching different per-lane `HookGroup`s in ONE forward pass!

use crate::orchestrator::ExactFootprint;
use crate::{BlockPass, BlockStreamer, ResidentPtrs};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, ManagedWorkspace, PinnedHostBuffer};
use dinkster_kernels::dk_scale_bypass_lora_lanes_bf16;
use dinkster_safetensors::{release_open_file_pages, LoraArchive, LoraPair};
pub use dinkster_safetensors::{FileLoraPairEntry, FileLoraPairs, FileTensorSlice};
use half::bf16;
use rayon::prelude::*;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;

pub const MAX_HOOK_LANES: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookInterpolation {
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
}

impl HookInterpolation {
    pub fn from_name(s: &str) -> Result<Self> {
        match s {
            "linear" => Ok(Self::Linear),
            "ease_in" => Ok(Self::EaseIn),
            "ease_out" => Ok(Self::EaseOut),
            "ease_in_out" => Ok(Self::EaseInOut),
            other => bail!("Unrecognized hook interpolation method '{other}'"),
        }
    }

    /// Exact match to `comfy.hooks.InterpolationMethod.get_weights`.
    pub fn get_weights(self, num_from: f32, num_to: f32, length: usize, reverse: bool) -> Vec<f32> {
        if length == 0 {
            return Vec::new();
        }
        if length == 1 {
            return vec![if reverse { num_to } else { num_from }];
        }
        let diff = (num_to - num_from) as f64;
        let base = num_from as f64;
        let denom = (length - 1) as f64;
        let mut out = Vec::with_capacity(length);
        for i in 0..length {
            let t = (i as f64) / denom;
            let v = match self {
                Self::Linear => base + diff * t,
                Self::EaseIn => base + diff * (t * t),
                Self::EaseOut => {
                    let u = 1.0 - t;
                    base + diff * (1.0 - u * u)
                }
                Self::EaseInOut => base + diff * ((1.0 - (t * std::f64::consts::PI).cos()) * 0.5),
            };
            out.push(v as f32);
        }
        if reverse {
            out.reverse();
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct HookKeyframe {
    pub strength: f32,
    pub start_percent: f32,
    pub start_t: f32,
    pub guarantee_steps: usize,
}

impl HookKeyframe {
    pub fn new(strength: f32, start_percent: f32, guarantee_steps: usize) -> Self {
        Self {
            strength,
            start_percent,
            start_t: 999_999_999.0,
            guarantee_steps,
        }
    }

    #[inline]
    pub fn effective_guarantee_steps(&self, max_sigma: f32) -> usize {
        if self.start_t > max_sigma + 1e-6 {
            0
        } else {
            self.guarantee_steps
        }
    }
}

/// Step-stateful keyframe schedule matching `comfy.hooks.HookKeyframeGroup` (`prepare_current_keyframe`).
#[derive(Debug, Clone, Default)]
pub struct HookKeyframeGroup {
    pub keyframes: Vec<HookKeyframe>,
    current_index: usize,
    current_used_steps: usize,
    current_strength: Option<f32>,
    curr_t: f32,
}

impl HookKeyframeGroup {
    pub fn new() -> Self {
        Self {
            keyframes: Vec::new(),
            current_index: 0,
            current_used_steps: 0,
            current_strength: None,
            curr_t: -1.0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.keyframes.is_empty()
    }

    pub fn add(&mut self, kf: HookKeyframe) {
        self.keyframes.push(kf);
        // Stable sort by `start_percent` matching `get_sorted_list_via_attr` in `comfy/hooks.py`.
        self.keyframes.sort_by(|a, b| {
            a.start_percent
                .partial_cmp(&b.start_percent)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.reset();
    }

    /// Matches ComfyUI's `CreateHookKeyframesInterpolated` node (`guarantee_steps = 1` on first, `0` on rest).
    pub fn add_interpolated(
        &mut self,
        strength_start: f32,
        strength_end: f32,
        interpolation: HookInterpolation,
        start_percent: f32,
        end_percent: f32,
        keyframes_count: usize,
    ) {
        let cnt = keyframes_count.max(2);
        let percents =
            HookInterpolation::Linear.get_weights(start_percent, end_percent, cnt, false);
        let strengths = interpolation.get_weights(strength_start, strength_end, cnt, false);
        for (i, (&p, &s)) in percents.iter().zip(strengths.iter()).enumerate() {
            let g = if i == 0 { 1 } else { 0 };
            self.add(HookKeyframe::new(s, p, g));
        }
    }

    /// Matches ComfyUI's `CreateHookKeyframesFromFloats` node.
    pub fn add_from_floats(&mut self, strengths: &[f32], start_percent: f32, end_percent: f32) {
        if strengths.is_empty() {
            return;
        }
        let percents = HookInterpolation::Linear.get_weights(
            start_percent,
            end_percent,
            strengths.len(),
            false,
        );
        for (i, (&p, &s)) in percents.iter().zip(strengths.iter()).enumerate() {
            let g = if i == 0 { 1 } else { 0 };
            self.add(HookKeyframe::new(s, p, g));
        }
    }

    pub fn reset(&mut self) {
        self.current_index = 0;
        self.current_used_steps = 0;
        self.current_strength = self.keyframes.first().map(|k| k.strength);
        self.curr_t = -1.0;
    }

    /// Initializes `start_t` for every keyframe using the model's `percent_to_sigma` mapping.
    pub fn initialize_timesteps<F>(&mut self, mut percent_to_sigma: F)
    where
        F: FnMut(f32) -> f32,
    {
        for kf in &mut self.keyframes {
            kf.start_t = percent_to_sigma(kf.start_percent);
        }
        self.reset();
    }

    #[inline]
    pub fn current_strength(&self) -> f32 {
        if self.keyframes.is_empty() {
            1.0
        } else {
            self.keyframes
                .get(self.current_index)
                .map(|k| k.strength)
                .unwrap_or(1.0)
        }
    }

    /// Advances keyframe state at `curr_sigma` (`curr_t`), matching `HookKeyframeGroup.prepare_current_keyframe`.
    /// Repeating the same `curr_sigma` (e.g. across multiple context windows or multi-step substeps) is idempotent!
    pub fn prepare_current_keyframe(&mut self, curr_sigma: f32, max_sigma: f32) -> bool {
        if self.keyframes.is_empty() {
            return false;
        }
        if (curr_sigma - self.curr_t).abs() <= 1e-7 {
            return false;
        }
        let prev_index = self.current_index;
        let prev_strength = self.current_strength;
        let cur_guar = self.keyframes[self.current_index].effective_guarantee_steps(max_sigma);
        if self.current_used_steps >= cur_guar && self.current_index + 1 < self.keyframes.len() {
            for i in (self.current_index + 1)..self.keyframes.len() {
                let eval_c = &self.keyframes[i];
                if eval_c.start_t + 1e-6 >= curr_sigma {
                    self.current_index = i;
                    self.current_strength = Some(eval_c.strength);
                    self.current_used_steps = 0;
                    if eval_c.effective_guarantee_steps(max_sigma) > 0 {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.current_used_steps += 1;
        self.curr_t = curr_sigma;
        prev_index != self.current_index && prev_strength != self.current_strength
    }
}

/// Conditioning-lane scope matching ComfyUI's `EnumHookScope` (`AllConditioning` vs `HookedOnly` per CFG/regional lane).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConditioningScope {
    /// Applies to every conditioning lane (`pos`, `neg`, and any regional lanes).
    AllConditioning,
    /// Bitmask of active batch lanes (`bit l == 1` enables the hook on conditioning lane `l`).
    /// For example, `0b01` applies the LoRA hook ONLY to positive conditioning (`lane 0`) while
    /// keeping negative conditioning (`lane 1`) unhooked inside the SAME batched forward pass!
    LaneBitmask(u64),
}

impl ConditioningScope {
    #[inline]
    pub fn applies_to_lane(self, lane_idx: usize) -> bool {
        match self {
            Self::AllConditioning => true,
            Self::LaneBitmask(mask) => {
                if lane_idx >= 64 {
                    false
                } else {
                    ((mask >> lane_idx) & 1) != 0
                }
            }
        }
    }
}

/// The LoRA of one `AdapterHookSpec`, open for reading.
pub(crate) enum OpenedLoraSource {
    File(LoraArchive),
    FilePairs(dinkster_safetensors::OpenedFileLoraPairs),
}

impl OpenedLoraSource {
    pub(crate) fn get_pair(&self, module_prefix: &str) -> Result<Option<LoraPair<'_>>> {
        match self {
            Self::File(arch) => arch.get_pair(module_prefix),
            Self::FilePairs(pairs) => pairs.get_pair(module_prefix),
        }
    }
}

/// Opens the LoRA of each hook. Also returns whether a LoRA file was opened by path, for
/// releasing its file pages afterwards.
pub(crate) fn open_lora_sources(
    hooks: &[AdapterHookSpec],
) -> Result<(Vec<OpenedLoraSource>, bool)> {
    let mut opened_files = false;
    let mut out = Vec::with_capacity(hooks.len());
    for h in hooks {
        out.push(match &h.file_pairs {
            Some(pairs) => OpenedLoraSource::FilePairs(pairs.open()?),
            None => {
                opened_files = true;
                OpenedLoraSource::File(LoraArchive::open(&h.path, 1.0)?)
            }
        });
    }
    Ok((out, opened_files))
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct RowMask {
    pub spatial: Vec<f32>,
    pub temporal: Vec<f32>,
    pub window: Vec<usize>,
}

fn map_rows(masks: &[&RowMask], window: &[usize], rows: &[(usize, usize)]) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(rows.len() * masks.len());
    for &(local_frame, pixel) in rows {
        let frame = *window.get(local_frame).context("unmapped frame")?;
        for mask in masks {
            let spatial = *mask.spatial.get(pixel).context("unmapped pixel")?;
            let temporal = *mask.temporal.get(frame).context("missing window index")?;
            if !(0.0..=1.0).contains(&spatial) || !(0.0..=1.0).contains(&temporal) {
                bail!("invalid mask strength");
            }
            out.push(spatial * temporal);
        }
    }
    Ok(out)
}

#[test]
fn reordered_window_and_image_rows() {
    let a = RowMask {
        spatial: vec![1., 0.25],
        temporal: vec![0., 0.5, 1.],
        window: vec![2, 0, 1, 2],
    };
    let b = RowMask {
        spatial: vec![0.5, 1.],
        temporal: vec![1., 0., 0.25],
        window: a.window.clone(),
    };
    let rows = [(0, 1), (1, 0), (2, 1), (3, 0)];
    let m = map_rows(&[&a, &b], &a.window, &rows).unwrap();
    assert_eq!(m, [0.25, 0.25, 0., 0.5, 0.125, 0., 1., 0.125]);
    assert!(map_rows(&[&a], &[3], &[(0, 0)]).is_err());
    assert!(map_rows(&[&a], &[0], &[(0, 2)]).is_err());
}

/// One LoRA and how it applies. The LoRA is the file at `path`, unless `file_pairs` gives
/// pairs as byte ranges of files. Either way the runtime reads it from files, so it can read
/// it again at any later time.
#[derive(Debug, Clone)]
pub struct AdapterHookSpec {
    pub path: PathBuf,
    pub file_pairs: Option<Arc<FileLoraPairs>>,
    pub strength_model: f32,
    pub keyframes: HookKeyframeGroup,
    pub scope: ConditioningScope,
    pub force_bypass: bool,
    pub row_mask: Option<RowMask>,
}

impl AdapterHookSpec {
    pub fn new_bypass(path: impl Into<PathBuf>, strength_model: f32) -> Self {
        Self {
            path: path.into(),
            file_pairs: None,
            strength_model,
            keyframes: HookKeyframeGroup::new(),
            scope: ConditioningScope::AllConditioning,
            force_bypass: true,
            row_mask: None,
        }
    }

    pub fn new_file_pairs(pairs: Arc<FileLoraPairs>, strength_model: f32) -> Self {
        Self {
            file_pairs: Some(pairs),
            ..Self::new_bypass(PathBuf::new(), strength_model)
        }
    }

    pub fn with_keyframes(mut self, kf: HookKeyframeGroup) -> Self {
        self.keyframes = kf;
        self
    }

    pub fn with_scope(mut self, scope: ConditioningScope) -> Self {
        self.scope = scope;
        self
    }

    pub fn requires_dynamic_bypass(&self) -> bool {
        self.force_bypass
            || !self.keyframes.is_empty()
            || self.scope != ConditioningScope::AllConditioning
    }
}

/// Target layer descriptor registered by a model engine when compiling `AdapterHookRuntime`.
#[derive(Debug, Clone)]
pub struct LayerTargetDesc {
    /// Logical site ID used at execution time (e.g. `"blk.0.img_qkv"` or `"in.1.attn1.to_q"`).
    pub site_id: String,
    /// One or more checkpoint module prefixes composing this linear/conv site.
    /// Single linear/conv: `vec![("double_blocks.0.img_mlp.0", out_features)]`.
    /// Sibling-fused QKV: `vec![("...to_q", q_dim), ("...to_k", k_dim), ("...to_v", v_dim)]`.
    pub sub_modules: Vec<(String, usize)>,
    pub in_features: usize,
    /// True when this site is a `Conv2d` with `kh * kw > 1` using NHWC `[kh, kw, c_in]` `im2col`.
    pub is_nhwc_spatial_conv: bool,
}

impl LayerTargetDesc {
    pub fn single(
        site_id: impl Into<String>,
        module_prefix: impl Into<String>,
        in_features: usize,
        out_features: usize,
        is_nhwc_spatial_conv: bool,
    ) -> Self {
        Self {
            site_id: site_id.into(),
            sub_modules: vec![(module_prefix.into(), out_features)],
            in_features,
            is_nhwc_spatial_conv,
        }
    }

    pub fn fused_siblings(
        site_id: impl Into<String>,
        sub_modules: Vec<(String, usize)>,
        in_features: usize,
    ) -> Self {
        Self {
            site_id: site_id.into(),
            sub_modules,
            in_features,
            is_nhwc_spatial_conv: false,
        }
    }

    pub fn total_out_features(&self) -> usize {
        self.sub_modules.iter().map(|(_, o)| *o).sum()
    }
}

#[derive(Debug, Clone)]
pub struct CompiledBypassSite {
    pub in_features: usize,
    pub out_features: usize,
    pub rank_sum: usize,
    pub a_cat_off: usize,       // BF16 [rank_sum, in_features]
    pub b_cat_off: usize,       // BF16 [out_features, rank_sum]
    pub adapter_ids_off: usize, // i32  [rank_sum] -> k in 0..num_adapters
    pub adapter_mask: u64,      // bitmask of adapter indices present on this site
}

const SCALES_RING_SLOTS: usize = 256;

/// Rows of a site's input one pair of adapter products is run on. A model runs a site on
/// all of a sequence's rows or on a tile of them, as its workspace allows, and the library
/// that multiplies does not round the same way at every row count; run on runs of this many
/// rows, a site gives the same values however the model tiles it, as long as its tiles are
/// multiples of this.
const HOOK_ROW_CHUNK: usize = 1024;

/// Sites' weights the ring holds when the adapters stream beside a model: the site that
/// runs and the next ones, copied in while it does.
const STREAM_RING_SITES: usize = 4;

/// GPU-resident fused Bypass Adapter Hook Runtime.
pub struct AdapterHookRuntime {
    backend: Arc<CudaBackend>,
    hooks: Vec<AdapterHookSpec>,
    /// The adapters' matrices, one block in a weight arena.
    weights: BlockStreamer,
    /// Keeps `weights` on the device at one address; `None` while parked or streamed.
    weights_held: Option<ResidentPtrs>,
    /// The matrices take device memory only as the model that reads them leaves it: whole
    /// when that model is whole on the device and they fit beside it, else streamed a site
    /// at a time during its pass (`begin_pass`).
    paged: bool,
    /// Address of the matrices during a pass that streams them.
    stream_base: Option<usize>,
    /// f32 `[MAX_HOOK_LANES, num_adapters]`, written every step. Its address is in captured
    /// graphs, so it is sized once and never refitted.
    scales_vmm: ManagedWorkspace,
    image_masks: HashMap<(usize, usize), ManagedWorkspace>,
    scales_pinned: PinnedHostBuffer, // 256-slot host ring buffer so async step updates never race DMA!
    scales_slot_bytes: usize,
    scales_ring_idx: usize,
    sites: HashMap<String, CompiledBypassSite>,
    indexed_sites: Vec<Option<CompiledBypassSite>>,
    max_rank_sum: usize,
    active_bitmask: u64,
    active_b_lanes: usize,
}

impl AdapterHookRuntime {
    /// Compiles `hooks` against `targets`, packing all low-rank `(A_cat, B_cat, adapter_ids)` matrices
    /// into one contiguous `VmmAllocation` (`0` ghost allocations).
    pub fn compile(
        backend: &Arc<CudaBackend>,
        hooks: Vec<AdapterHookSpec>,
        targets: &[LayerTargetDesc],
    ) -> Result<Option<Self>> {
        Self::compile_as(backend, hooks, targets, false)
    }

    /// `compile` for a model that calls `begin_pass` around each of its passes. Loading the
    /// adapters then takes no device memory from the model: they are held whole only when
    /// the model is whole on the device and they fit beside it, and are streamed a site at
    /// a time otherwise.
    pub fn compile_paged(
        backend: &Arc<CudaBackend>,
        hooks: Vec<AdapterHookSpec>,
        targets: &[LayerTargetDesc],
    ) -> Result<Option<Self>> {
        Self::compile_as(backend, hooks, targets, true)
    }

    fn compile_as(
        backend: &Arc<CudaBackend>,
        hooks: Vec<AdapterHookSpec>,
        targets: &[LayerTargetDesc],
        paged: bool,
    ) -> Result<Option<Self>> {
        if hooks.is_empty() {
            return Ok(None);
        }
        if hooks.len() > 64 {
            bail!(
                "AdapterHookRuntime supports up to 64 simultaneous dynamic adapter hooks, got {}",
                hooks.len()
            );
        }

        let source = crate::static_lora::LoraSource::capture(&hooks)?;
        let (sources, opened_files) = open_lora_sources(&source.hooks)?;

        struct SitePiece {
            adapter_k: usize,
            sub_off: usize,
            sub_out: usize,
            module: String,
            rank: usize,
        }
        struct SitePackPlan {
            in_f: usize,
            total_out: usize,
            rank_sum: usize,
            is_nhwc_spatial_conv: bool,
            slice_start: usize,
            slice_end: usize,
            a_rel_off: usize,
            b_rel_off: usize,
            ids_rel_off: usize,
            op_start: usize,
            op_end: usize,
            pieces: Vec<SitePiece>,
        }

        let mut sites = HashMap::with_capacity(targets.len());
        let mut indexed_sites = Vec::with_capacity(targets.len());
        let mut max_rank_sum = 0usize;
        let mut plans: Vec<SitePackPlan> = Vec::with_capacity(targets.len());
        let mut cursor = 0usize;

        for tgt in targets {
            let total_out = tgt.total_out_features();
            let in_f = tgt.in_features;

            let mut pieces: Vec<SitePiece> = Vec::new();
            let mut rank_sum = 0usize;
            let mut adapter_mask = 0u64;

            for (k, src) in sources.iter().enumerate() {
                let mut sub_off = 0usize;
                for (mod_pfx, sub_out) in &tgt.sub_modules {
                    if let Some(pair) = src.get_pair(mod_pfx)? {
                        if pair.in_features == in_f
                            && pair.out_features == *sub_out
                            && pair.rank > 0
                        {
                            rank_sum += pair.rank;
                            adapter_mask |= 1u64 << k;
                            pieces.push(SitePiece {
                                adapter_k: k,
                                sub_off,
                                sub_out: *sub_out,
                                module: mod_pfx.clone(),
                                rank: pair.rank,
                            });
                        }
                    }
                    sub_off += *sub_out;
                }
            }

            if pieces.is_empty() || rank_sum == 0 {
                indexed_sites.push(None);
                continue;
            }
            if hooks.iter().any(|h| h.row_mask.is_some())
                && ![
                    ".attn1.qkv",
                    ".attn1.out",
                    ".attn2.q",
                    ".attn2.out",
                    ".ff.proj",
                    ".ff.out",
                ]
                .iter()
                .any(|suffix| tgt.site_id.ends_with(suffix))
            {
                bail!("no image row map for {}", tgt.site_id);
            }
            max_rank_sum = max_rank_sum.max(rank_sum);

            let slice_start = cursor;
            let a_cat_off = slice_start;
            let a_bytes = rank_sum * in_f * 2;
            let b_cat_off = (a_cat_off + a_bytes).next_multiple_of(256);
            let b_bytes = total_out * rank_sum * 2;
            let adapter_ids_off = (b_cat_off + b_bytes).next_multiple_of(256);
            let ids_bytes = rank_sum * 4;
            let op_end = adapter_ids_off + ids_bytes;
            let slice_end = op_end.next_multiple_of(256);
            cursor = slice_end;

            let compiled = CompiledBypassSite {
                in_features: in_f,
                out_features: total_out,
                rank_sum,
                a_cat_off,
                b_cat_off,
                adapter_ids_off,
                adapter_mask,
            };
            indexed_sites.push(Some(compiled.clone()));
            sites.insert(tgt.site_id.clone(), compiled);
            plans.push(SitePackPlan {
                in_f,
                total_out,
                rank_sum,
                is_nhwc_spatial_conv: tgt.is_nhwc_spatial_conv,
                slice_start,
                slice_end,
                a_rel_off: a_cat_off - slice_start,
                b_rel_off: b_cat_off - slice_start,
                ids_rel_off: adapter_ids_off - slice_start,
                op_start: a_cat_off,
                op_end,
                pieces,
            });
        }

        if sites.is_empty() {
            return Ok(None);
        }

        let total_blob_bytes = cursor;
        fn pack_into_slice(
            plans: &[SitePackPlan],
            sources: &[OpenedLoraSource],
            dst_blob: &mut [u8],
        ) -> Result<()> {
            let mut site_chunks: Vec<(&SitePackPlan, &mut [u8])> = Vec::with_capacity(plans.len());
            let mut rest = dst_blob;
            for plan in plans {
                let len = plan.slice_end - plan.slice_start;
                let (mine, tail) = rest.split_at_mut(len);
                site_chunks.push((plan, mine));
                rest = tail;
            }
            site_chunks
                .into_par_iter()
                .try_for_each(|(plan, chunk)| -> Result<()> {
                    let a_bytes = plan.rank_sum * plan.in_f * 2;
                    let b_bytes = plan.total_out * plan.rank_sum * 2;
                    let ids_bytes = plan.rank_sum * 4;

                    // Zero 256-byte alignment gaps cleanly.
                    if plan.a_rel_off + a_bytes < plan.b_rel_off {
                        chunk[plan.a_rel_off + a_bytes..plan.b_rel_off].fill(0);
                    }
                    if plan.b_rel_off + b_bytes < plan.ids_rel_off {
                        chunk[plan.b_rel_off + b_bytes..plan.ids_rel_off].fill(0);
                    }
                    if plan.ids_rel_off + ids_bytes < chunk.len() {
                        chunk[plan.ids_rel_off + ids_bytes..].fill(0);
                    }

                    // Only zero `B_cat` when it is block-diagonal across multiple sub-modules or adapters.
                    let full_b_overwrite =
                        plan.pieces.len() == 1 && plan.pieces[0].sub_out == plan.total_out;
                    if !full_b_overwrite {
                        chunk[plan.b_rel_off..plan.b_rel_off + b_bytes].fill(0);
                    }

                    let mut cur_r = 0usize;
                    for piece in &plan.pieces {
                        let pair = sources[piece.adapter_k]
                            .get_pair(&piece.module)?
                            .filter(|p| {
                                p.in_features == plan.in_f
                                    && p.out_features == piece.sub_out
                                    && p.rank == piece.rank
                            })
                            .with_context(|| format!("LoRA layout changed for {}", piece.module))?;
                        let r_p = pair.rank;
                        {
                            let a_slice: &mut [bf16] = bytemuck::cast_slice_mut(
                                &mut chunk[plan.a_rel_off + cur_r * plan.in_f * 2
                                    ..plan.a_rel_off + (cur_r + r_p) * plan.in_f * 2],
                            );
                            pair.write_bf16_a_alpha_folded_into(
                                plan.is_nhwc_spatial_conv,
                                a_slice,
                            )?;
                        }
                        {
                            let b_sub_start = plan.b_rel_off + piece.sub_off * plan.rank_sum * 2;
                            let b_sub_end = b_sub_start + piece.sub_out * plan.rank_sum * 2;
                            let b_slice: &mut [bf16] =
                                bytemuck::cast_slice_mut(&mut chunk[b_sub_start..b_sub_end]);
                            pair.write_bf16_b_strided_into(b_slice, plan.rank_sum, cur_r)?;
                        }
                        {
                            let ids_slice: &mut [i32] = bytemuck::cast_slice_mut(
                                &mut chunk[plan.ids_rel_off + cur_r * 4
                                    ..plan.ids_rel_off + (cur_r + r_p) * 4],
                            );
                            ids_slice.fill(piece.adapter_k as i32);
                        }
                        cur_r += r_p;
                    }
                    Ok(())
                })
        }

        let pack = |_: usize, sw: &mut crate::SliceBlobWriter<'_>| -> Result<()> {
            use crate::BlobSink;
            let (at, dst_blob) = sw.alloc_aligned_slice(total_blob_bytes);
            pack_into_slice(&plans, &sources, dst_blob)?;
            for plan in &plans {
                sw.note_op(at + plan.op_start, at + plan.op_end);
            }
            Ok(())
        };
        let parked = if paged {
            BlockStreamer::build_parked_with_caps(backend, &[total_blob_bytes + 4096], &pack)
                .context("Failed to load the adapter hook weights")?
        } else {
            None
        };
        let paged = parked.is_some();
        let (weights, weights_held) = match parked {
            Some((_, weights)) => (weights, None),
            None => {
                let (_, weights) = BlockStreamer::build_streaming_with_caps(
                    backend,
                    &[total_blob_bytes + 4096],
                    0,
                    &pack,
                    |_| {
                        let mut fallback_vec = vec![0u8; total_blob_bytes];
                        pack_into_slice(&plans, &sources, &mut fallback_vec)?;
                        Ok(((), fallback_vec))
                    },
                )
                .context("Failed to load the adapter hook weights")?;
                let held = Self::hold(&weights)?;
                (weights, Some(held))
            }
        };

        // Pre-reserve FP32 bias-before-round accumulation scratch for the widest matched hook site
        // while weight arenas are unlocked, so models need no manual scratch reservation loops.
        let max_site_out = plans
            .iter()
            .filter(|p| !p.pieces.is_empty())
            .map(|p| p.total_out)
            .max()
            .unwrap_or(0);
        if max_site_out > 0 {
            crate::linear_exec::ensure_f32_beta_scratch(backend, max_site_out)?;
        }

        drop(sources);
        if opened_files {
            release_open_file_pages();
        }
        if let Some(host) = weights.shared_host_weights() {
            host.set_adapter_repacker(Box::new(move |_, sw| {
                use crate::BlobSink;
                source.verify()?;
                let (sources, _) = open_lora_sources(&source.hooks)?;
                let (_, dst) = sw.alloc_aligned_slice(total_blob_bytes);
                pack_into_slice(&plans, &sources, dst)
            }));
        }

        let scale_elems = MAX_HOOK_LANES * hooks.len();
        let scale_bytes = (scale_elems * std::mem::size_of::<f32>()).max(256);
        let scales_slot_bytes = (scale_bytes + 63) & !63;
        let scales_vmm = ManagedWorkspace::with_bytes(backend, scales_slot_bytes)?;
        let scales_pinned = PinnedHostBuffer::alloc(scales_slot_bytes * SCALES_RING_SLOTS)?;

        let mut image_masks = HashMap::new();
        if hooks.iter().any(|h| h.row_mask.is_some()) {
            let masks = hooks
                .iter()
                .map(|h| h.row_mask.as_ref().context("missing mask"))
                .collect::<Result<Vec<_>>>()?;
            let window = &masks[0].window;
            if window.is_empty()
                || window.len() > MAX_HOOK_LANES
                || masks
                    .iter()
                    .any(|m| m.spatial.len() != 4096 || m.window != *window)
            {
                bail!("expected 64x64 masks and a shared frame map");
            }
            // SD1.5 probe: one image per lane, repeated frame indices for CFG.
            for side in [64, 32, 16, 8] {
                let rows = (0..window.len())
                    .flat_map(|lane| {
                        (0..side * side).map(move |p| {
                            let x = (2 * (p % side) + 1) * 64 / (2 * side);
                            let y = (2 * (p / side) + 1) * 64 / (2 * side);
                            (lane, y * 64 + x)
                        })
                    })
                    .collect::<Vec<_>>();
                let values = map_rows(&masks, window, &rows)?;
                let bytes = bytemuck::cast_slice(&values);
                let device = ManagedWorkspace::with_bytes(backend, bytes.len())?;
                device.copy_from_host_async(0, bytes, backend.compute_stream())?;
                backend.sync_compute()?;
                image_masks.insert((side, side), device);
            }
        }
        let mut rt = Self {
            backend: Arc::clone(backend),
            image_masks,
            hooks,
            weights,
            weights_held,
            paged,
            stream_base: None,
            scales_vmm,
            scales_pinned,
            scales_slot_bytes,
            scales_ring_idx: 0,
            sites,
            indexed_sites,
            max_rank_sum,
            active_bitmask: 0,
            active_b_lanes: 1,
        };
        // Default initial scales before step 0
        rt.upload_scales_for_lanes(2, None)?;
        Ok(Some(rt))
    }

    /// The address of the adapters' matrices, kept on the device until the returned value
    /// is dropped.
    fn hold(weights: &BlockStreamer) -> Result<ResidentPtrs> {
        if weights.in_weight_arena() {
            weights.hold_resident()
        } else {
            weights
                .all_resident_ptrs()
                .context("the adapter hook weights are not on the device")
        }
    }

    /// Takes the adapters' matrices off the device; returns the bytes freed. The hooks
    /// cannot run until `resume`.
    pub fn park(&mut self) -> Result<usize> {
        self.weights_held = None;
        self.stream_base = None;
        self.weights.park_to_pinned_host()
    }

    /// Places the matrices for a pass of the model that reads them, and starts their own
    /// pass when they are streamed; the caller then finishes the returned pass once the
    /// model's last block is queued. `model_streams` says whether some of the model's own
    /// weights are off the device. Nothing to do, and `None`, unless the runtime was made
    /// with `compile_paged`.
    ///
    /// The matrices are held whole when the model is whole on the device and they fit in
    /// the memory free beside it. Otherwise device memory is short, and it goes to the
    /// model: the matrices keep a ring of a few sites and are copied in site by site, each
    /// while the sites before it compute. Work that reads streamed matrices cannot be
    /// replayed from a captured graph, so the caller captures none for such a pass.
    pub fn begin_pass(&mut self, model_streams: bool) -> Result<Option<BlockPass>> {
        self.stream_base = None;
        if !self.paged {
            return Ok(None);
        }
        if self.weights_held.is_some() && !model_streams {
            return Ok(None);
        }
        self.weights_held = None;
        // Held whole only out of memory nobody else holds: asking the model for it would
        // make the model stream, and the next pass would give it back.
        if model_streams || !self.weights.fits_in_free_memory() {
            self.weights.place_for_op_ring(STREAM_RING_SITES)?;
        }
        if self.weights.is_all_resident() || (!model_streams && self.weights.fits_in_free_memory())
        {
            self.weights_held = Some(self.weights.hold_resident()?);
            return Ok(None);
        }
        let mut pass = self.weights.begin_pass()?;
        self.stream_base = Some(pass.block(0)? as usize);
        Ok(Some(pass))
    }

    /// Puts the adapters' matrices back on the device, at the address they had; returns
    /// the bytes they hold.
    pub fn resume(&mut self) -> Result<usize> {
        if self.paged {
            // `begin_pass` places them, once the model that reads them is back.
            return Ok(self.weights.mapped_vmm_bytes());
        }
        if self.weights_held.is_none() {
            self.weights.resume_from_pinned_host(0)?;
            self.weights_held = Some(Self::hold(&self.weights)?);
        }
        Ok(self.weights.mapped_vmm_bytes())
    }

    pub fn num_adapters(&self) -> usize {
        self.hooks.len()
    }

    pub fn set_patch_grid(&mut self, masks: Vec<RowMask>, h: usize, w: usize) -> Result<()> {
        if masks.len() != self.hooks.len()
            || masks.iter().any(|m| {
                m.spatial.len() != h * w || m.window.len() != 1 || m.window != masks[0].window
            })
        {
            bail!("expected one image and a patch grid per adapter");
        }
        let rows = (0..h * w).map(|p| (0, p)).collect::<Vec<_>>();
        let values = map_rows(&masks.iter().collect::<Vec<_>>(), &masks[0].window, &rows)?;
        let bytes = bytemuck::cast_slice(&values);
        self.backend.sync_compute()?;
        let grid = ManagedWorkspace::with_bytes(&self.backend, bytes.len())?;
        grid.copy_from_host_async(0, bytes, self.backend.compute_stream())?;
        self.backend.sync_compute()?;
        self.image_masks.clear();
        self.image_masks.insert((h, w), grid);
        for (hook, mask) in self.hooks.iter_mut().zip(masks) {
            hook.row_mask = Some(mask);
        }
        Ok(())
    }

    pub fn image_mask(&self, h: usize, w: usize, n: usize, lanes: usize) -> Result<*const f32> {
        if self.image_masks.is_empty() {
            return Ok(std::ptr::null());
        }
        if n != lanes
            || n != self.hooks[0].row_mask.as_ref().unwrap().window.len()
            || self.active_b_lanes != lanes
        {
            bail!("expected one mapped frame per active lane");
        }
        Ok(self
            .image_masks
            .get(&(h, w))
            .context("no mapped image grid")?
            .as_ptr()
            .cast())
    }

    pub fn max_rank_sum(&self) -> usize {
        self.max_rank_sum
    }

    /// Required scratch bytes `[max_rows, max_rank_sum]` (`BF16`) for `exec_site_bf16`.
    pub fn scratch_bytes_for_rows(&self, max_rows: usize) -> usize {
        (max_rows * self.max_rank_sum * 2 + 255) & !255
    }

    pub fn exact_footprint(&self, max_rows: usize) -> ExactFootprint {
        ExactFootprint::new(
            "adapter_hook_runtime",
            self.weights.mapped_vmm_bytes() + self.scales_vmm.mapped_bytes(),
            self.scratch_bytes_for_rows(max_rows),
            Vec::new(),
        )
    }

    /// Bitmask of adapters with `|effective_scale| > 1e-8` on at least one active lane.
    /// Included in `CUgraph` bucket signatures so `0.0`-strength steps skip bypass GEMMs cleanly,
    /// while smooth non-zero keyframe transitions share the exact same `CUgraph` bucket!
    #[inline]
    pub fn active_hook_bitmask(&self) -> u64 {
        self.active_bitmask
    }

    pub fn initialize_schedules<F>(&mut self, mut percent_to_sigma: F)
    where
        F: FnMut(f32) -> f32,
    {
        for h in &mut self.hooks {
            h.keyframes.initialize_timesteps(&mut percent_to_sigma);
        }
    }

    pub fn reset_schedules(&mut self) {
        for h in &mut self.hooks {
            h.keyframes.reset();
        }
    }

    /// Advances all `HookKeyframeGroup` schedules for `curr_sigma` and uploads `[b_lanes, num_adapters]`
    /// scales to `scales_vmm` on `compute_stream` (`< 2 us` 64-byte async H2D copy, zero host stall).
    /// `lane_mult_overrides` optionally provides explicit `[b_lanes * num_adapters]` multipliers from
    /// Python `ModelPatcher` per-conditioning `HookGroup`s.
    pub fn update_step_scales(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        for h in &mut self.hooks {
            let _ = h.keyframes.prepare_current_keyframe(curr_sigma, max_sigma);
        }
        self.upload_scales_for_lanes(b_lanes, lane_mult_overrides)
    }

    /// Sets explicit per-adapter strengths (and optional per-lane overrides) without advancing step counters.
    pub fn set_explicit_strengths(
        &mut self,
        strengths: &[f32],
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        for (h, &s) in self.hooks.iter_mut().zip(strengths.iter()) {
            h.strength_model = s;
        }
        self.upload_scales_for_lanes(b_lanes, lane_mult_overrides)
    }

    fn upload_scales_for_lanes(
        &mut self,
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        let lanes = b_lanes.clamp(1, MAX_HOOK_LANES);
        let na = self.hooks.len();
        let copy_bytes = lanes * na * 4;
        if self.scales_ring_idx >= SCALES_RING_SLOTS {
            self.backend.sync_compute()?;
            self.scales_ring_idx = 0;
        }
        let slot_off = self.scales_ring_idx * self.scales_slot_bytes;
        self.scales_ring_idx += 1;

        let dst_f32: &mut [f32] = bytemuck::cast_slice_mut(
            &mut self.scales_pinned.as_mut_slice()[slot_off..slot_off + copy_bytes],
        );
        let mut bitmask = 0u64;

        for lane in 0..lanes {
            for (k, h) in self.hooks.iter().enumerate() {
                let scope_mult = if h.scope.applies_to_lane(lane) {
                    1.0f32
                } else {
                    0.0f32
                };
                let ov_mult = lane_mult_overrides
                    .and_then(|ov| ov.get(lane * na + k).copied())
                    .unwrap_or(1.0f32);
                let eff = h.strength_model * h.keyframes.current_strength() * scope_mult * ov_mult;
                dst_f32[lane * na + k] = eff;
                if eff.abs() > 1e-8 {
                    bitmask |= 1u64 << k;
                }
            }
        }

        self.scales_vmm.copy_from_host_async(
            0,
            &self.scales_pinned.as_slice()[slot_off..slot_off + copy_bytes],
            self.backend.compute_stream(),
        )?;
        self.active_bitmask = bitmask;
        self.active_b_lanes = lanes;
        Ok(bitmask)
    }

    pub fn num_matched_sites(&self) -> usize {
        self.sites.len()
    }

    #[inline]
    pub fn has_active_site_idx(&self, site_idx: usize) -> bool {
        if self.active_bitmask == 0 {
            return false;
        }
        self.indexed_sites
            .get(site_idx)
            .and_then(|s| s.as_ref())
            .map(|s| (s.adapter_mask & self.active_bitmask) != 0)
            .unwrap_or(false)
    }

    #[inline]
    pub fn has_active_site(&self, site_id: &str) -> bool {
        if self.active_bitmask == 0 {
            return false;
        }
        self.sites
            .get(site_id)
            .map(|s| (s.adapter_mask & self.active_bitmask) != 0)
            .unwrap_or(false)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_compiled_site_bf16(
        &self,
        backend: &CudaBackend,
        site: &CompiledBypassSite,
        x_bf16: *const c_void,
        y_bf16: *mut c_void,
        mid_scratch_bf16: *mut c_void,
        b_lanes: usize,
        lane_offset: usize,
        s_tokens: usize,
        spatial_mask_f32: *const f32,
        mask_has_lane_dim: bool,
        accumulate: bool,
    ) -> Result<()> {
        if (site.adapter_mask & self.active_bitmask) == 0 {
            return Ok(());
        }
        if !self.image_masks.is_empty() && spatial_mask_f32.is_null() {
            bail!("refusing unmasked site");
        }
        crate::linear_exec::ensure_f32_beta_scratch(backend, site.out_features)?;
        let base_u8 = match (&self.weights_held, self.stream_base) {
            (Some(held), _) => held[0] as *const u8,
            (None, Some(base)) => base as *const u8,
            (None, None) => bail!("the adapter hook weights are not on the device"),
        };
        // One announcement covers the site's matrices for all the work queued below.
        crate::weights_in_use(
            base_u8.add(site.a_cat_off) as *const c_void,
            backend.compute_stream(),
        )?;
        self.exec_site_rows_bf16(
            backend,
            site,
            base_u8,
            x_bf16,
            y_bf16,
            mid_scratch_bf16,
            b_lanes,
            lane_offset,
            s_tokens,
            spatial_mask_f32,
            mask_has_lane_dim,
            accumulate,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_site_rows_bf16(
        &self,
        backend: &CudaBackend,
        site: &CompiledBypassSite,
        base_u8: *const u8,
        x_bf16: *const c_void,
        y_bf16: *mut c_void,
        mid_scratch_bf16: *mut c_void,
        b_lanes: usize,
        lane_offset: usize,
        s_tokens: usize,
        spatial_mask_f32: *const f32,
        mask_has_lane_dim: bool,
        accumulate: bool,
    ) -> Result<()> {
        if b_lanes == 1
            && (spatial_mask_f32.is_null() || !self.image_masks.is_empty())
            && s_tokens > HOOK_ROW_CHUNK
        {
            let (in_row, out_row) = (site.in_features * 2, site.out_features * 2);
            let mut row = 0usize;
            while row < s_tokens {
                let rows = (s_tokens - row).min(HOOK_ROW_CHUNK);
                self.exec_site_rows_bf16(
                    backend,
                    site,
                    base_u8,
                    (x_bf16 as *const u8).add(row * in_row) as *const c_void,
                    (y_bf16 as *mut u8).add(row * out_row) as *mut c_void,
                    mid_scratch_bf16,
                    1,
                    lane_offset,
                    rows,
                    if spatial_mask_f32.is_null() {
                        spatial_mask_f32
                    } else {
                        spatial_mask_f32.add(row * self.hooks.len())
                    },
                    mask_has_lane_dim,
                    accumulate,
                )?;
                row += rows;
            }
            return Ok(());
        }
        let m = b_lanes * s_tokens;
        let a_ptr = base_u8.add(site.a_cat_off) as *const c_void;
        let b_ptr = base_u8.add(site.b_cat_off) as *const c_void;
        let ids_ptr = base_u8.add(site.adapter_ids_off) as *const i32;

        backend.gemm_float_raw(
            x_bf16,
            a_ptr,
            std::ptr::null(),
            mid_scratch_bf16,
            m,
            site.rank_sum,
            site.in_features,
            DType::BF16,
            1.0,
            0.0,
        )?;

        let scales_ptr =
            (self.scales_vmm.as_ptr() as *const f32).add(lane_offset * self.hooks.len());
        dk_scale_bypass_lora_lanes_bf16(
            mid_scratch_bf16,
            scales_ptr,
            ids_ptr,
            spatial_mask_f32,
            b_lanes as i32,
            s_tokens as i32,
            site.rank_sum as i32,
            self.hooks.len() as i32,
            if self.image_masks.is_empty() {
                i32::from(mask_has_lane_dim)
            } else {
                2
            },
            backend.compute_stream(),
        );

        backend.gemm_float_raw(
            mid_scratch_bf16,
            b_ptr,
            std::ptr::null(),
            y_bf16,
            m,
            site.out_features,
            site.rank_sum,
            DType::BF16,
            1.0,
            if accumulate { 1.0 } else { 0.0 },
        )
    }

    /// Zero-alloc `O(1)` indexed bypass LoRA execution with an explicit `lane_offset` (used when tiling `im2col` within a lane).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_site_idx_lane_offset_bf16(
        &self,
        site_idx: usize,
        x_bf16: *const c_void,
        y_bf16: *mut c_void,
        mid_scratch_bf16: *mut c_void,
        b_lanes: usize,
        lane_offset: usize,
        s_tokens: usize,
        spatial_mask_f32: *const f32,
        mask_has_lane_dim: bool,
    ) -> Result<()> {
        if self.active_bitmask == 0 || b_lanes == 0 || s_tokens == 0 {
            return Ok(());
        }
        let Some(Some(site)) = self.indexed_sites.get(site_idx) else {
            return Ok(());
        };
        self.exec_compiled_site_bf16(
            &self.backend,
            site,
            x_bf16,
            y_bf16,
            mid_scratch_bf16,
            b_lanes,
            lane_offset,
            s_tokens,
            spatial_mask_f32,
            mask_has_lane_dim,
            true,
        )
    }

    /// Writes the bypass branch `sum_k scale[lane, k] * (X @ A_k^T) @ B_k^T` of `site_idx` into
    /// `y_bf16`, replacing its contents, so the base layer can add its own output to it before
    /// rounding with `EpilogueMode::AddBeforeRound`. A branch smaller than the spacing of BF16
    /// at the layer's output survives that add; added after the layer rounds, it is lost.
    /// Returns the epilogue the base layer runs with: `AddBeforeRound`, or `None` when no
    /// adapter is active at the site and nothing was written.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn write_site_idx_bf16(
        &self,
        site_idx: usize,
        x_bf16: *const c_void,
        y_bf16: *mut c_void,
        mid_scratch_bf16: *mut c_void,
        b_lanes: usize,
        s_tokens: usize,
        spatial_mask_f32: *const f32,
        mask_has_lane_dim: bool,
    ) -> Result<crate::EpilogueMode> {
        if b_lanes == 0 || s_tokens == 0 || !self.has_active_site_idx(site_idx) {
            return Ok(crate::EpilogueMode::None);
        }
        let Some(Some(site)) = self.indexed_sites.get(site_idx) else {
            return Ok(crate::EpilogueMode::None);
        };
        self.exec_compiled_site_bf16(
            &self.backend,
            site,
            x_bf16,
            y_bf16,
            mid_scratch_bf16,
            b_lanes,
            0,
            s_tokens,
            spatial_mask_f32,
            mask_has_lane_dim,
            false,
        )?;
        Ok(crate::EpilogueMode::AddBeforeRound)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn write_site_idx_bf16_on(
        &self,
        backend: &CudaBackend,
        site_idx: usize,
        x_bf16: *const c_void,
        y_bf16: *mut c_void,
        mid_scratch_bf16: *mut c_void,
        b_lanes: usize,
        s_tokens: usize,
        spatial_mask_f32: *const f32,
        mask_has_lane_dim: bool,
    ) -> Result<crate::EpilogueMode> {
        if b_lanes == 0 || s_tokens == 0 || !self.has_active_site_idx(site_idx) {
            return Ok(crate::EpilogueMode::None);
        }
        let Some(Some(site)) = self.indexed_sites.get(site_idx) else {
            return Ok(crate::EpilogueMode::None);
        };
        self.exec_compiled_site_bf16(
            backend,
            site,
            x_bf16,
            y_bf16,
            mid_scratch_bf16,
            b_lanes,
            0,
            s_tokens,
            spatial_mask_f32,
            mask_has_lane_dim,
            false,
        )?;
        Ok(crate::EpilogueMode::AddBeforeRound)
    }

    /// Zero-alloc `O(1)` indexed bypass LoRA execution (`site_idx` matches index in `targets`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_site_idx_bf16(
        &self,
        site_idx: usize,
        x_bf16: *const c_void,
        y_bf16: *mut c_void,
        mid_scratch_bf16: *mut c_void,
        b_lanes: usize,
        s_tokens: usize,
        spatial_mask_f32: *const f32,
        mask_has_lane_dim: bool,
    ) -> Result<()> {
        self.exec_site_idx_lane_offset_bf16(
            site_idx,
            x_bf16,
            y_bf16,
            mid_scratch_bf16,
            b_lanes,
            0,
            s_tokens,
            spatial_mask_f32,
            mask_has_lane_dim,
        )
    }

    /// Executes the fused bypass LoRA branch `Y += sum_k scale[lane, k] * (X @ A_k^T) @ B_k^T`
    /// in-place on `y_bf16` (`[b_lanes * s_tokens, out_features]`).
    /// Safe to capture inside `CudaGraph`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn exec_site_bf16(
        &self,
        site_id: &str,
        x_bf16: *const c_void,
        y_bf16: *mut c_void,
        mid_scratch_bf16: *mut c_void,
        b_lanes: usize,
        s_tokens: usize,
        spatial_mask_f32: *const f32,
        mask_has_lane_dim: bool,
    ) -> Result<()> {
        if self.active_bitmask == 0 || b_lanes == 0 || s_tokens == 0 {
            return Ok(());
        }
        let Some(site) = self.sites.get(site_id) else {
            return Ok(());
        };
        self.exec_compiled_site_bf16(
            &self.backend,
            site,
            x_bf16,
            y_bf16,
            mid_scratch_bf16,
            b_lanes,
            0,
            s_tokens,
            spatial_mask_f32,
            mask_has_lane_dim,
            true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parked_adapter_reloads_both_files_and_rejects_changed_factors() -> Result<()> {
        use dinkster_hal::{BackendKind, ComputeBackend, HostRamReclaimer};
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new_on_device(0, 8 << 30)?;
        if be.kind() != BackendKind::Cuda {
            return Ok(());
        }
        let dir = std::env::temp_dir().join(format!("dk_adapter_{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let a = dir.join("a");
        let b = dir.join("b");
        std::fs::write(&a, bytemuck::cast_slice::<_, u8>(&[1f32, -2.]))?;
        std::fs::write(&b, bytemuck::cast_slice::<_, u8>(&[3f32, 4., 5.]))?;
        let entry = FileLoraPairEntry {
            lora_a: FileTensorSlice {
                file: 0,
                offset: 0,
                len: 8,
                dtype: DType::F32,
                shape: vec![1, 2],
            },
            lora_b: FileTensorSlice {
                file: 1,
                offset: 0,
                len: 12,
                dtype: DType::F32,
                shape: vec![3, 1],
            },
            alpha: None,
        };
        let pairs = FileLoraPairs::new(vec![a.clone(), b.clone()], vec![("q".into(), entry)])?;
        let runtime = AdapterHookRuntime::compile_paged(
            &be,
            vec![AdapterHookSpec::new_file_pairs(Arc::new(pairs), 1.)],
            &[LayerTargetDesc::single("q", "q", 2, 3, false)],
        )?
        .unwrap();
        let host = runtime.weights.shared_host_weights().unwrap();
        let len = host.packed_len(0);
        let read = || -> Result<Vec<u8>> {
            Ok(host
                .host_slices(0, 0, len)?
                .iter()
                .flat_map(|s| s.as_slice())
                .copied()
                .collect())
        };
        let original = read()?;
        assert!(original.iter().any(|&x| x != 0));
        assert!(host.evict_host_to_disk(usize::MAX) > 0);
        assert_eq!(read()?, original);
        assert!(host.evict_host_to_disk(usize::MAX) > 0);
        std::fs::write(&b, [0; 16])?;
        assert!(read().unwrap_err().to_string().contains("changed on disk"));
        std::fs::remove_file(a)?;
        std::fs::remove_file(b)?;
        std::fs::remove_dir(dir)?;
        Ok(())
    }

    #[test]
    fn test_hook_keyframe_group_comfy_parity_and_idempotence() {
        let mut kfg = HookKeyframeGroup::new();
        // Interpolate 5 keyframes from strength 1.0 -> 0.0 across percent 0.0 -> 1.0
        kfg.add_interpolated(1.0, 0.0, HookInterpolation::Linear, 0.0, 1.0, 5);
        assert_eq!(kfg.keyframes.len(), 5);
        // Simple linear sigma schedule: percent p -> sigma = 1.0 - p
        kfg.initialize_timesteps(|p| 1.0 - p);

        // Step 0: sigma = 1.0 (max_sigma = 1.0). Keyframe 0 has guarantee_steps = 1 -> strength = 1.0
        let _ = kfg.prepare_current_keyframe(1.0, 1.0);
        assert!((kfg.current_strength() - 1.0).abs() < 1e-6);

        // Calling again at the SAME sigma (e.g. second context window) must be idempotent!
        let changed_same = kfg.prepare_current_keyframe(1.0, 1.0);
        assert!(!changed_same);
        assert!((kfg.current_strength() - 1.0).abs() < 1e-6);

        // Step 1: sigma = 0.70 (past start_percent=0.25 -> start_t=0.75) -> advances to kf[1] (0.75)
        let changed_1 = kfg.prepare_current_keyframe(0.70, 1.0);
        assert!(changed_1);
        assert!((kfg.current_strength() - 0.75).abs() < 1e-6);

        // Step 2: sigma = 0.20 (jumps past 0.50 and 0.75 since guarantee_steps == 0 on interpolated tail) -> kf[3] (0.25)
        let changed_2 = kfg.prepare_current_keyframe(0.20, 1.0);
        assert!(changed_2);
        assert!((kfg.current_strength() - 0.25).abs() < 1e-6);

        // Step 3: sigma = 0.0 -> kf[4] (0.0)
        let changed_3 = kfg.prepare_current_keyframe(0.0, 1.0);
        assert!(changed_3);
        assert!((kfg.current_strength() - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_ease_in_out_and_conditioning_scope_lanes() {
        let w = HookInterpolation::EaseInOut.get_weights(0.0, 2.0, 3, false);
        assert!((w[0] - 0.0).abs() < 1e-6);
        assert!((w[1] - 1.0).abs() < 1e-6);
        assert!((w[2] - 2.0).abs() < 1e-6);

        let pos_only = ConditioningScope::LaneBitmask(0b01);
        assert!(pos_only.applies_to_lane(0));
        assert!(!pos_only.applies_to_lane(1));
    }
}
