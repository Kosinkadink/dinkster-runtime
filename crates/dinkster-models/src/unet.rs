//! Unified Convolutional UNet Engine (`ConvUNetEngine`: `SD1.5`, `SD2.x`, `SDXL`, `SDXL-Refiner`)
//! with Native `AnimateDiff-Evolved` Motion Modules (`v1`/`v2`/`v3`/`SDXL`/`HotshotXL`/`AnimateLCM`)
//! and Sliding Temporal Context Windows (`UniformLooped`, `UniformStandard`, `StaticStandard`, `Batched`).
//.
//! Features:
//! - Transparent `.safetensors`, `.ckpt`, `.pt`, and `.pth` weights-only loading via `SafetensorsFile`.
//! - Pure NHWC `BF16` spatial/sequence layout (zero `NCHW <-> sequence` transposes at `SpatialTransformer` boundaries).
//! - Vectorized `uint4` `3x3` `im2col` + `cuBLASLt` Tensor-Core GEMMs and `CuTe FlashAttention-2` across all
//!   head dimensions (`40`, `64`, `80`, `160`) with `gridDim.y`-safe batch chunking.
//! - Static cross-attention `K_ctx, V_ctx` hoisting across all denoising steps (eliminating 140 context GEMMs/step on SDXL)
//!   plus zero-copy `k_stride_b = 0` frame broadcasting for multi-frame `AnimateDiff`.
//! - Single Whole-UNet (+ `AnimateDiff`) `CudaGraph` capture & replay once warmed for a geometry.

use crate::autoencoder_kl::{
    exec_conv2d_nhwc_bf16, exec_conv2d_nhwc_bf16_hooked, exec_groupnorm_nhwc_bf16,
    pack_conv2d_nhwc_bf16, pack_groupnorm_f32, Conv2dNhwcSpec, GroupNormSpec,
    IM2COL_TILE_CAP_BYTES,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, CudaGraph, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_ad_bsfc_to_bfsc_add_bf16, dk_ad_gather_window_bf16, dk_ad_ln_bfsc_to_bsfc_pe_bf16,
    dk_add_emb_nhwc_bf16, dk_add_inplace_bf16, dk_avgpool2x_nhwc_bf16, dk_bias_add_residual_bf16,
    dk_concat_last_dim_bf16, dk_copy_2d_strided_bf16, dk_fa2_fwd, dk_geglu_bf16,
    dk_layernorm_adaln_bf16, dk_nchw_to_nhwc_bf16, dk_nhwc_bf16_to_nchw, dk_scale_bf16,
    dk_scaled_add_bf16, dk_silu_bf16, dk_upsample2x_nearest_nhwc_bf16, flash_attn_bf16_checked,
};
use dinkster_nn::adapter_hooks::{AdapterHookRuntime, AdapterHookSpec, LayerTargetDesc};
use dinkster_nn::control_slots::ControlScheduleDeviceTable;
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::ResidentWeights;
use dinkster_nn::runtime_ext::{ContextFuseKind, ContextScheduleKind, ContextWindowConfig};
use dinkster_nn::window_plan::{
    Canonical5DShape, CompositeWindowPlan, FamilyMediaDescriptor, GpuWindowMergeWorkspace,
    SequentialWarmupConfig, WindowPlanLayer,
};
use dinkster_nn::{par_copy_bytes, BlobBuilder, BlobSink, BlockPass, BlockStreamer, WindowBlobSink};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const UNET_GN_GROUPS: usize = 32;
const RESBLOCK_GN_EPS: f32 = 1e-5;
const TRANSFORMER_GN_EPS: f32 = 1e-6;
const LAYERNORM_EPS: f32 = 1e-5;
/// Device memory left beside the weights for activations when the weights are first placed
/// or put back; they give up more when a pass needs it.
const UNET_ACTIVATION_HEADROOM: usize = 1280 << 20;

/// A projection of a context into the cross-attention `K_ctx, V_ctx` of every transformer
/// block, which `ConvUNetEngine::prepare_context_kv` found is due.
struct KvProjection {
    context: *const c_void,
    rows: usize,
    eff_lanes: usize,
    tok_per_lane: usize,
    /// Where the hooks' scratch starts in the buffer that holds the projections.
    hook_mid_off: usize,
    b_ctx: usize,
    l_ctx: usize,
    ctx_fingerprint: u64,
}

/// Hands a pass the weights of each unit as the pass reaches it. See
/// `ConvUNetEngine::unit_starts`.
struct PassWeights<'a> {
    unit_starts: &'a [usize],
    source: UnitSource<'a>,
    /// The unit last asked for and the address its layer specs are relative to.
    current: Option<(usize, *const u8)>,
    /// Set when the pass projects the context as it goes. Streamed weights cross to the
    /// device once a pass, so a projection of its own would double that.
    project: Option<&'a KvProjection>,
}

enum UnitSource<'a> {
    /// Every unit is on the device, at these addresses.
    Resident(&'a [*const c_void]),
    Streamed(BlockPass),
}

impl PassWeights<'_> {
    /// The address the layer specs of unit `u` are relative to. Device work queued from now
    /// until another unit is asked for may read the unit. Units are asked for in ascending
    /// order.
    fn unit(&mut self, u: usize) -> Result<*const u8> {
        if let Some((cur, base)) = self.current {
            if cur == u {
                return Ok(base);
            }
        }
        let at = match &mut self.source {
            UnitSource::Resident(units) => units[u],
            UnitSource::Streamed(pass) => pass.block(u)?,
        };
        let base = (at as *const u8).wrapping_sub(self.unit_starts[u]);
        self.current = Some((u, base));
        Ok(base)
    }
}

#[derive(Debug, Clone)]
pub struct DenseMatSpec {
    pub in_features: usize,
    pub out_features: usize,
    pub w_bf16_off: usize,
    pub bias_f32_off: Option<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct LayerNormBf16Spec {
    pub(crate) dim: usize,
    pub(crate) eps: f32,
    pub(crate) w_bf16_off: usize,
    pub(crate) b_bf16_off: Option<usize>,
}

/// GPU-modulated NHWC `BF16` residual op (`UnetControlNet`, `T2I-Adapter`, `SparseCtrl`, stacked multi-ControlNet)
/// driven by `ControlScheduleDeviceTable::accumulate_into_bf16`.
#[derive(Clone, Copy)]
pub struct UnetModulatedResidualOp {
    pub src_bf16_addr: usize,
    pub src_b: usize,
    pub table_ptr: *const ControlScheduleDeviceTable,
    pub block_idx: usize,
}

unsafe impl Send for UnetModulatedResidualOp {}
unsafe impl Sync for UnetModulatedResidualOp {}

/// Unified per-block UNet attention & spatial hook interface used by:
/// - `ControlLLLiteUnetEngine` (`attn1` / `attn2` `to_q`/`to_k`/`to_v` bottleneck patches),
/// - `IpAdapterEngine` (cross-attention `(K_ip, V_ip)` accumulation with 2D schedule & spatial masks),
/// - `ReferenceOnlyEngine` (`attn1` reference K/V banking + `adain` spatial feature normalization).
pub trait UnetAttentionHook: Send {
    #[allow(clippy::too_many_arguments)]
    unsafe fn mod_attn1_qkv(
        &mut self,
        _backend: &CudaBackend,
        _blk_slot: usize,
        _norm1_in_bf16: *const c_void,
        _qkv_interleaved_bf16: *mut c_void,
        _n: usize,
        _h: usize,
        _w: usize,
        _dim: usize,
        _b_lanes: usize,
        _video_frames: usize,
    ) -> Result<()> {
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_custom_self_attn(
        &mut self,
        _backend: &CudaBackend,
        _blk_slot: usize,
        _attn1_qkv_w_ptr: *const c_void,
        _attn1_qkv_b_f32: *const f32,
        _norm1_out_bf16: *const c_void,
        _qkv_interleaved_bf16: *const c_void,
        _attn_out_dst_bf16: *mut c_void,
        _n: usize,
        _h: usize,
        _w: usize,
        _heads: usize,
        _head_dim: usize,
        _b_lanes: usize,
        _video_frames: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn mod_attn2_q_and_kv(
        &mut self,
        _backend: &CudaBackend,
        _blk_slot: usize,
        _norm2_in_bf16: *const c_void,
        _q_bf16: *mut c_void,
        _ctx_in_bf16: *const c_void,
        _k_ctx_bf16: *const c_void,
        _v_ctx_bf16: *const c_void,
        _n: usize,
        _h: usize,
        _w: usize,
        _dim: usize,
        _b_ctx: usize,
        _l_ctx: usize,
        _context_dim: usize,
        _b_lanes: usize,
        _video_frames: usize,
    ) -> Result<Option<(*const c_void, *const c_void)>> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn on_middle_patch(
        &mut self,
        _backend: &CudaBackend,
        _blk_slot: usize,
        _seq_cur_bf16: *mut c_void,
        _n: usize,
        _h: usize,
        _w: usize,
        _dim: usize,
        _b_lanes: usize,
        _video_frames: usize,
    ) -> Result<()> {
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn accum_ip_adapter_attn2(
        &mut self,
        _backend: &CudaBackend,
        _blk_slot: usize,
        _q_bf16: *const c_void,
        _attn2_out_accum_bf16: *mut c_void,
        _n: usize,
        _h: usize,
        _w: usize,
        _heads: usize,
        _head_dim: usize,
        _b_lanes: usize,
        _video_frames: usize,
    ) -> Result<()> {
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn on_stage_adain(
        &mut self,
        _backend: &CudaBackend,
        _stage_slot: usize,
        _feat_nhwc_bf16: *mut c_void,
        _n: usize,
        _h: usize,
        _w: usize,
        _c: usize,
        _b_lanes: usize,
        _video_frames: usize,
    ) -> Result<()> {
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct UnetResBlockSpec {
    c_in: usize,
    c_out: usize,
    use_scale_shift_norm: bool,
    in_norm: GroupNormSpec,
    in_conv: Conv2dNhwcSpec,
    hook_in_conv: usize,
    emb_proj: DenseMatSpec,
    hook_emb_proj: usize,
    out_norm: GroupNormSpec,
    out_conv: Conv2dNhwcSpec,
    hook_out_conv: usize,
    skip_conv: Option<Conv2dNhwcSpec>,
    hook_skip_conv: Option<usize>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct BasicTransformerBlockSpec {
    dim: usize,
    heads: usize,
    head_dim: usize,
    ff_dim: usize,
    context_dim: usize,
    ctx_kv_slot: usize,
    lllite_prefix: String,
    norm1: LayerNormBf16Spec,
    attn1_qkv: DenseMatSpec,
    hook_attn1_qkv: usize,
    attn1_out: DenseMatSpec,
    hook_attn1_out: usize,
    norm2: LayerNormBf16Spec,
    attn2_q: DenseMatSpec,
    hook_attn2_q: usize,
    attn2_k: DenseMatSpec,
    hook_attn2_k: usize,
    attn2_v: DenseMatSpec,
    hook_attn2_v: usize,
    attn2_out: DenseMatSpec,
    hook_attn2_out: usize,
    norm3: LayerNormBf16Spec,
    ff_proj: DenseMatSpec,
    hook_ff_proj: usize,
    ff_out: DenseMatSpec,
    hook_ff_out: usize,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct SpatialTransformerSpec {
    c_in: usize,
    inner_dim: usize,
    norm: GroupNormSpec,
    proj_in: Conv2dNhwcSpec,
    hook_proj_in: usize,
    blocks: Vec<BasicTransformerBlockSpec>,
    proj_out: Conv2dNhwcSpec,
    hook_proj_out: usize,
    /// Where each block's weights start in the packed blob, then where `proj_out` starts.
    block_starts: Vec<usize>,
    /// The engine's unit that holds `norm` and `proj_in`. Each block is the next unit in
    /// turn, and `proj_out` starts the one after the last block.
    first_unit: usize,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum InputBlockKind {
    ConvStem(Conv2dNhwcSpec, usize),
    DownsampleConv(Conv2dNhwcSpec, usize),
    DownsampleAvgPool {
        channels: usize,
    },
    Stage {
        resblock: UnetResBlockSpec,
        transformer: Option<SpatialTransformerSpec>,
        ad_slot: Option<usize>,
    },
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct InputBlockSpec {
    c_out: usize,
    ds_factor: usize,
    kind: InputBlockKind,
}

#[derive(Debug, Clone)]
struct MiddleBlockSpec {
    resblock1: UnetResBlockSpec,
    transformer: Option<SpatialTransformerSpec>,
    ad_slot: Option<usize>,
    resblock2: Option<UnetResBlockSpec>,
}

#[derive(Debug, Clone)]
struct OutputBlockSpec {
    skip_idx: usize,
    skip_c: usize,
    c_out: usize,
    resblock: UnetResBlockSpec,
    transformer: Option<SpatialTransformerSpec>,
    ad_slot: Option<usize>,
    upsample: Option<Option<(Conv2dNhwcSpec, usize)>>, // Some(Some((conv, hook_id))) = Upsample+conv
}

// ============================================================================
// Native AnimateDiff-Evolved Motion Module Specs & Context Window Options
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimateDiffSchedule {
    UniformLooped,
    UniformStandard,
    StaticStandard,
    Batched,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimateDiffFuseMethod {
    Pyramid,
    Flat,
    OverlapLinear,
}

#[derive(Debug, Clone)]
pub struct AnimateDiffContextOptions {
    pub context_length: usize,
    pub context_stride: usize,
    pub context_overlap: usize,
    pub schedule: AnimateDiffSchedule,
    pub fuse_method: AnimateDiffFuseMethod,
    pub closed_loop: bool,
}

impl Default for AnimateDiffContextOptions {
    fn default() -> Self {
        Self {
            context_length: 16,
            context_stride: 1,
            context_overlap: 4,
            schedule: AnimateDiffSchedule::UniformStandard,
            fuse_method: AnimateDiffFuseMethod::Pyramid,
            closed_loop: false,
        }
    }
}

impl AnimateDiffContextOptions {
    /// Converts `AnimateDiffContextOptions` directly into a generalized `WindowPlanLayer::Temporal`
    /// (`dinkster_nn::window_plan::CompositeWindowPlan`), eliminating any bespoke AnimateDiff windowing!
    pub fn to_window_plan_layer(&self) -> WindowPlanLayer {
        let schedule = match self.schedule {
            AnimateDiffSchedule::UniformLooped => ContextScheduleKind::LoopedUniform,
            AnimateDiffSchedule::UniformStandard => ContextScheduleKind::StandardUniform,
            AnimateDiffSchedule::StaticStandard => ContextScheduleKind::StandardStatic,
            AnimateDiffSchedule::Batched => ContextScheduleKind::Batched,
        };
        let fuse_method = match self.fuse_method {
            AnimateDiffFuseMethod::Pyramid => ContextFuseKind::Pyramid,
            AnimateDiffFuseMethod::Flat => ContextFuseKind::Flat,
            AnimateDiffFuseMethod::OverlapLinear => ContextFuseKind::OverlapLinear,
        };
        WindowPlanLayer::Temporal {
            config: ContextWindowConfig {
                schedule,
                fuse_method,
                context_length: self.context_length,
                context_overlap: self.context_overlap,
                context_stride: self.context_stride.max(1),
                closed_loop: self.closed_loop,
                causal_window_fix: false,
            },
            warmup: SequentialWarmupConfig::default(),
            retain_indices: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AnimateDiffConfig {
    pub video_frames: usize,
    pub effect_multival: f32,
    pub scale_multival: f32,
    pub context_options: Option<AnimateDiffContextOptions>,
}

impl Default for AnimateDiffConfig {
    fn default() -> Self {
        Self {
            video_frames: 16,
            effect_multival: 1.0,
            scale_multival: 1.0,
            context_options: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AnimateDiffInfo {
    pub sd_type: String,
    pub mm_format: String,
    pub mm_version: String,
    pub pe_max_len: usize,
    pub num_modules: usize,
}

#[derive(Debug, Clone)]
struct TemporalSelfAttnSpec {
    norm: LayerNormBf16Spec,
    pe_f32_off: Option<(usize, usize)>, // (byte_off, max_len)
    to_qkv: DenseMatSpec,               // fused `[3 * C, C]` (`[to_q; to_k; to_v]`)
    to_out: DenseMatSpec,
}

#[derive(Debug, Clone)]
struct TemporalBlockSpec {
    attns: Vec<TemporalSelfAttnSpec>,
    ff_norm: LayerNormBf16Spec,
    ff_proj: DenseMatSpec,
    ff_out: DenseMatSpec,
}

#[derive(Debug, Clone)]
struct TemporalModuleSpec {
    channels: usize,
    heads: usize,
    head_dim: usize,
    norm: GroupNormSpec,
    proj_in: Conv2dNhwcSpec,
    blocks: Vec<TemporalBlockSpec>,
    proj_out: Conv2dNhwcSpec,
}

#[allow(dead_code)]
struct LoadedAnimateDiff {
    info: AnimateDiffInfo,
    config: AnimateDiffConfig,
    weights_vmm: ResidentWeights,
    modules: Vec<TemporalModuleSpec>, // indexed by `ad_slot`
    step_counter: usize,
    last_step_t: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct UnetGraphKey {
    n: usize,
    h: usize,
    w: usize,
    b_ctx: usize,
    l_ctx: usize,
    video_frames: usize,
    has_adm: bool,
    ad_gen: u64,
    effect_bits: u32,
    scale_bits: u32,
    hook_mask: u64,
}

// ============================================================================
// Packing & Helper Functions
// ============================================================================

pub(crate) fn pack_dense_mat(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<DenseMatSpec> {
    let w_key = format!("{prefix}.weight");
    let meta = st.meta(&w_key)?;
    if meta.shape.len() != 2 {
        bail!("Expected 2D weight for {w_key}, got {:?}", meta.shape);
    }
    let out_features = meta.shape[0];
    let in_features = meta.shape[1];
    let w_len = st.bf16_byte_len(&w_key)?;
    let (w_bf16_off, dst) = builder.alloc_aligned_slice(w_len);
    if !dst.is_empty() {
        st.write_bf16_into(&w_key, dst)?;
    }
    let b_key = format!("{prefix}.bias");
    let bias_f32_off = if st.contains(&b_key) {
        Some(builder.push_made(out_features * 4, || {
            st.read_f32_vec(&b_key).map(|b| bytemuck::cast_slice::<f32, u8>(&b).to_vec())
        })?)
    } else {
        None
    };
    Ok(DenseMatSpec {
        in_features,
        out_features,
        w_bf16_off,
        bias_f32_off,
    })
}

pub(crate) fn pack_fused_qkv_mat(
    st: &SafetensorsFile,
    q_pfx: &str,
    k_pfx: &str,
    v_pfx: &str,
    builder: &mut impl BlobSink,
) -> Result<DenseMatSpec> {
    let q_key = format!("{q_pfx}.weight");
    let k_key = format!("{k_pfx}.weight");
    let v_key = format!("{v_pfx}.weight");
    let q_meta = st.meta(&q_key)?;
    let out_single = q_meta.shape[0];
    let in_features = q_meta.shape[1];
    let ql = st.bf16_byte_len(&q_key)?;
    let kl = st.bf16_byte_len(&k_key)?;
    let vl = st.bf16_byte_len(&v_key)?;
    let (w_bf16_off, dst) = builder.alloc_aligned_slice(ql + kl + vl);
    if !dst.is_empty() {
        st.write_bf16_into(&q_key, &mut dst[..ql])?;
        st.write_bf16_into(&k_key, &mut dst[ql..ql + kl])?;
        st.write_bf16_into(&v_key, &mut dst[ql + kl..])?;
    }

    let has_bq = st.contains(&format!("{q_pfx}.bias"));
    let has_bk = st.contains(&format!("{k_pfx}.bias"));
    let has_bv = st.contains(&format!("{v_pfx}.bias"));
    let bias_f32_off = if has_bq || has_bk || has_bv {
        Some(builder.push_made(out_single * 3 * 4, || -> Result<Vec<u8>> {
            let mut b_all = Vec::with_capacity(out_single * 3);
            if has_bq {
                b_all.extend_from_slice(&st.read_f32_vec(&format!("{q_pfx}.bias"))?);
            } else {
                b_all.resize(out_single, 0.0);
            }
            if has_bk {
                b_all.extend_from_slice(&st.read_f32_vec(&format!("{k_pfx}.bias"))?);
            } else {
                b_all.resize(out_single * 2, 0.0);
            }
            if has_bv {
                b_all.extend_from_slice(&st.read_f32_vec(&format!("{v_pfx}.bias"))?);
            } else {
                b_all.resize(out_single * 3, 0.0);
            }
            Ok(bytemuck::cast_slice::<f32, u8>(&b_all).to_vec())
        })?)
    } else {
        None
    };

    Ok(DenseMatSpec {
        in_features,
        out_features: out_single * 3,
        w_bf16_off,
        bias_f32_off,
    })
}

pub(crate) fn pack_layernorm_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    eps: f32,
    builder: &mut impl BlobSink,
) -> Result<LayerNormBf16Spec> {
    let w_key = format!("{prefix}.weight");
    let dim = st.meta(&w_key)?.shape[0];
    let w_bf16_off = builder.push_made(dim * 2, || st.read_bf16_bytes(&w_key))?;
    let b_key = format!("{prefix}.bias");
    let b_bf16_off = if st.contains(&b_key) {
        Some(builder.push_made(dim * 2, || st.read_bf16_bytes(&b_key))?)
    } else {
        None
    };
    Ok(LayerNormBf16Spec {
        dim,
        eps,
        w_bf16_off,
        b_bf16_off,
    })
}

fn pack_unet_resblock(
    st: &SafetensorsFile,
    prefix: &str,
    ldm_bare: &str,
    diff_bare: &str,
    hook_targets: &mut Vec<LayerTargetDesc>,
    builder: &mut impl BlobSink,
) -> Result<UnetResBlockSpec> {
    let in_norm = pack_groupnorm_f32(
        st,
        &format!("{prefix}.in_layers.0"),
        UNET_GN_GROUPS,
        RESBLOCK_GN_EPS,
        builder,
    )?;
    let in_conv = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.in_layers.2"), builder)?;
    let hook_in_conv = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        format!("{ldm_bare}.in_conv"),
        format!("{ldm_bare}.in_layers.2|{diff_bare}.conv1"),
        in_conv.kh * in_conv.kw * in_conv.c_in,
        in_conv.c_out,
        in_conv.kh * in_conv.kw > 1,
    ));

    let emb_proj = pack_dense_mat(st, &format!("{prefix}.emb_layers.1"), builder)?;
    let hook_emb_proj = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        format!("{ldm_bare}.emb_proj"),
        format!("{ldm_bare}.emb_layers.1|{diff_bare}.time_emb_proj"),
        emb_proj.in_features,
        emb_proj.out_features,
        false,
    ));

    let out_norm = pack_groupnorm_f32(
        st,
        &format!("{prefix}.out_layers.0"),
        UNET_GN_GROUPS,
        RESBLOCK_GN_EPS,
        builder,
    )?;
    let out_conv = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.out_layers.3"), builder)?;
    let hook_out_conv = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        format!("{ldm_bare}.out_conv"),
        format!("{ldm_bare}.out_layers.3|{diff_bare}.conv2"),
        out_conv.kh * out_conv.kw * out_conv.c_in,
        out_conv.c_out,
        out_conv.kh * out_conv.kw > 1,
    ));

    let (skip_conv, hook_skip_conv) = if st.contains(&format!("{prefix}.skip_connection.weight")) {
        let sc = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.skip_connection"), builder)?;
        let hid = hook_targets.len();
        hook_targets.push(LayerTargetDesc::single(
            format!("{ldm_bare}.skip_conv"),
            format!("{ldm_bare}.skip_connection|{diff_bare}.conv_shortcut"),
            sc.kh * sc.kw * sc.c_in,
            sc.c_out,
            sc.kh * sc.kw > 1,
        ));
        (Some(sc), Some(hid))
    } else {
        (None, None)
    };
    let c_in = in_conv.c_in;
    let c_out = out_conv.c_out;
    let use_scale_shift_norm = emb_proj.out_features == 2 * c_out;
    Ok(UnetResBlockSpec {
        c_in,
        c_out,
        use_scale_shift_norm,
        in_norm,
        in_conv,
        hook_in_conv,
        emb_proj,
        hook_emb_proj,
        out_norm,
        out_conv,
        hook_out_conv,
        skip_conv,
        hook_skip_conv,
    })
}

fn pack_spatial_transformer(
    st: &SafetensorsFile,
    prefix: &str,
    ldm_bare: &str,
    diff_bare: &str,
    ctx_kv_counter: &mut usize,
    max_context_dim: &mut usize,
    hook_targets: &mut Vec<LayerTargetDesc>,
    builder: &mut impl BlobSink,
) -> Result<SpatialTransformerSpec> {
    let norm = pack_groupnorm_f32(
        st,
        &format!("{prefix}.norm"),
        UNET_GN_GROUPS,
        TRANSFORMER_GN_EPS,
        builder,
    )?;
    let proj_in_meta = st.meta(&format!("{prefix}.proj_in.weight"))?;
    let use_linear_in_transformer = proj_in_meta.shape.len() == 2;
    let proj_in = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.proj_in"), builder)?;
    let hook_proj_in = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        format!("{ldm_bare}.proj_in"),
        format!("{ldm_bare}.proj_in|{diff_bare}.proj_in"),
        proj_in.c_in,
        proj_in.c_out,
        false,
    ));
    let c_in = proj_in.c_in;
    let inner_dim = proj_in.c_out;

    let (heads, head_dim) = if use_linear_in_transformer && inner_dim % 64 == 0 {
        (inner_dim / 64, 64)
    } else {
        (8, inner_dim / 8)
    };

    let mut blocks = Vec::new();
    let mut block_starts = Vec::new();
    let mut bi = 0usize;
    while st.contains(&format!(
        "{prefix}.transformer_blocks.{bi}.attn1.to_q.weight"
    )) {
        block_starts.push(builder.next_offset());
        let bpfx = format!("{prefix}.transformer_blocks.{bi}");
        let ldm_b = format!("{ldm_bare}.transformer_blocks.{bi}");
        let diff_b = format!("{diff_bare}.transformer_blocks.{bi}");

        let norm1 = pack_layernorm_bf16(st, &format!("{bpfx}.norm1"), LAYERNORM_EPS, builder)?;
        let attn1_qkv = pack_fused_qkv_mat(
            st,
            &format!("{bpfx}.attn1.to_q"),
            &format!("{bpfx}.attn1.to_k"),
            &format!("{bpfx}.attn1.to_v"),
            builder,
        )?;
        let hook_attn1_qkv = hook_targets.len();
        hook_targets.push(LayerTargetDesc::fused_siblings(
            format!("{ldm_b}.attn1.qkv"),
            vec![
                (
                    format!("{ldm_b}.attn1.to_q|{diff_b}.attn1.to_q|{diff_b}.attn1.processor.to_q"),
                    inner_dim,
                ),
                (
                    format!("{ldm_b}.attn1.to_k|{diff_b}.attn1.to_k|{diff_b}.attn1.processor.to_k"),
                    inner_dim,
                ),
                (
                    format!("{ldm_b}.attn1.to_v|{diff_b}.attn1.to_v|{diff_b}.attn1.processor.to_v"),
                    inner_dim,
                ),
            ],
            inner_dim,
        ));
        let attn1_out = pack_dense_mat(st, &format!("{bpfx}.attn1.to_out.0"), builder)?;
        let hook_attn1_out = hook_targets.len();
        hook_targets.push(LayerTargetDesc::single(
            format!("{ldm_b}.attn1.out"),
            format!(
                "{ldm_b}.attn1.to_out.0|{diff_b}.attn1.to_out.0|{diff_b}.attn1.processor.to_out"
            ),
            attn1_out.in_features,
            attn1_out.out_features,
            false,
        ));

        let norm2 = pack_layernorm_bf16(st, &format!("{bpfx}.norm2"), LAYERNORM_EPS, builder)?;
        let attn2_q = pack_dense_mat(st, &format!("{bpfx}.attn2.to_q"), builder)?;
        let hook_attn2_q = hook_targets.len();
        hook_targets.push(LayerTargetDesc::single(
            format!("{ldm_b}.attn2.q"),
            format!("{ldm_b}.attn2.to_q|{diff_b}.attn2.to_q|{diff_b}.attn2.processor.to_q"),
            attn2_q.in_features,
            attn2_q.out_features,
            false,
        ));
        let attn2_k = pack_dense_mat(st, &format!("{bpfx}.attn2.to_k"), builder)?;
        let hook_attn2_k = hook_targets.len();
        hook_targets.push(LayerTargetDesc::single(
            format!("{ldm_b}.attn2.k"),
            format!("{ldm_b}.attn2.to_k|{diff_b}.attn2.to_k|{diff_b}.attn2.processor.to_k"),
            attn2_k.in_features,
            attn2_k.out_features,
            false,
        ));
        let attn2_v = pack_dense_mat(st, &format!("{bpfx}.attn2.to_v"), builder)?;
        let hook_attn2_v = hook_targets.len();
        hook_targets.push(LayerTargetDesc::single(
            format!("{ldm_b}.attn2.v"),
            format!("{ldm_b}.attn2.to_v|{diff_b}.attn2.to_v|{diff_b}.attn2.processor.to_v"),
            attn2_v.in_features,
            attn2_v.out_features,
            false,
        ));
        let attn2_out = pack_dense_mat(st, &format!("{bpfx}.attn2.to_out.0"), builder)?;
        let hook_attn2_out = hook_targets.len();
        hook_targets.push(LayerTargetDesc::single(
            format!("{ldm_b}.attn2.out"),
            format!(
                "{ldm_b}.attn2.to_out.0|{diff_b}.attn2.to_out.0|{diff_b}.attn2.processor.to_out"
            ),
            attn2_out.in_features,
            attn2_out.out_features,
            false,
        ));

        let norm3 = pack_layernorm_bf16(st, &format!("{bpfx}.norm3"), LAYERNORM_EPS, builder)?;
        let ff_proj = pack_dense_mat(st, &format!("{bpfx}.ff.net.0.proj"), builder)?;
        let hook_ff_proj = hook_targets.len();
        hook_targets.push(LayerTargetDesc::single(
            format!("{ldm_b}.ff.proj"),
            format!("{ldm_b}.ff.net.0.proj|{diff_b}.ff.net.0.proj"),
            ff_proj.in_features,
            ff_proj.out_features,
            false,
        ));
        let ff_out = pack_dense_mat(st, &format!("{bpfx}.ff.net.2"), builder)?;
        let hook_ff_out = hook_targets.len();
        hook_targets.push(LayerTargetDesc::single(
            format!("{ldm_b}.ff.out"),
            format!("{ldm_b}.ff.net.2|{diff_b}.ff.net.2"),
            ff_out.in_features,
            ff_out.out_features,
            false,
        ));

        let context_dim = attn2_k.in_features;
        *max_context_dim = (*max_context_dim).max(context_dim);
        let ctx_kv_slot = *ctx_kv_counter;
        *ctx_kv_counter += 1;
        let lllite_prefix = format!("lllite_unet_{}", ldm_b.replace('.', "_"));

        blocks.push(BasicTransformerBlockSpec {
            dim: inner_dim,
            heads,
            head_dim,
            ff_dim: ff_out.in_features,
            context_dim,
            ctx_kv_slot,
            lllite_prefix,
            norm1,
            attn1_qkv,
            hook_attn1_qkv,
            attn1_out,
            hook_attn1_out,
            norm2,
            attn2_q,
            hook_attn2_q,
            attn2_k,
            hook_attn2_k,
            attn2_v,
            hook_attn2_v,
            attn2_out,
            hook_attn2_out,
            norm3,
            ff_proj,
            hook_ff_proj,
            ff_out,
            hook_ff_out,
        });
        bi += 1;
    }

    block_starts.push(builder.next_offset());
    let proj_out = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.proj_out"), builder)?;
    let hook_proj_out = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        format!("{ldm_bare}.proj_out"),
        format!("{ldm_bare}.proj_out|{diff_bare}.proj_out"),
        proj_out.c_in,
        proj_out.c_out,
        false,
    ));
    Ok(SpatialTransformerSpec {
        c_in,
        inner_dim,
        norm,
        proj_in,
        hook_proj_in,
        blocks,
        proj_out,
        hook_proj_out,
        block_starts,
        first_unit: 0,
    })
}

fn detect_unet_prefix(st: &SafetensorsFile) -> Result<&'static str> {
    if st.contains("model.diffusion_model.input_blocks.0.0.weight") {
        Ok("model.diffusion_model.")
    } else if st.contains("diffusion_model.input_blocks.0.0.weight") {
        Ok("diffusion_model.")
    } else if st.contains("input_blocks.0.0.weight") {
        Ok("")
    } else {
        bail!("Checkpoint does not contain OpenAI UNet input_blocks.0.0.weight")
    }
}

/// Sinusoidal timestep embedding (`comfy/ldm/modules/diffusionmodules/util.py:timestep_embedding`, `[cos, sin]`).
pub fn build_unet_timestep_embedding_bf16(timesteps: &[f32], dim: usize) -> Vec<bf16> {
    let half = dim / 2;
    let ln_max = (10000.0f32).ln();
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        freqs.push((-ln_max * (i as f32) / (half as f32)).exp());
    }
    let mut out = Vec::with_capacity(timesteps.len() * dim);
    for &t in timesteps {
        for &f in &freqs {
            out.push(bf16::from_f32((t * f).cos()));
        }
        for &f in &freqs {
            out.push(bf16::from_f32((t * f).sin()));
        }
        if dim % 2 == 1 {
            out.push(bf16::from_f32(0.0));
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn exec_dense_mat_bf16(
    backend: &CudaBackend,
    spec: &DenseMatSpec,
    w_base: *const u8,
    x_bf16: *const c_void,
    out_bf16: *mut c_void,
    resid_bf16: *const c_void,
    resid_scale: f32,
    m: usize,
) -> Result<()> {
    let stream = backend.compute_stream();
    let inplace_resid = !resid_bf16.is_null() && resid_bf16 == (out_bf16 as *const c_void);
    let gemm_beta = if inplace_resid { resid_scale } else { 0.0 };
    backend.gemm_float_raw(
        x_bf16,
        w_base.add(spec.w_bf16_off) as *const c_void,
        std::ptr::null(),
        out_bf16,
        m,
        spec.out_features,
        spec.in_features,
        DType::BF16,
        1.0,
        gemm_beta,
    )?;
    let post_resid = if inplace_resid {
        std::ptr::null()
    } else {
        resid_bf16
    };
    if spec.bias_f32_off.is_some() || !post_resid.is_null() {
        let b_ptr = spec
            .bias_f32_off
            .map(|o| w_base.add(o) as *const f32)
            .unwrap_or(std::ptr::null());
        dk_bias_add_residual_bf16(
            out_bf16,
            b_ptr,
            post_resid,
            m as i64,
            spec.out_features as i32,
            resid_scale,
            stream,
        );
    }
    Ok(())
}

pub(crate) unsafe fn exec_layernorm_bf16(
    backend: &CudaBackend,
    spec: &LayerNormBf16Spec,
    w_base: *const u8,
    x_bf16: *const c_void,
    out_bf16: *mut c_void,
    rows: usize,
) {
    let b_ptr = spec
        .b_bf16_off
        .map(|o| w_base.add(o) as *const c_void)
        .unwrap_or(std::ptr::null());
    dk_layernorm_adaln_bf16(
        x_bf16,
        w_base.add(spec.w_bf16_off) as *const c_void,
        b_ptr,
        std::ptr::null(),
        0,
        0,
        std::ptr::null(),
        0,
        0,
        std::ptr::null(),
        std::ptr::null(),
        1,
        out_bf16,
        1,
        rows as i32,
        spec.dim as i32,
        spec.eps,
        backend.compute_stream(),
    );
}

// ============================================================================
// ConvUNetEngine
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct UnetStemHookIds {
    time_0: usize,
    time_2: usize,
    label_0: Option<usize>,
    label_2: Option<usize>,
    out_conv: usize,
}

pub struct ConvUNetEngine {
    backend: Arc<CudaBackend>,
    /// The weights, cut into the units a pass reads one after another. A section of the
    /// pass is an input block (the first with the embeddings), the middle block, an output
    /// block, or the output layers. A section without a transformer is one unit. One with a
    /// transformer is a unit up to its first transformer block, a unit for each block, and
    /// a unit for the rest, so the largest unit is a transformer block or a ResBlock and the
    /// model runs in little more device memory than that.
    streamer: BlockStreamer,
    /// Where each unit starts in the offsets the layer specs carry, and where the last
    /// ends: the specs were packed as one blob, cut into the units at these offsets.
    unit_starts: Vec<usize>,
    /// The first unit of each section.
    section_unit: Vec<usize>,
    in_channels: usize,
    out_channels: usize,
    model_channels: usize,
    time_embed_dim: usize,
    adm_in_channels: Option<usize>,
    max_context_dim: usize,
    #[allow(dead_code)]
    max_channel: usize,
    max_ff_dim: usize,
    time_embed_0: DenseMatSpec,
    time_embed_2: DenseMatSpec,
    label_emb_0: Option<DenseMatSpec>,
    label_emb_2: Option<DenseMatSpec>,
    input_blocks: Vec<InputBlockSpec>,
    middle_block: MiddleBlockSpec,
    output_blocks: Vec<OutputBlockSpec>,
    out_norm: GroupNormSpec,
    out_conv: Conv2dNhwcSpec,
    ctx_kv_slots: Vec<usize>, // inner_dim per `BasicTransformerBlockSpec`

    hook_targets: Vec<LayerTargetDesc>,
    stem_hook_ids: UnetStemHookIds,
    hook_rt: Option<AdapterHookRuntime>,

    // Generalized N-D Window Plan layers (Temporal, 2D Spatial MultiDiffusion, Seamless Wrap Tiling)
    window_layers: Vec<WindowPlanLayer>,
    window_ws: Option<GpuWindowMergeWorkspace>,
    window_step_idx: usize,
    window_last_t: Option<f32>,

    // Cached static cross-attention K/V bank
    ctx_kv_vmm: Option<VmmAllocation>,
    ctx_kv_cap: usize,
    ctx_kv_offsets: Vec<(usize, usize)>, // (k_byte_off, v_byte_off) for current (b_ctx, l_ctx)
    cached_ctx_fingerprint: u64,
    cached_b_ctx: usize,
    cached_l_ctx: usize,

    // Native AnimateDiff-Evolved attachment
    animatediff: Option<LoadedAnimateDiff>,
    ad_generation: u64,

    // Zero-copy ControlNet NHWC BF16 device residual slots (`(dev_addr, scale)`)
    control_input_slots: Vec<Option<(usize, f32)>>,
    control_middle_slot: Option<(usize, f32)>,
    control_output_slots: Vec<Option<(usize, f32)>>,

    // Modulated 2D schedule + ControlWeights + SpatialMask + LaneScope device residual ops
    modulated_input_ops: Vec<Vec<UnetModulatedResidualOp>>,
    modulated_middle_ops: Vec<UnetModulatedResidualOp>,
    modulated_output_ops: Vec<Vec<UnetModulatedResidualOp>>,
    attn_hooks: Vec<*mut dyn UnetAttentionHook>,
    last_ctx_bf16_addr: usize,

    // Scratch & Whole-Model CUDA Graph cache
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    window_vmm: Option<VmmAllocation>,
    window_cap: usize,
    graphs: HashMap<UnetGraphKey, CudaGraph>,
}

/// What packing a UNet checkpoint's weights into a blob yields beside the blob.
struct PackedUnet {
    in_channels: usize,
    out_channels: usize,
    model_channels: usize,
    time_embed_dim: usize,
    adm_in_channels: Option<usize>,
    max_context_dim: usize,
    max_channel: usize,
    max_ff_dim: usize,
    time_embed_0: DenseMatSpec,
    time_embed_2: DenseMatSpec,
    label_emb_0: Option<DenseMatSpec>,
    label_emb_2: Option<DenseMatSpec>,
    input_blocks: Vec<InputBlockSpec>,
    middle_block: MiddleBlockSpec,
    output_blocks: Vec<OutputBlockSpec>,
    out_norm: GroupNormSpec,
    out_conv: Conv2dNhwcSpec,
    ctx_kv_slots: Vec<usize>,
    hook_targets: Vec<LayerTargetDesc>,
    stem_hook_ids: UnetStemHookIds,
    /// Where each section of a pass after the first starts in the blob; the last is the
    /// output layers.
    section_starts: Vec<usize>,
}

/// Packs the weights of the UNet under `pfx` into `builder`, in the order a pass reads them.
/// The layout does not depend on the sink, so the blob can be measured first and then
/// written a part at a time.
fn pack_unet(st: &SafetensorsFile, pfx: &str, builder: &mut impl BlobSink) -> Result<PackedUnet> {
    let mut hook_targets = Vec::with_capacity(320);

    let time_embed_0 = pack_dense_mat(st, &format!("{pfx}time_embed.0"), builder)?;
    let hook_time_0 = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        "time_embed.0",
        "time_embed.0|time_embedding.linear_1",
        time_embed_0.in_features,
        time_embed_0.out_features,
        false,
    ));
    let time_embed_2 = pack_dense_mat(st, &format!("{pfx}time_embed.2"), builder)?;
    let hook_time_2 = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        "time_embed.2",
        "time_embed.2|time_embedding.linear_2",
        time_embed_2.in_features,
        time_embed_2.out_features,
        false,
    ));
    let model_channels = time_embed_0.in_features;
    let time_embed_dim = time_embed_0.out_features;

    let (adm_in_channels, label_emb_0, hook_label_0, label_emb_2, hook_label_2) =
        if st.contains(&format!("{pfx}label_emb.0.0.weight")) {
            let l0 = pack_dense_mat(st, &format!("{pfx}label_emb.0.0"), builder)?;
            let hl0 = hook_targets.len();
            hook_targets.push(LayerTargetDesc::single(
                "label_emb.0.0",
                "label_emb.0.0|add_embedding.linear_1",
                l0.in_features,
                l0.out_features,
                false,
            ));
            let l2 = pack_dense_mat(st, &format!("{pfx}label_emb.0.2"), builder)?;
            let hl2 = hook_targets.len();
            hook_targets.push(LayerTargetDesc::single(
                "label_emb.0.2",
                "label_emb.0.2|add_embedding.linear_2",
                l2.in_features,
                l2.out_features,
                false,
            ));
            (
                Some(l0.in_features),
                Some(l0),
                Some(hl0),
                Some(l2),
                Some(hl2),
            )
        } else {
            (None, None, None, None, None)
        };

    let mut ctx_kv_counter = 0usize;
    let mut max_context_dim = 768usize;
    let mut max_channel = model_channels;
    let mut max_ff_dim = model_channels * 4;
    let mut ctx_kv_slots = Vec::new();

    let stem = pack_conv2d_nhwc_bf16(st, &format!("{pfx}input_blocks.0.0"), builder)?;
    let hook_stem = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        "input_blocks.0.0",
        "input_blocks.0.0|conv_in",
        stem.kh * stem.kw * stem.c_in,
        stem.c_out,
        stem.kh * stem.kw > 1,
    ));
    let in_channels = stem.c_in;
    let mut input_blocks = vec![InputBlockSpec {
        c_out: stem.c_out,
        ds_factor: 1,
        kind: InputBlockKind::ConvStem(stem, hook_stem),
    }];
    let mut cur_ds = 1usize;
    // Where each section after the first starts; the last is the output layers.
    let mut section_starts = vec![builder.next_offset()];

    let mut ib_idx = 1usize;
    let mut down_level = 0usize;
    let mut stage_in_level = 0usize;
    while st.contains(&format!("{pfx}input_blocks.{ib_idx}.0.in_layers.2.weight"))
        || st.contains(&format!("{pfx}input_blocks.{ib_idx}.0.op.weight"))
    {
        if st.contains(&format!("{pfx}input_blocks.{ib_idx}.0.op.weight")) {
            let ds_conv = pack_conv2d_nhwc_bf16(
                st,
                &format!("{pfx}input_blocks.{ib_idx}.0.op"),
                builder,
            )?;
            let hook_ds = hook_targets.len();
            hook_targets.push(LayerTargetDesc::single(
                format!("input_blocks.{ib_idx}.0.op"),
                format!(
                    "input_blocks.{ib_idx}.0.op|down_blocks.{down_level}.downsamplers.0.conv"
                ),
                ds_conv.kh * ds_conv.kw * ds_conv.c_in,
                ds_conv.c_out,
                ds_conv.kh * ds_conv.kw > 1,
            ));
            let cur_ch = ds_conv.c_out;
            cur_ds *= 2;
            max_channel = max_channel.max(cur_ch);
            input_blocks.push(InputBlockSpec {
                c_out: cur_ch,
                ds_factor: cur_ds,
                kind: InputBlockKind::DownsampleConv(ds_conv, hook_ds),
            });
            section_starts.push(builder.next_offset());
            down_level += 1;
            stage_in_level = 0;
        } else {
            let ldm_rb = format!("input_blocks.{ib_idx}.0");
            let diff_rb = format!("down_blocks.{down_level}.resnets.{stage_in_level}");
            let rb = pack_unet_resblock(
                st,
                &format!("{pfx}{ldm_rb}"),
                &ldm_rb,
                &diff_rb,
                &mut hook_targets,
                builder,
            )?;
            let cur_ch = rb.c_out;
            max_channel = max_channel.max(cur_ch);
            let transformer = if st
                .contains(&format!("{pfx}input_blocks.{ib_idx}.1.norm.weight"))
            {
                let ldm_tr = format!("input_blocks.{ib_idx}.1");
                let diff_tr = format!("down_blocks.{down_level}.attentions.{stage_in_level}");
                let st_spec = pack_spatial_transformer(
                    st,
                    &format!("{pfx}{ldm_tr}"),
                    &ldm_tr,
                    &diff_tr,
                    &mut ctx_kv_counter,
                    &mut max_context_dim,
                    &mut hook_targets,
                    builder,
                )?;
                for b in &st_spec.blocks {
                    ctx_kv_slots.push(b.dim);
                    max_ff_dim = max_ff_dim.max(b.ff_dim);
                }
                Some(st_spec)
            } else {
                None
            };
            input_blocks.push(InputBlockSpec {
                c_out: cur_ch,
                ds_factor: cur_ds,
                kind: InputBlockKind::Stage {
                    resblock: rb,
                    transformer,
                    ad_slot: None,
                },
            });
            section_starts.push(builder.next_offset());
            stage_in_level += 1;
        }
        ib_idx += 1;
    }

    let mid_rb1 = pack_unet_resblock(
        st,
        &format!("{pfx}middle_block.0"),
        "middle_block.0",
        "mid_block.resnets.0",
        &mut hook_targets,
        builder,
    )?;
    max_channel = max_channel.max(mid_rb1.c_out);
    let (mid_tr, mid_rb2) = if st.contains(&format!("{pfx}middle_block.1.norm.weight")) {
        let st_spec = pack_spatial_transformer(
            st,
            &format!("{pfx}middle_block.1"),
            "middle_block.1",
            "mid_block.attentions.0",
            &mut ctx_kv_counter,
            &mut max_context_dim,
            &mut hook_targets,
            builder,
        )?;
        for b in &st_spec.blocks {
            ctx_kv_slots.push(b.dim);
            max_ff_dim = max_ff_dim.max(b.ff_dim);
        }
        let rb2 = pack_unet_resblock(
            st,
            &format!("{pfx}middle_block.2"),
            "middle_block.2",
            "mid_block.resnets.1",
            &mut hook_targets,
            builder,
        )?;
        (Some(st_spec), Some(rb2))
    } else if st.contains(&format!("{pfx}middle_block.1.in_layers.2.weight")) {
        let rb2 = pack_unet_resblock(
            st,
            &format!("{pfx}middle_block.1"),
            "middle_block.1",
            "mid_block.resnets.1",
            &mut hook_targets,
            builder,
        )?;
        (None, Some(rb2))
    } else {
        (None, None)
    };
    let mut middle_block = MiddleBlockSpec {
        resblock1: mid_rb1,
        transformer: mid_tr,
        ad_slot: None,
        resblock2: mid_rb2,
    };

    section_starts.push(builder.next_offset());
    let num_in = input_blocks.len();
    let mut output_blocks = Vec::with_capacity(num_in);
    let mut up_level = 0usize;
    let mut up_in_level = 0usize;
    for ob_idx in 0..num_in {
        if !st.contains(&format!("{pfx}output_blocks.{ob_idx}.0.in_layers.2.weight")) {
            break;
        }
        let skip_idx = num_in - 1 - ob_idx;
        let skip_c = input_blocks[skip_idx].c_out;
        let ldm_rb = format!("output_blocks.{ob_idx}.0");
        let diff_rb = format!("up_blocks.{up_level}.resnets.{up_in_level}");
        let rb = pack_unet_resblock(
            st,
            &format!("{pfx}{ldm_rb}"),
            &ldm_rb,
            &diff_rb,
            &mut hook_targets,
            builder,
        )?;
        max_channel = max_channel.max(rb.c_in).max(rb.c_out);
        let has_tr = st.contains(&format!("{pfx}output_blocks.{ob_idx}.1.norm.weight"));
        let transformer = if has_tr {
            let ldm_tr = format!("output_blocks.{ob_idx}.1");
            let diff_tr = format!("up_blocks.{up_level}.attentions.{up_in_level}");
            let st_spec = pack_spatial_transformer(
                st,
                &format!("{pfx}{ldm_tr}"),
                &ldm_tr,
                &diff_tr,
                &mut ctx_kv_counter,
                &mut max_context_dim,
                &mut hook_targets,
                builder,
            )?;
            for b in &st_spec.blocks {
                ctx_kv_slots.push(b.dim);
                max_ff_dim = max_ff_dim.max(b.ff_dim);
            }
            Some(st_spec)
        } else {
            None
        };
        let up_layer_idx = if has_tr { 2 } else { 1 };
        let upsample = if st.contains(&format!(
            "{pfx}output_blocks.{ob_idx}.{up_layer_idx}.conv.weight"
        )) {
            let uc = pack_conv2d_nhwc_bf16(
                st,
                &format!("{pfx}output_blocks.{ob_idx}.{up_layer_idx}.conv"),
                builder,
            )?;
            let h_uc = hook_targets.len();
            hook_targets.push(LayerTargetDesc::single(
                format!("output_blocks.{ob_idx}.{up_layer_idx}.conv"),
                format!("output_blocks.{ob_idx}.{up_layer_idx}.conv|up_blocks.{up_level}.upsamplers.0.conv"),
                uc.kh * uc.kw * uc.c_in,
                uc.c_out,
                uc.kh * uc.kw > 1,
            ));
            Some(Some((uc, h_uc)))
        } else {
            None
        };
        let had_upsample = upsample.is_some();
        output_blocks.push(OutputBlockSpec {
            skip_idx,
            skip_c,
            c_out: rb.c_out,
            resblock: rb,
            transformer,
            ad_slot: None,
            upsample,
        });
        section_starts.push(builder.next_offset());
        if had_upsample || up_in_level == 2 {
            up_level += 1;
            up_in_level = 0;
        } else {
            up_in_level += 1;
        }
    }

    let out_norm = pack_groupnorm_f32(
        st,
        &format!("{pfx}out.0"),
        UNET_GN_GROUPS,
        RESBLOCK_GN_EPS,
        builder,
    )?;
    let out_conv = pack_conv2d_nhwc_bf16(st, &format!("{pfx}out.2"), builder)?;
    let hook_out_conv = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        "out.2",
        "out.2|conv_out",
        out_conv.kh * out_conv.kw * out_conv.c_in,
        out_conv.c_out,
        out_conv.kh * out_conv.kw > 1,
    ));
    let out_channels = out_conv.c_out;
    let stem_hook_ids = UnetStemHookIds {
        time_0: hook_time_0,
        time_2: hook_time_2,
        label_0: hook_label_0,
        label_2: hook_label_2,
        out_conv: hook_out_conv,
    };

    // Assign deterministic AnimateDiff injection slot indices matching `AnimateDiffModel._inject`.
    let mut next_ad_slot = 0usize;
    for ib in &mut input_blocks {
        if let InputBlockKind::Stage { ad_slot, .. } = &mut ib.kind {
            *ad_slot = Some(next_ad_slot);
            next_ad_slot += 1;
        }
    }
    for ob in &mut output_blocks {
        ob.ad_slot = Some(next_ad_slot);
        next_ad_slot += 1;
    }
    middle_block.ad_slot = Some(next_ad_slot);

    Ok(PackedUnet {
        in_channels,
        out_channels,
        model_channels,
        time_embed_dim,
        adm_in_channels,
        max_context_dim,
        max_channel,
        max_ff_dim,
        time_embed_0,
        time_embed_2,
        label_emb_0,
        label_emb_2,
        input_blocks,
        middle_block,
        output_blocks,
        out_norm,
        out_conv,
        ctx_kv_slots,
        hook_targets,
        stem_hook_ids,
        section_starts,
    })
}

unsafe impl Send for ConvUNetEngine {}

impl ConvUNetEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open UNet checkpoint {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_unet_prefix(st)?;
        let mut measure = WindowBlobSink::measure();
        let PackedUnet {
            in_channels,
            out_channels,
            model_channels,
            time_embed_dim,
            adm_in_channels,
            max_context_dim,
            max_channel,
            max_ff_dim,
            time_embed_0,
            time_embed_2,
            label_emb_0,
            label_emb_2,
            mut input_blocks,
            mut middle_block,
            mut output_blocks,
            out_norm,
            out_conv,
            ctx_kv_slots,
            hook_targets,
            stem_hook_ids,
            mut section_starts,
        } = pack_unet(st, pfx, &mut measure)?;
        let blob_len = measure.next_offset();
        section_starts.insert(0, 0);
        let mut unit_starts = Vec::new();
        let mut section_unit = Vec::with_capacity(section_starts.len());
        {
            let transformers = input_blocks
                .iter_mut()
                .map(|ib| match &mut ib.kind {
                    InputBlockKind::Stage { transformer, .. } => transformer.as_mut(),
                    _ => None,
                })
                .chain([middle_block.transformer.as_mut()])
                .chain(output_blocks.iter_mut().map(|ob| ob.transformer.as_mut()))
                .chain([None]);
            for (start, transformer) in section_starts.iter().zip(transformers) {
                section_unit.push(unit_starts.len());
                unit_starts.push(*start);
                if let Some(tr) = transformer {
                    tr.first_unit = unit_starts.len() - 1;
                    unit_starts.extend_from_slice(&tr.block_starts);
                }
            }
        }
        unit_starts.push(blob_len);
        let caps: Vec<usize> = unit_starts.windows(2).map(|w| w[1] - w[0]).collect();
        // The blob is never held whole: each unit is packed where the streamer wants it, by
        // packing the model again into a sink that keeps only that unit's bytes. Weights
        // outside the unit are laid out and not read.
        let pack_unit = |u: usize, dst: &mut [u8]| -> Result<()> {
            pack_unet(st, pfx, &mut WindowBlobSink::new(dst, unit_starts[u])).map(|_| ())
        };
        let (_, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &caps,
            UNET_ACTIVATION_HEADROOM,
            |u, sink| pack_unit(u, sink.alloc_aligned_slice(caps[u]).1),
            |u| {
                let mut unit = vec![0u8; caps[u]];
                pack_unit(u, &mut unit)?;
                Ok(((), unit))
            },
        )?;

        Ok(Self {
            backend: Arc::clone(backend),
            streamer,
            unit_starts,
            section_unit,
            in_channels,
            out_channels,
            model_channels,
            time_embed_dim,
            adm_in_channels,
            max_context_dim,
            max_channel,
            max_ff_dim,
            time_embed_0,
            time_embed_2,
            label_emb_0,
            label_emb_2,
            input_blocks,
            middle_block,
            output_blocks,
            out_norm,
            out_conv,
            ctx_kv_slots,
            hook_targets,
            stem_hook_ids,
            hook_rt: None,
            window_layers: Vec::new(),
            window_ws: None,
            window_step_idx: 0,
            window_last_t: None,
            ctx_kv_vmm: None,
            ctx_kv_cap: 0,
            ctx_kv_offsets: Vec::new(),
            cached_ctx_fingerprint: 0,
            cached_b_ctx: 0,
            cached_l_ctx: 0,
            animatediff: None,
            ad_generation: 0,
            control_input_slots: Vec::new(),
            control_middle_slot: None,
            control_output_slots: Vec::new(),
            modulated_input_ops: Vec::new(),
            modulated_middle_ops: Vec::new(),
            modulated_output_ops: Vec::new(),
            attn_hooks: Vec::new(),
            last_ctx_bf16_addr: 0,
            scratch_vmm: None,
            scratch_cap: 0,
            window_vmm: None,
            window_cap: 0,
            graphs: HashMap::new(),
        })
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    pub fn adm_in_channels(&self) -> Option<usize> {
        self.adm_in_channels
    }

    pub fn context_dim(&self) -> usize {
        self.max_context_dim
    }

    pub fn is_sdxl(&self) -> bool {
        self.adm_in_channels.is_some()
    }

    pub fn num_input_blocks(&self) -> usize {
        self.input_blocks.len()
    }

    pub fn num_output_blocks(&self) -> usize {
        self.output_blocks.len()
    }

    /// Returns `(ctx_kv_slot, inner_dim, context_dim, ds_factor, lllite_prefix)` for every
    /// `BasicTransformerBlock` in execution order (`input_blocks`, `middle_block`, `output_blocks`).
    pub fn transformer_block_descriptors(&self) -> Vec<(usize, usize, usize, usize, String)> {
        let mut out = Vec::with_capacity(self.ctx_kv_slots.len());
        for ib in &self.input_blocks {
            if let InputBlockKind::Stage {
                transformer: Some(tr),
                ..
            } = &ib.kind
            {
                for b in &tr.blocks {
                    out.push((
                        b.ctx_kv_slot,
                        b.dim,
                        b.context_dim,
                        ib.ds_factor,
                        b.lllite_prefix.clone(),
                    ));
                }
            }
        }
        let mid_ds = self.input_blocks.last().map(|b| b.ds_factor).unwrap_or(8);
        if let Some(tr) = &self.middle_block.transformer {
            for b in &tr.blocks {
                out.push((
                    b.ctx_kv_slot,
                    b.dim,
                    b.context_dim,
                    mid_ds,
                    b.lllite_prefix.clone(),
                ));
            }
        }
        let mut cur_ds = mid_ds;
        for ob in &self.output_blocks {
            if let Some(tr) = &ob.transformer {
                for b in &tr.blocks {
                    out.push((
                        b.ctx_kv_slot,
                        b.dim,
                        b.context_dim,
                        cur_ds,
                        b.lllite_prefix.clone(),
                    ));
                }
            }
            if ob.upsample.is_some() {
                cur_ds = (cur_ds / 2).max(1);
            }
        }
        out
    }

    pub fn reset_step_state(&mut self) {
        self.window_step_idx = 0;
        self.window_last_t = None;
        if let Some(ad) = &mut self.animatediff {
            ad.step_counter = 0;
            ad.last_step_t = None;
        }
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.streamer.mapped_vmm_bytes()
            + self
                .animatediff
                .as_ref()
                .map(|a| a.weights_vmm.mapped_bytes())
                .unwrap_or(0)
            + self
                .ctx_kv_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .window_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .window_ws
                .as_ref()
                .map(|w| w.mapped_vmm_bytes())
                .unwrap_or(0)
            + self
                .hook_rt
                .as_ref()
                .map(|h| h.exact_footprint(0).fixed_resident_bytes)
                .unwrap_or(0)
    }

    pub fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        if self.hook_rt.is_some() {
            self.backend.sync_compute()?;
        }
        self.graphs.clear();
        self.cached_ctx_fingerprint = 0;
        self.hook_rt = None;
        self.hook_rt = AdapterHookRuntime::compile(&self.backend, hooks, &self.hook_targets)?;
        Ok(self
            .hook_rt
            .as_ref()
            .map(|h| h.num_matched_sites())
            .unwrap_or(0))
    }

    pub fn clear_adapter_hooks(&mut self) {
        if self.hook_rt.is_some() {
            let _ = self.backend.sync_compute();
            self.hook_rt = None;
            self.cached_ctx_fingerprint = 0;
            self.graphs.clear();
        }
    }

    pub fn update_hook_step_scales(
        &mut self,
        curr_sigma: f32,
        max_sigma: f32,
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        if let Some(ref mut rt) = self.hook_rt {
            rt.update_step_scales(curr_sigma, max_sigma, b_lanes, lane_mult_overrides)
        } else {
            Ok(0)
        }
    }

    pub fn set_explicit_hook_strengths(
        &mut self,
        strengths: &[f32],
        b_lanes: usize,
        lane_mult_overrides: Option<&[f32]>,
    ) -> Result<u64> {
        if let Some(ref mut rt) = self.hook_rt {
            rt.set_explicit_strengths(strengths, b_lanes, lane_mult_overrides)
        } else {
            Ok(0)
        }
    }

    pub fn reset_hook_schedules(&mut self) {
        if let Some(ref mut rt) = self.hook_rt {
            rt.reset_schedules();
        }
    }

    pub fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.window_layers = layers;
        self.window_step_idx = 0;
        self.window_last_t = None;
    }

    pub fn clear_window_plan(&mut self) {
        if self.window_ws.is_some() || self.window_vmm.is_some() {
            let _ = self.backend.sync_compute();
        }
        self.window_layers.clear();
        self.window_ws = None;
        self.window_vmm = None;
        self.window_cap = 0;
        self.window_step_idx = 0;
        self.window_last_t = None;
    }

    pub fn detach_animatediff(&mut self) {
        if self.animatediff.is_some() {
            let _ = self.backend.sync_compute();
        }
        self.animatediff = None;
        self.ad_generation += 1;
        self.graphs.clear();
    }

    /// Attaches zero-copy NHWC `BF16` ControlNet residual slots (`middle` and `output[0..num_input_blocks]`,
    /// where `output[i]` corresponds to `zero_convs[i]` aligned with `input_blocks[i]`).
    pub fn set_control_residual_slots(
        &mut self,
        middle_slot: Option<(*const c_void, f32)>,
        output_slots: &[Option<(*const c_void, f32)>],
    ) {
        self.control_middle_slot = middle_slot.and_then(|(p, s)| {
            if p.is_null() || s == 0.0 {
                None
            } else {
                Some((p as usize, s))
            }
        });
        self.control_output_slots = output_slots
            .iter()
            .map(|opt| {
                opt.and_then(|(p, s)| {
                    if p.is_null() || s == 0.0 {
                        None
                    } else {
                        Some((p as usize, s))
                    }
                })
            })
            .collect();
    }

    pub fn set_control_input_slots(&mut self, input_slots: &[Option<(*const c_void, f32)>]) {
        self.control_input_slots = input_slots
            .iter()
            .map(|opt| {
                opt.and_then(|(p, s)| {
                    if p.is_null() || s == 0.0 {
                        None
                    } else {
                        Some((p as usize, s))
                    }
                })
            })
            .collect();
    }

    /// Appends modulated GPU residual ops (`UnetControlNet`, `T2I-Adapter`, `SparseCtrl`, stacked ControlNets).
    pub fn add_modulated_residual_ops(
        &mut self,
        input_ops: &[(usize, UnetModulatedResidualOp)],
        middle_op: Option<UnetModulatedResidualOp>,
        output_ops: &[(usize, UnetModulatedResidualOp)],
    ) {
        if self.modulated_input_ops.len() < self.input_blocks.len() {
            self.modulated_input_ops
                .resize_with(self.input_blocks.len(), Vec::new);
        }
        for &(idx, op) in input_ops {
            if idx < self.modulated_input_ops.len()
                && op.src_bf16_addr != 0
                && !op.table_ptr.is_null()
            {
                self.modulated_input_ops[idx].push(op);
            }
        }
        if let Some(op) = middle_op {
            if op.src_bf16_addr != 0 && !op.table_ptr.is_null() {
                self.modulated_middle_ops.push(op);
            }
        }
        if self.modulated_output_ops.len() < self.input_blocks.len() {
            self.modulated_output_ops
                .resize_with(self.input_blocks.len(), Vec::new);
        }
        for &(skip_idx, op) in output_ops {
            if skip_idx < self.modulated_output_ops.len()
                && op.src_bf16_addr != 0
                && !op.table_ptr.is_null()
            {
                self.modulated_output_ops[skip_idx].push(op);
            }
        }
    }

    /// Attaches transient per-step `UnetAttentionHook`s (`ControlLLLite`, `IP-Adapter`, `Reference-Only`).
    /// Caller ensures the pointed-to hooks outlive the `forward_device` call and clears them via `clear_control_residual_slots`.
    pub unsafe fn set_unet_attention_hooks(&mut self, hooks: Vec<*mut dyn UnetAttentionHook>) {
        self.attn_hooks = hooks;
    }

    pub fn clear_unet_attention_hooks(&mut self) {
        self.attn_hooks.clear();
    }

    pub fn clear_control_residual_slots(&mut self) {
        self.control_input_slots.clear();
        self.control_middle_slot = None;
        self.control_output_slots.clear();
        self.modulated_input_ops.clear();
        self.modulated_middle_ops.clear();
        self.modulated_output_ops.clear();
        self.attn_hooks.clear();
    }

    /// Attaches a native `AnimateDiff-Evolved` motion module (`.ckpt`, `.pth`, `.pt`, or `.safetensors`)
    /// directly into the UNet blocks (`v1` / `v2` / `v3` / `SDXL` / `HotshotXL` / `AnimateLCM`).
    pub fn attach_animatediff(
        &mut self,
        mm_path: impl AsRef<Path>,
        config: AnimateDiffConfig,
    ) -> Result<AnimateDiffInfo> {
        let st = SafetensorsFile::open(mm_path.as_ref()).with_context(|| {
            format!(
                "Failed to open AnimateDiff motion module {:?}",
                mm_path.as_ref()
            )
        })?;

        let mut is_hotshot = false;
        let mut has_pe = false;
        let mut pe_max_len = 0usize;
        let mut has_mid = false;
        let mut max_down_blk: isize = -1;
        let mut max_attn_blk = 0usize;

        for k in st.tensor_names() {
            if k.ends_with("pos_encoder.positional_encoding") {
                is_hotshot = true;
            }
            if k.ends_with("pos_encoder.pe") || k.ends_with("pos_encoder.positional_encoding") {
                has_pe = true;
                if let Ok(m) = st.meta(k) {
                    if m.shape.len() == 3 {
                        pe_max_len = pe_max_len.max(m.shape[1]);
                    }
                }
            }
            if k.starts_with("mid_block.") {
                has_mid = true;
            }
            if let Some(rest) = k.strip_prefix("down_blocks.") {
                if let Some(num_s) = rest.split('.').next() {
                    if let Ok(idx) = num_s.parse::<isize>() {
                        max_down_blk = max_down_blk.max(idx);
                    }
                }
            }
            if let Some(pos) = k.find(".attention_blocks.") {
                let after = &k[pos + ".attention_blocks.".len()..];
                if let Some(num_s) = after.split('.').next() {
                    if let Ok(idx) = num_s.parse::<usize>() {
                        max_attn_blk = max_attn_blk.max(idx + 1);
                    }
                }
            }
        }
        if max_attn_blk == 0 {
            max_attn_blk = 2;
        }
        if !has_pe {
            pe_max_len = 64; // AnimateLCM
        }

        let sd_type = if max_down_blk == 2 {
            "SDXL".to_string()
        } else if max_down_blk == 3 {
            "SD1.5".to_string()
        } else {
            bail!("Invalid AnimateDiff motion module: down_blocks max index = {max_down_blk}");
        };

        let expected_down = (max_down_blk + 1) as usize;
        let in_stage_count = self
            .input_blocks
            .iter()
            .filter(|b| matches!(b.kind, InputBlockKind::Stage { .. }))
            .count();
        if expected_down * 2 != in_stage_count {
            bail!(
                "AnimateDiff motion module ({sd_type}, {} down stages) incompatible with UNet ({} input stages)",
                expected_down * 2,
                in_stage_count
            );
        }

        let mm_format = if is_hotshot {
            "HotshotXL"
        } else if !has_pe {
            "AnimateLCM"
        } else {
            "AnimateDiff"
        }
        .to_string();
        let mm_version = if has_mid {
            "v2"
        } else if sd_type == "SD1.5" && pe_max_len == 32 {
            "v3"
        } else {
            "v1"
        }
        .to_string();

        let mut builder = BlobBuilder::with_capacity(256 << 20);
        let mut pack_one_tm = |section: &str,
                               blk_idx: Option<usize>,
                               mod_idx: usize,
                               builder: &mut BlobBuilder|
         -> Result<TemporalModuleSpec> {
            let base = match (blk_idx, is_hotshot) {
                (Some(b), true) => format!("{section}.{b}.temporal_attentions.{mod_idx}"),
                (None, true) => format!("{section}.temporal_attentions.{mod_idx}"),
                (Some(b), false) => {
                    format!("{section}.{b}.motion_modules.{mod_idx}.temporal_transformer")
                }
                (None, false) => format!("{section}.motion_modules.{mod_idx}.temporal_transformer"),
            };

            let norm = pack_groupnorm_f32(
                &st,
                &format!("{base}.norm"),
                UNET_GN_GROUPS,
                TRANSFORMER_GN_EPS,
                builder,
            )?;
            let proj_in = pack_conv2d_nhwc_bf16(&st, &format!("{base}.proj_in"), builder)?;
            let channels = proj_in.c_in;
            let inner_dim = proj_in.c_out;
            let heads = 8usize;
            let head_dim = inner_dim / heads;

            let mut blocks = Vec::new();
            let mut tb_idx = 0usize;
            while st.contains(&format!(
                "{base}.transformer_blocks.{tb_idx}.attention_blocks.0.to_q.weight"
            )) {
                let tbp = format!("{base}.transformer_blocks.{tb_idx}");
                let mut attns = Vec::with_capacity(max_attn_blk);
                for ai in 0..max_attn_blk {
                    let norm_a = pack_layernorm_bf16(
                        &st,
                        &format!("{tbp}.norms.{ai}"),
                        LAYERNORM_EPS,
                        builder,
                    )?;
                    let ap = format!("{tbp}.attention_blocks.{ai}");
                    let pe_key_ad = format!("{ap}.pos_encoder.pe");
                    let pe_key_hs = format!("{ap}.pos_encoder.positional_encoding");
                    let pe_f32_off = if st.contains(&pe_key_ad) {
                        let m = st.meta(&pe_key_ad)?;
                        let f32s = st.read_f32_vec(&pe_key_ad)?;
                        Some((builder.push_pod(&f32s), m.shape[1]))
                    } else if st.contains(&pe_key_hs) {
                        let m = st.meta(&pe_key_hs)?;
                        let f32s = st.read_f32_vec(&pe_key_hs)?;
                        Some((builder.push_pod(&f32s), m.shape[1]))
                    } else {
                        None
                    };
                    let to_qkv = pack_fused_qkv_mat(
                        &st,
                        &format!("{ap}.to_q"),
                        &format!("{ap}.to_k"),
                        &format!("{ap}.to_v"),
                        builder,
                    )?;
                    let to_out = pack_dense_mat(&st, &format!("{ap}.to_out.0"), builder)?;
                    attns.push(TemporalSelfAttnSpec {
                        norm: norm_a,
                        pe_f32_off,
                        to_qkv,
                        to_out,
                    });
                }
                let ff_norm =
                    pack_layernorm_bf16(&st, &format!("{tbp}.ff_norm"), LAYERNORM_EPS, builder)?;
                let ff_proj = pack_dense_mat(&st, &format!("{tbp}.ff.net.0.proj"), builder)?;
                let ff_out = pack_dense_mat(&st, &format!("{tbp}.ff.net.2"), builder)?;
                self.max_ff_dim = self.max_ff_dim.max(ff_out.in_features);
                blocks.push(TemporalBlockSpec {
                    attns,
                    ff_norm,
                    ff_proj,
                    ff_out,
                });
                tb_idx += 1;
            }
            let proj_out = pack_conv2d_nhwc_bf16(&st, &format!("{base}.proj_out"), builder)?;
            Ok(TemporalModuleSpec {
                channels,
                heads,
                head_dim,
                norm,
                proj_in,
                blocks,
                proj_out,
            })
        };

        let mut modules = Vec::new();
        for b in 0..expected_down {
            for m in 0..2 {
                modules.push(pack_one_tm("down_blocks", Some(b), m, &mut builder)?);
            }
        }
        for b in 0..expected_down {
            for m in 0..3 {
                modules.push(pack_one_tm("up_blocks", Some(b), m, &mut builder)?);
            }
        }
        if has_mid {
            modules.push(pack_one_tm("mid_block", None, 0, &mut builder)?);
        }

        let blob_vec = builder.finish_vec();
        let weights_vmm = ResidentWeights::alloc(&self.backend, blob_vec.len())?;
        let chunk_cap = blob_vec.len().min(64 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = self.backend.compute_stream();
        let mut off = 0usize;
        while off < blob_vec.len() {
            let take = (blob_vec.len() - off).min(chunk_cap);
            par_copy_bytes(
                &mut pinned.as_mut_slice()[..take],
                &blob_vec[off..off + take],
            );
            weights_vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            self.backend.sync_compute()?;
            off += take;
        }

        let info = AnimateDiffInfo {
            sd_type,
            mm_format,
            mm_version,
            pe_max_len,
            num_modules: modules.len(),
        };
        if self.animatediff.is_some() {
            self.backend.sync_compute()?;
        }
        self.animatediff = Some(LoadedAnimateDiff {
            info: info.clone(),
            config,
            weights_vmm,
            modules,
            step_counter: 0,
            last_step_t: None,
        });
        self.ad_generation += 1;
        self.graphs.clear();
        Ok(info)
    }

    pub fn set_animatediff_config(&mut self, config: AnimateDiffConfig) {
        if let Some(ad) = &mut self.animatediff {
            ad.config = config;
        }
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.graphs.clear();
            self.scratch_vmm = None;
            let alloc = VmmAllocation::alloc(&self.backend, aligned)?;
            self.scratch_cap = aligned;
            self.scratch_vmm = Some(alloc);
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    fn ensure_window_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.window_cap < aligned {
            if self.window_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.window_vmm = None;
            let alloc = VmmAllocation::alloc(&self.backend, aligned)?;
            self.window_cap = aligned;
            self.window_vmm = Some(alloc);
        }
        Ok(self.window_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    fn has_active_cross_kv_hooks(&self) -> bool {
        let Some(ref rt) = self.hook_rt else {
            return false;
        };
        if rt.active_hook_bitmask() == 0 {
            return false;
        }
        let check_st = |st_spec: &SpatialTransformerSpec| -> bool {
            st_spec.blocks.iter().any(|b| {
                rt.has_active_site_idx(b.hook_attn2_k) || rt.has_active_site_idx(b.hook_attn2_v)
            })
        };
        for ib in &self.input_blocks {
            if let InputBlockKind::Stage {
                transformer: Some(tr),
                ..
            } = &ib.kind
            {
                if check_st(tr) {
                    return true;
                }
            }
        }
        if let Some(tr) = &self.middle_block.transformer {
            if check_st(tr) {
                return true;
            }
        }
        for ob in &self.output_blocks {
            if let Some(tr) = &ob.transformer {
                if check_st(tr) {
                    return true;
                }
            }
        }
        false
    }

    /// Makes room for the cross-attention `K_ctx, V_ctx` of every `BasicTransformerBlock` and
    /// returns what projects them when `context` changed, or when `attn2.to_k`/`to_v` hooks
    /// are active and they are projected every pass. They keep their device addresses
    /// across passes, so a captured Whole-UNet `CudaGraph` replays on new ones.
    fn prepare_context_kv(
        &mut self,
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        l_ctx: usize,
        b_lanes: usize,
        ctx_fingerprint: u64,
    ) -> Result<Option<KvProjection>> {
        let dynamic_kv_hooks = self.has_active_cross_kv_hooks();
        if !dynamic_kv_hooks
            && self.cached_ctx_fingerprint == ctx_fingerprint
            && ctx_fingerprint != 0
            && self.cached_b_ctx == b_ctx
            && self.cached_l_ctx == l_ctx
            && self.ctx_kv_vmm.is_some()
        {
            return Ok(None);
        }

        let align = |x: usize| (x + 255) & !255;
        let rows = b_ctx * l_ctx;
        let mut total_bytes = 0usize;
        let mut offsets = Vec::with_capacity(self.ctx_kv_slots.len());
        for &dim in &self.ctx_kv_slots {
            let seg = align(rows * dim * 2);
            let k_off = total_bytes;
            let v_off = k_off + seg;
            total_bytes = v_off + seg;
            offsets.push((k_off, v_off));
        }
        let hook_mid_off = total_bytes;
        let hook_mid_bytes = self
            .hook_rt
            .as_ref()
            .map(|h| h.scratch_bytes_for_rows(rows))
            .unwrap_or(0);
        let needed = (total_bytes + hook_mid_bytes).max(4096);
        if self.ctx_kv_cap < needed {
            if self.ctx_kv_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.graphs.clear();
            self.ctx_kv_vmm = None;
            self.ctx_kv_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.ctx_kv_cap = needed;
        }
        self.ctx_kv_offsets = offsets;
        // What the buffer holds is for no context until every section is projected.
        self.cached_ctx_fingerprint = 0;
        let eff_lanes = b_lanes.max(1).min(rows.max(1));
        Ok(Some(KvProjection {
            context: context_bf16_dev,
            rows,
            eff_lanes,
            tok_per_lane: rows / eff_lanes,
            hook_mid_off,
            b_ctx,
            l_ctx,
            ctx_fingerprint,
        }))
    }

    /// Records that every section's `K_ctx, V_ctx` are projected for `p`.
    fn finish_context_kv(&mut self, p: &KvProjection) {
        self.cached_ctx_fingerprint = p.ctx_fingerprint;
        self.cached_b_ctx = p.b_ctx;
        self.cached_l_ctx = p.l_ctx;
    }

    /// Every transformer, in the order a pass runs them.
    fn transformers(&self) -> impl Iterator<Item = &SpatialTransformerSpec> {
        self.input_blocks
            .iter()
            .filter_map(|ib| match &ib.kind {
                InputBlockKind::Stage { transformer, .. } => transformer.as_ref(),
                _ => None,
            })
            .chain(self.middle_block.transformer.as_ref())
            .chain(self.output_blocks.iter().filter_map(|ob| ob.transformer.as_ref()))
    }

    /// Projects the `K_ctx, V_ctx` of transformer block `blk`, whose layer specs are
    /// relative to `w_base`.
    unsafe fn project_block_kv(
        &self,
        blk: &BasicTransformerBlockSpec,
        w_base: *const u8,
        p: &KvProjection,
    ) -> Result<()> {
        let backend = &self.backend;
        let kv_base = self.ctx_kv_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let hook_mid_ptr = kv_base.add(p.hook_mid_off) as *mut c_void;
        let (k_off, v_off) = self.ctx_kv_offsets[blk.ctx_kv_slot];
        for (mat, hook, off) in [
            (&blk.attn2_k, blk.hook_attn2_k, k_off),
            (&blk.attn2_v, blk.hook_attn2_v, v_off),
        ] {
            let dst = kv_base.add(off) as *mut c_void;
            exec_dense_mat_bf16(
                backend,
                mat,
                w_base,
                p.context,
                dst,
                std::ptr::null(),
                0.0,
                p.rows,
            )?;
            if let Some(rt) = self.hook_rt.as_ref() {
                rt.exec_site_idx_bf16(
                    hook,
                    p.context,
                    dst,
                    hook_mid_ptr,
                    p.eff_lanes,
                    p.tok_per_lane,
                    std::ptr::null(),
                    false,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_unet_resblock(
        backend: &CudaBackend,
        rb: &UnetResBlockSpec,
        w_base: *const u8,
        x_in: *const c_void,
        silu_emb_bf16: *const c_void,
        n_emb: usize,
        emb_tmp: *mut c_void,
        tmp1: *mut c_void,
        tmp2: *mut c_void,
        im2col: *mut c_void,
        out_buf: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
        b_lanes: usize,
        hook_rt: Option<&AdapterHookRuntime>,
        hook_mid: *mut c_void,
    ) -> Result<()> {
        let hw = h * w;
        let stream = backend.compute_stream();

        exec_groupnorm_nhwc_bf16(backend, &rb.in_norm, w_base, x_in, tmp1, n, hw, true);
        exec_conv2d_nhwc_bf16_hooked(
            backend,
            &rb.in_conv,
            w_base,
            tmp1,
            im2col,
            tmp2,
            std::ptr::null(),
            0.0,
            n,
            h,
            w,
            h,
            w,
            1,
            1,
            1,
            1,
            hook_rt.map(|rt| (rt, rb.hook_in_conv, hook_mid, b_lanes)),
        )?;

        exec_dense_mat_bf16(
            backend,
            &rb.emb_proj,
            w_base,
            silu_emb_bf16,
            emb_tmp,
            std::ptr::null(),
            0.0,
            n_emb,
        )?;
        if let Some(rt) = hook_rt {
            let el = b_lanes.max(1).min(n_emb.max(1));
            rt.exec_site_idx_bf16(
                rb.hook_emb_proj,
                silu_emb_bf16,
                emb_tmp,
                hook_mid,
                el,
                n_emb / el,
                std::ptr::null(),
                false,
            )?;
        }

        if rb.use_scale_shift_norm {
            exec_groupnorm_nhwc_bf16(backend, &rb.out_norm, w_base, tmp2, tmp1, n, hw, false);
            dk_add_emb_nhwc_bf16(
                tmp1,
                emb_tmp,
                n as i32,
                n_emb as i32,
                hw as i32,
                rb.c_out as i32,
                1,
                stream,
            );
        } else {
            dk_add_emb_nhwc_bf16(
                tmp2,
                emb_tmp,
                n as i32,
                n_emb as i32,
                hw as i32,
                rb.c_out as i32,
                0,
                stream,
            );
            exec_groupnorm_nhwc_bf16(backend, &rb.out_norm, w_base, tmp2, tmp1, n, hw, true);
        }

        if let Some(sc) = &rb.skip_conv {
            exec_conv2d_nhwc_bf16_hooked(
                backend,
                sc,
                w_base,
                x_in,
                im2col,
                tmp2,
                std::ptr::null(),
                0.0,
                n,
                h,
                w,
                h,
                w,
                1,
                1,
                (sc.kh / 2) as i32,
                (sc.kw / 2) as i32,
                hook_rt.and_then(|rt| rb.hook_skip_conv.map(|hid| (rt, hid, hook_mid, b_lanes))),
            )?;
            exec_conv2d_nhwc_bf16_hooked(
                backend,
                &rb.out_conv,
                w_base,
                tmp1,
                im2col,
                out_buf,
                tmp2,
                1.0,
                n,
                h,
                w,
                h,
                w,
                1,
                1,
                1,
                1,
                hook_rt.map(|rt| (rt, rb.hook_out_conv, hook_mid, b_lanes)),
            )?;
        } else {
            exec_conv2d_nhwc_bf16_hooked(
                backend,
                &rb.out_conv,
                w_base,
                tmp1,
                im2col,
                out_buf,
                x_in,
                1.0,
                n,
                h,
                w,
                h,
                w,
                1,
                1,
                1,
                1,
                hook_rt.map(|rt| (rt, rb.hook_out_conv, hook_mid, b_lanes)),
            )?;
        }
        Ok(())
    }

    /// `weights(0)` is the address the specs of `norm` and `proj_in` are relative to,
    /// `weights(1 + i)` that of block `i` and `weights(1 + blocks.len())` that of `proj_out`.
    /// Each is asked for as the pass reaches it, and `project` runs on each block first.
    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_spatial_transformer(
        backend: &CudaBackend,
        st_spec: &SpatialTransformerSpec,
        weights: &mut dyn FnMut(usize) -> Result<*const u8>,
        kv_base: *const u8,
        kv_offsets: &[(usize, usize)],
        ctx_in_bf16: *const c_void,
        b_ctx: usize,
        l_ctx: usize,
        x_in: *const c_void,
        seq_cur: *mut c_void,
        seq_tmp: *mut c_void,
        qkv_or_ff_buf: *mut c_void,
        geglu_buf: *mut c_void,
        out_buf: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
        b_lanes: usize,
        video_frames: usize,
        hook_rt: Option<&AdapterHookRuntime>,
        hook_mid: *mut c_void,
        attn_hooks: &[*mut (dyn UnetAttentionHook + 'static)],
        project: Option<&dyn Fn(&BasicTransformerBlockSpec, *const u8) -> Result<()>>,
    ) -> Result<()> {
        let s = h * w;
        let rows = n * s;
        let bl = b_lanes.max(1).min(rows.max(1));
        let tok_per_lane = rows / bl;
        let stream = backend.compute_stream();

        let w_base = weights(0)?;
        exec_groupnorm_nhwc_bf16(backend, &st_spec.norm, w_base, x_in, seq_tmp, n, s, false);
        exec_conv2d_nhwc_bf16_hooked(
            backend,
            &st_spec.proj_in,
            w_base,
            seq_tmp,
            std::ptr::null_mut(),
            seq_cur,
            std::ptr::null(),
            0.0,
            n,
            h,
            w,
            h,
            w,
            1,
            1,
            0,
            0,
            hook_rt.map(|rt| (rt, st_spec.hook_proj_in, hook_mid, bl)),
        )?;

        for (bi, blk) in st_spec.blocks.iter().enumerate() {
            let w_base = weights(1 + bi)?;
            if let Some(project) = project {
                project(blk, w_base)?;
            }
            let dim = blk.dim;
            // 1. Self-Attention (`attn1`) with fused `[3 * dim, dim]` QKV GEMM
            exec_layernorm_bf16(backend, &blk.norm1, w_base, seq_cur, seq_tmp, rows);
            exec_dense_mat_bf16(
                backend,
                &blk.attn1_qkv,
                w_base,
                seq_tmp,
                qkv_or_ff_buf,
                std::ptr::null(),
                0.0,
                rows,
            )?;
            if let Some(rt) = hook_rt {
                rt.exec_site_idx_bf16(
                    blk.hook_attn1_qkv,
                    seq_tmp,
                    qkv_or_ff_buf,
                    hook_mid,
                    bl,
                    tok_per_lane,
                    std::ptr::null(),
                    false,
                )?;
            }
            for &hk_ptr in attn_hooks {
                (&mut *hk_ptr).mod_attn1_qkv(
                    backend,
                    blk.ctx_kv_slot,
                    seq_tmp,
                    qkv_or_ff_buf,
                    n,
                    h,
                    w,
                    dim,
                    b_lanes,
                    video_frames,
                )?;
            }
            let mut handled_self_attn = false;
            if !attn_hooks.is_empty() {
                let qkv_w_ptr = w_base.add(blk.attn1_qkv.w_bf16_off) as *const c_void;
                let qkv_b_ptr = blk
                    .attn1_qkv
                    .bias_f32_off
                    .map(|o| w_base.add(o) as *const f32)
                    .unwrap_or(std::ptr::null());
                for &hk_ptr in attn_hooks {
                    if (&mut *hk_ptr).run_custom_self_attn(
                        backend,
                        blk.ctx_kv_slot,
                        qkv_w_ptr,
                        qkv_b_ptr,
                        seq_tmp,
                        qkv_or_ff_buf,
                        geglu_buf,
                        n,
                        h,
                        w,
                        blk.heads,
                        blk.head_dim,
                        b_lanes,
                        video_frames,
                    )? {
                        dinkster_hal::d2d_copy_async(seq_tmp, geglu_buf, rows * dim * 2, stream)?;
                        handled_self_attn = true;
                        break;
                    }
                }
            }
            if !handled_self_attn {
                let _blk_guard = dinkster_nn::AttentionBlockGuard::new(blk.ctx_kv_slot);
                let q_ptr = qkv_or_ff_buf as *const u8;
                let k_ptr = q_ptr.add(dim * 2);
                let v_ptr = q_ptr.add(dim * 4);
                let stride_s = 3 * dim;
                let stride_b = s * stride_s;
                dinkster_nn::runtime_ext::flash_attn_bf16_pag_aware(
                    q_ptr as *const c_void,
                    stride_b,
                    stride_s,
                    k_ptr as *const c_void,
                    stride_b,
                    stride_s,
                    v_ptr as *const c_void,
                    stride_b,
                    stride_s,
                    seq_tmp,
                    n,
                    s,
                    s,
                    blk.heads,
                    blk.heads,
                    blk.head_dim,
                    false,
                    stream,
                )?;
            }
            exec_dense_mat_bf16(
                backend,
                &blk.attn1_out,
                w_base,
                seq_tmp,
                seq_cur,
                seq_cur,
                1.0,
                rows,
            )?;
            if let Some(rt) = hook_rt {
                rt.exec_site_idx_bf16(
                    blk.hook_attn1_out,
                    seq_tmp,
                    seq_cur,
                    hook_mid,
                    bl,
                    tok_per_lane,
                    std::ptr::null(),
                    false,
                )?;
            }

            for &hk_ptr in attn_hooks {
                (&mut *hk_ptr).on_middle_patch(
                    backend,
                    blk.ctx_kv_slot,
                    seq_cur,
                    n,
                    h,
                    w,
                    dim,
                    b_lanes,
                    video_frames,
                )?;
            }

            // 2. Cross-Attention (`attn2`) using hoisted/refreshed `K_ctx, V_ctx`.
            exec_layernorm_bf16(backend, &blk.norm2, w_base, seq_cur, seq_tmp, rows);
            exec_dense_mat_bf16(
                backend,
                &blk.attn2_q,
                w_base,
                seq_tmp,
                qkv_or_ff_buf,
                std::ptr::null(),
                0.0,
                rows,
            )?;
            if let Some(rt) = hook_rt {
                rt.exec_site_idx_bf16(
                    blk.hook_attn2_q,
                    seq_tmp,
                    qkv_or_ff_buf,
                    hook_mid,
                    bl,
                    tok_per_lane,
                    std::ptr::null(),
                    false,
                )?;
            }
            let (k_off, v_off) = kv_offsets[blk.ctx_kv_slot];
            let mut k_ctx_ptr = kv_base.add(k_off) as *const u8;
            let mut v_ctx_ptr = kv_base.add(v_off) as *const u8;
            for &hk_ptr in attn_hooks {
                if let Some((ko, vo)) = (&mut *hk_ptr).mod_attn2_q_and_kv(
                    backend,
                    blk.ctx_kv_slot,
                    seq_tmp,
                    qkv_or_ff_buf,
                    ctx_in_bf16,
                    k_ctx_ptr as *const c_void,
                    v_ctx_ptr as *const c_void,
                    n,
                    h,
                    w,
                    dim,
                    b_ctx,
                    l_ctx,
                    blk.context_dim,
                    b_lanes,
                    video_frames,
                )? {
                    k_ctx_ptr = ko as *const u8;
                    v_ctx_ptr = vo as *const u8;
                }
            }
            if b_ctx == n {
                flash_attn_bf16_checked(
                    qkv_or_ff_buf,
                    s * dim,
                    dim,
                    k_ctx_ptr as *const c_void,
                    l_ctx * dim,
                    dim,
                    v_ctx_ptr as *const c_void,
                    l_ctx * dim,
                    dim,
                    seq_tmp,
                    n,
                    s,
                    l_ctx,
                    blk.heads,
                    blk.heads,
                    blk.head_dim,
                    false,
                    stream,
                )?;
            } else if b_ctx == 1 {
                // Zero-copy broadcast (`k_stride_b = 0`) across all `n` frames/batches!
                if !dk_fa2_fwd(
                    qkv_or_ff_buf,
                    (s * dim) as i64,
                    dim as i64,
                    blk.head_dim as i64,
                    k_ctx_ptr as *const c_void,
                    0,
                    dim as i64,
                    blk.head_dim as i64,
                    v_ctx_ptr as *const c_void,
                    0,
                    dim as i64,
                    blk.head_dim as i64,
                    seq_tmp,
                    (s * dim) as i64,
                    dim as i64,
                    blk.head_dim as i64,
                    n as i32,
                    s as i32,
                    l_ctx as i32,
                    blk.heads as i32,
                    blk.heads as i32,
                    blk.head_dim as i32,
                    1,
                    0,
                    stream,
                ) {
                    bail!("dk_fa2_fwd broadcast failed for head_dim={}", blk.head_dim);
                }
            } else if n % b_ctx == 0 {
                // Multi-frame CFG broadcast (e.g. `b_ctx = 2` `[uncond, cond]`, `n = 32` -> 2 launches of 16 frames with `k_stride_b = 0`)
                let f_per = n / b_ctx;
                let q_u8 = qkv_or_ff_buf as *const u8;
                let out_u8 = seq_tmp as *mut u8;
                for ci in 0..b_ctx {
                    let q_sub = q_u8.add(ci * f_per * s * dim * 2) as *const c_void;
                    let o_sub = out_u8.add(ci * f_per * s * dim * 2) as *mut c_void;
                    let k_sub = k_ctx_ptr.add(ci * l_ctx * dim * 2) as *const c_void;
                    let v_sub = v_ctx_ptr.add(ci * l_ctx * dim * 2) as *const c_void;
                    if !dk_fa2_fwd(
                        q_sub,
                        (s * dim) as i64,
                        dim as i64,
                        blk.head_dim as i64,
                        k_sub,
                        0,
                        dim as i64,
                        blk.head_dim as i64,
                        v_sub,
                        0,
                        dim as i64,
                        blk.head_dim as i64,
                        o_sub,
                        (s * dim) as i64,
                        dim as i64,
                        blk.head_dim as i64,
                        f_per as i32,
                        s as i32,
                        l_ctx as i32,
                        blk.heads as i32,
                        blk.heads as i32,
                        blk.head_dim as i32,
                        1,
                        0,
                        stream,
                    ) {
                        bail!("dk_fa2_fwd multi-frame CFG broadcast failed");
                    }
                }
            } else {
                bail!("Incompatible UNet batch {n} and context batch {b_ctx}");
            }
            for &hk_ptr in attn_hooks {
                (&mut *hk_ptr).accum_ip_adapter_attn2(
                    backend,
                    blk.ctx_kv_slot,
                    qkv_or_ff_buf,
                    seq_tmp,
                    n,
                    h,
                    w,
                    blk.heads,
                    blk.head_dim,
                    b_lanes,
                    video_frames,
                )?;
            }
            exec_dense_mat_bf16(
                backend,
                &blk.attn2_out,
                w_base,
                seq_tmp,
                seq_cur,
                seq_cur,
                1.0,
                rows,
            )?;
            if let Some(rt) = hook_rt {
                rt.exec_site_idx_bf16(
                    blk.hook_attn2_out,
                    seq_tmp,
                    seq_cur,
                    hook_mid,
                    bl,
                    tok_per_lane,
                    std::ptr::null(),
                    false,
                )?;
            }

            // 3. GEGLU FeedForward (`ff`)
            exec_layernorm_bf16(backend, &blk.norm3, w_base, seq_cur, seq_tmp, rows);
            exec_dense_mat_bf16(
                backend,
                &blk.ff_proj,
                w_base,
                seq_tmp,
                qkv_or_ff_buf,
                std::ptr::null(),
                0.0,
                rows,
            )?;
            if let Some(rt) = hook_rt {
                rt.exec_site_idx_bf16(
                    blk.hook_ff_proj,
                    seq_tmp,
                    qkv_or_ff_buf,
                    hook_mid,
                    bl,
                    tok_per_lane,
                    std::ptr::null(),
                    false,
                )?;
            }
            dk_geglu_bf16(
                qkv_or_ff_buf,
                geglu_buf,
                rows as i64,
                blk.ff_dim as i32,
                stream,
            );
            exec_dense_mat_bf16(
                backend,
                &blk.ff_out,
                w_base,
                geglu_buf,
                seq_cur,
                seq_cur,
                1.0,
                rows,
            )?;
            if let Some(rt) = hook_rt {
                rt.exec_site_idx_bf16(
                    blk.hook_ff_out,
                    geglu_buf,
                    seq_cur,
                    hook_mid,
                    bl,
                    tok_per_lane,
                    std::ptr::null(),
                    false,
                )?;
            }
        }

        let w_base = weights(1 + st_spec.blocks.len())?;
        exec_conv2d_nhwc_bf16_hooked(
            backend,
            &st_spec.proj_out,
            w_base,
            seq_cur,
            std::ptr::null_mut(),
            out_buf,
            x_in,
            1.0,
            n,
            h,
            w,
            h,
            w,
            1,
            1,
            0,
            0,
            hook_rt.map(|rt| (rt, st_spec.hook_proj_out, hook_mid, bl)),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_temporal_module(
        backend: &CudaBackend,
        tm: &TemporalModuleSpec,
        ad_w_base: *const u8,
        effect: f32,
        scale_mult: f32,
        video_frames: usize,
        x_in: *const c_void,
        cur_bfsc: *mut c_void,
        tmp_bfsc: *mut c_void,
        bsfc_q: *mut c_void,
        bsfc_k: *mut c_void,
        bsfc_v_or_ff: *mut c_void,
        geglu_buf: *mut c_void,
        out_buf: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let stream = backend.compute_stream();
        let s = h * w;
        let c = tm.channels;
        if effect.abs() < 1e-7 || video_frames <= 1 || n % video_frames != 0 {
            if x_in != out_buf as *const c_void {
                dinkster_hal::d2d_copy_async(out_buf, x_in, n * s * c * 2, stream)?;
            }
            return Ok(());
        }
        let b_cond = n / video_frames;
        let f = video_frames;
        let rows = n * s; // == b_cond * s * f

        exec_groupnorm_nhwc_bf16(backend, &tm.norm, ad_w_base, x_in, tmp_bfsc, n, s, false);
        exec_conv2d_nhwc_bf16(
            backend,
            &tm.proj_in,
            ad_w_base,
            tmp_bfsc,
            std::ptr::null_mut(),
            cur_bfsc,
            std::ptr::null(),
            0.0,
            n,
            h,
            w,
            h,
            w,
            1,
            1,
            0,
            0,
        )?;

        for tb in &tm.blocks {
            for attn in &tb.attns {
                let (pe_ptr, pe_len) = match attn.pe_f32_off {
                    Some((off, ml)) => (ad_w_base.add(off) as *const f32, ml as i32),
                    None => (std::ptr::null(), 0),
                };
                let ln_w = ad_w_base.add(attn.norm.w_bf16_off) as *const c_void;
                let ln_b = attn
                    .norm
                    .b_bf16_off
                    .map_or(std::ptr::null(), |off| ad_w_base.add(off) as *const c_void);
                // Vectorized `uint4` fused `LayerNorm + (B_cond * F, S, C) -> (B_cond * S, F, C) + Temporal PE`.
                dk_ad_ln_bfsc_to_bsfc_pe_bf16(
                    cur_bfsc,
                    ln_w,
                    ln_b,
                    pe_ptr,
                    geglu_buf,
                    b_cond as i32,
                    f as i32,
                    s as i32,
                    c as i32,
                    pe_len,
                    attn.norm.eps,
                    stream,
                );
                // Fused `[to_q; to_k; to_v]` GEMM -> strided CuTe FlashAttention-2 (1 GEMM instead of 3)
                exec_dense_mat_bf16(
                    backend,
                    &attn.to_qkv,
                    ad_w_base,
                    geglu_buf,
                    bsfc_v_or_ff,
                    std::ptr::null(),
                    0.0,
                    rows,
                )?;
                let qkv_u8 = bsfc_v_or_ff as *const u8;
                let qkv_s_stride = (3 * c) as i64;
                let qkv_b_stride = (f * 3 * c) as i64;
                let (k_ptr, k_b_stride, k_s_stride) = if (scale_mult - 1.0).abs() > 1e-6 {
                    dinkster_kernels::dk_copy_2d_strided_bf16(
                        qkv_u8.add(c * 2) as *const c_void,
                        qkv_b_stride,
                        qkv_s_stride,
                        bsfc_k,
                        (f * c) as i64,
                        c as i64,
                        (b_cond * s) as i32,
                        f as i32,
                        c as i32,
                        stream,
                    );
                    dk_scale_bf16(bsfc_k, scale_mult, (rows * c) as i64, stream);
                    (bsfc_k as *const c_void, (f * c) as i64, c as i64)
                } else {
                    (
                        qkv_u8.add(c * 2) as *const c_void,
                        qkv_b_stride,
                        qkv_s_stride,
                    )
                };
                if !dk_fa2_fwd(
                    qkv_u8 as *const c_void,
                    qkv_b_stride,
                    qkv_s_stride,
                    tm.head_dim as i64,
                    k_ptr,
                    k_b_stride,
                    k_s_stride,
                    tm.head_dim as i64,
                    qkv_u8.add(2 * c * 2) as *const c_void,
                    qkv_b_stride,
                    qkv_s_stride,
                    tm.head_dim as i64,
                    geglu_buf,
                    (f * c) as i64,
                    c as i64,
                    tm.head_dim as i64,
                    (b_cond * s) as i32,
                    f as i32,
                    f as i32,
                    tm.heads as i32,
                    tm.heads as i32,
                    tm.head_dim as i32,
                    1,
                    0,
                    stream,
                ) {
                    bail!("dk_fa2_fwd temporal failed for head_dim={}", tm.head_dim);
                }
                exec_dense_mat_bf16(
                    backend,
                    &attn.to_out,
                    ad_w_base,
                    geglu_buf,
                    bsfc_q,
                    std::ptr::null(),
                    0.0,
                    rows,
                )?;
                // Vectorized `uint4` fused `(B_cond * S, F, C) -> (B_cond * F, S, C) + Residual Add`.
                dk_ad_bsfc_to_bfsc_add_bf16(
                    bsfc_q,
                    cur_bfsc,
                    b_cond as i32,
                    f as i32,
                    s as i32,
                    c as i32,
                    stream,
                );
            }

            // GEGLU FeedForward
            let ff_dim = tb.ff_out.in_features;
            exec_layernorm_bf16(backend, &tb.ff_norm, ad_w_base, cur_bfsc, tmp_bfsc, rows);
            exec_dense_mat_bf16(
                backend,
                &tb.ff_proj,
                ad_w_base,
                tmp_bfsc,
                bsfc_v_or_ff,
                std::ptr::null(),
                0.0,
                rows,
            )?;
            dk_geglu_bf16(bsfc_v_or_ff, geglu_buf, rows as i64, ff_dim as i32, stream);
            exec_dense_mat_bf16(
                backend, &tb.ff_out, ad_w_base, geglu_buf, cur_bfsc, cur_bfsc, 1.0, rows,
            )?;
        }

        if (effect - 1.0).abs() <= 1e-6 {
            exec_conv2d_nhwc_bf16(
                backend,
                &tm.proj_out,
                ad_w_base,
                cur_bfsc,
                std::ptr::null_mut(),
                out_buf,
                x_in,
                1.0,
                n,
                h,
                w,
                h,
                w,
                1,
                1,
                0,
                0,
            )?;
        } else {
            exec_conv2d_nhwc_bf16(
                backend,
                &tm.proj_out,
                ad_w_base,
                cur_bfsc,
                std::ptr::null_mut(),
                out_buf,
                std::ptr::null(),
                0.0,
                n,
                h,
                w,
                h,
                w,
                1,
                1,
                0,
                0,
            )?;
            dk_scale_bf16(out_buf, effect, (rows * c) as i64, stream);
            dk_add_inplace_bf16(out_buf, x_in, (rows * c) as i64, stream);
        }
        Ok(())
    }

    /// Core fixed-address NHWC UNet (+ optional AnimateDiff) body executed eagerly on warm-up
    /// and captured into a single `CudaGraph` on second call!
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_core_nhwc_body(
        &self,
        weights: &mut PassWeights<'_>,
        s_base: *mut u8,
        off_in_nhwc: usize,
        off_out_nhwc: usize,
        off_t_sin_bf16: usize,
        off_y_adm_bf16: Option<usize>,
        hs_offsets: &[usize],
        off_work: [usize; 7],
        off_im2col: usize,
        off_emb_a: usize,
        off_emb_b: usize,
        off_hook_mid: usize,
        n: usize,
        n_t: usize,
        h_in: usize,
        w_in: usize,
        b_ctx: usize,
        l_ctx: usize,
        video_frames: usize,
    ) -> Result<()> {
        let backend = &self.backend;
        let stream = backend.compute_stream();
        let num_in = self.input_blocks.len();
        // The address the layer specs of the unit being run are relative to.
        let mut w_base = weights.unit(0)?;
        let kv_projection = weights.project;
        let project_block = |blk: &BasicTransformerBlockSpec, w_base: *const u8| match kv_projection {
            Some(p) => self.project_block_kv(blk, w_base, p),
            None => Ok(()),
        };
        let project: Option<&dyn Fn(&BasicTransformerBlockSpec, *const u8) -> Result<()>> =
            kv_projection.map(|_| &project_block as _);
        let kv_base = self
            .ctx_kv_vmm
            .as_ref()
            .map(|v| v.as_ptr() as *const u8)
            .unwrap_or(std::ptr::null());

        let in_nhwc = s_base.add(off_in_nhwc) as *const c_void;
        let out_nhwc = s_base.add(off_out_nhwc) as *mut c_void;
        let t_sin = s_base.add(off_t_sin_bf16) as *const c_void;
        let emb_a = s_base.add(off_emb_a) as *mut c_void;
        let emb_b = s_base.add(off_emb_b) as *mut c_void;
        let hook_mid = s_base.add(off_hook_mid) as *mut c_void;
        let hook_rt_ref = self.hook_rt.as_ref();
        let b_lanes = (n / video_frames.max(1)).max(1);

        let work0 = s_base.add(off_work[0]) as *mut c_void;
        let work1 = s_base.add(off_work[1]) as *mut c_void;
        let work2 = s_base.add(off_work[2]) as *mut c_void;
        let work3 = s_base.add(off_work[3]) as *mut c_void;
        let work4 = s_base.add(off_work[4]) as *mut c_void;
        let work5 = s_base.add(off_work[5]) as *mut c_void;
        let work6 = s_base.add(off_work[6]) as *mut c_void;
        let im2col = s_base.add(off_im2col) as *mut c_void;

        let t_lanes = b_lanes.min(n_t.max(1));
        // 1. Timestep (+ optional SDXL ADM `y`) embedding -> `silu_emb` in `emb_a`
        exec_dense_mat_bf16(
            backend,
            &self.time_embed_0,
            w_base,
            t_sin,
            emb_a,
            std::ptr::null(),
            0.0,
            n_t,
        )?;
        if let Some(rt) = hook_rt_ref {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.time_0,
                t_sin,
                emb_a,
                hook_mid,
                t_lanes,
                n_t / t_lanes,
                std::ptr::null(),
                false,
            )?;
        }
        dk_silu_bf16(emb_a, emb_a, (n_t * self.time_embed_dim) as i64, stream);
        exec_dense_mat_bf16(
            backend,
            &self.time_embed_2,
            w_base,
            emb_a,
            emb_b,
            std::ptr::null(),
            0.0,
            n_t,
        )?;
        if let Some(rt) = hook_rt_ref {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.time_2,
                emb_a,
                emb_b,
                hook_mid,
                t_lanes,
                n_t / t_lanes,
                std::ptr::null(),
                false,
            )?;
        }

        if let (Some(y_off), Some(l0), Some(l2)) =
            (off_y_adm_bf16, &self.label_emb_0, &self.label_emb_2)
        {
            let y_ptr = s_base.add(y_off) as *const c_void;
            exec_dense_mat_bf16(
                backend,
                l0,
                w_base,
                y_ptr,
                emb_a,
                std::ptr::null(),
                0.0,
                n_t,
            )?;
            if let (Some(rt), Some(hid0)) = (hook_rt_ref, self.stem_hook_ids.label_0) {
                rt.exec_site_idx_bf16(
                    hid0,
                    y_ptr,
                    emb_a,
                    hook_mid,
                    t_lanes,
                    n_t / t_lanes,
                    std::ptr::null(),
                    false,
                )?;
            }
            dk_silu_bf16(emb_a, emb_a, (n_t * self.time_embed_dim) as i64, stream);
            exec_dense_mat_bf16(backend, l2, w_base, emb_a, emb_b, emb_b, 1.0, n_t)?;
            if let (Some(rt), Some(hid2)) = (hook_rt_ref, self.stem_hook_ids.label_2) {
                rt.exec_site_idx_bf16(
                    hid2,
                    emb_a,
                    emb_b,
                    hook_mid,
                    t_lanes,
                    n_t / t_lanes,
                    std::ptr::null(),
                    false,
                )?;
            }
        }
        // Precompute `silu(emb)` once for all 25 ResBlocks!
        dk_silu_bf16(emb_b, emb_a, (n_t * self.time_embed_dim) as i64, stream);
        let silu_emb = emb_a as *const c_void;

        let ad_ref = self.animatediff.as_ref();
        let ad_weights = ad_ref.map(|a| a.weights_vmm.pin()).transpose()?;
        let ad_w_base = ad_weights
            .as_ref()
            .map(|a| a.as_ptr() as *const u8)
            .unwrap_or(std::ptr::null());
        let ad_effect = ad_ref.map(|a| a.config.effect_multival).unwrap_or(0.0);
        let ad_scale = ad_ref.map(|a| a.config.scale_multival).unwrap_or(1.0);

        let ctx_in_ptr = self.last_ctx_bf16_addr as *const c_void;
        let mut stage_adain_idx = 0usize;

        // 2. `input_blocks`: each block writes its final output directly into `hs_slots[id]`.
        let mut cur_ptr = in_nhwc;
        let mut cur_h = h_in;
        let mut cur_w = w_in;
        for (id, ib) in self.input_blocks.iter().enumerate() {
            w_base = weights.unit(self.section_unit[id])?;
            let hs_dst = s_base.add(hs_offsets[id]) as *mut c_void;
            match &ib.kind {
                InputBlockKind::ConvStem(stem, h_stem) => {
                    exec_conv2d_nhwc_bf16_hooked(
                        backend,
                        stem,
                        w_base,
                        cur_ptr,
                        im2col,
                        hs_dst,
                        std::ptr::null(),
                        0.0,
                        n,
                        cur_h,
                        cur_w,
                        cur_h,
                        cur_w,
                        1,
                        1,
                        1,
                        1,
                        hook_rt_ref.map(|rt| (rt, *h_stem, hook_mid, b_lanes)),
                    )?;
                }
                InputBlockKind::DownsampleConv(ds_conv, h_ds) => {
                    let next_h = (cur_h + 1) / 2;
                    let next_w = (cur_w + 1) / 2;
                    exec_conv2d_nhwc_bf16_hooked(
                        backend,
                        ds_conv,
                        w_base,
                        cur_ptr,
                        im2col,
                        hs_dst,
                        std::ptr::null(),
                        0.0,
                        n,
                        cur_h,
                        cur_w,
                        next_h,
                        next_w,
                        2,
                        2,
                        1,
                        1,
                        hook_rt_ref.map(|rt| (rt, *h_ds, hook_mid, b_lanes)),
                    )?;
                    cur_h = next_h;
                    cur_w = next_w;
                }
                InputBlockKind::DownsampleAvgPool { channels } => {
                    dk_avgpool2x_nhwc_bf16(
                        cur_ptr,
                        hs_dst,
                        n as i32,
                        cur_h as i32,
                        cur_w as i32,
                        *channels as i32,
                        stream,
                    );
                    cur_h /= 2;
                    cur_w /= 2;
                }
                InputBlockKind::Stage {
                    resblock,
                    transformer,
                    ad_slot,
                } => {
                    let has_ad = ad_ref
                        .and_then(|a| ad_slot.and_then(|si| a.modules.get(si)))
                        .is_some()
                        && video_frames > 1;
                    let rb_dst = if transformer.is_some() || has_ad {
                        work0
                    } else {
                        hs_dst
                    };
                    Self::exec_unet_resblock(
                        backend,
                        resblock,
                        w_base,
                        cur_ptr,
                        silu_emb,
                        n_t,
                        emb_b,
                        work1,
                        work2,
                        im2col,
                        rb_dst,
                        n,
                        cur_h,
                        cur_w,
                        b_lanes,
                        hook_rt_ref,
                        hook_mid,
                    )?;
                    let mut stage_cur = rb_dst;
                    if let Some(tr) = transformer {
                        let tr_dst = if has_ad { work1 } else { hs_dst };
                        Self::exec_spatial_transformer(
                            backend,
                            tr,
                            &mut |part| weights.unit(tr.first_unit + part),
                            kv_base,
                            &self.ctx_kv_offsets,
                            ctx_in_ptr,
                            b_ctx,
                            l_ctx,
                            stage_cur,
                            work2,
                            work3,
                            work5,
                            work6,
                            tr_dst,
                            n,
                            cur_h,
                            cur_w,
                            b_lanes,
                            video_frames,
                            hook_rt_ref,
                            hook_mid,
                            &self.attn_hooks,
                            project,
                        )?;
                        stage_cur = tr_dst;
                    }
                    if has_ad {
                        let tm = &ad_ref.unwrap().modules[ad_slot.unwrap()];
                        Self::exec_temporal_module(
                            backend,
                            tm,
                            ad_w_base,
                            ad_effect,
                            ad_scale,
                            video_frames,
                            stage_cur,
                            work2,
                            work3,
                            work4,
                            im2col,
                            work5,
                            work6,
                            hs_dst,
                            n,
                            cur_h,
                            cur_w,
                        )?;
                    }
                    for &hk_ptr in &self.attn_hooks {
                        (&mut *hk_ptr).on_stage_adain(
                            backend,
                            stage_adain_idx,
                            hs_dst,
                            n,
                            cur_h,
                            cur_w,
                            ib.c_out,
                            b_lanes,
                            video_frames,
                        )?;
                    }
                    stage_adain_idx += 1;
                }
            }
            // Optional `T2I-Adapter` / `input` control residual injection (`openaimodel.py:880` right before `hs.append(h)`)
            if let Some(Some((ctrl_in_addr, ctrl_in_scale))) = self.control_input_slots.get(id) {
                dk_scaled_add_bf16(
                    hs_dst,
                    *ctrl_in_addr as *const c_void,
                    *ctrl_in_scale,
                    (n * cur_h * cur_w * ib.c_out) as i64,
                    stream,
                );
            }
            if let Some(ops) = self.modulated_input_ops.get(id) {
                let f_eff = video_frames.max(1);
                let s_elems = cur_h * cur_w * ib.c_out;
                for op in ops {
                    (&*op.table_ptr).accumulate_into_bf16(
                        op.src_bf16_addr as *const c_void,
                        if op.src_b == n {
                            f_eff * s_elems
                        } else {
                            s_elems
                        },
                        hs_dst,
                        f_eff * s_elems,
                        0,
                        op.block_idx,
                        b_lanes,
                        if op.src_b == n { b_lanes } else { 1 },
                        f_eff,
                        cur_h,
                        cur_w,
                        ib.c_out,
                        true,
                    );
                }
            }
            cur_ptr = hs_dst as *const c_void;
        }

        // 3. `middle_block`: `ResBlock1 -> (optional SpatialTransformer) -> (optional AnimateDiff mid) -> ResBlock2`
        w_base = weights.unit(self.section_unit[num_in])?;
        Self::exec_unet_resblock(
            backend,
            &self.middle_block.resblock1,
            w_base,
            cur_ptr,
            silu_emb,
            n_t,
            emb_b,
            work1,
            work2,
            im2col,
            work0,
            n,
            cur_h,
            cur_w,
            b_lanes,
            hook_rt_ref,
            hook_mid,
        )?;
        let mut mid_cur: *mut c_void = work0;
        let mut mid_alt: *mut c_void = work1;
        if let Some(tr) = &self.middle_block.transformer {
            Self::exec_spatial_transformer(
                backend,
                tr,
                &mut |part| weights.unit(tr.first_unit + part),
                kv_base,
                &self.ctx_kv_offsets,
                ctx_in_ptr,
                b_ctx,
                l_ctx,
                mid_cur,
                work2,
                work3,
                work5,
                work6,
                mid_alt,
                n,
                cur_h,
                cur_w,
                b_lanes,
                video_frames,
                hook_rt_ref,
                hook_mid,
                &self.attn_hooks,
                project,
            )?;
            w_base = weights.unit(tr.first_unit + tr.blocks.len() + 1)?;
            std::mem::swap(&mut mid_cur, &mut mid_alt);
        }
        if let (Some(ad), Some(si)) = (ad_ref, self.middle_block.ad_slot) {
            if let Some(tm) = ad.modules.get(si) {
                if video_frames > 1 {
                    Self::exec_temporal_module(
                        backend,
                        tm,
                        ad_w_base,
                        ad_effect,
                        ad_scale,
                        video_frames,
                        mid_cur,
                        work2,
                        work3,
                        work4,
                        im2col,
                        work5,
                        work6,
                        mid_alt,
                        n,
                        cur_h,
                        cur_w,
                    )?;
                    std::mem::swap(&mut mid_cur, &mut mid_alt);
                }
            }
        }
        if let Some(rb2) = &self.middle_block.resblock2 {
            Self::exec_unet_resblock(
                backend,
                rb2,
                w_base,
                mid_cur,
                silu_emb,
                n_t,
                emb_b,
                work2,
                work3,
                im2col,
                mid_alt,
                n,
                cur_h,
                cur_w,
                b_lanes,
                hook_rt_ref,
                hook_mid,
            )?;
            std::mem::swap(&mut mid_cur, &mut mid_alt);
        }

        // 4. `output_blocks`: `cat(h, hs.pop()) -> ResBlock -> (optional SpatialTransformer) -> (optional AnimateDiff) -> (optional Upsample)`
        let mut cur_c = self
            .middle_block
            .resblock2
            .as_ref()
            .map(|r| r.c_out)
            .unwrap_or(self.middle_block.resblock1.c_out);

        for &hk_ptr in &self.attn_hooks {
            (&mut *hk_ptr).on_stage_adain(
                backend,
                stage_adain_idx,
                mid_cur,
                n,
                cur_h,
                cur_w,
                cur_c,
                b_lanes,
                video_frames,
            )?;
        }
        stage_adain_idx += 1;

        if let Some((ctrl_mid_addr, ctrl_mid_scale)) = self.control_middle_slot {
            dk_scaled_add_bf16(
                mid_cur,
                ctrl_mid_addr as *const c_void,
                ctrl_mid_scale,
                (n * cur_h * cur_w * cur_c) as i64,
                stream,
            );
        }
        for op in &self.modulated_middle_ops {
            let f_eff = video_frames.max(1);
            let s_elems = cur_h * cur_w * cur_c;
            (&*op.table_ptr).accumulate_into_bf16(
                op.src_bf16_addr as *const c_void,
                if op.src_b == n {
                    f_eff * s_elems
                } else {
                    s_elems
                },
                mid_cur,
                f_eff * s_elems,
                0,
                op.block_idx,
                b_lanes,
                if op.src_b == n { b_lanes } else { 1 },
                f_eff,
                cur_h,
                cur_w,
                cur_c,
                true,
            );
        }

        for (ob_idx, ob) in self.output_blocks.iter().enumerate() {
            w_base = weights.unit(self.section_unit[num_in + 1 + ob_idx])?;
            let skip_mut_ptr = s_base.add(hs_offsets[ob.skip_idx]) as *mut c_void;
            if let Some(Some((ctrl_out_addr, ctrl_out_scale))) =
                self.control_output_slots.get(ob.skip_idx)
            {
                dk_scaled_add_bf16(
                    skip_mut_ptr,
                    *ctrl_out_addr as *const c_void,
                    *ctrl_out_scale,
                    (n * cur_h * cur_w * ob.skip_c) as i64,
                    stream,
                );
            }
            if let Some(ops) = self.modulated_output_ops.get(ob.skip_idx) {
                let f_eff = video_frames.max(1);
                let s_elems = cur_h * cur_w * ob.skip_c;
                for op in ops {
                    (&*op.table_ptr).accumulate_into_bf16(
                        op.src_bf16_addr as *const c_void,
                        if op.src_b == n {
                            f_eff * s_elems
                        } else {
                            s_elems
                        },
                        skip_mut_ptr,
                        f_eff * s_elems,
                        0,
                        op.block_idx,
                        b_lanes,
                        if op.src_b == n { b_lanes } else { 1 },
                        f_eff,
                        cur_h,
                        cur_w,
                        ob.skip_c,
                        true,
                    );
                }
            }
            let skip_ptr = skip_mut_ptr as *const c_void;
            dk_concat_last_dim_bf16(
                mid_cur,
                cur_c as i32,
                skip_ptr,
                ob.skip_c as i32,
                work4,
                (n * cur_h * cur_w) as i64,
                stream,
            );
            Self::exec_unet_resblock(
                backend,
                &ob.resblock,
                w_base,
                work4,
                silu_emb,
                n_t,
                emb_b,
                work2,
                work3,
                im2col,
                mid_alt,
                n,
                cur_h,
                cur_w,
                b_lanes,
                hook_rt_ref,
                hook_mid,
            )?;
            std::mem::swap(&mut mid_cur, &mut mid_alt);
            cur_c = ob.c_out;

            if let Some(tr) = &ob.transformer {
                Self::exec_spatial_transformer(
                    backend,
                    tr,
                    &mut |part| weights.unit(tr.first_unit + part),
                    kv_base,
                    &self.ctx_kv_offsets,
                    ctx_in_ptr,
                    b_ctx,
                    l_ctx,
                    mid_cur,
                    work2,
                    work3,
                    work5,
                    work6,
                    mid_alt,
                    n,
                    cur_h,
                    cur_w,
                    b_lanes,
                    video_frames,
                    hook_rt_ref,
                    hook_mid,
                    &self.attn_hooks,
                    project,
                )?;
                w_base = weights.unit(tr.first_unit + tr.blocks.len() + 1)?;
                std::mem::swap(&mut mid_cur, &mut mid_alt);
            }
            for &hk_ptr in &self.attn_hooks {
                (&mut *hk_ptr).on_stage_adain(
                    backend,
                    stage_adain_idx,
                    mid_cur,
                    n,
                    cur_h,
                    cur_w,
                    cur_c,
                    b_lanes,
                    video_frames,
                )?;
            }
            stage_adain_idx += 1;

            if let (Some(ad), Some(si)) = (ad_ref, ob.ad_slot) {
                if let Some(tm) = ad.modules.get(si) {
                    if video_frames > 1 {
                        Self::exec_temporal_module(
                            backend,
                            tm,
                            ad_w_base,
                            ad_effect,
                            ad_scale,
                            video_frames,
                            mid_cur,
                            work2,
                            work3,
                            work4,
                            im2col,
                            work5,
                            work6,
                            mid_alt,
                            n,
                            cur_h,
                            cur_w,
                        )?;
                        std::mem::swap(&mut mid_cur, &mut mid_alt);
                    }
                }
            }

            if let Some(up_opt) = &ob.upsample {
                dk_upsample2x_nearest_nhwc_bf16(
                    mid_cur,
                    mid_alt,
                    n as i32,
                    cur_h as i32,
                    cur_w as i32,
                    cur_c as i32,
                    stream,
                );
                std::mem::swap(&mut mid_cur, &mut mid_alt);
                cur_h *= 2;
                cur_w *= 2;
                if let Some((up_conv, h_up)) = up_opt {
                    exec_conv2d_nhwc_bf16_hooked(
                        backend,
                        up_conv,
                        w_base,
                        mid_cur,
                        im2col,
                        mid_alt,
                        std::ptr::null(),
                        0.0,
                        n,
                        cur_h,
                        cur_w,
                        cur_h,
                        cur_w,
                        1,
                        1,
                        1,
                        1,
                        hook_rt_ref.map(|rt| (rt, *h_up, hook_mid, b_lanes)),
                    )?;
                    std::mem::swap(&mut mid_cur, &mut mid_alt);
                    cur_c = up_conv.c_out;
                }
            }
        }

        // 5. Final `out.0` (`GroupNorm`) + `SiLU` + `out.2` (`3x3` Conv2d) -> `out_nhwc`
        w_base = weights.unit(self.section_unit[num_in + 1 + self.output_blocks.len()])?;
        exec_groupnorm_nhwc_bf16(
            backend,
            &self.out_norm,
            w_base,
            mid_cur,
            mid_alt,
            n,
            cur_h * cur_w,
            true,
        );
        exec_conv2d_nhwc_bf16_hooked(
            backend,
            &self.out_conv,
            w_base,
            mid_alt,
            im2col,
            out_nhwc,
            std::ptr::null(),
            0.0,
            n,
            cur_h,
            cur_w,
            cur_h,
            cur_w,
            1,
            1,
            1,
            1,
            hook_rt_ref.map(|rt| (rt, self.stem_hook_ids.out_conv, hook_mid, b_lanes)),
        )?;
        Ok(())
    }

    /// Runs a single contiguous UNet (+ AnimateDiff) pass on GPU device pointers (zero-copy).
    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_single_window_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        l_ctx: usize,
        ctx_fingerprint: u64,
        y_adm_bf16_dev: *const c_void,
        out_dev: *mut c_void,
        out_dtype: DType,
        n: usize,
        h_in: usize,
        w_in: usize,
        video_frames: usize,
    ) -> Result<()> {
        let b_lanes = (n / video_frames.max(1)).max(1);
        self.last_ctx_bf16_addr = context_bf16_dev as usize;
        let kv_due =
            self.prepare_context_kv(context_bf16_dev, b_ctx, l_ctx, b_lanes, ctx_fingerprint)?;

        let align = |x: usize| (x + 255) & !255;
        let hw0 = h_in * w_in;

        // Calculate exact `hs_slots` offsets and max activation sizes across resolution levels!
        let mut cursor = 0usize;
        let off_in_nhwc = cursor;
        cursor += align(n * hw0 * self.in_channels * 2);
        let off_out_nhwc = cursor;
        cursor += align(n * hw0 * self.out_channels * 2);

        let n_t = timesteps_host.len().max(1);
        let off_t_sin_bf16 = cursor;
        cursor += align(n_t * self.model_channels * 2);
        let off_y_adm_bf16 = if !y_adm_bf16_dev.is_null() && self.adm_in_channels.is_some() {
            let off = cursor;
            cursor += align(n_t * self.adm_in_channels.unwrap() * 2);
            Some(off)
        } else {
            None
        };
        let off_emb_a = cursor;
        cursor += align(n_t * (self.time_embed_dim * 2) * 2);
        let off_emb_b = cursor;
        cursor += align(n_t * (self.time_embed_dim * 2) * 2);

        let mut hs_offsets = Vec::with_capacity(self.input_blocks.len());
        let mut max_feat_bytes = 0usize;
        let mut max_concat_bytes = 0usize;
        let mut max_im2col_bytes = 0usize;
        let mut max_ff_proj_bytes = 0usize;
        let mut max_geglu_bytes = 0usize;

        let tr_bounds = |hw: usize,
                         tr_opt: &Option<SpatialTransformerSpec>,
                         c_stage: usize|
         -> (usize, usize, usize, usize) {
            let mut fb = 0usize;
            let cb = if video_frames > 1 {
                align(n * hw * c_stage * 2)
            } else {
                0
            };
            let mut fpb = if video_frames > 1 {
                align(n * hw * (c_stage * 8) * 2)
            } else {
                0
            };
            let mut gb = if video_frames > 1 {
                align(n * hw * (c_stage * 4) * 2)
            } else {
                0
            };
            if let Some(tr) = tr_opt {
                fb = fb.max(align(n * hw * tr.inner_dim.max(tr.c_in) * 2));
                for blk in &tr.blocks {
                    fpb = fpb.max(align(n * hw * (3 * blk.dim).max(2 * blk.ff_dim) * 2));
                    gb = gb.max(align(n * hw * blk.dim.max(blk.ff_dim) * 2));
                }
            }
            (fb, cb, fpb, gb)
        };

        let mut sim_h = h_in;
        let mut sim_w = w_in;
        let mut sim_c = self.in_channels;
        for ib in &self.input_blocks {
            match &ib.kind {
                InputBlockKind::ConvStem(stem, _) => {
                    let hw = sim_h * sim_w;
                    max_im2col_bytes = max_im2col_bytes.max(align(n * hw * 9 * stem.c_in * 2));
                    sim_c = stem.c_out;
                }
                InputBlockKind::DownsampleConv(ds, _) => {
                    let next_h = (sim_h + 1) / 2;
                    let next_w = (sim_w + 1) / 2;
                    max_im2col_bytes =
                        max_im2col_bytes.max(align(n * next_h * next_w * 9 * ds.c_in * 2));
                    sim_h = next_h;
                    sim_w = next_w;
                    sim_c = ds.c_out;
                }
                InputBlockKind::DownsampleAvgPool { channels } => {
                    sim_h /= 2;
                    sim_w /= 2;
                    sim_c = *channels;
                }
                InputBlockKind::Stage {
                    resblock,
                    transformer,
                    ..
                } => {
                    let hw = sim_h * sim_w;
                    let c_max = resblock.c_in.max(resblock.c_out);
                    max_feat_bytes = max_feat_bytes.max(align(n * hw * c_max * 2));
                    max_im2col_bytes = max_im2col_bytes.max(align(n * hw * 9 * c_max * 2));
                    let (fb, cb, fpb, gb) = tr_bounds(hw, transformer, resblock.c_out);
                    max_feat_bytes = max_feat_bytes.max(fb);
                    max_concat_bytes = max_concat_bytes.max(cb);
                    max_ff_proj_bytes = max_ff_proj_bytes.max(fpb);
                    max_geglu_bytes = max_geglu_bytes.max(gb);
                    sim_c = resblock.c_out;
                }
            }
            let bytes = align(n * sim_h * sim_w * sim_c * 2);
            hs_offsets.push(cursor);
            cursor += bytes;
            max_feat_bytes = max_feat_bytes.max(bytes);
        }

        // Middle block bounds at `(sim_h, sim_w)`
        {
            let hw = sim_h * sim_w;
            let c1 = self
                .middle_block
                .resblock1
                .c_in
                .max(self.middle_block.resblock1.c_out);
            let c2 = self
                .middle_block
                .resblock2
                .as_ref()
                .map(|r| r.c_in.max(r.c_out))
                .unwrap_or(c1);
            let c_max = c1.max(c2);
            max_feat_bytes = max_feat_bytes.max(align(n * hw * c_max * 2));
            max_im2col_bytes = max_im2col_bytes.max(align(n * hw * 9 * c_max * 2));
            let (fb, cb, fpb, gb) = tr_bounds(hw, &self.middle_block.transformer, c_max);
            max_feat_bytes = max_feat_bytes.max(fb);
            max_concat_bytes = max_concat_bytes.max(cb);
            max_ff_proj_bytes = max_ff_proj_bytes.max(fpb);
            max_geglu_bytes = max_geglu_bytes.max(gb);
        }

        // Output blocks bounds (including `cur_c + skip_c` concat width AND post-upsample 2x spatial feature size)
        for ob in &self.output_blocks {
            let hw = sim_h * sim_w;
            let concat_c = ob.resblock.c_in;
            let c_max = concat_c.max(ob.c_out);
            max_concat_bytes = max_concat_bytes.max(align(n * hw * concat_c * 2));
            max_feat_bytes = max_feat_bytes.max(align(n * hw * c_max * 2));
            max_im2col_bytes = max_im2col_bytes.max(align(n * hw * 9 * c_max * 2));
            let (fb, cb, fpb, gb) = tr_bounds(hw, &ob.transformer, ob.c_out);
            max_feat_bytes = max_feat_bytes.max(fb);
            max_concat_bytes = max_concat_bytes.max(cb);
            max_ff_proj_bytes = max_ff_proj_bytes.max(fpb);
            max_geglu_bytes = max_geglu_bytes.max(gb);
            sim_c = ob.c_out;
            if let Some(up_opt) = &ob.upsample {
                sim_h *= 2;
                sim_w *= 2;
                let up_hw = sim_h * sim_w;
                max_feat_bytes = max_feat_bytes.max(align(n * up_hw * sim_c * 2));
                if let Some((up_conv, _)) = up_opt {
                    let up_c_max = up_conv.c_in.max(up_conv.c_out);
                    max_feat_bytes = max_feat_bytes.max(align(n * up_hw * up_c_max * 2));
                    max_im2col_bytes = max_im2col_bytes.max(align(n * up_hw * 9 * up_c_max * 2));
                    sim_c = up_conv.c_out;
                }
            }
        }
        // Final `out_conv` at `(h_in, w_in)` + L2-resident 48 MiB `im2col` cap!
        max_feat_bytes = max_feat_bytes.max(align(n * hw0 * sim_c * 2));
        let ad_scale_nonunit = self
            .animatediff
            .as_ref()
            .map(|a| (a.config.scale_multival - 1.0).abs() > 1e-6)
            .unwrap_or(false);
        max_im2col_bytes = max_im2col_bytes
            .max(align(
                n * hw0 * 9 * self.out_conv.c_in.max(self.out_conv.c_out) * 2,
            ))
            .min(align(IM2COL_TILE_CAP_BYTES + 4096))
            .max(if video_frames > 1 && ad_scale_nonunit {
                max_concat_bytes
            } else {
                0
            });

        // Work buffers:
        // work[0..3]: feature buffers (`max_feat_bytes`)
        // work[4]: 2x concat / temporal V buffer (`max_concat_bytes`)
        // work[5]: QKV (`3*C`) or GEGLU input (`8*C`) buffer (`max_ff_proj_bytes`)
        // work[6]: GEGLU mid (`4*C`) buffer (`max_geglu_bytes`)
        let mut off_work = [0usize; 7];
        for slot in off_work.iter_mut().take(4) {
            *slot = cursor;
            cursor += max_feat_bytes;
        }
        off_work[4] = cursor;
        cursor += max_concat_bytes;
        off_work[5] = cursor;
        cursor += max_ff_proj_bytes;
        off_work[6] = cursor;
        cursor += max_geglu_bytes;

        let off_im2col = cursor;
        cursor += max_im2col_bytes;
        let off_hook_mid = cursor;
        cursor += self
            .hook_rt
            .as_ref()
            .map(|h| h.scratch_bytes_for_rows(n * hw0))
            .unwrap_or(4096);

        let s_base = self.ensure_scratch(cursor)?;
        let stream = self.backend.compute_stream();

        // Upload tiny `t_sin_bf16` (`<= 64 KB`) and copy `y_adm_bf16_dev` + convert `x_dev` NCHW -> `in_nhwc`
        let t_sin_host = build_unet_timestep_embedding_bf16(timesteps_host, self.model_channels);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_t_sin_bf16,
            bytemuck::cast_slice(&t_sin_host),
            stream,
        )?;
        if let Some(y_off) = off_y_adm_bf16 {
            dinkster_hal::d2d_copy_async(
                s_base.add(y_off) as *mut c_void,
                y_adm_bf16_dev,
                n_t * self.adm_in_channels.unwrap() * 2,
                stream,
            )?;
        }

        if x_dev.is_null() {
            dinkster_hal::memset_async(
                s_base.add(off_in_nhwc) as *mut c_void,
                0,
                n * hw0 * self.in_channels * 2,
                stream,
            )?;
        } else {
            let in_code = match x_dtype {
                DType::BF16 => 1,
                DType::F16 => 2,
                _ => 0,
            };
            dk_nchw_to_nhwc_bf16(
                x_dev,
                s_base.add(off_in_nhwc) as *mut c_void,
                n as i32,
                self.in_channels as i32,
                hw0 as i32,
                in_code,
                stream,
            );
        }

        let ad_effect_bits = self
            .animatediff
            .as_ref()
            .map(|a| a.config.effect_multival.to_bits())
            .unwrap_or(0);
        let ad_scale_bits = self
            .animatediff
            .as_ref()
            .map(|a| a.config.scale_multival.to_bits())
            .unwrap_or(0);
        let (ws_ptr, ws_cap) = self.backend.workspace_ptr_and_cap();
        unsafe {
            dinkster_kernels::dk_set_attention_workspace(ws_ptr, ws_cap);
        }
        dinkster_nn::prewarm_attention_kernels();
        let attn_tag = dinkster_nn::current_effective_attention_graph_tag();
        let hook_mask = self
            .hook_rt
            .as_ref()
            .map(|h| h.active_hook_bitmask())
            .unwrap_or(0)
            ^ attn_tag.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
        let gkey = UnetGraphKey {
            n,
            h: h_in,
            w: w_in,
            b_ctx,
            l_ctx,
            video_frames,
            has_adm: off_y_adm_bf16.is_some(),
            ad_gen: self.ad_generation,
            effect_bits: ad_effect_bits,
            scale_bits: ad_scale_bits,
            hook_mask,
        };

        let has_control = self.control_middle_slot.is_some()
            || self.control_input_slots.iter().any(|s| s.is_some())
            || self.control_output_slots.iter().any(|s| s.is_some())
            || !self.modulated_middle_ops.is_empty()
            || self.modulated_input_ops.iter().any(|v| !v.is_empty())
            || self.modulated_output_ops.iter().any(|v| !v.is_empty())
            || !self.attn_hooks.is_empty();

        let body = |this: &Self, weights: &mut PassWeights<'_>| {
            this.run_core_nhwc_body(
                weights,
                s_base,
                off_in_nhwc,
                off_out_nhwc,
                off_t_sin_bf16,
                off_y_adm_bf16,
                &hs_offsets,
                off_work,
                off_im2col,
                off_emb_a,
                off_emb_b,
                off_hook_mid,
                n,
                n_t,
                h_in,
                w_in,
                b_ctx,
                l_ctx,
                video_frames,
            )
        };
        // Asked after this pass's allocations, which the weights make room for by starting
        // to stream. While `resident` lives they stay where they are.
        if let Some(resident) = self.streamer.all_resident_ptrs() {
            let mut weights = PassWeights {
                unit_starts: &self.unit_starts,
                source: UnitSource::Resident(&resident),
                current: None,
                project: None,
            };
            if let Some(p) = &kv_due {
                for tr in self.transformers() {
                    for (bi, blk) in tr.blocks.iter().enumerate() {
                        let w_base = weights.unit(tr.first_unit + 1 + bi)?;
                        self.project_block_kv(blk, w_base, p)?;
                    }
                }
            }
            if has_control {
                body(self, &mut weights)?;
            } else if let Some(graph) = self.graphs.get(&gkey) {
                self.backend.launch_graph(graph)?;
            } else {
                // 1st pass: warm cuBLASLt & kernels eagerly, then capture Whole-UNet `CudaGraph`.
                body(self, &mut weights)?;
                self.backend.sync_compute()?;
                if self.backend.begin_graph_capture().is_ok() {
                    let body_res = body(self, &mut weights);
                    let cap_res = self.backend.end_graph_capture();
                    if body_res.is_ok() {
                        if let Ok(g) = cap_res {
                            self.graphs.insert(gkey, g);
                        }
                    }
                }
            }
        } else {
            let mut weights = PassWeights {
                unit_starts: &self.unit_starts,
                source: UnitSource::Streamed(self.streamer.begin_pass()?),
                current: None,
                project: kv_due.as_ref(),
            };
            body(self, &mut weights)?;
            if let UnitSource::Streamed(pass) = weights.source {
                pass.finish()?;
            }
        }
        if let Some(p) = &kv_due {
            self.finish_context_kv(p);
        }

        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_nhwc_bf16_to_nchw(
            s_base.add(off_out_nhwc) as *const c_void,
            out_dev,
            n as i32,
            self.out_channels as i32,
            hw0 as i32,
            out_code,
            stream,
        );
        Ok(())
    }

    /// Zero-copy GPU device-pointer forward pass for `SD1.5`, `SD2.x`, `SDXL`, and `AnimateDiff-Evolved`.
    /// Routes BOTH `AnimateDiff` sliding temporal context windows AND 2D Spatial MultiDiffusion / seamless
    /// wrap-around tiling (and their Cartesian product) through `dinkster_nn::window_plan::CompositeWindowPlan`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        l_ctx: usize,
        ctx_fingerprint: u64,
        y_adm_bf16_dev: *const c_void,
        out_dev: *mut c_void,
        out_dtype: DType,
        n: usize,
        h_in: usize,
        w_in: usize,
    ) -> Result<()> {
        let _ad_weights = match self.animatediff.as_ref() {
            Some(ad) => Some(ad.weights_vmm.pin()?),
            None => None,
        };
        let t0 = timesteps_host.first().copied().unwrap_or(0.0);
        let (video_frames, ad_temporal_layer, ad_step) = match &mut self.animatediff {
            Some(ad) => {
                let s = match ad.last_step_t {
                    None => {
                        ad.step_counter = 0;
                        ad.last_step_t = Some(t0);
                        0
                    }
                    Some(prev_t) if t0 > prev_t + 1e-4 => {
                        ad.step_counter = 0;
                        ad.last_step_t = Some(t0);
                        0
                    }
                    Some(prev_t) if (t0 - prev_t).abs() <= 1e-4 => ad.step_counter,
                    Some(_) => {
                        ad.step_counter = ad.step_counter.wrapping_add(1);
                        ad.last_step_t = Some(t0);
                        ad.step_counter
                    }
                };
                let tl = ad
                    .config
                    .context_options
                    .as_ref()
                    .filter(|o| o.context_length > 1 && ad.config.video_frames > o.context_length)
                    .map(|o| o.to_window_plan_layer());
                (ad.config.video_frames.max(1), tl, Some(s))
            }
            None => (1usize, None, None),
        };

        // Compose explicit `self.window_layers` with `AnimateDiff`'s temporal layer (explicit Temporal overrides `ad.context_options`).
        let mut active_layers = self.window_layers.clone();
        let has_explicit_temporal = active_layers
            .iter()
            .any(|l| matches!(l, WindowPlanLayer::Temporal { .. }));
        if !has_explicit_temporal {
            if let Some(tl) = ad_temporal_layer {
                active_layers.insert(0, tl);
            }
        }

        if !active_layers.is_empty() && n % video_frames == 0 {
            let b_cond = n / video_frames;
            let in_shape = Canonical5DShape {
                outer: b_cond,
                full_t: video_frames,
                mid_c: self.in_channels,
                full_h: h_in,
                full_w: w_in,
            };
            let out_shape = Canonical5DShape {
                outer: b_cond,
                full_t: video_frames,
                mid_c: self.out_channels,
                full_h: h_in,
                full_w: w_in,
            };
            let plan = CompositeWindowPlan::compile(
                FamilyMediaDescriptor::conv_unet_animatediff(),
                out_shape,
                0,
                active_layers,
            )?;
            if plan.is_active() {
                let step_idx = ad_step.unwrap_or_else(|| match self.window_last_t {
                    None => {
                        self.window_step_idx = 0;
                        self.window_last_t = Some(t0);
                        0
                    }
                    Some(prev_t) if t0 > prev_t + 1e-4 => {
                        self.window_step_idx = 0;
                        self.window_last_t = Some(t0);
                        0
                    }
                    Some(prev_t) if (t0 - prev_t).abs() <= 1e-4 => self.window_step_idx,
                    Some(_) => {
                        self.window_step_idx = self.window_step_idx.wrapping_add(1);
                        self.window_last_t = Some(t0);
                        self.window_step_idx
                    }
                });
                let windows = plan.windows_for_step(step_idx)?;
                let (max_win_f, max_win_h, max_win_w) = plan.max_window_dims();
                let align = |v: usize| (v + 255) & !255;
                let in_eb = match x_dtype {
                    DType::BF16 | DType::F16 => 2usize,
                    _ => 4usize,
                };
                let s_ctx_elem = l_ctx * self.max_context_dim;
                let s_adm_elem = self.adm_in_channels.unwrap_or(0);

                let mut cur = 0usize;
                let off_sub_in = cur;
                cur += align(b_cond * max_win_f * self.in_channels * max_win_h * max_win_w * in_eb);
                let off_sub_out = cur;
                cur += align(b_cond * max_win_f * self.out_channels * max_win_h * max_win_w * 2);
                let off_sub_ctx = cur;
                cur += if b_ctx == n && video_frames > 1 {
                    align(b_cond * max_win_f * s_ctx_elem * 2)
                } else {
                    0
                };
                let off_sub_adm = cur;
                cur += if !y_adm_bf16_dev.is_null() && s_adm_elem > 0 && video_frames > 1 {
                    align(b_cond * max_win_f * s_adm_elem * 2)
                } else {
                    0
                };
                let off_idxs = cur;
                cur += align(max_win_f * 4);

                let w_ptr = self.ensure_window_scratch(cur)?;
                let need_ws = self
                    .window_ws
                    .as_ref()
                    .map(|w| w.shape() != out_shape)
                    .unwrap_or(true);
                if need_ws {
                    if self.window_ws.is_some() {
                        self.backend.sync_compute()?;
                    }
                    self.window_ws = None;
                    self.window_ws =
                        Some(GpuWindowMergeWorkspace::alloc(&self.backend, out_shape)?);
                }
                self.window_ws.as_ref().unwrap().reset_accumulators()?;
                let stream = self.backend.compute_stream();

                for jw in &windows {
                    let sub_f = jw.eval_t_indices.len();
                    let sub_h = jw.h_indices.len();
                    let sub_w = jw.w_indices.len();
                    let sub_n = b_cond * sub_f;
                    let sub_in_ptr = w_ptr.add(off_sub_in) as *mut c_void;
                    let sub_out_ptr = w_ptr.add(off_sub_out) as *mut c_void;

                    self.window_ws
                        .as_mut()
                        .unwrap()
                        .gather_joint_window_shaped(in_shape, jw, x_dev, sub_in_ptr, x_dtype)?;

                    // Gather per-window `context` (`[sub_n, l_ctx, ctx_dim]`) when `b_ctx == n` (e.g. PromptTravel)
                    let (win_ctx_ptr, win_b_ctx, win_ctx_fp) =
                        if b_ctx == n && video_frames > 1 && sub_f < video_frames {
                            let idxs_i32: Vec<i32> =
                                jw.eval_t_indices.iter().map(|&i| i as i32).collect();
                            self.window_vmm.as_ref().unwrap().copy_from_host_async(
                                off_idxs,
                                bytemuck::cast_slice(&idxs_i32),
                                stream,
                            )?;
                            dk_ad_gather_window_bf16(
                                context_bf16_dev,
                                w_ptr.add(off_idxs) as *const i32,
                                w_ptr.add(off_sub_ctx) as *mut c_void,
                                b_cond as i32,
                                video_frames as i32,
                                sub_f as i32,
                                s_ctx_elem as i64,
                                stream,
                            );
                            (w_ptr.add(off_sub_ctx) as *const c_void, sub_n, 0u64)
                        } else {
                            (context_bf16_dev, b_ctx, ctx_fingerprint)
                        };

                    let win_adm_ptr = if !y_adm_bf16_dev.is_null()
                        && s_adm_elem > 0
                        && timesteps_host.len() == n
                        && video_frames > 1
                        && sub_f < video_frames
                    {
                        let idxs_i32: Vec<i32> =
                            jw.eval_t_indices.iter().map(|&i| i as i32).collect();
                        self.window_vmm.as_ref().unwrap().copy_from_host_async(
                            off_idxs,
                            bytemuck::cast_slice(&idxs_i32),
                            stream,
                        )?;
                        dk_ad_gather_window_bf16(
                            y_adm_bf16_dev,
                            w_ptr.add(off_idxs) as *const i32,
                            w_ptr.add(off_sub_adm) as *mut c_void,
                            b_cond as i32,
                            video_frames as i32,
                            sub_f as i32,
                            s_adm_elem as i64,
                            stream,
                        );
                        w_ptr.add(off_sub_adm) as *const c_void
                    } else {
                        y_adm_bf16_dev
                    };

                    let sub_t: Vec<f32> = if timesteps_host.len() == n && sub_f < video_frames {
                        let mut v = Vec::with_capacity(sub_n);
                        for bc in 0..b_cond {
                            for &fi in &jw.eval_t_indices {
                                v.push(timesteps_host[bc * video_frames + fi]);
                            }
                        }
                        v
                    } else {
                        timesteps_host.to_vec()
                    };

                    self.forward_single_window_device(
                        sub_in_ptr,
                        x_dtype,
                        &sub_t,
                        win_ctx_ptr,
                        win_b_ctx,
                        l_ctx,
                        win_ctx_fp,
                        win_adm_ptr,
                        sub_out_ptr,
                        DType::BF16,
                        sub_n,
                        sub_h,
                        sub_w,
                        sub_f,
                    )?;

                    self.window_ws.as_mut().unwrap().scatter_add_joint_window(
                        jw,
                        sub_out_ptr,
                        0,
                        DType::BF16,
                    )?;
                }

                self.window_ws
                    .as_ref()
                    .unwrap()
                    .finalize_into(out_dev, out_dtype)?;
                return Ok(());
            }
        }

        self.forward_single_window_device(
            x_dev,
            x_dtype,
            timesteps_host,
            context_bf16_dev,
            b_ctx,
            l_ctx,
            ctx_fingerprint,
            y_adm_bf16_dev,
            out_dev,
            out_dtype,
            n,
            h_in,
            w_in,
            video_frames,
        )
    }

    /// Host convenience method for CLI / Rust tests (`x_nchw`: `[n, in_channels, h, w]`,
    /// `context`: `[b_ctx, l_ctx, context_dim]`, optional `y_adm`: `[n_t, adm_in_channels]`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_host_f32(
        &mut self,
        x_nchw: &[f32],
        timesteps: &[f32],
        context_f32: &[f32],
        b_ctx: usize,
        l_ctx: usize,
        y_adm_f32: Option<&[f32]>,
        n: usize,
        h_in: usize,
        w_in: usize,
    ) -> Result<Vec<f32>> {
        if x_nchw.len() != n * self.in_channels * h_in * w_in {
            bail!(
                "ConvUNetEngine::forward_host_f32 expected {} x floats, got {}",
                n * self.in_channels * h_in * w_in,
                x_nchw.len()
            );
        }
        if context_f32.len() != b_ctx * l_ctx * self.max_context_dim {
            bail!(
                "ConvUNetEngine::forward_host_f32 expected {} context floats, got {}",
                b_ctx * l_ctx * self.max_context_dim,
                context_f32.len()
            );
        }
        let ctx_bf16: Vec<bf16> = context_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        // Fast FNV-1a sample fingerprint
        let mut fp = 0xcbf29ce484222325u64 ^ (ctx_bf16.len() as u64);
        let step = (ctx_bf16.len() / 64).max(1);
        for item in ctx_bf16.iter().step_by(step) {
            fp ^= item.to_bits() as u64;
            fp = fp.wrapping_mul(0x100000001b3);
        }

        let stream = self.backend.compute_stream();
        let x_vmm = VmmAllocation::alloc(&self.backend, x_nchw.len() * 4)?;
        let ctx_vmm = VmmAllocation::alloc(&self.backend, ctx_bf16.len() * 2)?;
        let out_elems = n * self.out_channels * h_in * w_in;
        let out_vmm = VmmAllocation::alloc(&self.backend, out_elems * 4)?;

        x_vmm.copy_from_host_async(0, bytemuck::cast_slice(x_nchw), stream)?;
        ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;

        let y_vmm_opt = if let Some(y_slice) = y_adm_f32 {
            let y_bf16: Vec<bf16> = y_slice.iter().map(|&v| bf16::from_f32(v)).collect();
            let yv = VmmAllocation::alloc(&self.backend, y_bf16.len() * 2)?;
            yv.copy_from_host_async(0, bytemuck::cast_slice(&y_bf16), stream)?;
            Some(yv)
        } else {
            None
        };
        let y_ptr = y_vmm_opt
            .as_ref()
            .map(|v| v.as_ptr() as *const c_void)
            .unwrap_or(std::ptr::null());

        unsafe {
            self.forward_device(
                x_vmm.as_ptr(),
                DType::F32,
                timesteps,
                ctx_vmm.as_ptr(),
                b_ctx,
                l_ctx,
                fp,
                y_ptr,
                out_vmm.ptr_offset(0),
                DType::F32,
                n,
                h_in,
                w_in,
            )?;
        }

        let mut out = vec![0.0f32; out_elems];
        out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut(&mut out), stream)?;
        self.backend.sync_compute()?;
        Ok(out)
    }

    /// Exact memory footprint INCLUDING any attached `AnimateDiff-Evolved` motion modules
    /// (zero unaccounted "ghost" `mm` parameters).
    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        let ad_bytes = self
            .animatediff
            .as_ref()
            .map(|a| a.weights_vmm.len_bytes())
            .unwrap_or(0);
        ExactFootprint::new(
            "conv_unet_engine",
            self.unit_starts.last().copied().unwrap_or(0) + ad_bytes,
            scratch_estimate_bytes,
            Vec::new(),
        )
    }
}

impl ParkableStage for ConvUNetEngine {
    fn stage_name(&self) -> &str {
        "conv_unet_engine"
    }

    fn is_parked(&self) -> bool {
        self.streamer.is_parked()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        let mut freed = 0usize;
        self.graphs.clear();
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        if let Some(v) = self.ctx_kv_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.ctx_kv_cap = 0;
        self.cached_ctx_fingerprint = 0;
        if let Some(v) = self.window_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.window_cap = 0;
        if let Some(w) = self.window_ws.take() {
            freed += w.mapped_vmm_bytes();
        }
        freed += self.streamer.park_to_pinned_host()?;
        if let Some(ref mut ad) = self.animatediff {
            freed +=
                ad.weights_vmm.park()?;
        }
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        let mut mapped = if self.streamer.is_parked() {
            self.streamer
                .resume_from_pinned_host(headroom_bytes.max(UNET_ACTIVATION_HEADROOM))?
        } else {
            self.streamer.mapped_vmm_bytes()
        };
        if let Some(ref mut ad) = self.animatediff {
            mapped +=
                ad.weights_vmm.resume()?;
        }
        Ok(mapped)
    }
}

// ============================================================================
// Unified ConvUNet ControlNet Runner (`SD1.5`, `SD2.x`, `SDXL`, CompVis & Diffusers)
// ============================================================================

#[derive(Debug, Clone)]
pub struct UnetControlResidualSlots {
    pub middle_bf16_ptr: *const c_void,
    pub middle_shape_nhwc: [usize; 4],
    pub output_bf16_ptrs: Vec<*const c_void>,
    pub output_shapes_nhwc: Vec<[usize; 4]>,
}

impl UnetControlResidualSlots {
    /// Builds `(middle_slot, output_slots)` ready for `ConvUNetEngine::set_control_residual_slots`
    /// with uniform `strength`.
    pub fn to_engine_slots(
        &self,
        strength: f32,
    ) -> (
        Option<(*const c_void, f32)>,
        Vec<Option<(*const c_void, f32)>>,
    ) {
        let mid = Some((self.middle_bf16_ptr, strength));
        let outs = self
            .output_bf16_ptrs
            .iter()
            .map(|&p| Some((p, strength)))
            .collect();
        (mid, outs)
    }

    /// Attaches these ControlNet residuals to `ConvUNetEngine` modulated by `table`.
    /// Block weight indexing follows `Advanced-ControlNet` (`output_0..N-1` where `output_0` is the
    /// deepest skip `skip_idx = N - 1`, followed by `middle_block` at `block_idx = N`).
    pub fn attach_modulated_to_unet(
        &self,
        unet: &mut ConvUNetEngine,
        table: &ControlScheduleDeviceTable,
    ) {
        let num_out = self.output_bf16_ptrs.len();
        let src_b = self.middle_shape_nhwc[0];
        let mut out_ops = Vec::with_capacity(num_out);
        for (skip_idx, &ptr) in self.output_bf16_ptrs.iter().enumerate() {
            // `ob_idx = num_out - 1 - skip_idx`: in `Advanced-ControlNet` `SoftControlNetWeightsSD15`,
            // `output_0` (`ob_idx = 0`, `skip_idx = 11`? Wait: in ACN `SoftControlNetWeightsSD15`,
            // `uncond_Weights = [0.0994, ..., 0.825]` where `output_0` = `0.0994` (highest res `skip_idx = 0` or lowest res?
            // Let's check: `openaimodel.py` `id = 0` pops `skip_idx = 11`, wait: in ACN `apply_control`:
            // `control_output` has 12 items `[zero_conv_0 (64x64), ..., zero_conv_11 (8x8)]`; ACN weights `control_output[i] *= weights.get(i)`,
            // where `i = 0` is `zero_conv_0` (`skip_idx = 0`, 64x64, `0.0994`) and `i = 11` is `zero_conv_11` (`skip_idx = 11`, 8x8, `0.825`),
            // and `middle` (`i = 12`) is `1.0`).
            // That means `skip_idx` (`0..num_out`) IS ALREADY the exact `Advanced-ControlNet` weight index `0..num_out`!.
            out_ops.push((
                skip_idx,
                UnetModulatedResidualOp {
                    src_bf16_addr: ptr as usize,
                    src_b,
                    table_ptr: table as *const ControlScheduleDeviceTable,
                    block_idx: skip_idx,
                },
            ));
        }
        let mid_op = UnetModulatedResidualOp {
            src_bf16_addr: self.middle_bf16_ptr as usize,
            src_b,
            table_ptr: table as *const ControlScheduleDeviceTable,
            block_idx: num_out,
        };
        unet.add_modulated_residual_ops(&[], Some(mid_op), &out_ops);
    }
}

#[derive(Debug, Clone)]
struct UnionControlNetSpec {
    num_control_type: usize,
    add_in_dim: usize,
    control_add_1: DenseMatSpec,
    control_add_2: DenseMatSpec,
    task_embeddings_f32: Vec<Vec<f32>>,
    tr_ln1: LayerNormBf16Spec,
    tr_in_proj: DenseMatSpec,
    tr_out_proj: DenseMatSpec,
    tr_ln2: LayerNormBf16Spec,
    tr_mlp_fc: DenseMatSpec,
    tr_mlp_proj: DenseMatSpec,
    spatial_ch_projs: DenseMatSpec,
}

fn pack_dense_mat_explicit(
    st: &SafetensorsFile,
    w_key: &str,
    b_key: &str,
    builder: &mut impl BlobSink,
) -> Result<DenseMatSpec> {
    let meta = st.meta(w_key)?;
    if meta.shape.len() != 2 {
        bail!("Expected 2D weight for {w_key}, got {:?}", meta.shape);
    }
    let out_features = meta.shape[0];
    let in_features = meta.shape[1];
    let w_len = st.bf16_byte_len(w_key)?;
    let (w_bf16_off, dst) = builder.alloc_aligned_slice(w_len);
    st.write_bf16_into(w_key, dst)?;
    let bias_f32_off = if st.contains(b_key) {
        Some(builder.push_pod(&st.read_f32_vec(b_key)?))
    } else {
        None
    };
    Ok(DenseMatSpec {
        in_features,
        out_features,
        w_bf16_off,
        bias_f32_off,
    })
}

fn try_pack_union_control_spec(
    st: &SafetensorsFile,
    pfx: &str,
    builder: &mut impl BlobSink,
) -> Result<Option<UnionControlNetSpec>> {
    let ca1_k = format!("{pfx}control_add_embedding.linear_1.weight");
    let te_k = format!("{pfx}task_embedding");
    if !st.contains(&ca1_k) || !st.contains(&te_k) {
        return Ok(None);
    }
    let te_meta = st.meta(&te_k)?;
    let num_control_type = te_meta.shape[0];
    let ch = te_meta.shape[1];
    let te_flat = st.read_f32_vec(&te_k)?;
    let mut task_embeddings_f32 = Vec::with_capacity(num_control_type);
    for ti in 0..num_control_type {
        task_embeddings_f32.push(te_flat[ti * ch..(ti + 1) * ch].to_vec());
    }
    let control_add_1 =
        pack_dense_mat(st, &format!("{pfx}control_add_embedding.linear_1"), builder)?;
    let control_add_2 =
        pack_dense_mat(st, &format!("{pfx}control_add_embedding.linear_2"), builder)?;
    let add_in_dim = control_add_1.in_features / num_control_type.max(1);
    let tr_ln1 = pack_layernorm_bf16(
        st,
        &format!("{pfx}transformer_layes.0.ln_1"),
        LAYERNORM_EPS,
        builder,
    )?;
    let tr_in_proj = pack_dense_mat_explicit(
        st,
        &format!("{pfx}transformer_layes.0.attn.in_proj_weight"),
        &format!("{pfx}transformer_layes.0.attn.in_proj_bias"),
        builder,
    )?;
    let tr_out_proj = pack_dense_mat(
        st,
        &format!("{pfx}transformer_layes.0.attn.out_proj"),
        builder,
    )?;
    let tr_ln2 = pack_layernorm_bf16(
        st,
        &format!("{pfx}transformer_layes.0.ln_2"),
        LAYERNORM_EPS,
        builder,
    )?;
    let tr_mlp_fc = pack_dense_mat(st, &format!("{pfx}transformer_layes.0.mlp.c_fc"), builder)?;
    let tr_mlp_proj = pack_dense_mat(st, &format!("{pfx}transformer_layes.0.mlp.c_proj"), builder)?;
    let spatial_ch_projs = pack_dense_mat(st, &format!("{pfx}spatial_ch_projs"), builder)?;
    Ok(Some(UnionControlNetSpec {
        num_control_type,
        add_in_dim,
        control_add_1,
        control_add_2,
        task_embeddings_f32,
        tr_ln1,
        tr_in_proj,
        tr_out_proj,
        tr_ln2,
        tr_mlp_fc,
        tr_mlp_proj,
        spatial_ch_projs,
    }))
}

fn pack_diffusers_resblock(
    st: &SafetensorsFile,
    prefix: &str,
    hook_targets: &mut Vec<LayerTargetDesc>,
    builder: &mut impl BlobSink,
) -> Result<UnetResBlockSpec> {
    let in_norm = pack_groupnorm_f32(
        st,
        &format!("{prefix}.norm1"),
        UNET_GN_GROUPS,
        RESBLOCK_GN_EPS,
        builder,
    )?;
    let in_conv = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.conv1"), builder)?;
    let hook_in_conv = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        format!("{prefix}.conv1"),
        format!("{prefix}.conv1"),
        in_conv.kh * in_conv.kw * in_conv.c_in,
        in_conv.c_out,
        in_conv.kh * in_conv.kw > 1,
    ));
    let emb_proj = pack_dense_mat(st, &format!("{prefix}.time_emb_proj"), builder)?;
    let hook_emb_proj = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        format!("{prefix}.time_emb_proj"),
        format!("{prefix}.time_emb_proj"),
        emb_proj.in_features,
        emb_proj.out_features,
        false,
    ));
    let out_norm = pack_groupnorm_f32(
        st,
        &format!("{prefix}.norm2"),
        UNET_GN_GROUPS,
        RESBLOCK_GN_EPS,
        builder,
    )?;
    let out_conv = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.conv2"), builder)?;
    let hook_out_conv = hook_targets.len();
    hook_targets.push(LayerTargetDesc::single(
        format!("{prefix}.conv2"),
        format!("{prefix}.conv2"),
        out_conv.kh * out_conv.kw * out_conv.c_in,
        out_conv.c_out,
        out_conv.kh * out_conv.kw > 1,
    ));
    let (skip_conv, hook_skip_conv) = if st.contains(&format!("{prefix}.conv_shortcut.weight")) {
        let sc = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.conv_shortcut"), builder)?;
        let hid = hook_targets.len();
        hook_targets.push(LayerTargetDesc::single(
            format!("{prefix}.conv_shortcut"),
            format!("{prefix}.conv_shortcut"),
            sc.kh * sc.kw * sc.c_in,
            sc.c_out,
            sc.kh * sc.kw > 1,
        ));
        (Some(sc), Some(hid))
    } else {
        (None, None)
    };
    let c_in = in_conv.c_in;
    let c_out = out_conv.c_out;
    let use_scale_shift_norm = emb_proj.out_features == 2 * c_out;
    Ok(UnetResBlockSpec {
        c_in,
        c_out,
        use_scale_shift_norm,
        in_norm,
        in_conv,
        hook_in_conv,
        emb_proj,
        hook_emb_proj,
        out_norm,
        out_conv,
        hook_out_conv,
        skip_conv,
        hook_skip_conv,
    })
}

pub struct UnetControlNetEngine {
    backend: Arc<CudaBackend>,
    weights_vmm: ResidentWeights,
    in_channels: usize,
    hint_channels: usize,
    model_channels: usize,
    time_embed_dim: usize,
    adm_in_channels: Option<usize>,
    max_context_dim: usize,
    time_embed_0: DenseMatSpec,
    time_embed_2: DenseMatSpec,
    label_emb_0: Option<DenseMatSpec>,
    label_emb_2: Option<DenseMatSpec>,
    hint_convs: Vec<(Conv2dNhwcSpec, usize, bool)>, // (conv, stride, apply_silu_after)
    input_blocks: Vec<InputBlockSpec>,
    zero_convs: Vec<Conv2dNhwcSpec>,
    middle_block: MiddleBlockSpec,
    middle_block_out: Conv2dNhwcSpec,
    union_spec: Option<UnionControlNetSpec>,
    union_control_type: Option<usize>,
    zero_noisy_x: bool,
    ctx_kv_slots: Vec<usize>,
    ctx_kv_vmm: Option<VmmAllocation>,
    ctx_kv_cap: usize,
    ctx_kv_offsets: Vec<(usize, usize)>,
    cached_ctx_fingerprint: u64,
    cached_b_ctx: usize,
    cached_l_ctx: usize,
    residuals_vmm: Option<VmmAllocation>,
    residuals_cap: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl UnetControlNetEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open UNet ControlNet {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let is_diffusers = st.contains("controlnet_cond_embedding.conv_in.weight")
            && st.contains("controlnet_down_blocks.0.weight");

        let mut builder = BlobBuilder::with_capacity(256 << 20);
        let mut dummy_hooks = Vec::new();
        let mut ctx_kv_counter = 0usize;
        let mut max_context_dim = 768usize;
        let mut ctx_kv_slots = Vec::new();

        let (
            time_embed_0,
            time_embed_2,
            adm_in_channels,
            label_emb_0,
            label_emb_2,
            hint_convs,
            input_blocks,
            zero_convs,
            middle_block,
            middle_block_out,
            union_spec,
        ) = if is_diffusers {
            let t0 = pack_dense_mat(st, "time_embedding.linear_1", &mut builder)?;
            let t2 = pack_dense_mat(st, "time_embedding.linear_2", &mut builder)?;
            let (adm_c, l0, l2) = if st.contains("add_embedding.linear_1.weight") {
                let a0 = pack_dense_mat(st, "add_embedding.linear_1", &mut builder)?;
                let a2 = pack_dense_mat(st, "add_embedding.linear_2", &mut builder)?;
                (Some(a0.in_features), Some(a0), Some(a2))
            } else {
                (None, None, None)
            };

            let mut hc = Vec::with_capacity(8);
            hc.push((
                pack_conv2d_nhwc_bf16(st, "controlnet_cond_embedding.conv_in", &mut builder)?,
                1,
                true,
            ));
            let mut bi = 0usize;
            while st.contains(&format!("controlnet_cond_embedding.blocks.{bi}.weight")) {
                let stride = if bi % 2 == 1 { 2 } else { 1 };
                hc.push((
                    pack_conv2d_nhwc_bf16(
                        st,
                        &format!("controlnet_cond_embedding.blocks.{bi}"),
                        &mut builder,
                    )?,
                    stride,
                    true,
                ));
                bi += 1;
            }
            hc.push((
                pack_conv2d_nhwc_bf16(st, "controlnet_cond_embedding.conv_out", &mut builder)?,
                1,
                false,
            ));

            let stem = pack_conv2d_nhwc_bf16(st, "conv_in", &mut builder)?;
            let mut ibs = vec![InputBlockSpec {
                c_out: stem.c_out,
                ds_factor: 1,
                kind: InputBlockKind::ConvStem(stem, 0),
            }];
            let mut cur_ds = 1usize;
            let mut dl = 0usize;
            while st.contains(&format!("down_blocks.{dl}.resnets.0.conv1.weight")) {
                let mut ri = 0usize;
                while st.contains(&format!("down_blocks.{dl}.resnets.{ri}.conv1.weight")) {
                    let rb_pfx = format!("down_blocks.{dl}.resnets.{ri}");
                    let rb = pack_diffusers_resblock(st, &rb_pfx, &mut dummy_hooks, &mut builder)?;
                    let cur_ch = rb.c_out;
                    let tr_pfx = format!("down_blocks.{dl}.attentions.{ri}");
                    let tr = if st.contains(&format!("{tr_pfx}.norm.weight")) {
                        let sp = pack_spatial_transformer(
                            st,
                            &tr_pfx,
                            &tr_pfx,
                            &tr_pfx,
                            &mut ctx_kv_counter,
                            &mut max_context_dim,
                            &mut dummy_hooks,
                            &mut builder,
                        )?;
                        for b in &sp.blocks {
                            ctx_kv_slots.push(b.dim);
                        }
                        Some(sp)
                    } else {
                        None
                    };
                    ibs.push(InputBlockSpec {
                        c_out: cur_ch,
                        ds_factor: cur_ds,
                        kind: InputBlockKind::Stage {
                            resblock: rb,
                            transformer: tr,
                            ad_slot: None,
                        },
                    });
                    ri += 1;
                }
                let ds_pfx = format!("down_blocks.{dl}.downsamplers.0.conv");
                if st.contains(&format!("{ds_pfx}.weight")) {
                    let ds_conv = pack_conv2d_nhwc_bf16(st, &ds_pfx, &mut builder)?;
                    cur_ds *= 2;
                    ibs.push(InputBlockSpec {
                        c_out: ds_conv.c_out,
                        ds_factor: cur_ds,
                        kind: InputBlockKind::DownsampleConv(ds_conv, 0),
                    });
                }
                dl += 1;
            }

            let mut zcs = Vec::with_capacity(ibs.len());
            for zi in 0..ibs.len() {
                zcs.push(pack_conv2d_nhwc_bf16(
                    st,
                    &format!("controlnet_down_blocks.{zi}"),
                    &mut builder,
                )?);
            }

            let mid_rb1 =
                pack_diffusers_resblock(st, "mid_block.resnets.0", &mut dummy_hooks, &mut builder)?;
            let mid_tr = if st.contains("mid_block.attentions.0.norm.weight") {
                let sp = pack_spatial_transformer(
                    st,
                    "mid_block.attentions.0",
                    "mid_block.attentions.0",
                    "mid_block.attentions.0",
                    &mut ctx_kv_counter,
                    &mut max_context_dim,
                    &mut dummy_hooks,
                    &mut builder,
                )?;
                for b in &sp.blocks {
                    ctx_kv_slots.push(b.dim);
                }
                Some(sp)
            } else {
                None
            };
            let mid_rb2 = if st.contains("mid_block.resnets.1.conv1.weight") {
                Some(pack_diffusers_resblock(
                    st,
                    "mid_block.resnets.1",
                    &mut dummy_hooks,
                    &mut builder,
                )?)
            } else {
                None
            };
            let mid = MiddleBlockSpec {
                resblock1: mid_rb1,
                transformer: mid_tr,
                ad_slot: None,
                resblock2: mid_rb2,
            };
            let mid_out = pack_conv2d_nhwc_bf16(st, "controlnet_mid_block", &mut builder)?;
            let uspec = try_pack_union_control_spec(st, "", &mut builder)?;
            (t0, t2, adm_c, l0, l2, hc, ibs, zcs, mid, mid_out, uspec)
        } else {
            let pfx = ["control_model.", "model.control_model.", ""]
                .into_iter()
                .find(|p| st.contains(&format!("{p}input_blocks.0.0.weight")))
                .with_context(|| {
                    format!(
                        "Could not find ControlNet `input_blocks.0.0.weight` in {}",
                        st.path().display()
                    )
                })?;

            let t0 = pack_dense_mat(st, &format!("{pfx}time_embed.0"), &mut builder)?;
            let t2 = pack_dense_mat(st, &format!("{pfx}time_embed.2"), &mut builder)?;
            let (adm_c, l0, l2) = if st.contains(&format!("{pfx}label_emb.0.0.weight")) {
                let a0 = pack_dense_mat(st, &format!("{pfx}label_emb.0.0"), &mut builder)?;
                let a2 = pack_dense_mat(st, &format!("{pfx}label_emb.0.2"), &mut builder)?;
                (Some(a0.in_features), Some(a0), Some(a2))
            } else {
                (None, None, None)
            };

            let mut hc = Vec::with_capacity(8);
            let hint_indices = [0usize, 2, 4, 6, 8, 10, 12, 14];
            let hint_strides = [1usize, 1, 2, 1, 2, 1, 2, 1];
            for (pos, (&hi, &hs)) in hint_indices.iter().zip(hint_strides.iter()).enumerate() {
                let hk = format!("{pfx}input_hint_block.{hi}");
                if st.contains(&format!("{hk}.weight")) {
                    let apply_silu = pos + 1 < hint_indices.len();
                    hc.push((
                        pack_conv2d_nhwc_bf16(st, &hk, &mut builder)?,
                        hs,
                        apply_silu,
                    ));
                }
            }
            if hc.is_empty() {
                bail!("ControlNet missing `input_hint_block` layers");
            }

            let stem = pack_conv2d_nhwc_bf16(st, &format!("{pfx}input_blocks.0.0"), &mut builder)?;
            let mut ibs = vec![InputBlockSpec {
                c_out: stem.c_out,
                ds_factor: 1,
                kind: InputBlockKind::ConvStem(stem, 0),
            }];
            let mut cur_ds = 1usize;
            let mut ib_idx = 1usize;
            while st.contains(&format!("{pfx}zero_convs.{ib_idx}.0.weight")) {
                if st.contains(&format!("{pfx}input_blocks.{ib_idx}.0.op.weight")) {
                    let ds_conv = pack_conv2d_nhwc_bf16(
                        st,
                        &format!("{pfx}input_blocks.{ib_idx}.0.op"),
                        &mut builder,
                    )?;
                    cur_ds *= 2;
                    ibs.push(InputBlockSpec {
                        c_out: ds_conv.c_out,
                        ds_factor: cur_ds,
                        kind: InputBlockKind::DownsampleConv(ds_conv, 0),
                    });
                } else if st.contains(&format!("{pfx}input_blocks.{ib_idx}.0.in_layers.2.weight")) {
                    let ldm_rb = format!("input_blocks.{ib_idx}.0");
                    let rb = pack_unet_resblock(
                        st,
                        &format!("{pfx}{ldm_rb}"),
                        &ldm_rb,
                        &ldm_rb,
                        &mut dummy_hooks,
                        &mut builder,
                    )?;
                    let cur_ch = rb.c_out;
                    let tr = if st.contains(&format!("{pfx}input_blocks.{ib_idx}.1.norm.weight")) {
                        let ldm_tr = format!("input_blocks.{ib_idx}.1");
                        let sp = pack_spatial_transformer(
                            st,
                            &format!("{pfx}{ldm_tr}"),
                            &ldm_tr,
                            &ldm_tr,
                            &mut ctx_kv_counter,
                            &mut max_context_dim,
                            &mut dummy_hooks,
                            &mut builder,
                        )?;
                        for b in &sp.blocks {
                            ctx_kv_slots.push(b.dim);
                        }
                        Some(sp)
                    } else {
                        None
                    };
                    ibs.push(InputBlockSpec {
                        c_out: cur_ch,
                        ds_factor: cur_ds,
                        kind: InputBlockKind::Stage {
                            resblock: rb,
                            transformer: tr,
                            ad_slot: None,
                        },
                    });
                } else {
                    let prev_ch = ibs.last().unwrap().c_out;
                    cur_ds *= 2;
                    ibs.push(InputBlockSpec {
                        c_out: prev_ch,
                        ds_factor: cur_ds,
                        kind: InputBlockKind::DownsampleAvgPool { channels: prev_ch },
                    });
                }
                ib_idx += 1;
            }

            let mut zcs = Vec::with_capacity(ibs.len());
            for zi in 0..ibs.len() {
                zcs.push(pack_conv2d_nhwc_bf16(
                    st,
                    &format!("{pfx}zero_convs.{zi}.0"),
                    &mut builder,
                )?);
            }

            let mid_rb1 = pack_unet_resblock(
                st,
                &format!("{pfx}middle_block.0"),
                "middle_block.0",
                "middle_block.0",
                &mut dummy_hooks,
                &mut builder,
            )?;
            let (mid_tr, mid_rb2) = if st.contains(&format!("{pfx}middle_block.1.norm.weight")) {
                let sp = pack_spatial_transformer(
                    st,
                    &format!("{pfx}middle_block.1"),
                    "middle_block.1",
                    "middle_block.1",
                    &mut ctx_kv_counter,
                    &mut max_context_dim,
                    &mut dummy_hooks,
                    &mut builder,
                )?;
                for b in &sp.blocks {
                    ctx_kv_slots.push(b.dim);
                }
                let rb2 = if st.contains(&format!("{pfx}middle_block.2.in_layers.2.weight")) {
                    Some(pack_unet_resblock(
                        st,
                        &format!("{pfx}middle_block.2"),
                        "middle_block.2",
                        "middle_block.2",
                        &mut dummy_hooks,
                        &mut builder,
                    )?)
                } else {
                    None
                };
                (Some(sp), rb2)
            } else if st.contains(&format!("{pfx}middle_block.1.in_layers.2.weight")) {
                let rb2 = pack_unet_resblock(
                    st,
                    &format!("{pfx}middle_block.1"),
                    "middle_block.1",
                    "middle_block.1",
                    &mut dummy_hooks,
                    &mut builder,
                )?;
                (None, Some(rb2))
            } else {
                (None, None)
            };
            let mid = MiddleBlockSpec {
                resblock1: mid_rb1,
                transformer: mid_tr,
                ad_slot: None,
                resblock2: mid_rb2,
            };
            let mid_out =
                pack_conv2d_nhwc_bf16(st, &format!("{pfx}middle_block_out.0"), &mut builder)?;
            let uspec = try_pack_union_control_spec(st, pfx, &mut builder)?;
            (t0, t2, adm_c, l0, l2, hc, ibs, zcs, mid, mid_out, uspec)
        };

        let in_channels = match &input_blocks[0].kind {
            InputBlockKind::ConvStem(s, _) => s.c_in,
            _ => 4,
        };
        let hint_channels = hint_convs[0].0.c_in;
        let model_channels = time_embed_0.in_features;
        let time_embed_dim = time_embed_0.out_features;

        let blob_vec = builder.finish_vec();
        let weights_vmm = ResidentWeights::alloc(backend, blob_vec.len().max(4096))?;
        let chunk_cap = blob_vec.len().min(64 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = backend.compute_stream();
        let mut off = 0usize;
        while off < blob_vec.len() {
            let take = (blob_vec.len() - off).min(chunk_cap);
            par_copy_bytes(
                &mut pinned.as_mut_slice()[..take],
                &blob_vec[off..off + take],
            );
            weights_vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            backend.sync_compute()?;
            off += take;
        }

        Ok(Self {
            backend: Arc::clone(backend),
            weights_vmm,
            in_channels,
            hint_channels,
            model_channels,
            time_embed_dim,
            adm_in_channels,
            max_context_dim,
            time_embed_0,
            time_embed_2,
            label_emb_0,
            label_emb_2,
            hint_convs,
            input_blocks,
            zero_convs,
            middle_block,
            middle_block_out,
            union_spec,
            union_control_type: None,
            zero_noisy_x: false,
            ctx_kv_slots,
            ctx_kv_vmm: None,
            ctx_kv_cap: 0,
            ctx_kv_offsets: Vec::new(),
            cached_ctx_fingerprint: 0,
            cached_b_ctx: 0,
            cached_l_ctx: 0,
            residuals_vmm: None,
            residuals_cap: 0,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn hint_channels(&self) -> usize {
        self.hint_channels
    }

    pub fn context_dim(&self) -> usize {
        self.max_context_dim
    }

    pub fn adm_in_channels(&self) -> Option<usize> {
        self.adm_in_channels
    }

    pub fn num_output_residuals(&self) -> usize {
        self.zero_convs.len()
    }

    pub fn is_union(&self) -> bool {
        self.union_spec.is_some()
    }

    pub fn num_union_control_types(&self) -> Option<usize> {
        self.union_spec.as_ref().map(|u| u.num_control_type)
    }

    /// Selects the active `SDXL ControlNet-Union / ProMax` task index (`None` = auto/untyped mode).
    pub fn set_union_control_type(&mut self, control_type: Option<usize>) {
        self.union_control_type = control_type;
    }

    /// Enables `SparseCtrl` zero-noisy-`x` mode (`x_input` zeroed before `input_blocks.0`).
    pub fn set_zero_noisy_x(&mut self, zero_x: bool) {
        self.zero_noisy_x = zero_x;
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights_vmm.mapped_bytes()
            + self
                .ctx_kv_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .residuals_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    unsafe fn ensure_hoisted_context_kv(
        &mut self,
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        l_ctx: usize,
        ctx_fingerprint: u64,
    ) -> Result<()> {
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights_vmm.pin()?;
        if self.cached_ctx_fingerprint == ctx_fingerprint
            && ctx_fingerprint != 0
            && self.cached_b_ctx == b_ctx
            && self.cached_l_ctx == l_ctx
            && self.ctx_kv_vmm.is_some()
        {
            return Ok(());
        }
        let align = |x: usize| (x + 255) & !255;
        let rows = b_ctx * l_ctx;
        let mut total_bytes = 0usize;
        let mut offsets = Vec::with_capacity(self.ctx_kv_slots.len());
        for &dim in &self.ctx_kv_slots {
            let seg = align(rows * dim * 2);
            let k_off = total_bytes;
            let v_off = k_off + seg;
            total_bytes = v_off + seg;
            offsets.push((k_off, v_off));
        }
        let needed = total_bytes.max(4096);
        if self.ctx_kv_cap < needed {
            if self.ctx_kv_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.ctx_kv_vmm = None;
            self.ctx_kv_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.ctx_kv_cap = needed;
        }
        let kv_base = self.ctx_kv_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let w_base = weights.as_ptr() as *const u8;
        let backend = &self.backend;
        let project_st = |st_spec: &SpatialTransformerSpec| -> Result<()> {
            for blk in &st_spec.blocks {
                let (k_off, v_off) = offsets[blk.ctx_kv_slot];
                exec_dense_mat_bf16(
                    backend,
                    &blk.attn2_k,
                    w_base,
                    context_bf16_dev,
                    kv_base.add(k_off) as *mut c_void,
                    std::ptr::null(),
                    0.0,
                    rows,
                )?;
                exec_dense_mat_bf16(
                    backend,
                    &blk.attn2_v,
                    w_base,
                    context_bf16_dev,
                    kv_base.add(v_off) as *mut c_void,
                    std::ptr::null(),
                    0.0,
                    rows,
                )?;
            }
            Ok(())
        };
        for ib in &self.input_blocks {
            if let InputBlockKind::Stage {
                transformer: Some(tr),
                ..
            } = &ib.kind
            {
                project_st(tr)?;
            }
        }
        if let Some(tr) = &self.middle_block.transformer {
            project_st(tr)?;
        }
        self.ctx_kv_offsets = offsets;
        self.cached_ctx_fingerprint = ctx_fingerprint;
        self.cached_b_ctx = b_ctx;
        self.cached_l_ctx = l_ctx;
        Ok(())
    }

    /// Runs the ControlNet on GPU device pointers (`x_dev` NCHW `[N, C, H, W]`, `hint_dev` NCHW `[N_hint, 3, H*8, W*8]`)
    /// and returns zero-copy device residual pointers ready for `ConvUNetEngine::set_control_residual_slots`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        hint_dev: *const c_void,
        hint_dtype: DType,
        n_hint: usize,
        h_hint: usize,
        w_hint: usize,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        l_ctx: usize,
        ctx_fingerprint: u64,
        y_adm_bf16_dev: *const c_void,
        n: usize,
        h_in: usize,
        w_in: usize,
    ) -> Result<UnetControlResidualSlots> {
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights_vmm.pin()?;
        if h_hint != h_in * 8 || w_hint != w_in * 8 {
            bail!(
                "UnetControlNetEngine: expected 8x spatial hint {}x{}, got {}x{}",
                h_in * 8,
                w_in * 8,
                h_hint,
                w_hint
            );
        }
        if n_hint != n && n_hint != 1 {
            bail!("UnetControlNetEngine: n_hint ({n_hint}) must equal n ({n}) or 1");
        }
        self.ensure_hoisted_context_kv(context_bf16_dev, b_ctx, l_ctx, ctx_fingerprint)?;

        let align = |x: usize| (x + 255) & !255;
        let hw0 = h_in * w_in;
        let n_t = timesteps_host.len().max(1);

        let mut res_cursor = 0usize;
        let mut out_res_offs = Vec::with_capacity(self.zero_convs.len());
        let mut out_shapes = Vec::with_capacity(self.zero_convs.len());
        let mut sim_h = h_in;
        let mut sim_w = w_in;
        let mut max_feat_bytes = align(n * h_hint * w_hint * 32 * 2);
        let mut max_im2col_bytes =
            align((n_hint * h_hint * w_hint * 9 * 16 * 2).min(IM2COL_TILE_CAP_BYTES + 4096));
        let mut max_ff_proj_bytes = 4096usize;
        let mut max_geglu_bytes = 4096usize;

        for (hc, _, _) in &self.hint_convs {
            let hw_h = h_hint * w_hint;
            max_feat_bytes = max_feat_bytes.max(align(n_hint * hw_h * hc.c_out.max(hc.c_in) * 2));
        }

        for (ib, zc) in self.input_blocks.iter().zip(self.zero_convs.iter()) {
            match &ib.kind {
                InputBlockKind::ConvStem(stem, _) => {
                    max_im2col_bytes = max_im2col_bytes.max(align(n * hw0 * 9 * stem.c_in * 2));
                }
                InputBlockKind::DownsampleConv(ds, _) => {
                    let next_h = (sim_h + 1) / 2;
                    let next_w = (sim_w + 1) / 2;
                    max_im2col_bytes =
                        max_im2col_bytes.max(align(n * next_h * next_w * 9 * ds.c_in * 2));
                    sim_h = next_h;
                    sim_w = next_w;
                }
                InputBlockKind::DownsampleAvgPool { .. } => {
                    sim_h /= 2;
                    sim_w /= 2;
                }
                InputBlockKind::Stage {
                    resblock,
                    transformer,
                    ..
                } => {
                    let hw = sim_h * sim_w;
                    let c_max = resblock.c_in.max(resblock.c_out);
                    max_feat_bytes = max_feat_bytes.max(align(n * hw * c_max * 2));
                    max_im2col_bytes = max_im2col_bytes.max(align(n * hw * 9 * c_max * 2));
                    if let Some(tr) = transformer {
                        max_feat_bytes =
                            max_feat_bytes.max(align(n * hw * tr.inner_dim.max(tr.c_in) * 2));
                        for blk in &tr.blocks {
                            max_ff_proj_bytes = max_ff_proj_bytes
                                .max(align(n * hw * (3 * blk.dim).max(2 * blk.ff_dim) * 2));
                            max_geglu_bytes =
                                max_geglu_bytes.max(align(n * hw * blk.dim.max(blk.ff_dim) * 2));
                        }
                    }
                }
            }
            let bytes = align(n * sim_h * sim_w * zc.c_out * 2);
            out_res_offs.push(res_cursor);
            out_shapes.push([n, sim_h, sim_w, zc.c_out]);
            res_cursor += bytes;
            max_feat_bytes = max_feat_bytes.max(bytes);
        }

        let mid_hw = sim_h * sim_w;
        let mid_c = self.middle_block_out.c_out;
        {
            let c1 = self
                .middle_block
                .resblock1
                .c_in
                .max(self.middle_block.resblock1.c_out);
            max_feat_bytes = max_feat_bytes.max(align(n * mid_hw * c1.max(mid_c) * 2));
            max_im2col_bytes = max_im2col_bytes.max(align(n * mid_hw * 9 * c1.max(mid_c) * 2));
            if let Some(tr) = &self.middle_block.transformer {
                for blk in &tr.blocks {
                    max_ff_proj_bytes = max_ff_proj_bytes
                        .max(align(n * mid_hw * (3 * blk.dim).max(2 * blk.ff_dim) * 2));
                    max_geglu_bytes =
                        max_geglu_bytes.max(align(n * mid_hw * blk.dim.max(blk.ff_dim) * 2));
                }
            }
        }
        max_im2col_bytes = max_im2col_bytes.min(align(IM2COL_TILE_CAP_BYTES + 4096));

        let mid_res_off = res_cursor;
        let mid_shape = [n, sim_h, sim_w, mid_c];
        res_cursor += align(n * mid_hw * mid_c * 2);

        if self.residuals_cap < res_cursor {
            self.residuals_vmm = None;
            self.residuals_vmm = Some(VmmAllocation::alloc(&self.backend, res_cursor.max(4096))?);
            self.residuals_cap = res_cursor.max(4096);
        }

        let mut sc_cursor = 0usize;
        let off_in_nhwc = sc_cursor;
        sc_cursor += align(n * hw0 * self.in_channels * 2);
        let off_t_sin = sc_cursor;
        sc_cursor += align(n_t * self.model_channels * 2);
        let off_emb_a = sc_cursor;
        sc_cursor += align(n_t * (self.time_embed_dim * 2) * 2);
        let off_emb_b = sc_cursor;
        sc_cursor += align(n_t * (self.time_embed_dim * 2) * 2);
        let off_guided_hint = sc_cursor;
        sc_cursor += align(n * hw0 * self.model_channels * 2);
        let mut off_work = [0usize; 6];
        for slot in off_work.iter_mut().take(4) {
            *slot = sc_cursor;
            sc_cursor += max_feat_bytes;
        }
        off_work[4] = sc_cursor;
        sc_cursor += max_ff_proj_bytes;
        off_work[5] = sc_cursor;
        sc_cursor += max_geglu_bytes;
        let off_im2col = sc_cursor;
        sc_cursor += max_im2col_bytes;
        let off_union_scratch = sc_cursor;
        sc_cursor += align((n_t.max(n) * 4096 + hw0 * 16) * 2);

        if self.scratch_cap < sc_cursor {
            self.scratch_vmm = None;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, sc_cursor.max(4096))?);
            self.scratch_cap = sc_cursor.max(4096);
        }

        let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let r_base = self.residuals_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let w_base = weights.as_ptr() as *const u8;
        let kv_base = self
            .ctx_kv_vmm
            .as_ref()
            .map(|v| v.as_ptr() as *const u8)
            .unwrap_or(std::ptr::null());
        let stream = self.backend.compute_stream();
        let backend = &self.backend;

        let t_sin_host = build_unet_timestep_embedding_bf16(timesteps_host, self.model_channels);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_t_sin,
            bytemuck::cast_slice(&t_sin_host),
            stream,
        )?;

        if x_dev.is_null() {
            dinkster_hal::memset_async(
                s_base.add(off_in_nhwc) as *mut c_void,
                0,
                n * hw0 * self.in_channels * 2,
                stream,
            )?;
        } else {
            let in_code = match x_dtype {
                DType::BF16 => 1,
                DType::F16 => 2,
                _ => 0,
            };
            dk_nchw_to_nhwc_bf16(
                x_dev,
                s_base.add(off_in_nhwc) as *mut c_void,
                n as i32,
                self.in_channels as i32,
                hw0 as i32,
                in_code,
                stream,
            );
        }

        let work0 = s_base.add(off_work[0]) as *mut c_void;
        let work1 = s_base.add(off_work[1]) as *mut c_void;
        let work2 = s_base.add(off_work[2]) as *mut c_void;
        let work3 = s_base.add(off_work[3]) as *mut c_void;
        let work4 = s_base.add(off_work[4]) as *mut c_void;
        let work5 = s_base.add(off_work[5]) as *mut c_void;
        let im2col = s_base.add(off_im2col) as *mut c_void;
        let emb_a = s_base.add(off_emb_a) as *mut c_void;
        let emb_b = s_base.add(off_emb_b) as *mut c_void;

        // 1. `input_hint_block`: NCHW hint -> NHWC `work0`, then 8 Conv2d (+ SiLU) -> `guided_hint` `[n, h_in, w_in, model_channels]`
        let hint_code = match hint_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_nchw_to_nhwc_bf16(
            hint_dev,
            work0,
            n_hint as i32,
            self.hint_channels as i32,
            (h_hint * w_hint) as i32,
            hint_code,
            stream,
        );
        let mut h_cur = h_hint;
        let mut w_cur = w_hint;
        let mut hint_cur = work0;
        let mut hint_alt = work1;
        for (idx, (hc, stride, apply_silu)) in self.hint_convs.iter().enumerate() {
            let next_h = if *stride == 2 { (h_cur + 1) / 2 } else { h_cur };
            let next_w = if *stride == 2 { (w_cur + 1) / 2 } else { w_cur };
            let dst = if idx + 1 == self.hint_convs.len() && n_hint == n {
                s_base.add(off_guided_hint) as *mut c_void
            } else {
                hint_alt
            };
            exec_conv2d_nhwc_bf16(
                backend,
                hc,
                w_base,
                hint_cur,
                im2col,
                dst,
                std::ptr::null(),
                0.0,
                n_hint,
                h_cur,
                w_cur,
                next_h,
                next_w,
                *stride,
                *stride,
                1,
                1,
            )?;
            if *apply_silu {
                dk_silu_bf16(
                    dst,
                    dst,
                    (n_hint * next_h * next_w * hc.c_out) as i64,
                    stream,
                );
            }
            h_cur = next_h;
            w_cur = next_w;
            if idx + 1 < self.hint_convs.len() {
                std::mem::swap(&mut hint_cur, &mut hint_alt);
            } else if n_hint == 1 && n > 1 {
                let single_bytes = hw0 * self.model_channels * 2;
                for bi in 0..n {
                    dinkster_hal::d2d_copy_async(
                        s_base.add(off_guided_hint + bi * single_bytes) as *mut c_void,
                        dst,
                        single_bytes,
                        stream,
                    )?;
                }
            }
        }

        // Optional `SDXL ControlNet-Union / ProMax` `union_controlnet_merge` (`cldm.py:353-379`):
        if let (Some(uspec), Some(ct)) = (&self.union_spec, self.union_control_type) {
            if ct >= uspec.num_control_type {
                bail!(
                    "ControlNet-Union control_type={ct} out of range (num_control_type={})",
                    uspec.num_control_type
                );
            }
            let ch = self.model_channels; // 320
            let hw_pad = (hw0 + 7) & !7;
            // Convert `guided_hint [n, hw0, 320]` NHWC -> `work2 [n, 320, hw0]` NCHW BF16,
            // then spatial mean via `ones [1, hw_pad] * guided_nchw [320, hw_pad]^T * (1/hw0)` + `task_embedding[ct]`.
            let ones_bf16 = vec![bf16::from_f32(1.0); hw_pad];
            let mut task_bf16 = Vec::with_capacity(n * ch);
            for _ in 0..n {
                for &tv in &uspec.task_embeddings_f32[ct] {
                    task_bf16.push(bf16::from_f32(tv));
                }
            }
            let u_ones_off = off_union_scratch;
            let u_feat_off = u_ones_off + align(hw_pad * 2);
            let u_tmp1_off = u_feat_off + align(n * ch * 2);
            let u_tmp2_off = u_tmp1_off + align(n * ch * 4 * 2);
            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                u_ones_off,
                bytemuck::cast_slice(&ones_bf16),
                stream,
            )?;
            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                u_feat_off,
                bytemuck::cast_slice(&task_bf16),
                stream,
            )?;
            dk_nhwc_bf16_to_nchw(
                s_base.add(off_guided_hint) as *const c_void,
                work2,
                n as i32,
                ch as i32,
                hw0 as i32,
                1,
                stream,
            );
            let inv_hw = 1.0f32 / (hw0 as f32);
            for bi in 0..n {
                let src_nchw_bi = (work2 as *mut u8).add(bi * ch * hw0 * 2);
                let b_mat_ptr = if hw_pad == hw0 {
                    src_nchw_bi as *const c_void
                } else {
                    dinkster_hal::memset_async(work3, 0, ch * hw_pad * 2, stream)?;
                    dk_copy_2d_strided_bf16(
                        src_nchw_bi as *const c_void,
                        (ch * hw0) as i64,
                        hw0 as i64,
                        work3,
                        (ch * hw_pad) as i64,
                        hw_pad as i64,
                        1,
                        ch as i32,
                        hw0 as i32,
                        stream,
                    );
                    work3 as *const c_void
                };
                // `feat_seq[bi] = inv_hw * mean_hw(guided_hint[bi]) + 1.0 * task_embedding[ct]`
                backend.gemm_float_raw(
                    s_base.add(u_ones_off) as *const c_void,
                    b_mat_ptr,
                    std::ptr::null(),
                    s_base.add(u_feat_off + bi * ch * 2) as *mut c_void,
                    1,
                    ch,
                    hw_pad,
                    DType::BF16,
                    inv_hw,
                    1.0,
                )?;
            }
            let u_feat = s_base.add(u_feat_off) as *mut c_void;
            let u_tmp1 = s_base.add(u_tmp1_off) as *mut c_void;
            let u_tmp2 = s_base.add(u_tmp2_off) as *mut c_void;
            // `ResBlockUnionControlnet` on 1-token sequence `[n, 1, 320]`:
            // 1) `x = x + out_proj(V(in_proj(ln_1(x))))` (for 1 token, softmax attention weight == 1.0 -> `attn(x) == out_proj(V)`)
            exec_layernorm_bf16(backend, &uspec.tr_ln1, w_base, u_feat, u_tmp1, n);
            exec_dense_mat_bf16(
                backend,
                &uspec.tr_in_proj,
                w_base,
                u_tmp1,
                u_tmp2,
                std::ptr::null(),
                0.0,
                n,
            )?;
            // Extract `V` slice (`[2*ch .. 3*ch]`) from `[n, 3*ch]` into `u_tmp1 [n, ch]`
            dinkster_kernels::dk_copy_2d_strided_bf16(
                (u_tmp2 as *const u8).add(2 * ch * 2) as *const c_void,
                (3 * ch) as i64,
                (3 * ch) as i64,
                u_tmp1,
                ch as i64,
                ch as i64,
                n as i32,
                1,
                ch as i32,
                stream,
            );
            exec_dense_mat_bf16(
                backend,
                &uspec.tr_out_proj,
                w_base,
                u_tmp1,
                u_feat,
                u_feat,
                1.0,
                n,
            )?;
            // 2) `x = x + c_proj(QuickGELU(c_fc(ln_2(x))))` where `QuickGELU(z) == SiLU(1.702 * z) / 1.702`.
            exec_layernorm_bf16(backend, &uspec.tr_ln2, w_base, u_feat, u_tmp1, n);
            exec_dense_mat_bf16(
                backend,
                &uspec.tr_mlp_fc,
                w_base,
                u_tmp1,
                u_tmp2,
                std::ptr::null(),
                0.0,
                n,
            )?;
            let mlp_elems = (n * uspec.tr_mlp_fc.out_features) as i64;
            dk_scale_bf16(u_tmp2, 1.702, mlp_elems, stream);
            dk_silu_bf16(u_tmp2, u_tmp2, mlp_elems, stream);
            dk_scale_bf16(u_tmp2, 1.0f32 / 1.702f32, mlp_elems, stream);
            exec_dense_mat_bf16(
                backend,
                &uspec.tr_mlp_proj,
                w_base,
                u_tmp2,
                u_feat,
                u_feat,
                1.0,
                n,
            )?;
            // 3) `alpha = spatial_ch_projs(x) [n, 320]`, broadcast-add across `(h_in, w_in)` of `guided_hint`.
            exec_dense_mat_bf16(
                backend,
                &uspec.spatial_ch_projs,
                w_base,
                u_feat,
                u_tmp1,
                std::ptr::null(),
                0.0,
                n,
            )?;
            dk_add_emb_nhwc_bf16(
                s_base.add(off_guided_hint) as *mut c_void,
                u_tmp1 as *const c_void,
                n as i32,
                n as i32,
                hw0 as i32,
                ch as i32,
                0,
                stream,
            );
        }

        // 2. Timestep (+ optional Union `control_add_embedding` + optional SDXL `label_emb`) -> `silu_emb`
        exec_dense_mat_bf16(
            backend,
            &self.time_embed_0,
            w_base,
            s_base.add(off_t_sin) as *const c_void,
            emb_a,
            std::ptr::null(),
            0.0,
            n_t,
        )?;
        dk_silu_bf16(emb_a, emb_a, (n_t * self.time_embed_dim) as i64, stream);
        exec_dense_mat_bf16(
            backend,
            &self.time_embed_2,
            w_base,
            emb_a,
            emb_b,
            std::ptr::null(),
            0.0,
            n_t,
        )?;
        if let Some(uspec) = &self.union_spec {
            // `cldm.py:343-346,403`: `c_type` one-hot (or all-zeros when untyped) -> `timestep_embedding(c_type, 256)` -> `linear_1 -> SiLU -> linear_2` added to `emb`.
            let mut c_type = vec![0.0f32; uspec.num_control_type];
            if let Some(ct) = self.union_control_type {
                if ct < c_type.len() {
                    c_type[ct] = 1.0;
                }
            }
            let c_sin_1 = build_unet_timestep_embedding_bf16(&c_type, uspec.add_in_dim);
            let mut c_sin_nt = Vec::with_capacity(n_t * c_sin_1.len());
            for _ in 0..n_t {
                c_sin_nt.extend_from_slice(&c_sin_1);
            }
            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                off_union_scratch,
                bytemuck::cast_slice(&c_sin_nt),
                stream,
            )?;
            exec_dense_mat_bf16(
                backend,
                &uspec.control_add_1,
                w_base,
                s_base.add(off_union_scratch) as *const c_void,
                emb_a,
                std::ptr::null(),
                0.0,
                n_t,
            )?;
            dk_silu_bf16(emb_a, emb_a, (n_t * self.time_embed_dim) as i64, stream);
            exec_dense_mat_bf16(
                backend,
                &uspec.control_add_2,
                w_base,
                emb_a,
                emb_b,
                emb_b,
                1.0,
                n_t,
            )?;
        }
        if let (Some(l0), Some(l2)) = (&self.label_emb_0, &self.label_emb_2) {
            if !y_adm_bf16_dev.is_null() {
                exec_dense_mat_bf16(
                    backend,
                    l0,
                    w_base,
                    y_adm_bf16_dev,
                    emb_a,
                    std::ptr::null(),
                    0.0,
                    n_t,
                )?;
                dk_silu_bf16(emb_a, emb_a, (n_t * self.time_embed_dim) as i64, stream);
                exec_dense_mat_bf16(backend, l2, w_base, emb_a, emb_b, emb_b, 1.0, n_t)?;
            }
        }
        dk_silu_bf16(emb_b, emb_a, (n_t * self.time_embed_dim) as i64, stream);
        let silu_emb = emb_a as *const c_void;

        // 3. `input_blocks` + `guided_hint` (at `id == 0`) + `zero_convs[id]` -> `residuals_vmm[out_res_offs[id]]`
        let mut feat_cur = work0;
        let mut feat_alt = work1;
        let mut cur_h = h_in;
        let mut cur_w = w_in;
        for (id, (ib, zc)) in self
            .input_blocks
            .iter()
            .zip(self.zero_convs.iter())
            .enumerate()
        {
            let src_ptr = if id == 0 {
                s_base.add(off_in_nhwc) as *const c_void
            } else {
                feat_cur as *const c_void
            };
            match &ib.kind {
                InputBlockKind::ConvStem(stem, _) => {
                    exec_conv2d_nhwc_bf16(
                        backend,
                        stem,
                        w_base,
                        src_ptr,
                        im2col,
                        feat_cur,
                        s_base.add(off_guided_hint) as *const c_void,
                        1.0,
                        n,
                        cur_h,
                        cur_w,
                        cur_h,
                        cur_w,
                        1,
                        1,
                        1,
                        1,
                    )?;
                }
                InputBlockKind::DownsampleConv(ds_conv, _) => {
                    let next_h = (cur_h + 1) / 2;
                    let next_w = (cur_w + 1) / 2;
                    exec_conv2d_nhwc_bf16(
                        backend,
                        ds_conv,
                        w_base,
                        src_ptr,
                        im2col,
                        feat_alt,
                        std::ptr::null(),
                        0.0,
                        n,
                        cur_h,
                        cur_w,
                        next_h,
                        next_w,
                        2,
                        2,
                        1,
                        1,
                    )?;
                    std::mem::swap(&mut feat_cur, &mut feat_alt);
                    cur_h = next_h;
                    cur_w = next_w;
                }
                InputBlockKind::DownsampleAvgPool { channels } => {
                    dk_avgpool2x_nhwc_bf16(
                        src_ptr,
                        feat_alt,
                        n as i32,
                        cur_h as i32,
                        cur_w as i32,
                        *channels as i32,
                        stream,
                    );
                    std::mem::swap(&mut feat_cur, &mut feat_alt);
                    cur_h /= 2;
                    cur_w /= 2;
                }
                InputBlockKind::Stage {
                    resblock,
                    transformer,
                    ..
                } => {
                    ConvUNetEngine::exec_unet_resblock(
                        backend,
                        resblock,
                        w_base,
                        src_ptr,
                        silu_emb,
                        n_t,
                        emb_b,
                        work2,
                        work3,
                        im2col,
                        feat_alt,
                        n,
                        cur_h,
                        cur_w,
                        n,
                        None,
                        std::ptr::null_mut(),
                    )?;
                    std::mem::swap(&mut feat_cur, &mut feat_alt);
                    if let Some(tr) = transformer {
                        ConvUNetEngine::exec_spatial_transformer(
                            backend,
                            tr,
                            &mut |_| Ok(w_base),
                            kv_base,
                            &self.ctx_kv_offsets,
                            std::ptr::null(),
                            b_ctx,
                            l_ctx,
                            feat_cur,
                            work2,
                            work3,
                            work4,
                            work5,
                            feat_alt,
                            n,
                            cur_h,
                            cur_w,
                            n,
                            1,
                            None,
                            std::ptr::null_mut(),
                            &[],
                            None,
                        )?;
                        std::mem::swap(&mut feat_cur, &mut feat_alt);
                    }
                }
            }

            let zc_dst = r_base.add(out_res_offs[id]) as *mut c_void;
            exec_conv2d_nhwc_bf16(
                backend,
                zc,
                w_base,
                feat_cur,
                std::ptr::null_mut(),
                zc_dst,
                std::ptr::null(),
                0.0,
                n,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                0,
                0,
            )?;
        }

        // 4. `middle_block` + `middle_block_out` -> `r_base + mid_res_off`
        ConvUNetEngine::exec_unet_resblock(
            backend,
            &self.middle_block.resblock1,
            w_base,
            feat_cur,
            silu_emb,
            n_t,
            emb_b,
            work2,
            work3,
            im2col,
            feat_alt,
            n,
            cur_h,
            cur_w,
            n,
            None,
            std::ptr::null_mut(),
        )?;
        std::mem::swap(&mut feat_cur, &mut feat_alt);
        if let Some(tr) = &self.middle_block.transformer {
            ConvUNetEngine::exec_spatial_transformer(
                backend,
                tr,
                &mut |_| Ok(w_base),
                kv_base,
                &self.ctx_kv_offsets,
                std::ptr::null(),
                b_ctx,
                l_ctx,
                feat_cur,
                work2,
                work3,
                work4,
                work5,
                feat_alt,
                n,
                cur_h,
                cur_w,
                n,
                1,
                None,
                std::ptr::null_mut(),
                &[],
                None,
            )?;
            std::mem::swap(&mut feat_cur, &mut feat_alt);
        }
        if let Some(rb2) = &self.middle_block.resblock2 {
            ConvUNetEngine::exec_unet_resblock(
                backend,
                rb2,
                w_base,
                feat_cur,
                silu_emb,
                n_t,
                emb_b,
                work2,
                work3,
                im2col,
                feat_alt,
                n,
                cur_h,
                cur_w,
                n,
                None,
                std::ptr::null_mut(),
            )?;
            std::mem::swap(&mut feat_cur, &mut feat_alt);
        }
        let mid_dst = r_base.add(mid_res_off) as *mut c_void;
        exec_conv2d_nhwc_bf16(
            backend,
            &self.middle_block_out,
            w_base,
            feat_cur,
            std::ptr::null_mut(),
            mid_dst,
            std::ptr::null(),
            0.0,
            n,
            cur_h,
            cur_w,
            cur_h,
            cur_w,
            1,
            1,
            0,
            0,
        )?;

        let output_bf16_ptrs = out_res_offs
            .iter()
            .map(|&off| r_base.add(off) as *const c_void)
            .collect();
        Ok(UnetControlResidualSlots {
            middle_bf16_ptr: mid_dst as *const c_void,
            middle_shape_nhwc: mid_shape,
            output_bf16_ptrs,
            output_shapes_nhwc: out_shapes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_and_run_unet_host_f32(
        &mut self,
        unet: &mut ConvUNetEngine,
        strength: f32,
        x_nchw_f32: &[f32],
        hint_nchw_f32: &[f32],
        n_hint: usize,
        timesteps: &[f32],
        context_f32: &[f32],
        b_ctx: usize,
        l_ctx: usize,
        y_adm_f32: Option<&[f32]>,
        n: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>> {
        let stream = self.backend.compute_stream();
        let x_vmm = VmmAllocation::alloc(&self.backend, (x_nchw_f32.len() * 4).max(4096))?;
        x_vmm.copy_from_host_async(0, bytemuck::cast_slice(x_nchw_f32), stream)?;
        let h_vmm = VmmAllocation::alloc(&self.backend, (hint_nchw_f32.len() * 4).max(4096))?;
        h_vmm.copy_from_host_async(0, bytemuck::cast_slice(hint_nchw_f32), stream)?;

        let mut ctx_bf16 = vec![0u8; context_f32.len() * 2];
        for (dc, &fv) in ctx_bf16.chunks_exact_mut(2).zip(context_f32.iter()) {
            dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
        }
        let ctx_vmm = VmmAllocation::alloc(&self.backend, ctx_bf16.len().max(4096))?;
        ctx_vmm.copy_from_host_async(0, &ctx_bf16, stream)?;

        let y_vmm_opt = if let Some(yf) = y_adm_f32 {
            let mut yb = vec![0u8; yf.len() * 2];
            for (dc, &fv) in yb.chunks_exact_mut(2).zip(yf.iter()) {
                dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
            }
            let yv = VmmAllocation::alloc(&self.backend, yb.len().max(4096))?;
            yv.copy_from_host_async(0, &yb, stream)?;
            Some(yv)
        } else {
            None
        };
        let y_ptr = y_vmm_opt
            .as_ref()
            .map(|v| v.ptr_offset(0) as *const c_void)
            .unwrap_or(std::ptr::null());

        let out_elems = n * unet.out_channels() * h * w;
        let out_vmm = VmmAllocation::alloc(&self.backend, (out_elems * 4).max(4096))?;

        unsafe {
            let slots = self.forward_device(
                x_vmm.ptr_offset(0),
                DType::F32,
                h_vmm.ptr_offset(0),
                DType::F32,
                n_hint,
                h * 8,
                w * 8,
                timesteps,
                ctx_vmm.ptr_offset(0),
                b_ctx,
                l_ctx,
                0,
                y_ptr,
                n,
                h,
                w,
            )?;
            let (mid_slot, out_slots) = slots.to_engine_slots(strength);
            unet.set_control_residual_slots(mid_slot, &out_slots);
            let run_res = unet.forward_device(
                x_vmm.ptr_offset(0),
                DType::F32,
                timesteps,
                ctx_vmm.ptr_offset(0),
                b_ctx,
                l_ctx,
                0,
                y_ptr,
                out_vmm.ptr_offset(0),
                DType::F32,
                n,
                h,
                w,
            );
            unet.clear_control_residual_slots();
            run_res?;
        }

        let mut out = vec![0.0f32; out_elems];
        out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut(&mut out), stream)?;
        self.backend.sync_compute()?;
        Ok(out)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "unet_controlnet",
            self.weights_vmm.len_bytes(),
            scratch_estimate_bytes.max(self.scratch_cap + self.residuals_cap),
            Vec::new(),
        )
    }
}

impl ParkableStage for UnetControlNetEngine {
    fn stage_name(&self) -> &str {
        "unet_controlnet"
    }

    fn is_parked(&self) -> bool {
        self.weights_vmm.is_unmapped()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        let mut freed = 0usize;
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        if let Some(v) = self.residuals_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.residuals_cap = 0;
        if let Some(v) = self.ctx_kv_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.ctx_kv_cap = 0;
        self.cached_ctx_fingerprint = 0;
        freed += self.weights_vmm.park()?;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        self.weights_vmm.resume()
    }
}
