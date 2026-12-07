//! Unified Convolutional UNet Engine (`ConvUNetEngine`: `SD1.5`, `SD2.x`, `SDXL`, `SDXL-Refiner`)
//! with Native `AnimateDiff-Evolved` Motion Modules (`v1`/`v2`/`v3`/`SDXL`/`HotshotXL`/`AnimateLCM`)
//! and Sliding Temporal Context Windows (`UniformLooped`, `UniformStandard`, `StaticStandard`, `Batched`).
//!
//! Features:
//! - Transparent `.safetensors`, `.ckpt`, `.pt`, and `.pth` weights-only loading via `SafetensorsFile`.
//! - Pure NHWC `BF16` spatial/sequence layout (zero `NCHW <-> sequence` transposes at `SpatialTransformer` boundaries!).
//! - Vectorized `uint4` `3x3` `im2col` + `cuBLASLt` Tensor-Core GEMMs and `CuTe FlashAttention-2` across all
//!   head dimensions (`40`, `64`, `80`, `160`) with `gridDim.y`-safe batch chunking.
//! - Static cross-attention `K_ctx, V_ctx` hoisting across all denoising steps (eliminating 140 context GEMMs/step on SDXL!)
//!   plus zero-copy `k_stride_b = 0` frame broadcasting for multi-frame `AnimateDiff`.
//! - Single Whole-UNet (+ `AnimateDiff`!) `CudaGraph` capture & replay once warmed for a geometry.

use crate::autoencoder_kl::{
    exec_conv2d_nhwc_bf16, exec_groupnorm_nhwc_bf16, pack_conv2d_nhwc_bf16, pack_groupnorm_f32,
    Conv2dNhwcSpec, GroupNormSpec, IM2COL_TILE_CAP_BYTES,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, CudaGraph, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_ad_bfsc_to_bsfc_pe_bf16, dk_ad_bsfc_to_bfsc_bf16, dk_ad_finalize_window_bf16,
    dk_ad_gather_window_bf16, dk_ad_scatter_add_window_f32, dk_add_emb_nhwc_bf16,
    dk_add_inplace_bf16, dk_avgpool2x_nhwc_bf16, dk_bias_add_residual_bf16,
    dk_concat_last_dim_bf16, dk_fa2_fwd, dk_geglu_bf16, dk_layernorm_adaln_bf16,
    dk_nchw_to_nhwc_bf16, dk_nhwc_bf16_to_nchw, dk_scale_bf16, dk_silu_bf16,
    dk_upsample2x_nearest_nhwc_bf16, flash_attn_bf16_checked,
};
use dinkster_nn::{par_copy_bytes, BlobBuilder, BlobSink};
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

#[derive(Debug, Clone)]
struct DenseMatSpec {
    in_features: usize,
    out_features: usize,
    w_bf16_off: usize,
    bias_f32_off: Option<usize>,
}

#[derive(Debug, Clone)]
struct LayerNormBf16Spec {
    dim: usize,
    eps: f32,
    w_bf16_off: usize,
    b_bf16_off: Option<usize>,
}

#[derive(Debug, Clone)]
struct UnetResBlockSpec {
    c_in: usize,
    c_out: usize,
    use_scale_shift_norm: bool,
    in_norm: GroupNormSpec,
    in_conv: Conv2dNhwcSpec,
    emb_proj: DenseMatSpec,
    out_norm: GroupNormSpec,
    out_conv: Conv2dNhwcSpec,
    skip_conv: Option<Conv2dNhwcSpec>,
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
    norm1: LayerNormBf16Spec,
    attn1_qkv: DenseMatSpec,
    attn1_out: DenseMatSpec,
    norm2: LayerNormBf16Spec,
    attn2_q: DenseMatSpec,
    attn2_k: DenseMatSpec,
    attn2_v: DenseMatSpec,
    attn2_out: DenseMatSpec,
    norm3: LayerNormBf16Spec,
    ff_proj: DenseMatSpec,
    ff_out: DenseMatSpec,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct SpatialTransformerSpec {
    c_in: usize,
    inner_dim: usize,
    norm: GroupNormSpec,
    proj_in: Conv2dNhwcSpec,
    blocks: Vec<BasicTransformerBlockSpec>,
    proj_out: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum InputBlockKind {
    ConvStem(Conv2dNhwcSpec),
    DownsampleConv(Conv2dNhwcSpec),
    DownsampleAvgPool { channels: usize },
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
    upsample: Option<Option<Conv2dNhwcSpec>>, // Some(Some(conv)) = Upsample+conv, Some(None) = Upsample nearest only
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
    weights_vmm: VmmAllocation,
    modules: Vec<TemporalModuleSpec>, // indexed by `ad_slot`
    step_counter: usize,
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
}

// ============================================================================
// Packing & Helper Functions
// ============================================================================

fn pack_dense_mat(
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
    st.write_bf16_into(&w_key, dst)?;
    let b_key = format!("{prefix}.bias");
    let bias_f32_off = if st.contains(&b_key) {
        Some(builder.push_pod(&st.read_f32_vec(&b_key)?))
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

fn pack_fused_qkv_mat(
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
    st.write_bf16_into(&q_key, &mut dst[..ql])?;
    st.write_bf16_into(&k_key, &mut dst[ql..ql + kl])?;
    st.write_bf16_into(&v_key, &mut dst[ql + kl..])?;

    let has_bq = st.contains(&format!("{q_pfx}.bias"));
    let has_bk = st.contains(&format!("{k_pfx}.bias"));
    let has_bv = st.contains(&format!("{v_pfx}.bias"));
    let bias_f32_off = if has_bq || has_bk || has_bv {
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
        Some(builder.push_pod(&b_all))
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

fn pack_layernorm_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    eps: f32,
    builder: &mut impl BlobSink,
) -> Result<LayerNormBf16Spec> {
    let w_key = format!("{prefix}.weight");
    let dim = st.meta(&w_key)?.shape[0];
    let w_bf16_off = builder.push_aligned(&st.read_bf16_bytes(&w_key)?);
    let b_key = format!("{prefix}.bias");
    let b_bf16_off = if st.contains(&b_key) {
        Some(builder.push_aligned(&st.read_bf16_bytes(&b_key)?))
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
    let emb_proj = pack_dense_mat(st, &format!("{prefix}.emb_layers.1"), builder)?;
    let out_norm = pack_groupnorm_f32(
        st,
        &format!("{prefix}.out_layers.0"),
        UNET_GN_GROUPS,
        RESBLOCK_GN_EPS,
        builder,
    )?;
    let out_conv = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.out_layers.3"), builder)?;
    let skip_conv = if st.contains(&format!("{prefix}.skip_connection.weight")) {
        Some(pack_conv2d_nhwc_bf16(
            st,
            &format!("{prefix}.skip_connection"),
            builder,
        )?)
    } else {
        None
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
        emb_proj,
        out_norm,
        out_conv,
        skip_conv,
    })
}

fn pack_spatial_transformer(
    st: &SafetensorsFile,
    prefix: &str,
    ctx_kv_counter: &mut usize,
    max_context_dim: &mut usize,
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
    let c_in = proj_in.c_in;
    let inner_dim = proj_in.c_out;

    // ComfyUI head rule (`model_detection.py` / `supported_models.py`):
    // - SD1.5 (`use_linear_in_transformer == false`): `num_heads = 8`, `head_dim = inner_dim / 8` (`40, 80, 160`)
    // - SD2.x & SDXL (`use_linear_in_transformer == true`): `head_dim = 64`, `num_heads = inner_dim / 64` (`5, 10, 20`)
    let (heads, head_dim) = if use_linear_in_transformer && inner_dim % 64 == 0 {
        (inner_dim / 64, 64)
    } else {
        (8, inner_dim / 8)
    };

    let mut blocks = Vec::new();
    let mut bi = 0usize;
    while st.contains(&format!("{prefix}.transformer_blocks.{bi}.attn1.to_q.weight")) {
        let bpfx = format!("{prefix}.transformer_blocks.{bi}");
        let norm1 = pack_layernorm_bf16(st, &format!("{bpfx}.norm1"), LAYERNORM_EPS, builder)?;
        let attn1_qkv = pack_fused_qkv_mat(
            st,
            &format!("{bpfx}.attn1.to_q"),
            &format!("{bpfx}.attn1.to_k"),
            &format!("{bpfx}.attn1.to_v"),
            builder,
        )?;
        let attn1_out = pack_dense_mat(st, &format!("{bpfx}.attn1.to_out.0"), builder)?;
        let norm2 = pack_layernorm_bf16(st, &format!("{bpfx}.norm2"), LAYERNORM_EPS, builder)?;
        let attn2_q = pack_dense_mat(st, &format!("{bpfx}.attn2.to_q"), builder)?;
        let attn2_k = pack_dense_mat(st, &format!("{bpfx}.attn2.to_k"), builder)?;
        let attn2_v = pack_dense_mat(st, &format!("{bpfx}.attn2.to_v"), builder)?;
        let attn2_out = pack_dense_mat(st, &format!("{bpfx}.attn2.to_out.0"), builder)?;
        let norm3 = pack_layernorm_bf16(st, &format!("{bpfx}.norm3"), LAYERNORM_EPS, builder)?;
        let ff_proj = pack_dense_mat(st, &format!("{bpfx}.ff.net.0.proj"), builder)?;
        let ff_out = pack_dense_mat(st, &format!("{bpfx}.ff.net.2"), builder)?;

        let context_dim = attn2_k.in_features;
        *max_context_dim = (*max_context_dim).max(context_dim);
        let ctx_kv_slot = *ctx_kv_counter;
        *ctx_kv_counter += 1;

        blocks.push(BasicTransformerBlockSpec {
            dim: inner_dim,
            heads,
            head_dim,
            ff_dim: ff_out.in_features,
            context_dim,
            ctx_kv_slot,
            norm1,
            attn1_qkv,
            attn1_out,
            norm2,
            attn2_q,
            attn2_k,
            attn2_v,
            attn2_out,
            norm3,
            ff_proj,
            ff_out,
        });
        bi += 1;
    }

    let proj_out = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.proj_out"), builder)?;
    Ok(SpatialTransformerSpec {
        c_in,
        inner_dim,
        norm,
        proj_in,
        blocks,
        proj_out,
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
unsafe fn exec_dense_mat_bf16(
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

unsafe fn exec_layernorm_bf16(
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
// AnimateDiff-Evolved Sliding Window Generators (`animatediff/context.py`)
// ============================================================================

#[inline]
fn ordered_halving(step: usize) -> f64 {
    ((step as u64).reverse_bits() as f64) / 18446744073709551616.0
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
    let start_val = window[0];
    for v in window.iter_mut() {
        *v = ((*v + num_frames) - (start_val % num_frames)) % num_frames;
    }
    let end_val = *window.last().unwrap();
    let end_delta = num_frames - end_val - 1;
    for v in window.iter_mut() {
        *v += end_delta;
    }
}

pub fn get_animatediff_context_windows(
    num_frames: usize,
    opts: &AnimateDiffContextOptions,
    step: usize,
) -> Vec<Vec<usize>> {
    if opts.context_length == 0 || num_frames <= opts.context_length {
        return vec![(0..num_frames).collect()];
    }
    match opts.schedule {
        AnimateDiffSchedule::Batched => {
            let mut windows = Vec::new();
            let mut start = 0usize;
            while start < num_frames {
                let end = (start + opts.context_length).min(num_frames);
                windows.push((start..end).collect());
                start += opts.context_length;
            }
            windows
        }
        AnimateDiffSchedule::StaticStandard => {
            let mut windows = Vec::new();
            let delta = opts.context_length.saturating_sub(opts.context_overlap).max(1);
            let mut start = 0usize;
            while start < num_frames {
                let ending = start + opts.context_length;
                if ending >= num_frames {
                    let final_start = num_frames - opts.context_length;
                    windows.push((final_start..final_start + opts.context_length).collect());
                    break;
                }
                windows.push((start..ending).collect());
                start += delta;
            }
            windows
        }
        AnimateDiffSchedule::UniformLooped | AnimateDiffSchedule::UniformStandard => {
            let max_stride = ((num_frames as f64 / opts.context_length as f64).log2().ceil() as usize) + 1;
            let context_stride = opts.context_stride.max(1).min(max_stride);
            let halving = ordered_halving(step);
            let is_looped = opts.schedule == AnimateDiffSchedule::UniformLooped;
            let closed = is_looped && opts.closed_loop;
            let mut windows: Vec<Vec<usize>> = Vec::new();

            for s_pow in 0..context_stride {
                let context_step = 1usize << s_pow;
                let pad = ((num_frames as f64) * halving).round() as isize;
                let j_start = ((halving * (context_step as f64)) as isize) + pad;
                let j_end = (num_frames as isize) + pad + if closed { 0 } else { -(opts.context_overlap as isize) };
                let j_step = ((opts.context_length * context_step) as isize - (opts.context_overlap as isize)).max(1);
                let mut j = j_start;
                while j < j_end {
                    let mut win = Vec::with_capacity(opts.context_length);
                    for k in 0..opts.context_length {
                        let idx = (j + (k * context_step) as isize).rem_euclid(num_frames as isize) as usize;
                        win.push(idx);
                    }
                    windows.push(win);
                    j += j_step;
                }
            }

            if !is_looped {
                let mut win_i = 0usize;
                let mut delete_idxs = Vec::new();
                while win_i < windows.len() {
                    if let Some(roll_idx) = does_window_roll_over(&windows[win_i], num_frames) {
                        let roll_val = windows[win_i][roll_idx];
                        shift_window_to_end(&mut windows[win_i], num_frames);
                        let next_i = (win_i + 1) % windows.len();
                        if !windows[next_i].contains(&roll_val) && roll_val + opts.context_length <= num_frames {
                            windows.insert(win_i + 1, (roll_val..roll_val + opts.context_length).collect());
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
            }
            if windows.is_empty() {
                windows.push((0..opts.context_length).collect());
            }
            windows
        }
    }
}

pub fn get_animatediff_context_weights(
    length: usize,
    full_length: usize,
    idxs: &[usize],
    opts: &AnimateDiffContextOptions,
) -> Vec<f32> {
    match opts.fuse_method {
        AnimateDiffFuseMethod::Flat => vec![1.0f32; length],
        AnimateDiffFuseMethod::Pyramid => {
            if length % 2 == 0 {
                let half = length / 2;
                let mut w = Vec::with_capacity(length);
                for i in 1..=half {
                    w.push(i as f32);
                }
                for i in (1..=half).rev() {
                    w.push(i as f32);
                }
                w
            } else {
                let half = (length + 1) / 2;
                let mut w = Vec::with_capacity(length);
                for i in 1..half {
                    w.push(i as f32);
                }
                w.push(half as f32);
                for i in (1..half).rev() {
                    w.push(i as f32);
                }
                w
            }
        }
        AnimateDiffFuseMethod::OverlapLinear => {
            let mut w = vec![1.0f32; length];
            let ov = opts.context_overlap.min(length);
            if ov > 1 {
                let min_idx = idxs.iter().copied().min().unwrap_or(0);
                let max_idx = idxs.iter().copied().max().unwrap_or(0);
                if min_idx > 0 {
                    for i in 0..ov {
                        w[i] = 1e-37 + (1.0 - 1e-37) * (i as f32) / ((ov - 1) as f32);
                    }
                }
                if max_idx + 1 < full_length {
                    for i in 0..ov {
                        w[length - ov + i] = 1.0 - (1.0 - 1e-37) * (i as f32) / ((ov - 1) as f32);
                    }
                }
            }
            w
        }
    }
}

// ============================================================================
// ConvUNetEngine
// ============================================================================

pub struct ConvUNetEngine {
    backend: Arc<CudaBackend>,
    weights_vmm: VmmAllocation,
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

    // Scratch & Whole-Model CUDA Graph cache
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    window_vmm: Option<VmmAllocation>,
    window_cap: usize,
    graphs: HashMap<UnetGraphKey, CudaGraph>,
}

impl ConvUNetEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open UNet checkpoint {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_unet_prefix(st)?;
        let mut builder = BlobBuilder::with_capacity(512 << 20);

        let time_embed_0 = pack_dense_mat(st, &format!("{pfx}time_embed.0"), &mut builder)?;
        let time_embed_2 = pack_dense_mat(st, &format!("{pfx}time_embed.2"), &mut builder)?;
        let model_channels = time_embed_0.in_features;
        let time_embed_dim = time_embed_0.out_features;

        let (adm_in_channels, label_emb_0, label_emb_2) =
            if st.contains(&format!("{pfx}label_emb.0.0.weight")) {
                let l0 = pack_dense_mat(st, &format!("{pfx}label_emb.0.0"), &mut builder)?;
                let l2 = pack_dense_mat(st, &format!("{pfx}label_emb.0.2"), &mut builder)?;
                (Some(l0.in_features), Some(l0), Some(l2))
            } else {
                (None, None, None)
            };

        let mut ctx_kv_counter = 0usize;
        let mut max_context_dim = 768usize;
        let mut max_channel = model_channels;
        let mut max_ff_dim = model_channels * 4;
        let mut ctx_kv_slots = Vec::new();

        let stem = pack_conv2d_nhwc_bf16(st, &format!("{pfx}input_blocks.0.0"), &mut builder)?;
        let in_channels = stem.c_in;
        let mut input_blocks = vec![InputBlockSpec {
            c_out: stem.c_out,
            ds_factor: 1,
            kind: InputBlockKind::ConvStem(stem),
        }];
        let mut cur_ds = 1usize;

        let mut ib_idx = 1usize;
        while st.contains(&format!("{pfx}input_blocks.{ib_idx}.0.in_layers.2.weight"))
            || st.contains(&format!("{pfx}input_blocks.{ib_idx}.0.op.weight"))
        {
            if st.contains(&format!("{pfx}input_blocks.{ib_idx}.0.op.weight")) {
                let ds_conv = pack_conv2d_nhwc_bf16(
                    st,
                    &format!("{pfx}input_blocks.{ib_idx}.0.op"),
                    &mut builder,
                )?;
                let cur_ch = ds_conv.c_out;
                cur_ds *= 2;
                max_channel = max_channel.max(cur_ch);
                input_blocks.push(InputBlockSpec {
                    c_out: cur_ch,
                    ds_factor: cur_ds,
                    kind: InputBlockKind::DownsampleConv(ds_conv),
                });
            } else {
                let rb = pack_unet_resblock(
                    st,
                    &format!("{pfx}input_blocks.{ib_idx}.0"),
                    &mut builder,
                )?;
                let cur_ch = rb.c_out;
                max_channel = max_channel.max(cur_ch);
                let transformer = if st.contains(&format!("{pfx}input_blocks.{ib_idx}.1.norm.weight")) {
                    let st_spec = pack_spatial_transformer(
                        st,
                        &format!("{pfx}input_blocks.{ib_idx}.1"),
                        &mut ctx_kv_counter,
                        &mut max_context_dim,
                        &mut builder,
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
            }
            ib_idx += 1;
        }

        let mid_rb1 = pack_unet_resblock(st, &format!("{pfx}middle_block.0"), &mut builder)?;
        max_channel = max_channel.max(mid_rb1.c_out);
        let (mid_tr, mid_rb2) = if st.contains(&format!("{pfx}middle_block.1.norm.weight")) {
            let st_spec = pack_spatial_transformer(
                st,
                &format!("{pfx}middle_block.1"),
                &mut ctx_kv_counter,
                &mut max_context_dim,
                &mut builder,
            )?;
            for b in &st_spec.blocks {
                ctx_kv_slots.push(b.dim);
                max_ff_dim = max_ff_dim.max(b.ff_dim);
            }
            let rb2 = pack_unet_resblock(st, &format!("{pfx}middle_block.2"), &mut builder)?;
            (Some(st_spec), Some(rb2))
        } else if st.contains(&format!("{pfx}middle_block.1.in_layers.2.weight")) {
            let rb2 = pack_unet_resblock(st, &format!("{pfx}middle_block.1"), &mut builder)?;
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

        let num_in = input_blocks.len();
        let mut output_blocks = Vec::with_capacity(num_in);
        for ob_idx in 0..num_in {
            if !st.contains(&format!("{pfx}output_blocks.{ob_idx}.0.in_layers.2.weight")) {
                break;
            }
            let skip_idx = num_in - 1 - ob_idx;
            let skip_c = input_blocks[skip_idx].c_out;
            let rb = pack_unet_resblock(
                st,
                &format!("{pfx}output_blocks.{ob_idx}.0"),
                &mut builder,
            )?;
            max_channel = max_channel.max(rb.c_in).max(rb.c_out);
            let has_tr = st.contains(&format!("{pfx}output_blocks.{ob_idx}.1.norm.weight"));
            let transformer = if has_tr {
                let st_spec = pack_spatial_transformer(
                    st,
                    &format!("{pfx}output_blocks.{ob_idx}.1"),
                    &mut ctx_kv_counter,
                    &mut max_context_dim,
                    &mut builder,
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
                Some(Some(pack_conv2d_nhwc_bf16(
                    st,
                    &format!("{pfx}output_blocks.{ob_idx}.{up_layer_idx}.conv"),
                    &mut builder,
                )?))
            } else {
                None
            };
            output_blocks.push(OutputBlockSpec {
                skip_idx,
                skip_c,
                c_out: rb.c_out,
                resblock: rb,
                transformer,
                ad_slot: None,
                upsample,
            });
        }

        let out_norm = pack_groupnorm_f32(
            st,
            &format!("{pfx}out.0"),
            UNET_GN_GROUPS,
            RESBLOCK_GN_EPS,
            &mut builder,
        )?;
        let out_conv = pack_conv2d_nhwc_bf16(st, &format!("{pfx}out.2"), &mut builder)?;
        let out_channels = out_conv.c_out;

        // Assign deterministic AnimateDiff injection slot indices matching `AnimateDiffModel._inject`!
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

        let blob_vec = builder.finish_vec();
        let weights_vmm = VmmAllocation::alloc(backend, blob_vec.len())?;
        let chunk_cap = blob_vec.len().min(64 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = backend.compute_stream();
        let mut off = 0usize;
        while off < blob_vec.len() {
            let take = (blob_vec.len() - off).min(chunk_cap);
            par_copy_bytes(&mut pinned.as_mut_slice()[..take], &blob_vec[off..off + take]);
            weights_vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            backend.sync_compute()?;
            off += take;
        }

        Ok(Self {
            backend: Arc::clone(backend),
            weights_vmm,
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
            ctx_kv_vmm: None,
            ctx_kv_cap: 0,
            ctx_kv_offsets: Vec::new(),
            cached_ctx_fingerprint: 0,
            cached_b_ctx: 0,
            cached_l_ctx: 0,
            animatediff: None,
            ad_generation: 0,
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

    pub fn reset_step_state(&mut self) {
        if let Some(ad) = &mut self.animatediff {
            ad.step_counter = 0;
        }
    }

    pub fn detach_animatediff(&mut self) {
        self.animatediff = None;
        self.ad_generation += 1;
        self.graphs.clear();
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
                let ff_proj =
                    pack_dense_mat(&st, &format!("{tbp}.ff.net.0.proj"), builder)?;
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
        let weights_vmm = VmmAllocation::alloc(&self.backend, blob_vec.len())?;
        let chunk_cap = blob_vec.len().min(64 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = self.backend.compute_stream();
        let mut off = 0usize;
        while off < blob_vec.len() {
            let take = (blob_vec.len() - off).min(chunk_cap);
            par_copy_bytes(&mut pinned.as_mut_slice()[..take], &blob_vec[off..off + take]);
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
        self.animatediff = Some(LoadedAnimateDiff {
            info: info.clone(),
            config,
            weights_vmm,
            modules,
            step_counter: 0,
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
            self.window_vmm = None;
            let alloc = VmmAllocation::alloc(&self.backend, aligned)?;
            self.window_cap = aligned;
            self.window_vmm = Some(alloc);
        }
        Ok(self.window_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    /// Projects static cross-attention `K_ctx, V_ctx` across all `BasicTransformerBlock`s whenever `context` changes!
    unsafe fn ensure_hoisted_context_kv(
        &mut self,
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        l_ctx: usize,
        ctx_fingerprint: u64,
    ) -> Result<()> {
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
            self.graphs.clear();
            self.ctx_kv_vmm = None;
            self.ctx_kv_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.ctx_kv_cap = needed;
        }

        let kv_base = self.ctx_kv_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let w_base = self.weights_vmm.as_ptr() as *const u8;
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
        for ob in &self.output_blocks {
            if let Some(tr) = &ob.transformer {
                project_st(tr)?;
            }
        }

        self.ctx_kv_offsets = offsets;
        self.cached_ctx_fingerprint = ctx_fingerprint;
        self.cached_b_ctx = b_ctx;
        self.cached_l_ctx = l_ctx;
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
    ) -> Result<()> {
        let hw = h * w;
        let stream = backend.compute_stream();

        exec_groupnorm_nhwc_bf16(backend, &rb.in_norm, w_base, x_in, tmp1, n, hw, true);
        exec_conv2d_nhwc_bf16(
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
            exec_conv2d_nhwc_bf16(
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
            )?;
            exec_conv2d_nhwc_bf16(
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
            )?;
        } else {
            exec_conv2d_nhwc_bf16(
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
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_spatial_transformer(
        backend: &CudaBackend,
        st_spec: &SpatialTransformerSpec,
        w_base: *const u8,
        kv_base: *const u8,
        kv_offsets: &[(usize, usize)],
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
    ) -> Result<()> {
        let s = h * w;
        let rows = n * s;
        let stream = backend.compute_stream();

        exec_groupnorm_nhwc_bf16(backend, &st_spec.norm, w_base, x_in, seq_tmp, n, s, false);
        exec_conv2d_nhwc_bf16(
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
        )?;

        for blk in &st_spec.blocks {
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
            // `attn1_qkv` packed `[W_q; W_k; W_v]`, so row stride is `3 * dim` (`[Q | K | V]` per token)!
            let q_ptr = qkv_or_ff_buf as *const u8;
            let k_ptr = q_ptr.add(dim * 2);
            let v_ptr = q_ptr.add(dim * 4);
            let stride_s = 3 * dim;
            let stride_b = s * stride_s;
            flash_attn_bf16_checked(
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

            // 2. Cross-Attention (`attn2`) using hoisted static `K_ctx, V_ctx`!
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
            let (k_off, v_off) = kv_offsets[blk.ctx_kv_slot];
            let k_ctx_ptr = kv_base.add(k_off);
            let v_ctx_ptr = kv_base.add(v_off);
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
                // Multi-frame CFG broadcast (e.g. `b_ctx = 2` `[uncond, cond]`, `n = 32` -> 2 launches of 16 frames with `k_stride_b = 0`)!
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
            dk_geglu_bf16(qkv_or_ff_buf, geglu_buf, rows as i64, blk.ff_dim as i32, stream);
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
        }

        exec_conv2d_nhwc_bf16(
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
                exec_layernorm_bf16(backend, &attn.norm, ad_w_base, cur_bfsc, tmp_bfsc, rows);
                let (pe_ptr, pe_len) = match attn.pe_f32_off {
                    Some((off, ml)) => (ad_w_base.add(off) as *const f32, ml as i32),
                    None => (std::ptr::null(), 0),
                };
                // `(B_cond * F, S, C) -> (B_cond * S, F, C)` + temporal positional encoding!
                dk_ad_bfsc_to_bsfc_pe_bf16(
                    tmp_bfsc,
                    pe_ptr,
                    geglu_buf,
                    b_cond as i32,
                    f as i32,
                    s as i32,
                    c as i32,
                    pe_len,
                    stream,
                );
                // Fused `[to_q; to_k; to_v]` GEMM -> strided CuTe FlashAttention-2 (1 GEMM instead of 3!)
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
                    (qkv_u8.add(c * 2) as *const c_void, qkv_b_stride, qkv_s_stride)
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
                dk_ad_bsfc_to_bfsc_bf16(
                    bsfc_q,
                    tmp_bfsc,
                    b_cond as i32,
                    f as i32,
                    s as i32,
                    c as i32,
                    stream,
                );
                dk_add_inplace_bf16(cur_bfsc, tmp_bfsc, (rows * c) as i64, stream);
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
                backend,
                &tb.ff_out,
                ad_w_base,
                geglu_buf,
                cur_bfsc,
                cur_bfsc,
                1.0,
                rows,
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
        let w_base = self.weights_vmm.as_ptr() as *const u8;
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

        let work0 = s_base.add(off_work[0]) as *mut c_void;
        let work1 = s_base.add(off_work[1]) as *mut c_void;
        let work2 = s_base.add(off_work[2]) as *mut c_void;
        let work3 = s_base.add(off_work[3]) as *mut c_void;
        let work4 = s_base.add(off_work[4]) as *mut c_void;
        let work5 = s_base.add(off_work[5]) as *mut c_void;
        let work6 = s_base.add(off_work[6]) as *mut c_void;
        let im2col = s_base.add(off_im2col) as *mut c_void;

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

        if let (Some(y_off), Some(l0), Some(l2)) = (off_y_adm_bf16, &self.label_emb_0, &self.label_emb_2) {
            let y_ptr = s_base.add(y_off) as *const c_void;
            exec_dense_mat_bf16(backend, l0, w_base, y_ptr, emb_a, std::ptr::null(), 0.0, n_t)?;
            dk_silu_bf16(emb_a, emb_a, (n_t * self.time_embed_dim) as i64, stream);
            exec_dense_mat_bf16(backend, l2, w_base, emb_a, emb_b, emb_b, 1.0, n_t)?;
        }
        // Precompute `silu(emb)` once for all 25 ResBlocks!
        dk_silu_bf16(emb_b, emb_a, (n_t * self.time_embed_dim) as i64, stream);
        let silu_emb = emb_a as *const c_void;

        let ad_ref = self.animatediff.as_ref();
        let ad_w_base = ad_ref
            .map(|a| a.weights_vmm.as_ptr() as *const u8)
            .unwrap_or(std::ptr::null());
        let ad_effect = ad_ref.map(|a| a.config.effect_multival).unwrap_or(0.0);
        let ad_scale = ad_ref.map(|a| a.config.scale_multival).unwrap_or(1.0);

        // 2. `input_blocks`: each block writes its final output directly into `hs_slots[id]`!
        let mut cur_ptr = in_nhwc;
        let mut cur_h = h_in;
        let mut cur_w = w_in;
        for (id, ib) in self.input_blocks.iter().enumerate() {
            let hs_dst = s_base.add(hs_offsets[id]) as *mut c_void;
            match &ib.kind {
                InputBlockKind::ConvStem(stem) => {
                    exec_conv2d_nhwc_bf16(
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
                    )?;
                }
                InputBlockKind::DownsampleConv(ds_conv) => {
                    let next_h = (cur_h + 1) / 2;
                    let next_w = (cur_w + 1) / 2;
                    exec_conv2d_nhwc_bf16(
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
                    )?;
                    let mut stage_cur = rb_dst;
                    if let Some(tr) = transformer {
                        let tr_dst = if has_ad { work1 } else { hs_dst };
                        Self::exec_spatial_transformer(
                            backend,
                            tr,
                            w_base,
                            kv_base,
                            &self.ctx_kv_offsets,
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
                            im2col, // safe huge buffer >= rows*c*2
                            work5,
                            work6,
                            hs_dst,
                            n,
                            cur_h,
                            cur_w,
                        )?;
                    }
                }
            }
            cur_ptr = hs_dst as *const c_void;
        }

        // 3. `middle_block`: `ResBlock1 -> (optional SpatialTransformer) -> (optional AnimateDiff mid) -> ResBlock2`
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
        )?;
        let mut mid_cur: *mut c_void = work0;
        let mut mid_alt: *mut c_void = work1;
        if let Some(tr) = &self.middle_block.transformer {
            Self::exec_spatial_transformer(
                backend,
                tr,
                w_base,
                kv_base,
                &self.ctx_kv_offsets,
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
            )?;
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

        for ob in &self.output_blocks {
            let skip_ptr = s_base.add(hs_offsets[ob.skip_idx]) as *const c_void;
            // Concatenate `[n * cur_h * cur_w, cur_c + ob.skip_c]` into `work4` (2x-wide concat buffer!)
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
            )?;
            std::mem::swap(&mut mid_cur, &mut mid_alt);
            cur_c = ob.c_out;

            if let Some(tr) = &ob.transformer {
                Self::exec_spatial_transformer(
                    backend,
                    tr,
                    w_base,
                    kv_base,
                    &self.ctx_kv_offsets,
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
                )?;
                std::mem::swap(&mut mid_cur, &mut mid_alt);
            }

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
                if let Some(up_conv) = up_opt {
                    exec_conv2d_nhwc_bf16(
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
                    )?;
                    std::mem::swap(&mut mid_cur, &mut mid_alt);
                    cur_c = up_conv.c_out;
                }
            }
        }

        // 5. Final `out.0` (`GroupNorm`) + `SiLU` + `out.2` (`3x3` Conv2d) -> `out_nhwc`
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
        exec_conv2d_nhwc_bf16(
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
        )?;
        Ok(())
    }

    /// Runs a single contiguous UNet (+ AnimateDiff) pass on GPU device pointers (zero-copy!).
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
        self.ensure_hoisted_context_kv(context_bf16_dev, b_ctx, l_ctx, ctx_fingerprint)?;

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

        let tr_bounds = |hw: usize, tr_opt: &Option<SpatialTransformerSpec>, c_stage: usize| -> (usize, usize, usize, usize) {
            let mut fb = 0usize;
            let cb = if video_frames > 1 { align(n * hw * c_stage * 2) } else { 0 };
            let mut fpb = if video_frames > 1 { align(n * hw * (c_stage * 8) * 2) } else { 0 };
            let mut gb = if video_frames > 1 { align(n * hw * (c_stage * 4) * 2) } else { 0 };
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
                InputBlockKind::ConvStem(stem) => {
                    let hw = sim_h * sim_w;
                    max_im2col_bytes = max_im2col_bytes.max(align(n * hw * 9 * stem.c_in * 2));
                    sim_c = stem.c_out;
                }
                InputBlockKind::DownsampleConv(ds) => {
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
            let c1 = self.middle_block.resblock1.c_in.max(self.middle_block.resblock1.c_out);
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

        // Output blocks bounds (including `cur_c + skip_c` concat width AND post-upsample 2x spatial feature size!)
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
                if let Some(up_conv) = up_opt {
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
            .max(align(n * hw0 * 9 * self.out_conv.c_in.max(self.out_conv.c_out) * 2))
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
        };

        if let Some(graph) = self.graphs.get(&gkey) {
            self.backend.launch_graph(graph)?;
        } else {
            // 1st pass: warm cuBLASLt & kernels eagerly, then capture Whole-UNet `CudaGraph`!
            self.run_core_nhwc_body(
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
                n,
                n_t,
                h_in,
                w_in,
                b_ctx,
                l_ctx,
                video_frames,
            )?;
            self.backend.sync_compute()?;
            if self.backend.begin_graph_capture().is_ok() {
                let body_res = self.run_core_nhwc_body(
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
                    n,
                    n_t,
                    h_in,
                    w_in,
                    b_ctx,
                    l_ctx,
                    video_frames,
                );
                let cap_res = self.backend.end_graph_capture();
                if body_res.is_ok() {
                    if let Ok(g) = cap_res {
                        self.graphs.insert(gkey, g);
                    }
                }
            }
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

    /// Zero-copy GPU device-pointer forward pass for `SD1.5`, `SD2.x`, `SDXL`, and `AnimateDiff-Evolved`
    /// (automatically executing GPU sliding temporal context windows when `video_frames > context_length`!).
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
        let (video_frames, ctx_opts_opt, step_idx) = match &mut self.animatediff {
            Some(ad) => {
                let s = ad.step_counter;
                ad.step_counter += 1;
                (ad.config.video_frames, ad.config.context_options.clone(), s)
            }
            None => (1usize, None, 0usize),
        };

        if let Some(opts) = &ctx_opts_opt {
            if video_frames > opts.context_length
                && opts.context_length > 1
                && n % video_frames == 0
            {
                let b_cond = n / video_frames;
                let windows = get_animatediff_context_windows(video_frames, opts, step_idx);
                let hw = h_in * w_in;
                let align = |v: usize| (v + 255) & !255;
                let max_win_f = windows.iter().map(|w| w.len()).max().unwrap_or(opts.context_length);

                let in_elem_bytes = match x_dtype {
                    DType::BF16 | DType::F16 => 2usize,
                    _ => 4usize,
                };
                let s_c_in = self.in_channels * hw;
                let s_c_out = self.out_channels * hw;

                // Window buffer layout in `window_vmm`:
                // - `full_in_bf16`: `[b_cond, video_frames, s_c_in]` (BF16)
                // - `sub_in_bf16`: `[b_cond, max_win_f, s_c_in]` (BF16)
                // - `sub_out_bf16`: `[b_cond, max_win_f, s_c_out]` (BF16)
                // - `acc_val_f32`: `[b_cond, video_frames, s_c_out]` (F32)
                // - `acc_w_f32`: `[video_frames]` (F32)
                // - `full_out_bf16`: `[b_cond, video_frames, s_c_out]` (BF16)
                // - `sub_idxs_i32` + `weights_f32`
                let s_ctx_elem = l_ctx * self.max_context_dim;
                let s_adm_elem = self.adm_in_channels.unwrap_or(0);

                let mut cur = 0usize;
                let off_full_in = cur;
                cur += align(n * s_c_in * 2);
                let off_sub_in = cur;
                cur += align(b_cond * max_win_f * s_c_in * 2);
                let off_sub_out = cur;
                cur += align(b_cond * max_win_f * s_c_out * 2);
                let off_sub_ctx = cur;
                cur += if b_ctx == n {
                    align(b_cond * max_win_f * s_ctx_elem * 2)
                } else {
                    0
                };
                let off_sub_adm = cur;
                cur += if !y_adm_bf16_dev.is_null() && s_adm_elem > 0 {
                    align(b_cond * max_win_f * s_adm_elem * 2)
                } else {
                    0
                };
                let off_acc_val = cur;
                let acc_val_bytes = align(n * s_c_out * 4);
                cur += acc_val_bytes;
                let off_acc_w = cur;
                let acc_w_bytes = align(video_frames * 4);
                cur += acc_w_bytes;
                let off_full_out = cur;
                cur += align(n * s_c_out * 2);
                let off_idxs = cur;
                cur += align(max_win_f * 4);
                let off_weights = cur;
                cur += align(max_win_f * 4);

                let w_ptr = self.ensure_window_scratch(cur)?;
                let stream = self.backend.compute_stream();

                // Cast `x_dev` (`[n, C_in, H, W]`) to BF16 (`full_in_bf16`) if needed
                let full_in_ptr = if x_dtype == DType::BF16 {
                    x_dev
                } else {
                    if in_elem_bytes == 4 {
                        dinkster_kernels::dk_cast_f32_to_bf16(
                            x_dev as *const f32,
                            w_ptr.add(off_full_in) as *mut c_void,
                            (n * s_c_in) as i64,
                            stream,
                        );
                    } else {
                        dinkster_kernels::dk_cast_f16_to_bf16(
                            x_dev,
                            w_ptr.add(off_full_in) as *mut c_void,
                            (n * s_c_in) as i64,
                            stream,
                        );
                    }
                    w_ptr.add(off_full_in) as *const c_void
                };

                dinkster_hal::memset_async(w_ptr.add(off_acc_val) as *mut c_void, 0, acc_val_bytes, stream)?;
                dinkster_hal::memset_async(w_ptr.add(off_acc_w) as *mut c_void, 0, acc_w_bytes, stream)?;

                for win in &windows {
                    let sub_f = win.len();
                    let sub_n = b_cond * sub_f;
                    let idxs_i32: Vec<i32> = win.iter().map(|&i| i as i32).collect();
                    let weights_f32 =
                        get_animatediff_context_weights(sub_f, video_frames, win, opts);
                    self.window_vmm.as_ref().unwrap().copy_from_host_async(
                        off_idxs,
                        bytemuck::cast_slice(&idxs_i32),
                        stream,
                    )?;
                    self.window_vmm.as_ref().unwrap().copy_from_host_async(
                        off_weights,
                        bytemuck::cast_slice(&weights_f32),
                        stream,
                    )?;

                    dk_ad_gather_window_bf16(
                        full_in_ptr,
                        w_ptr.add(off_idxs) as *const i32,
                        w_ptr.add(off_sub_in) as *mut c_void,
                        b_cond as i32,
                        video_frames as i32,
                        sub_f as i32,
                        s_c_in as i64,
                        stream,
                    );

                    // Gather per-window `context` (`[sub_n, l_ctx, ctx_dim]`) when `b_ctx == n`
                    // (handles ComfyUI frame-expanded `[B_cfg * F, L, D]` AND PromptTravel per-frame prompts!)
                    let (win_ctx_ptr, win_b_ctx, win_ctx_fp) = if b_ctx == n {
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

                    let win_adm_ptr = if !y_adm_bf16_dev.is_null() && s_adm_elem > 0 && timesteps_host.len() == n {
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

                    // Slice `timesteps_host` if per-frame (`len == n`), else broadcast (`len <= b_cond`)
                    let sub_t: Vec<f32> = if timesteps_host.len() == n {
                        let mut v = Vec::with_capacity(sub_n);
                        for bc in 0..b_cond {
                            for &fi in win {
                                v.push(timesteps_host[bc * video_frames + fi]);
                            }
                        }
                        v
                    } else {
                        timesteps_host.to_vec()
                    };

                    self.forward_single_window_device(
                        w_ptr.add(off_sub_in) as *const c_void,
                        DType::BF16,
                        &sub_t,
                        win_ctx_ptr,
                        win_b_ctx,
                        l_ctx,
                        win_ctx_fp,
                        win_adm_ptr,
                        w_ptr.add(off_sub_out) as *mut c_void,
                        DType::BF16,
                        sub_n,
                        h_in,
                        w_in,
                        sub_f,
                    )?;

                    dk_ad_scatter_add_window_f32(
                        w_ptr.add(off_sub_out) as *const c_void,
                        w_ptr.add(off_idxs) as *const i32,
                        w_ptr.add(off_weights) as *const f32,
                        w_ptr.add(off_acc_val) as *mut f32,
                        w_ptr.add(off_acc_w) as *mut f32,
                        b_cond as i32,
                        video_frames as i32,
                        sub_f as i32,
                        s_c_out as i64,
                        stream,
                    );
                }

                let final_bf16_dst = if out_dtype == DType::BF16 {
                    out_dev
                } else {
                    w_ptr.add(off_full_out) as *mut c_void
                };
                dk_ad_finalize_window_bf16(
                    w_ptr.add(off_acc_val) as *const f32,
                    w_ptr.add(off_acc_w) as *const f32,
                    final_bf16_dst,
                    b_cond as i32,
                    video_frames as i32,
                    s_c_out as i64,
                    stream,
                );
                match out_dtype {
                    DType::BF16 => {}
                    DType::F32 => {
                        dinkster_kernels::dk_cast_bf16_to_f32(
                            final_bf16_dst,
                            out_dev as *mut f32,
                            (n * s_c_out) as i64,
                            stream,
                        );
                    }
                    DType::F16 => {
                        // BF16 -> F32 -> F16 via `acc_val` scratch
                        dinkster_kernels::dk_cast_bf16_to_f32(
                            final_bf16_dst,
                            w_ptr.add(off_acc_val) as *mut f32,
                            (n * s_c_out) as i64,
                            stream,
                        );
                        dinkster_kernels::dk_cast_f32_to_f16(
                            w_ptr.add(off_acc_val) as *const f32,
                            out_dev,
                            (n * s_c_out) as i64,
                            stream,
                        );
                    }
                    other => bail!("Unsupported ConvUNet output dtype {other:?}"),
                }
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
}
