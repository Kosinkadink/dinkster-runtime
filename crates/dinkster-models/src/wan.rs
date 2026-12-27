//! Unified Cross-Attention Video DiT Engine (`WanEngine`: `Wan 2.1` & `Wan 2.2` `1.3B` / `5B TI2V` / `14B` T2V & I2V)
//! Built on `BlockStreamer` (96 GiB full VMM residency + 24 GiB / 8 GiB async DMA streaming + per-block `CudaGraph`s),
//! ComfyUI's unified `[1, S, D/2, 2, 2]` 3D `EmbedND` (`[44, 42, 42]`, `theta = 10000`) RoPE + full-inner `RMSNorm(dim)`
//! (`dk_rms_rope_2x2_strided_bf16` with `norm_mode = 2`), fused sibling `self_attn.{q,k,v}` GEMM,
//! zero-copy strided `V` `CuTe FlashAttention-2`, fused `[1, 6, dim]` `self.modulation + e` AdaLN
//! (supporting both uniform `[B]` and `Wan 2.2 TI2V` per-token `[B, L]` timesteps), and hoisted static cross-attention `K/V`.

use crate::flux::{
    build_comfy_embed_nd_2x2_f32, build_flux_timestep_embedding_bf16, PassWorkspace,
};
use crate::unet::UnetModulatedResidualOp;
use crate::wan_ext::{
    encode_wan_animate_face_pre_proj_bf16, encode_wan_s2v_audio_pre_final_bf16,
    exec_add_cond_mask_row_bf16, exec_wan_animate_face_fuser_bf16,
    exec_wan_animate_finalize_face_bf16, exec_wan_animate_pose_add_bf16,
    exec_wan_camera_adapter_add_bf16, exec_wan_s2v_audio_injector_bf16,
    exec_wan_s2v_finalize_global_audio_bf16, pack_wan_animate, pack_wan_camera_adapter,
    pack_wan_s2v, unshuffle_wan_camera_plucker_to_nhwc_bf16, WanAnimateSpec, WanCameraAdapterSpec,
    WanS2vSpec,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, ManagedWorkspace};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_flux_mlp_act_strided_bf16, dk_fp8_pvskip_attn_bf16,
    dk_gated_residual_adaln_bf16, dk_gelu_exact_bf16, dk_layernorm_adaln_bf16,
    dk_patchify_3d_to_bf16, dk_rms_rope_2x2_strided_bf16, dk_scaled_add_bf16, dk_silu_bf16,
    dk_unpatchify_3d_from_bf16, flash_attn_bf16_strided_out_checked, EpilogueMode, InputAct,
};
use dinkster_nn::adapter_hooks::{AdapterHookRuntime, AdapterHookSpec, LayerTargetDesc};
use dinkster_nn::control_slots::ControlScheduleDeviceTable;
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::window_plan::{
    Canonical5DShape, CompositeWindowPlan, FamilyMediaDescriptor, GpuWindowMergeWorkspace,
    WindowPlanLayer,
};
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear_with_workspace as exec_linear, pack_combined_linears,
    pack_linear, BlobSink, LinearRows, LinearWorkspace,
    BlockSpan, BlockStreamer, CarriedBuf, LinearEncoding, LinearScratch, LinearSpec, ResidentPtrs,
    SequenceRank, Usp2dAttentionContext, Usp2dScratchLayout,
};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::SamplerKind;
use half::bf16;
use std::collections::HashSet;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const WAN_EPS: f32 = 1e-6;
const WAN_FREQ_DIM: usize = 256;

#[derive(Debug, Clone)]
struct WanI2vImgEmbSpec {
    norm_in_w_off: usize,
    norm_in_b_off: usize,
    fc1: LinearSpec,
    fc2: LinearSpec,
    norm_out_w_off: usize,
    norm_out_b_off: usize,
    emb_pos_off: Option<(usize, usize)>, // (bf16_off, max_tokens)
}

#[derive(Debug, Clone)]
struct WanVaceSubBlockSpec {
    before_proj: Option<LinearSpec>,
    inner: Box<WanBlockSpec>,
    after_proj: LinearSpec,
}

#[derive(Debug, Clone)]
struct WanBlockSpec {
    modulation_off: usize, // [6 * dim] BF16 (`shift1, scale1, gate1, shift2, scale2, gate2`)
    self_qkv: LinearSpec,  // fused [3 * dim, dim]
    self_norm_q_off: usize,
    self_norm_k_off: usize,
    self_o: LinearSpec,
    norm3_w_off: Option<usize>,
    norm3_b_off: Option<usize>,
    cross_q: LinearSpec,
    cross_norm_q_off: usize,
    cross_k: LinearSpec,
    cross_norm_k_off: usize,
    cross_v: LinearSpec,
    cross_k_img: Option<LinearSpec>,
    cross_norm_k_img_off: Option<usize>,
    cross_v_img: Option<LinearSpec>,
    cross_o: LinearSpec,
    ffn_0: LinearSpec,
    ffn_2: LinearSpec,
    vace: Option<WanVaceSubBlockSpec>,
}

fn detect_wan_prefix(st: &SafetensorsFile) -> Result<&'static str> {
    for cand in ["model.diffusion_model.", "diffusion_model.", ""] {
        if st.contains(&format!("{cand}head.modulation"))
            && st.contains(&format!("{cand}patch_embedding.weight"))
        {
            return Ok(cand);
        }
    }
    bail!("Checkpoint does not match Wan 2.1 / 2.2 architecture (missing head.modulation / patch_embedding)")
}

/// Modules that read tokens across the sequence outside self-attention: the audio
/// injectors of speech-to-video and the face adapter of Animate.
const READS_ACROSS_TOKENS: &[&str] = &["audio_injector.", "face_adapter."];

/// Attention heads a sequence split of the checkpoint divides among ranks, or `None`
/// when it has modules a split cannot run. Read from the header alone.
fn sequence_heads_of(st: &SafetensorsFile, pfx: &str) -> Result<Option<usize>> {
    let reads_across = st
        .tensor_names()
        .filter_map(|name| name.strip_prefix(pfx))
        .any(|name| READS_ACROSS_TOKENS.iter().any(|module| name.starts_with(module)));
    let dim = st.meta(&format!("{pfx}patch_embedding.weight"))?.shape[0];
    Ok((!reads_across).then_some(dim / 128))
}

/// Whether the checkpoint is a Wan model that samples a video from its text alone, as
/// Wan 2.1 T2V and Wan 2.2 TI2V 5B do: the latent it reads has the channels of the latent
/// it predicts, and it has no module for an image, VACE, camera, audio or motion input.
pub fn samples_from_text_alone(ckpt_path: impl AsRef<Path>) -> Result<bool> {
    text_alone(&SafetensorsFile::open(ckpt_path.as_ref())?)
}

/// Whether the checkpoint has the 14B text-to-video network that Wan 2.1 publishes: it
/// samples from text alone and is 5120 wide. Wan 2.2's 14B text-to-video checkpoints hold
/// the same tensors, so a header does not tell them from Wan 2.1's.
pub(crate) fn is_text_to_video_14b(st: &SafetensorsFile) -> Result<bool> {
    let Ok(pfx) = detect_wan_prefix(st) else {
        return Ok(false);
    };
    Ok(text_alone(st)? && st.meta(&format!("{pfx}patch_embedding.weight"))?.shape[0] == 5120)
}

fn text_alone(st: &SafetensorsFile) -> Result<bool> {
    const CONDITIONED: &[&str] = &[
        "img_emb.",
        "vace_",
        "control_adapter.",
        "trainable_cond_mask.",
        "cond_encoder.",
        "frame_packer.",
        "casual_audio_encoder.",
        "audio_injector.",
        "pose_patch_embedding.",
        "motion_encoder.",
        "face_encoder.",
        "face_adapter.",
    ];
    let Ok(pfx) = detect_wan_prefix(st) else {
        return Ok(false);
    };
    let conditioned = st
        .tensor_names()
        .filter_map(|name| name.strip_prefix(pfx))
        .any(|name| CONDITIONED.iter().any(|module| name.starts_with(module)));
    let patch = &st.meta(&format!("{pfx}patch_embedding.weight"))?.shape;
    let head = format!("{pfx}head.head");
    if conditioned || patch.len() != 5 || !st.contains(&format!("{head}.weight")) {
        return Ok(false);
    }
    let (predicted, _) = st.linear_logical_shape(&head)?;
    Ok(predicted == patch[1..].iter().product::<usize>())
}

/// ComfyUI's `simple` scheduler over the table of `ModelSamplingDiscreteFlow` at `shift`:
/// 1000 sigmas `shift * t / (1 + (shift - 1) * t)`, sampled at `steps` evenly spaced
/// points from the last one, then zero. The table is computed in `f32` in the order
/// PyTorch computes it, timestep scaling included, so the sigmas match ComfyUI's bit for
/// bit.
fn shifted_simple_sigmas(shift: f64, steps: usize) -> Vec<f32> {
    const TABLE_LEN: usize = 1000;
    const MULTIPLIER: f32 = 1000.0;
    let (alpha, slope) = (shift as f32, (shift - 1.0) as f32);
    let sigma = |index: usize| {
        let t = (index + 1) as f32 / TABLE_LEN as f32 * MULTIPLIER / MULTIPLIER;
        if shift == 1.0 {
            t
        } else {
            alpha * t / (1.0 + slope * t)
        }
    };
    let stride = TABLE_LEN as f64 / steps as f64;
    let mut sigmas: Vec<f32> = (0..steps)
        .map(|x| sigma(TABLE_LEN - 1 - (x as f64 * stride) as usize))
        .collect();
    sigmas.push(0.0);
    sigmas
}

/// The sigmas KSampler runs a Wan model at with the `simple` scheduler and the model's
/// sampling shift, which `ModelSamplingSD3` sets.
pub fn simple_sample_schedule(shift: f64, steps: usize, sampler: SamplerKind) -> Result<Vec<f32>> {
    if !(shift.is_finite() && shift > 0.0) {
        bail!("Invalid Wan sampling shift");
    }
    if !(1..=1000).contains(&steps) {
        bail!("Invalid Wan step count");
    }
    let sigmas = sampler.schedule(steps, |steps| shifted_simple_sigmas(shift, steps));
    if sigmas[0] == sigmas[1] {
        bail!("Wan UniPC needs an extra scheduler interval; use at most 999 steps");
    }
    Ok(sigmas)
}

/// Modules of a Wan checkpoint outside its attention blocks.
const STEM_HEAD_MODULES: &[&str] = &[
    "patch_embedding.",
    "text_embedding.",
    "time_embedding.",
    "time_projection.",
    "img_emb.",
    "head.",
    "vace_patch_embedding.",
    "control_adapter.",
    "trainable_cond_mask.",
    "cond_encoder.",
    "frame_packer.",
    "casual_audio_encoder.encoder.final_linear.",
    "audio_injector.",
    "pose_patch_embedding.",
    "face_encoder.out_proj.",
    "face_adapter.fuser_blocks.",
];

/// How many attention blocks the checkpoint has, and how many VACE blocks beside them.
fn block_depths(st: &SafetensorsFile, pfx: &str) -> Result<(usize, usize)> {
    let mut num_layers = 0usize;
    while st.contains(&format!("{pfx}blocks.{num_layers}.self_attn.o.weight")) {
        num_layers += 1;
    }
    if num_layers == 0 {
        bail!("Wan checkpoint contains 0 blocks");
    }
    let mut vace_layers = 0usize;
    if st.contains(&format!("{pfx}vace_patch_embedding.weight")) {
        while st.contains(&format!("{pfx}vace_blocks.{vace_layers}.after_proj.weight")) {
            vace_layers += 1;
        }
    }
    Ok((num_layers, vace_layers))
}

/// The VACE block that is packed and run with attention block `idx`, if one is.
fn vace_index(num_layers: usize, vace_layers: usize, idx: usize) -> Option<usize> {
    if vace_layers == 0 {
        return None;
    }
    let step = (num_layers / vace_layers).max(1);
    (idx % step == 0 && idx / step < vace_layers).then_some(idx / step)
}

/// Packed bytes of each attention block, with the VACE block packed beside it.
fn block_capacities(
    st: &SafetensorsFile,
    pfx: &str,
    num_layers: usize,
    vace_layers: usize,
) -> Result<Vec<usize>> {
    let linears = |module: &str, names: &[&str]| -> Result<usize> {
        let mut sum = 0;
        for name in names {
            sum += estimate_packed_linear_bytes(st, &format!("{module}.{name}"), DType::BF16)?;
        }
        Ok(sum)
    };
    const ATTENTION_BLOCK: &[&str] = &[
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.o",
        "cross_attn.q",
        "cross_attn.k",
        "cross_attn.v",
        "cross_attn.o",
        "ffn.0",
        "ffn.2",
    ];
    let mut block_caps = Vec::with_capacity(num_layers);
    for idx in 0..num_layers {
        let bp = format!("{pfx}blocks.{idx}");
        let mut sum = linears(&bp, ATTENTION_BLOCK)?;
        if st.contains(&format!("{bp}.cross_attn.k_img.weight")) {
            sum += linears(&bp, &["cross_attn.k_img", "cross_attn.v_img"])?;
        }
        if let Some(vi) = vace_index(num_layers, vace_layers, idx) {
            let vp = format!("{pfx}vace_blocks.{vi}");
            sum += linears(&vp, ATTENTION_BLOCK)? + linears(&vp, &["after_proj"])?;
            if st.contains(&format!("{vp}.before_proj.weight")) {
                sum += linears(&vp, &["before_proj"])?;
            }
        }
        block_caps.push(sum + (4 << 20));
    }
    Ok(block_caps)
}

fn pack_bf16_tensor(st: &SafetensorsFile, key: &str, builder: &mut impl BlobSink) -> Result<usize> {
    let len = st.bf16_byte_len(key)?;
    let (off, dst) = builder.alloc_aligned_slice(len);
    st.write_bf16_into(key, dst)?;
    Ok(off)
}

fn pack_wan_patch_embedding(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<(LinearSpec, usize, (usize, usize, usize))> {
    let w_key = format!("{prefix}.weight");
    let meta = st.meta(&w_key)?;
    if meta.shape.len() != 5 {
        bail!(
            "Expected 5D Wan patch_embedding.weight, got {:?}",
            meta.shape
        );
    }
    let dim = meta.shape[0];
    let in_dim = meta.shape[1];
    let pt = meta.shape[2];
    let ph = meta.shape[3];
    let pw = meta.shape[4];
    let in_features = in_dim * pt * ph * pw;

    let w_off = pack_bf16_tensor(st, &w_key, builder)?;
    let b_key = format!("{prefix}.bias");
    let bias_off = if st.contains(&b_key) {
        Some(pack_bf16_tensor(st, &b_key, builder)?)
    } else {
        None
    };

    Ok((
        LinearSpec {
            out_features: dim,
            in_features,
            encoding: LinearEncoding::Dense {
                dtype: DType::BF16,
                w_off,
                bias_off,
            },
        },
        in_dim,
        (pt, ph, pw),
    ))
}

fn pack_wan_block_at_prefix(
    st: &SafetensorsFile,
    bp: &str,
    builder: &mut impl BlobSink,
) -> Result<WanBlockSpec> {
    let modulation_off = pack_bf16_tensor(st, &format!("{bp}.modulation"), builder)?;
    let self_qkv = pack_combined_linears(
        st,
        &[
            &format!("{bp}.self_attn.q"),
            &format!("{bp}.self_attn.k"),
            &format!("{bp}.self_attn.v"),
        ],
        DType::BF16,
        builder,
    )?;
    let self_norm_q_off = pack_bf16_tensor(st, &format!("{bp}.self_attn.norm_q.weight"), builder)?;
    let self_norm_k_off = pack_bf16_tensor(st, &format!("{bp}.self_attn.norm_k.weight"), builder)?;
    let self_o = pack_linear(st, &format!("{bp}.self_attn.o"), DType::BF16, None, builder)?;

    let (norm3_w_off, norm3_b_off) = if st.contains(&format!("{bp}.norm3.weight")) {
        (
            Some(pack_bf16_tensor(
                st,
                &format!("{bp}.norm3.weight"),
                builder,
            )?),
            if st.contains(&format!("{bp}.norm3.bias")) {
                Some(pack_bf16_tensor(st, &format!("{bp}.norm3.bias"), builder)?)
            } else {
                None
            },
        )
    } else {
        (None, None)
    };

    let cross_q = pack_linear(
        st,
        &format!("{bp}.cross_attn.q"),
        DType::BF16,
        None,
        builder,
    )?;
    let cross_norm_q_off =
        pack_bf16_tensor(st, &format!("{bp}.cross_attn.norm_q.weight"), builder)?;
    let cross_k = pack_linear(
        st,
        &format!("{bp}.cross_attn.k"),
        DType::BF16,
        None,
        builder,
    )?;
    let cross_norm_k_off =
        pack_bf16_tensor(st, &format!("{bp}.cross_attn.norm_k.weight"), builder)?;
    let cross_v = pack_linear(
        st,
        &format!("{bp}.cross_attn.v"),
        DType::BF16,
        None,
        builder,
    )?;

    let (cross_k_img, cross_norm_k_img_off, cross_v_img) =
        if st.contains(&format!("{bp}.cross_attn.k_img.weight")) {
            (
                Some(pack_linear(
                    st,
                    &format!("{bp}.cross_attn.k_img"),
                    DType::BF16,
                    None,
                    builder,
                )?),
                Some(pack_bf16_tensor(
                    st,
                    &format!("{bp}.cross_attn.norm_k_img.weight"),
                    builder,
                )?),
                Some(pack_linear(
                    st,
                    &format!("{bp}.cross_attn.v_img"),
                    DType::BF16,
                    None,
                    builder,
                )?),
            )
        } else {
            (None, None, None)
        };

    let cross_o = pack_linear(
        st,
        &format!("{bp}.cross_attn.o"),
        DType::BF16,
        None,
        builder,
    )?;
    let ffn_0 = pack_linear(st, &format!("{bp}.ffn.0"), DType::BF16, None, builder)?;
    let ffn_2 = pack_linear(st, &format!("{bp}.ffn.2"), DType::BF16, None, builder)?;

    Ok(WanBlockSpec {
        modulation_off,
        self_qkv,
        self_norm_q_off,
        self_norm_k_off,
        self_o,
        norm3_w_off,
        norm3_b_off,
        cross_q,
        cross_norm_q_off,
        cross_k,
        cross_norm_k_off,
        cross_v,
        cross_k_img,
        cross_norm_k_img_off,
        cross_v_img,
        cross_o,
        ffn_0,
        ffn_2,
        vace: None,
    })
}

fn pack_wan_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    vace_idx: Option<usize>,
    builder: &mut impl BlobSink,
) -> Result<WanBlockSpec> {
    let mut base = pack_wan_block_at_prefix(st, &format!("{pfx}blocks.{idx}"), builder)?;
    if let Some(vi) = vace_idx {
        let vp = format!("{pfx}vace_blocks.{vi}");
        let before_proj = if st.contains(&format!("{vp}.before_proj.weight")) {
            Some(pack_linear(
                st,
                &format!("{vp}.before_proj"),
                DType::BF16,
                None,
                builder,
            )?)
        } else {
            None
        };
        let inner = Box::new(pack_wan_block_at_prefix(st, &vp, builder)?);
        let after_proj = pack_linear(st, &format!("{vp}.after_proj"), DType::BF16, None, builder)?;
        base.vace = Some(WanVaceSubBlockSpec {
            before_proj,
            inner,
            after_proj,
        });
    }
    Ok(base)
}

#[derive(Debug, Clone, Copy)]
struct WanStemHookIds {
    patch_emb: usize,
    text_0: usize,
    text_2: usize,
    time_0: usize,
    time_2: usize,
    time_proj: usize,
    head: usize,
}

#[derive(Debug, Clone, Copy)]
struct WanBlockHookIds {
    self_qkv: usize,
    self_o: usize,
    cross_q: usize,
    cross_k: usize,
    cross_v: usize,
    cross_k_img: Option<usize>,
    cross_v_img: Option<usize>,
    cross_o: usize,
    ffn_0: usize,
    ffn_2: usize,
}

/// One rank's part of a forward whose tokens are divided among ranks.
struct WanSplit<'a, 'r> {
    rank: SequenceRank<'r>,
    /// Receives the head's BF16 rows for the rank's tokens that are not padding.
    rows: &'a mut Vec<u8>,
}

pub struct WanEngine {
    backend: Arc<CudaBackend>,
    source: crate::DiskSourceStamp,
    stem_head: BlockStreamer,
    parked: bool,
    in_dim: usize,
    out_dim: usize,
    patch_size: (usize, usize, usize),
    dim: usize,
    ffn_dim: usize,
    text_dim: usize,
    num_heads: usize,
    head_dim: usize,
    sequence_heads: Option<usize>,
    num_layers: usize,
    vace_layers: usize,
    vace_in_dim: usize,
    is_i2v: bool,
    has_int8: bool,

    patch_embedding: LinearSpec,
    vace_patch_embedding: Option<LinearSpec>,
    text_emb_0: LinearSpec,
    text_emb_2: LinearSpec,
    time_emb_0: LinearSpec,
    time_emb_2: LinearSpec,
    time_proj_1: LinearSpec, // [6 * dim, dim]
    img_emb: Option<WanI2vImgEmbSpec>,
    head_modulation_off: usize, // [2 * dim] BF16
    head_linear: LinearSpec,    // [out_dim * pt * ph * pw, dim]

    blocks: Vec<WanBlockSpec>,
    streamer: BlockStreamer,

    hook_targets: Vec<LayerTargetDesc>,
    stem_hook_ids: WanStemHookIds,
    block_hook_ids: Vec<WanBlockHookIds>,
    hook_rt: Option<AdapterHookRuntime>,

    window_layers: Vec<WindowPlanLayer>,
    window_ws: Option<GpuWindowMergeWorkspace>,
    window_sub: PassWorkspace,
    window_step_idx: usize,
    window_last_t: Option<f32>,

    // 3D RoPE table `[1, tokens, head_dim/2, 2, 2]` on the device for
    // `(f_p, h_p, w_p, y_off_bits, x_off_bits, first token, tokens)`.
    pe: PassWorkspace,
    pe_key: Option<(usize, usize, usize, u32, u32, usize, usize)>,

    // Hoisted static `ctx_emb` (`text_embedding(context)`) + optional per-layer `(K_ctx, V_ctx)` when all resident!
    ctx_cache: PassWorkspace,
    cached_ctx_fp: u64,
    cached_b_ctx: usize,
    cached_s_txt: usize,
    cached_s_clip: usize,
    hoisted_all_kv: bool,

    scratch: PassWorkspace,
    warmed_sigs: HashSet<u64>,
    pv_skip_eps: Option<f32>,
    pv_skip_counts: Option<ManagedWorkspace>,

    /// Optional per-stream `ControlScheduleDeviceTable` pointers for `Wan VACE` + per-block ops for `WanUni3CControlEngine`.
    vace_schedule_tables: Vec<*const ControlScheduleDeviceTable>,
    modulated_block_ops: Vec<Vec<UnetModulatedResidualOp>>,

    /// Optional `WanCamera`, `Wan2.2-S2V`, and `WanAnimate` native stem/injector modules.
    camera_adapter: Option<WanCameraAdapterSpec>,
    s2v_spec: Option<Arc<WanS2vSpec>>,
    animate_spec: Option<Arc<WanAnimateSpec>>,
    active_camera_nhwc_bf16: Option<Vec<bf16>>,
    active_s2v_audio_f32: Option<Arc<crate::unified::ConditioningBuffer>>,
    active_s2v_control_video_f32: Option<Arc<Vec<f32>>>,
    active_animate_pose_f32: Option<(Arc<crate::unified::ConditioningBuffer>, usize)>,
    active_animate_face_f32: Option<(Arc<Vec<f32>>, usize, usize)>, // (data, t_px, feat_dim)
}

unsafe impl Send for WanEngine {}

impl WanEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open Wan checkpoint {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    /// Host bytes of the checkpoint's packed weights with none on a device, the part of
    /// them in the attention blocks, and the largest of those blocks.
    pub fn host_weight_capacity(path: &Path) -> Result<(usize, usize, usize)> {
        Ok(Self::host_plan(path)?.0)
    }

    /// What is read of the checkpoint at `path` to plan a sample before it is loaded,
    /// from one opening of it: `host_weight_capacity`, `sequence_heads`, and what a
    /// sequence split does if its ranks round by the rows each holds.
    pub fn host_plan(
        path: &Path,
    ) -> Result<((usize, usize, usize), Option<usize>, Option<crate::unified::ShareRounding>)> {
        let st = SafetensorsFile::open(path)?;
        let pfx = detect_wan_prefix(&st)?;
        let family = crate::unified::DiffusionFamilyKind::Wan;
        let rounding = crate::unified::ShareRounding::of(&st, family)?;
        Ok((Self::capacity_of(&st, pfx)?, sequence_heads_of(&st, pfx)?, rounding))
    }

    fn capacity_of(st: &SafetensorsFile, pfx: &str) -> Result<(usize, usize, usize)> {
        let (num_layers, vace_layers) = block_depths(st, pfx)?;
        let caps = block_capacities(st, pfx, num_layers, vace_layers)?;
        let (total, streamed, largest) = crate::host_layout::decoder_capacity(&caps);
        let stem = crate::stem_capacity(st, pfx, STEM_HEAD_MODULES)?;
        Ok((crate::host_layout::mapped_blocks(&[stem]) + total, streamed, largest))
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_wan_prefix(st)?;
        let cap = crate::stem_capacity(st, pfx, STEM_HEAD_MODULES)?;
        let (mut specs, stem_head) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "wan.stem_head",
            &[cap],
            0,
            move |st, _, writer| {
                let (patch_embedding, in_dim, patch_size) =
                    pack_wan_patch_embedding(st, &format!("{pfx}patch_embedding"), writer)?;

                let text_emb_0 = pack_linear(
                    st,
                    &format!("{pfx}text_embedding.0"),
                    DType::BF16,
                    None,
                    writer,
                )?;
                let text_emb_2 = pack_linear(
                    st,
                    &format!("{pfx}text_embedding.2"),
                    DType::BF16,
                    None,
                    writer,
                )?;

                let time_emb_0 = pack_linear(
                    st,
                    &format!("{pfx}time_embedding.0"),
                    DType::BF16,
                    None,
                    writer,
                )?;
                let time_emb_2 = pack_linear(
                    st,
                    &format!("{pfx}time_embedding.2"),
                    DType::BF16,
                    None,
                    writer,
                )?;
                let time_proj_1 = pack_linear(
                    st,
                    &format!("{pfx}time_projection.1"),
                    DType::BF16,
                    None,
                    writer,
                )?;

                let is_i2v = st.contains(&format!("{pfx}img_emb.proj.1.weight"));
                let img_emb = if is_i2v {
                    let norm_in_w_off =
                        pack_bf16_tensor(st, &format!("{pfx}img_emb.proj.0.weight"), writer)?;
                    let norm_in_b_off =
                        pack_bf16_tensor(st, &format!("{pfx}img_emb.proj.0.bias"), writer)?;
                    let fc1 = pack_linear(
                        st,
                        &format!("{pfx}img_emb.proj.1"),
                        DType::BF16,
                        None,
                        writer,
                    )?;
                    let fc2 = pack_linear(
                        st,
                        &format!("{pfx}img_emb.proj.3"),
                        DType::BF16,
                        None,
                        writer,
                    )?;
                    let norm_out_w_off =
                        pack_bf16_tensor(st, &format!("{pfx}img_emb.proj.4.weight"), writer)?;
                    let norm_out_b_off =
                        pack_bf16_tensor(st, &format!("{pfx}img_emb.proj.4.bias"), writer)?;
                    let emb_pos_off = if st.contains(&format!("{pfx}img_emb.emb_pos")) {
                        let m = st.meta(&format!("{pfx}img_emb.emb_pos"))?;
                        let off = pack_bf16_tensor(st, &format!("{pfx}img_emb.emb_pos"), writer)?;
                        Some((off, m.shape[1]))
                    } else {
                        None
                    };
                    Some(WanI2vImgEmbSpec {
                        norm_in_w_off,
                        norm_in_b_off,
                        fc1,
                        fc2,
                        norm_out_w_off,
                        norm_out_b_off,
                        emb_pos_off,
                    })
                } else {
                    None
                };

                let head_modulation_off =
                    pack_bf16_tensor(st, &format!("{pfx}head.modulation"), writer)?;
                let head_linear =
                    pack_linear(st, &format!("{pfx}head.head"), DType::BF16, None, writer)?;

                let (vace_patch_embedding, vace_in_dim) =
                    if st.contains(&format!("{pfx}vace_patch_embedding.weight")) {
                        let (vpe, vin, vps) = pack_wan_patch_embedding(
                            st,
                            &format!("{pfx}vace_patch_embedding"),
                            writer,
                        )?;
                        if vps != patch_size {
                            bail!("Wan VACE patch_size {vps:?} != base patch_size {patch_size:?}");
                        }
                        (Some(vpe), vin)
                    } else {
                        (None, 0)
                    };

                Ok((
                    (patch_embedding, in_dim, patch_size),
                    (text_emb_0, text_emb_2),
                    (time_emb_0, time_emb_2, time_proj_1),
                    img_emb,
                    (head_modulation_off, head_linear),
                    (vace_patch_embedding, vace_in_dim),
                    pack_wan_camera_adapter(st, pfx, writer)?,
                    pack_wan_s2v(st, pfx, writer)?.map(Arc::new),
                    pack_wan_animate(st, pfx, writer)?.map(Arc::new),
                ))
            },
        )?;
        let (
            (patch_embedding, in_dim, patch_size),
            (text_emb_0, text_emb_2),
            (time_emb_0, time_emb_2, time_proj_1),
            img_emb,
            (head_modulation_off, head_linear),
            (vace_patch_embedding, vace_in_dim),
            camera_adapter,
            s2v_spec,
            animate_spec,
        ) = specs.pop().context("missing Wan stem")?;
        let dim = patch_embedding.out_features;
        let head_dim = 128usize;
        let num_heads = dim / head_dim;
        let sequence_heads = sequence_heads_of(st, pfx)?;
        let text_dim = text_emb_0.in_features;
        let is_i2v = img_emb.is_some();
        let patch_vol = patch_size.0 * patch_size.1 * patch_size.2;
        let out_dim = head_linear.out_features / patch_vol;

        let (num_layers, vace_layers) = block_depths(st, pfx)?;
        let ffn_dim = st.linear_logical_shape(&format!("{pfx}blocks.0.ffn.0"))?.0;
        let block_caps = block_capacities(st, pfx, num_layers, vace_layers)?;
        let vace_idx_for_layer = move |idx: usize| vace_index(num_layers, vace_layers, idx);

        let (blocks, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "wan.blocks",
            &block_caps,
            0,
            move |st, idx, writer| pack_wan_block(st, pfx, idx, vace_idx_for_layer(idx), writer),
        )?;

        let mut has_int8 = patch_embedding.needs_quant_scratch()
            || text_emb_0.needs_quant_scratch()
            || text_emb_2.needs_quant_scratch()
            || time_emb_0.needs_quant_scratch()
            || time_emb_2.needs_quant_scratch()
            || time_proj_1.needs_quant_scratch()
            || head_linear.needs_quant_scratch()
            || s2v_spec
                .as_ref()
                .map(|s| {
                    s.final_linear.needs_quant_scratch()
                        || s.injectors.iter().any(|inj| {
                            inj.q.needs_quant_scratch() || inj.adain_linear.needs_quant_scratch()
                        })
                })
                .unwrap_or(false)
            || animate_spec
                .as_ref()
                .map(|a| {
                    a.face_out_proj.needs_quant_scratch()
                        || a.fuser_blocks
                            .iter()
                            .any(|fb| fb.linear1_q.needs_quant_scratch())
                })
                .unwrap_or(false);
        for blk in &blocks {
            if blk.self_qkv.needs_quant_scratch()
                || blk.self_o.needs_quant_scratch()
                || blk.cross_q.needs_quant_scratch()
                || blk.cross_k.needs_quant_scratch()
                || blk.cross_v.needs_quant_scratch()
                || blk.cross_o.needs_quant_scratch()
                || blk.ffn_0.needs_quant_scratch()
                || blk.ffn_2.needs_quant_scratch()
                || blk
                    .cross_k_img
                    .as_ref()
                    .map(|x| x.needs_quant_scratch())
                    .unwrap_or(false)
                || blk
                    .cross_v_img
                    .as_ref()
                    .map(|x| x.needs_quant_scratch())
                    .unwrap_or(false)
            {
                has_int8 = true;
                break;
            }
        }

        let mut hook_targets = Vec::with_capacity(8 + num_layers * 10);
        let mut push_single = |site: String, pfx: String, sp: &LinearSpec| -> usize {
            let idx = hook_targets.len();
            hook_targets.push(LayerTargetDesc::single(
                site,
                pfx,
                sp.in_features,
                sp.out_features,
                false,
            ));
            idx
        };
        let stem_hook_ids = WanStemHookIds {
            patch_emb: push_single(
                "patch_emb".into(),
                "patch_embedding".into(),
                &patch_embedding,
            ),
            text_0: push_single("text.0".into(), "text_embedding.0".into(), &text_emb_0),
            text_2: push_single("text.2".into(), "text_embedding.2".into(), &text_emb_2),
            time_0: push_single("time.0".into(), "time_embedding.0".into(), &time_emb_0),
            time_2: push_single("time.2".into(), "time_embedding.2".into(), &time_emb_2),
            time_proj: push_single("time.proj".into(), "time_projection.1".into(), &time_proj_1),
            head: push_single("head".into(), "head.head".into(), &head_linear),
        };
        let mut block_hook_ids = Vec::with_capacity(num_layers);
        for (li, blk) in blocks.iter().enumerate() {
            let self_qkv = {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::fused_siblings(
                    format!("blk.{li}.self_qkv"),
                    vec![
                        (format!("blocks.{li}.self_attn.q"), dim),
                        (format!("blocks.{li}.self_attn.k"), dim),
                        (format!("blocks.{li}.self_attn.v"), dim),
                    ],
                    dim,
                ));
                idx
            };
            let self_o = {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::single(
                    format!("blk.{li}.self_o"),
                    format!("blocks.{li}.self_attn.o"),
                    blk.self_o.in_features,
                    blk.self_o.out_features,
                    false,
                ));
                idx
            };
            let cross_q = {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::single(
                    format!("blk.{li}.cross_q"),
                    format!("blocks.{li}.cross_attn.q"),
                    blk.cross_q.in_features,
                    blk.cross_q.out_features,
                    false,
                ));
                idx
            };
            let cross_k = {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::single(
                    format!("blk.{li}.cross_k"),
                    format!("blocks.{li}.cross_attn.k"),
                    blk.cross_k.in_features,
                    blk.cross_k.out_features,
                    false,
                ));
                idx
            };
            let cross_v = {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::single(
                    format!("blk.{li}.cross_v"),
                    format!("blocks.{li}.cross_attn.v"),
                    blk.cross_v.in_features,
                    blk.cross_v.out_features,
                    false,
                ));
                idx
            };
            let cross_k_img = blk.cross_k_img.as_ref().map(|sp| {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::single(
                    format!("blk.{li}.cross_k_img"),
                    format!("blocks.{li}.cross_attn.k_img"),
                    sp.in_features,
                    sp.out_features,
                    false,
                ));
                idx
            });
            let cross_v_img = blk.cross_v_img.as_ref().map(|sp| {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::single(
                    format!("blk.{li}.cross_v_img"),
                    format!("blocks.{li}.cross_attn.v_img"),
                    sp.in_features,
                    sp.out_features,
                    false,
                ));
                idx
            });
            let cross_o = {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::single(
                    format!("blk.{li}.cross_o"),
                    format!("blocks.{li}.cross_attn.o"),
                    blk.cross_o.in_features,
                    blk.cross_o.out_features,
                    false,
                ));
                idx
            };
            let ffn_0 = {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::single(
                    format!("blk.{li}.ffn.0"),
                    format!("blocks.{li}.ffn.0"),
                    blk.ffn_0.in_features,
                    blk.ffn_0.out_features,
                    false,
                ));
                idx
            };
            let ffn_2 = {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::single(
                    format!("blk.{li}.ffn.2"),
                    format!("blocks.{li}.ffn.2"),
                    blk.ffn_2.in_features,
                    blk.ffn_2.out_features,
                    false,
                ));
                idx
            };
            block_hook_ids.push(WanBlockHookIds {
                self_qkv,
                self_o,
                cross_q,
                cross_k,
                cross_v,
                cross_k_img,
                cross_v_img,
                cross_o,
                ffn_0,
                ffn_2,
            });
        }

        Ok(Self {
            backend: Arc::clone(backend),
            source: crate::DiskSourceStamp::capture(st.path())?,
            stem_head,
            parked: false,
            in_dim,
            out_dim,
            patch_size,
            dim,
            ffn_dim,
            text_dim,
            num_heads,
            head_dim,
            sequence_heads,
            num_layers,
            vace_layers,
            vace_in_dim,
            is_i2v,
            has_int8,
            patch_embedding,
            vace_patch_embedding,
            text_emb_0,
            text_emb_2,
            time_emb_0,
            time_emb_2,
            time_proj_1,
            img_emb,
            head_modulation_off,
            head_linear,
            blocks,
            streamer,
            hook_targets,
            stem_hook_ids,
            block_hook_ids,
            hook_rt: None,
            window_layers: Vec::new(),
            window_ws: None,
            window_sub: PassWorkspace::new(backend),
            window_step_idx: 0,
            window_last_t: None,
            pe: PassWorkspace::new(backend),
            pe_key: None,
            ctx_cache: PassWorkspace::new(backend),
            cached_ctx_fp: 0,
            cached_b_ctx: 0,
            cached_s_txt: 0,
            cached_s_clip: 0,
            hoisted_all_kv: false,
            scratch: PassWorkspace::new(backend),
            warmed_sigs: HashSet::new(),
            pv_skip_eps: None,
            pv_skip_counts: None,
            vace_schedule_tables: Vec::new(),
            modulated_block_ops: Vec::new(),
            camera_adapter,
            s2v_spec,
            animate_spec,
            active_camera_nhwc_bf16: None,
            active_s2v_audio_f32: None,
            active_s2v_control_video_f32: None,
            active_animate_pose_f32: None,
            active_animate_face_f32: None,
        })
    }

    pub fn set_pv_skip_eps(&mut self, eps: Option<f32>) -> Result<()> {
        if self.pv_skip_eps != eps {
            self.pv_skip_eps = eps;
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
        }
        if eps.is_some() && self.pv_skip_counts.is_none() {
            // The counters accumulate across passes, so they are never left idle.
            let v = ManagedWorkspace::with_bytes(&self.backend, 4096)?;
            v.zero_async(self.backend.compute_stream())?;
            self.pv_skip_counts = Some(v);
        }
        Ok(())
    }

    pub fn reset_pv_skip_stats(&self) -> Result<()> {
        if let Some(ref v) = self.pv_skip_counts {
            v.zero_async(self.backend.compute_stream())?;
        }
        Ok(())
    }

    pub fn read_pv_skip_stats(&self) -> Result<(u64, u64)> {
        if let Some(ref v) = self.pv_skip_counts {
            self.backend.sync_compute()?;
            let c = v.download_vec::<u64>(0, 2)?;
            Ok((c[0], c[1]))
        } else {
            Ok((0, 0))
        }
    }

    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Attention heads a sequence split divides among ranks, or `None` when the
    /// checkpoint has modules a split cannot run.
    pub fn sequence_heads(&self) -> Option<usize> {
        self.sequence_heads
    }

    /// Tokens of a latent of `f` by `h` by `w`.
    pub fn sequence_tokens(&self, f: usize, h: usize, w: usize) -> usize {
        let (pt, ph, pw) = self.patch_size;
        f.div_ceil(pt) * h.div_ceil(ph) * w.div_ceil(pw)
    }

    pub fn text_dim(&self) -> usize {
        self.text_dim
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }

    pub fn is_i2v(&self) -> bool {
        self.is_i2v
    }

    pub fn has_vace(&self) -> bool {
        self.vace_layers > 0 && self.vace_patch_embedding.is_some()
    }

    pub fn vace_layers(&self) -> usize {
        self.vace_layers
    }

    pub fn vace_in_dim(&self) -> usize {
        self.vace_in_dim
    }

    pub(crate) fn stem_time_specs(&self) -> Result<(ResidentPtrs, &LinearSpec, &LinearSpec)> {
        Ok((
            self.stem_head.hold_all()?,
            &self.time_emb_0,
            &self.time_emb_2,
        ))
    }

    pub unsafe fn set_vace_schedule_tables(
        &mut self,
        tables: Vec<*const ControlScheduleDeviceTable>,
    ) {
        self.vace_schedule_tables = tables;
    }

    pub fn add_modulated_control_ops(&mut self, ops: &[(usize, UnetModulatedResidualOp)]) {
        if self.modulated_block_ops.len() < self.num_layers {
            self.modulated_block_ops
                .resize_with(self.num_layers, Vec::new);
        }
        for &(bi, op) in ops {
            if bi < self.modulated_block_ops.len()
                && op.src_bf16_addr != 0
                && !op.table_ptr.is_null()
            {
                self.modulated_block_ops[bi].push(op);
            }
        }
    }

    pub fn clear_control_residual_slots(&mut self) {
        self.vace_schedule_tables.clear();
        self.modulated_block_ops.clear();
        self.active_camera_nhwc_bf16 = None;
        self.active_s2v_audio_f32 = None;
        self.active_s2v_control_video_f32 = None;
        self.active_animate_pose_f32 = None;
        self.active_animate_face_f32 = None;
    }

    pub fn has_camera_adapter(&self) -> bool {
        self.camera_adapter.is_some()
    }

    pub fn has_s2v(&self) -> bool {
        self.s2v_spec.is_some()
    }

    pub fn has_animate(&self) -> bool {
        self.animate_spec.is_some()
    }

    pub fn set_camera_plucker_rays(
        &mut self,
        rays_f32: &[f32],
        b: usize,
        c_in: usize,
        f_in: usize,
        h_px: usize,
        w_px: usize,
        f_lat: usize,
    ) -> Result<()> {
        let nhwc =
            unshuffle_wan_camera_plucker_to_nhwc_bf16(rays_f32, b, c_in, f_in, h_px, w_px, f_lat)?;
        self.active_camera_nhwc_bf16 = Some(nhwc);
        Ok(())
    }

    pub fn set_s2v_conditioning(
        &mut self,
        audio_f32: Option<Arc<crate::unified::ConditioningBuffer>>,
        control_video_f32: Option<Arc<Vec<f32>>>,
    ) {
        self.active_s2v_audio_f32 = audio_f32;
        self.active_s2v_control_video_f32 = control_video_f32;
    }

    pub fn set_animate_conditioning(
        &mut self,
        pose_latents_f32: Option<(Arc<crate::unified::ConditioningBuffer>, usize)>,
        face_f32: Option<(Arc<Vec<f32>>, usize, usize)>,
    ) {
        self.active_animate_pose_f32 = pose_latents_f32;
        self.active_animate_face_f32 = face_f32;
    }

    /// The checkpoint, while a fresh load of it on another device would predict what
    /// this engine does: nothing attached since loading changes its output.
    pub(crate) fn replica_source(&self) -> Option<&crate::DiskSourceStamp> {
        let plain = self.hook_rt.is_none()
            && self.window_layers.is_empty()
            && self.pv_skip_eps.is_none()
            && self.vace_schedule_tables.is_empty()
            && self.modulated_block_ops.iter().all(Vec::is_empty)
            && self.active_camera_nhwc_bf16.is_none()
            && self.active_s2v_audio_f32.is_none()
            && self.active_s2v_control_video_f32.is_none()
            && self.active_animate_pose_f32.is_none()
            && self.active_animate_face_f32.is_none();
        plain.then_some(&self.source)
    }

    /// The host copies of the checkpoint this engine reads its weights from.
    pub fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        self.stem_head
            .host_weight_owners()
            .chain(self.streamer.host_weight_owners())
            .map(|host| host as Arc<_>)
            .collect()
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_head.mapped_vmm_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self.pe.mem.mapped_bytes()
            + self.ctx_cache.mem.mapped_bytes()
            + self.scratch.mem.mapped_bytes()
            + self
                .pv_skip_counts
                .as_ref()
                .map_or(0, ManagedWorkspace::mapped_bytes)
            + self
                .window_ws
                .as_ref()
                .map(|w| w.mapped_vmm_bytes())
                .unwrap_or(0)
            + self.window_sub.mem.mapped_bytes()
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
        self.warmed_sigs.clear();
        self.streamer.invalidate_graphs();
        self.cached_ctx_fp = 0;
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
            self.cached_ctx_fp = 0;
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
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
        if self.window_ws.is_some() {
            let _ = self.backend.sync_compute();
        }
        self.window_layers.clear();
        self.window_ws = None;
        let _ = self.window_sub.release();
        self.window_step_idx = 0;
        self.window_last_t = None;
    }

    fn has_active_cross_kv_hooks(&self) -> bool {
        let Some(ref rt) = self.hook_rt else {
            return false;
        };
        if rt.active_hook_bitmask() == 0 {
            return false;
        }
        if rt.has_active_site_idx(self.stem_hook_ids.text_0)
            || rt.has_active_site_idx(self.stem_hook_ids.text_2)
        {
            return true;
        }
        for bh in &self.block_hook_ids {
            if rt.has_active_site_idx(bh.cross_k)
                || rt.has_active_site_idx(bh.cross_v)
                || bh
                    .cross_k_img
                    .map(|i| rt.has_active_site_idx(i))
                    .unwrap_or(false)
                || bh
                    .cross_v_img
                    .map(|i| rt.has_active_site_idx(i))
                    .unwrap_or(false)
            {
                return true;
            }
        }
        false
    }

    /// The table for `tokens` tokens of the latent from `first` on. Tokens past the end
    /// of the latent are padding and are not rotated.
    #[allow(clippy::too_many_arguments)]
    fn ensure_pe_table(
        &mut self,
        f_p: usize,
        h_p: usize,
        w_p: usize,
        y_patch_off: f32,
        x_patch_off: f32,
        first: usize,
        tokens: usize,
    ) -> Result<*const f32> {
        let full_key =
            (f_p, h_p, w_p, y_patch_off.to_bits(), x_patch_off.to_bits(), first, tokens);
        // Taken back before the key is trusted: a table that gave way while idle is gone.
        if !self.pe.mem.take_active() {
            self.pe_key = None;
        }
        if self.pe_key == Some(full_key) {
            return Ok(self.pe.mem.as_ptr() as *const f32);
        }
        let d = self.head_dim;
        let axes_dim = [d - 4 * (d / 6), 2 * (d / 6), 2 * (d / 6)];
        let mut ids = Vec::with_capacity(tokens * 3);
        for token in first..first + tokens {
            let (ft, hp, wp) = (token / (h_p * w_p), token / w_p % h_p, token % w_p);
            if ft < f_p {
                ids.extend([ft as f32, y_patch_off + hp as f32, x_patch_off + wp as f32]);
            } else {
                ids.extend([0.0; 3]);
            }
        }
        let pe_f32 = build_comfy_embed_nd_2x2_f32(&ids, tokens, &axes_dim, 10000.0);
        let needed_bytes = (pe_f32.len() * 4).max(256);
        // Block graphs replay with the table's address, which stays put across the windows
        // of a pass and changes only when the table outgrows its memory or gave way while
        // idle.
        self.pe_key = None;
        if self.pe.fit(needed_bytes)? {
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
        }
        self.pe.mem.copy_from_host_async(
            0,
            bytemuck::cast_slice(&pe_f32),
            self.backend.compute_stream(),
        )?;
        self.pe_key = Some(full_key);
        Ok(self.pe.mem.as_ptr() as *const f32)
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        if self.scratch.fit((needed + 4095) & !4095)? {
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
        }
        Ok(self.scratch.mem.as_ptr() as *mut u8)
    }

    /// Lets the pool take the scratch memory back between passes. The next pass fits it
    /// again, and encodes the text again if its cache gave way.
    pub fn leave_workspace_idle(&mut self) {
        self.scratch.leave_idle();
        self.pe.leave_idle();
        self.ctx_cache.leave_idle();
        self.window_sub.leave_idle();
        if let Some(ws) = &mut self.window_ws {
            ws.leave_idle();
        }
    }

    /// Hoists static `text_embedding(context)` (+ optional `img_emb(clip_fea)`) AND, when all blocks reside in VMM,
    /// hoists all `num_layers` cross-attention `(K_ctx, V_ctx)` projections across all denoising steps!
    #[allow(clippy::too_many_arguments)]
    unsafe fn ensure_hoisted_context(
        &mut self,
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_txt: usize,
        clip_fea_bf16_dev: *const c_void,
        s_clip: usize,
        ctx_fp: u64,
        tmp_buf_a: *mut c_void,
        tmp_buf_b: *mut c_void,
        hook_mid_ptr: *mut c_void,
        lscratch: &LinearWorkspace<'_>,
    ) -> Result<()> {
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let stem = self.stem_head.hold_all()?;
        // Taken back before the fingerprint is trusted: a cache that gave way while idle
        // is gone.
        if !self.ctx_cache.mem.take_active() {
            self.cached_ctx_fp = 0;
        }
        let active_cross_hooks = self.has_active_cross_kv_hooks();
        let active_text_emb_hooks = self
            .hook_rt
            .as_ref()
            .map(|rt| {
                rt.has_active_site_idx(self.stem_hook_ids.text_0)
                    || rt.has_active_site_idx(self.stem_hook_ids.text_2)
            })
            .unwrap_or(false);

        if !active_cross_hooks
            && self.cached_ctx_fp == ctx_fp
            && ctx_fp != 0
            && self.cached_b_ctx == b_ctx
            && self.cached_s_txt == s_txt
            && self.cached_s_clip == s_clip
        {
            return Ok(());
        }
        // If only per-block `cross_k`/`cross_v` hooks are active (no `text_embedding` hooks) and `ctx_emb` is already cached,
        // skip re-running `text_embedding` and simply disable `hoisted_all_kv` so `cross_k`/`cross_v` run dynamically per step!
        if active_cross_hooks
            && !active_text_emb_hooks
            && self.cached_ctx_fp == ctx_fp
            && ctx_fp != 0
            && self.cached_b_ctx == b_ctx
            && self.cached_s_txt == s_txt
            && self.cached_s_clip == s_clip
        {
            if self.hoisted_all_kv {
                self.hoisted_all_kv = false;
                self.warmed_sigs.clear();
                self.streamer.invalidate_graphs();
            }
            return Ok(());
        }

        let align = |v: usize| (v + 255) & !255;
        let d = self.dim;
        let txt_bytes = align(b_ctx * s_txt * d * 2);
        let clip_bytes = align(b_ctx * s_clip * d * 2);
        let res_ptrs_opt = if active_cross_hooks {
            None
        } else {
            self.streamer.all_resident_ptrs()
        };
        let can_hoist_kv = res_ptrs_opt.is_some();

        let per_layer_kv_bytes = if can_hoist_kv {
            2 * txt_bytes + if s_clip > 0 { 2 * clip_bytes } else { 0 }
        } else {
            0
        };
        let total_needed =
            (txt_bytes + clip_bytes + self.num_layers * per_layer_kv_bytes).max(4096);
        // What the cache held is replaced below, whether or not it moves.
        self.cached_ctx_fp = 0;
        if self.ctx_cache.fit(total_needed)? {
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
        }

        let c_base = self.ctx_cache.mem.as_ptr() as *mut u8;
        let stem_base = stem[0];
        let stream = self.backend.compute_stream();

        // 1. `ctx_emb = text_embedding.2(gelu_tanh(text_embedding.0(context)))` -> `c_base[0..txt_bytes]`
        exec_linear(
            &self.backend,
            &self.text_emb_0,
            stem_base,
            context_bf16_dev,
            b_ctx * s_txt,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            tmp_buf_a,
            lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.text_0,
                context_bf16_dev,
                tmp_buf_a,
                hook_mid_ptr,
                b_ctx,
                s_txt,
                std::ptr::null(),
                false,
            )?;
        }
        if active_text_emb_hooks {
            dk_flux_mlp_act_strided_bf16(
                tmp_buf_a,
                self.text_emb_0.out_features as i64,
                tmp_buf_b,
                self.text_emb_2.in_features as i64,
                (b_ctx * s_txt) as i64,
                self.text_emb_2.in_features as i32,
                0,
                stream,
            );
            exec_linear(
                &self.backend,
                &self.text_emb_2,
                stem_base,
                tmp_buf_b,
                b_ctx * s_txt,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                c_base as *mut c_void,
                lscratch,
            )?;
            if let Some(ref rt) = self.hook_rt {
                rt.exec_site_idx_bf16(
                    self.stem_hook_ids.text_2,
                    tmp_buf_b,
                    c_base as *mut c_void,
                    hook_mid_ptr,
                    b_ctx,
                    s_txt,
                    std::ptr::null(),
                    false,
                )?;
            }
        } else {
            exec_linear(
                &self.backend,
                &self.text_emb_2,
                stem_base,
                tmp_buf_a,
                b_ctx * s_txt,
                DType::BF16,
                InputAct::GeluTanh,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                c_base as *mut c_void,
                lscratch,
            )?;
        }

        // 2. Optional `clip_emb = img_emb(clip_fea)` -> `c_base[txt_bytes .. txt_bytes + clip_bytes]`
        if s_clip > 0 && !clip_fea_bf16_dev.is_null() {
            if let Some(ie) = &self.img_emb {
                let stem_u8 = stem_base as *const u8;
                let clip_in = if let Some((ep_off, max_tok)) = ie.emb_pos_off {
                    let use_tok = s_clip.min(max_tok);
                    dinkster_hal::d2d_copy_async(
                        tmp_buf_a,
                        clip_fea_bf16_dev,
                        b_ctx * s_clip * 1280 * 2,
                        stream,
                    )?;
                    for bi in 0..b_ctx {
                        dk_add_inplace_bf16(
                            (tmp_buf_a as *mut u8).add(bi * s_clip * 1280 * 2) as *mut c_void,
                            stem_u8.add(ep_off) as *const c_void,
                            (use_tok * 1280) as i64,
                            stream,
                        );
                    }
                    tmp_buf_a as *const c_void
                } else {
                    clip_fea_bf16_dev
                };
                dk_layernorm_adaln_bf16(
                    clip_in,
                    stem_u8.add(ie.norm_in_w_off) as *const c_void,
                    stem_u8.add(ie.norm_in_b_off) as *const c_void,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    tmp_buf_b,
                    b_ctx as i32,
                    s_clip as i32,
                    1280,
                    1e-5,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &ie.fc1,
                    stem_base,
                    tmp_buf_b,
                    b_ctx * s_clip,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    tmp_buf_a,
                    lscratch,
                )?;
                dk_gelu_exact_bf16(tmp_buf_a, tmp_buf_a, (b_ctx * s_clip * 1280) as i64, stream);
                exec_linear(
                    &self.backend,
                    &ie.fc2,
                    stem_base,
                    tmp_buf_a,
                    b_ctx * s_clip,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    tmp_buf_b,
                    lscratch,
                )?;
                dk_layernorm_adaln_bf16(
                    tmp_buf_b,
                    stem_u8.add(ie.norm_out_w_off) as *const c_void,
                    stem_u8.add(ie.norm_out_b_off) as *const c_void,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    c_base.add(txt_bytes) as *mut c_void,
                    b_ctx as i32,
                    s_clip as i32,
                    d as i32,
                    1e-5,
                    stream,
                );
            }
        }

        // 3. When all blocks are VMM-resident, pre-project `K_ctx = norm_k(k(ctx_emb))` and `V_ctx = v(ctx_emb)` once!
        if let Some(res_ptrs) = res_ptrs_opt {
            let ctx_emb_ptr = c_base as *const c_void;
            let clip_emb_ptr = c_base.add(txt_bytes) as *const c_void;
            let kv_start = txt_bytes + clip_bytes;
            for (li, &blk_ptr) in res_ptrs.iter().enumerate() {
                let blk = &self.blocks[li];
                let blk_u8 = blk_ptr as *const u8;
                let layer_base = c_base.add(kv_start + li * per_layer_kv_bytes);
                let k_dst = layer_base as *mut c_void;
                let v_dst = layer_base.add(txt_bytes) as *mut c_void;

                exec_linear(
                    &self.backend,
                    &blk.cross_k,
                    blk_ptr,
                    ctx_emb_ptr,
                    b_ctx * s_txt,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    tmp_buf_a,
                    lscratch,
                )?;
                dk_rms_rope_2x2_strided_bf16(
                    tmp_buf_a,
                    (s_txt * d) as i64,
                    d as i64,
                    blk_u8.add(blk.cross_norm_k_off) as *const c_void,
                    std::ptr::null(),
                    1,
                    0,
                    k_dst,
                    (s_txt * d) as i64,
                    d as i64,
                    b_ctx as i32,
                    s_txt as i32,
                    self.num_heads as i32,
                    self.head_dim as i32,
                    2,
                    WAN_EPS,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &blk.cross_v,
                    blk_ptr,
                    ctx_emb_ptr,
                    b_ctx * s_txt,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    v_dst,
                    lscratch,
                )?;

                if s_clip > 0 {
                    if let (Some(ki), Some(nki_off), Some(vi)) =
                        (&blk.cross_k_img, blk.cross_norm_k_img_off, &blk.cross_v_img)
                    {
                        let ki_dst = layer_base.add(2 * txt_bytes) as *mut c_void;
                        let vi_dst = layer_base.add(2 * txt_bytes + clip_bytes) as *mut c_void;
                        exec_linear(
                            &self.backend,
                            ki,
                            blk_ptr,
                            clip_emb_ptr,
                            b_ctx * s_clip,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            tmp_buf_a,
                            lscratch,
                        )?;
                        dk_rms_rope_2x2_strided_bf16(
                            tmp_buf_a,
                            (s_clip * d) as i64,
                            d as i64,
                            blk_u8.add(nki_off) as *const c_void,
                            std::ptr::null(),
                            1,
                            0,
                            ki_dst,
                            (s_clip * d) as i64,
                            d as i64,
                            b_ctx as i32,
                            s_clip as i32,
                            self.num_heads as i32,
                            self.head_dim as i32,
                            2,
                            WAN_EPS,
                            stream,
                        );
                        exec_linear(
                            &self.backend,
                            vi,
                            blk_ptr,
                            clip_emb_ptr,
                            b_ctx * s_clip,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            vi_dst,
                            lscratch,
                        )?;
                    }
                }
            }
        }

        self.cached_ctx_fp = ctx_fp;
        self.cached_b_ctx = b_ctx;
        self.cached_s_txt = s_txt;
        self.cached_s_clip = s_clip;
        self.hoisted_all_kv = can_hoist_kv;
        Ok(())
    }

    /// Zero-copy GPU device-pointer forward pass for `Wan 2.1` and `Wan 2.2` (`1.3B`, `5B TI2V`, `14B` T2V & I2V).
    /// - `x_dev`: `[b, in_dim, f_orig, h_orig, w_orig]` in `x_dtype`
    /// - `timesteps_host`: `[b * mod_s]` (`mod_s == 1` for uniform timesteps, or `mod_s == f_p` / `s_vid` for `Wan 2.2 TI2V`)
    ///   (Already scaled by `ModelSamplingDiscreteFlow` `multiplier = 1000`, matching `WanModel.forward`)
    /// - `context_bf16_dev`: `[b_ctx, s_txt, text_dim]` (`BF16`, `b_ctx == b` or `b_ctx == 1`)
    /// - `clip_fea_bf16_dev`: optional `[b_ctx, s_clip, 1280]` (`BF16`, null / `s_clip = 0` for T2V / TI2V)
    /// - `out_dev`: `[b, out_dim, f_orig, h_orig, w_orig]` in `out_dtype`
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_txt: usize,
        ctx_fp: u64,
        clip_fea_bf16_dev: *const c_void,
        s_clip: usize,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        if !self.window_layers.is_empty() {
            let in_shape = Canonical5DShape::bcthw(b, self.in_dim, f_orig, h_orig, w_orig);
            let out_shape = Canonical5DShape::bcthw(b, self.out_dim, f_orig, h_orig, w_orig);
            let plan = CompositeWindowPlan::compile(
                FamilyMediaDescriptor::wan_video_dit(),
                out_shape,
                0,
                self.window_layers.clone(),
            )?;
            if plan.is_active() {
                let (max_tf, max_th, max_tw) = plan.max_window_dims();
                let in_eb = match x_dtype {
                    DType::BF16 | DType::F16 => 2,
                    _ => 4,
                };
                let align = |v: usize| (v + 255) & !255;
                let off_sub_in = 0usize;
                let off_sub_out = align(b * self.in_dim * max_tf * max_th * max_tw * in_eb);
                let sub_needed =
                    off_sub_out + align(b * self.out_dim * max_tf * max_th * max_tw * 2);
                self.window_sub.fit(sub_needed)?;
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
                } else {
                    self.window_ws.as_mut().unwrap().activate()?;
                }
                let t0 = timesteps_host.first().copied().unwrap_or(0.0);
                let step_i = match self.window_last_t {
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
                };
                let windows = plan.windows_for_step(step_i)?;
                self.window_ws.as_ref().unwrap().reset_accumulators()?;
                let sub_base = self.window_sub.mem.as_ptr() as *mut u8;
                let (pt, ph, pw) = self.patch_size;
                let full_fp = f_orig.div_ceil(pt);
                // Size the RoPE table for `max_tf` up front so variable-length causal windows (`6` -> `7`)
                // never move it mid-step.
                let (max_f, max_h, max_w) =
                    (max_tf.div_ceil(pt), max_th.div_ceil(ph), max_tw.div_ceil(pw));
                let _ =
                    self.ensure_pe_table(max_f, max_h, max_w, 0.0, 0.0, 0, max_f * max_h * max_w)?;

                for jw in &windows {
                    let sub_f = jw.eval_t_indices.len();
                    let sub_h = jw.h_indices.len();
                    let sub_w = jw.w_indices.len();
                    let sub_in_ptr = sub_base.add(off_sub_in) as *mut c_void;
                    let sub_out_ptr = sub_base.add(off_sub_out) as *mut c_void;
                    self.window_ws
                        .as_mut()
                        .unwrap()
                        .gather_joint_window_shaped(in_shape, jw, x_dev, sub_in_ptr, x_dtype)?;

                    let sub_t_host: Vec<f32> = if timesteps_host.len() == b * full_fp && pt == 1 {
                        let mut tv = Vec::with_capacity(b * sub_f);
                        for bi in 0..b {
                            for &fi in &jw.eval_t_indices {
                                tv.push(timesteps_host[bi * full_fp + fi]);
                            }
                        }
                        tv
                    } else {
                        timesteps_host[..b.min(timesteps_host.len())].to_vec()
                    };

                    let y_off = (jw.h_indices.first().copied().unwrap_or(0) / ph) as f32;
                    let x_off = (jw.w_indices.first().copied().unwrap_or(0) / pw) as f32;
                    self.forward_single_window_device(
                        sub_in_ptr,
                        x_dtype,
                        &sub_t_host,
                        context_bf16_dev,
                        b_ctx,
                        s_txt,
                        ctx_fp,
                        clip_fea_bf16_dev,
                        s_clip,
                        sub_out_ptr,
                        DType::BF16,
                        b,
                        sub_f,
                        sub_h,
                        sub_w,
                        y_off,
                        x_off,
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
            s_txt,
            ctx_fp,
            clip_fea_bf16_dev,
            s_clip,
            out_dev,
            out_dtype,
            b,
            f_orig,
            h_orig,
            w_orig,
            0.0,
            0.0,
        )
    }

    /// Zero-copy GPU device-pointer forward pass for `Wan VACE` (`wan2.1_vace_1.3B` / `14B`).
    /// - `vace_ctx_dev`: `[b, n_vace, vace_in_dim, f_orig, h_orig, w_orig]` in `vace_dtype`
    /// - `vace_strengths`: `[n_vace]` per-stream VACE residual scales
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_vace_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_txt: usize,
        ctx_fp: u64,
        clip_fea_bf16_dev: *const c_void,
        s_clip: usize,
        vace_ctx_dev: *const c_void,
        vace_dtype: DType,
        vace_strengths: &[f32],
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        if !self.has_vace() {
            bail!("WanEngine::forward_vace_device called on non-VACE Wan checkpoint");
        }
        if vace_ctx_dev.is_null() || vace_strengths.is_empty() {
            return self.forward_device(
                x_dev,
                x_dtype,
                timesteps_host,
                context_bf16_dev,
                b_ctx,
                s_txt,
                ctx_fp,
                clip_fea_bf16_dev,
                s_clip,
                out_dev,
                out_dtype,
                b,
                f_orig,
                h_orig,
                w_orig,
            );
        }
        self.forward_single_window_device_ext(
            x_dev,
            x_dtype,
            timesteps_host,
            context_bf16_dev,
            b_ctx,
            s_txt,
            ctx_fp,
            clip_fea_bf16_dev,
            s_clip,
            Some((vace_ctx_dev, vace_dtype, vace_strengths)),
            out_dev,
            out_dtype,
            b,
            f_orig,
            h_orig,
            w_orig,
            0.0,
            0.0,
            BlockSpan::whole(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_single_window_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_txt: usize,
        ctx_fp: u64,
        clip_fea_bf16_dev: *const c_void,
        s_clip: usize,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
        y_patch_off: f32,
        x_patch_off: f32,
    ) -> Result<()> {
        self.forward_single_window_device_ext(
            x_dev,
            x_dtype,
            timesteps_host,
            context_bf16_dev,
            b_ctx,
            s_txt,
            ctx_fp,
            clip_fea_bf16_dev,
            s_clip,
            None,
            out_dev,
            out_dtype,
            b,
            f_orig,
            h_orig,
            w_orig,
            y_patch_off,
            x_patch_off,
            BlockSpan::whole(),
            None,
        )
    }

    /// `forward_device` over this engine's block window, as one stage of a forward split
    /// over devices (`dinkster_nn::run_block_pipeline`). The first stage embeds `x_dev`;
    /// a later one takes the hidden state from `span.receive` and does not read `x_dev`.
    /// All but the last give theirs to `span.hand_on` and write nothing to `out_dev`; the
    /// last applies the head. Every stage embeds the text and the timestep itself. With
    /// the default span and no window this is the whole forward.
    ///
    /// # Safety
    ///
    /// As `forward_device`: the pointers name memory of this engine's backend that is
    /// valid for the shapes given.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_span_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_txt: usize,
        ctx_fp: u64,
        clip_fea_bf16_dev: *const c_void,
        s_clip: usize,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
        span: BlockSpan<'_>,
    ) -> Result<()> {
        if !self.window_layers.is_empty() {
            bail!("a forward over a span of blocks does not support context windows");
        }
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        self.forward_single_window_device_ext(
            x_dev,
            x_dtype,
            timesteps_host,
            context_bf16_dev,
            b_ctx,
            s_txt,
            ctx_fp,
            clip_fea_bf16_dev,
            s_clip,
            None,
            out_dev,
            out_dtype,
            b,
            f_orig,
            h_orig,
            w_orig,
            0.0,
            0.0,
            span,
            None,
        )
    }

    /// Limits the blocks this engine places and runs on its device to `window`, for a
    /// forward whose other blocks run on another device, or lifts the limit with `None`.
    /// See `BlockStreamer::set_block_window`.
    pub fn set_block_window(&mut self, window: Option<std::ops::Range<usize>>) -> Result<()> {
        if window.is_some() {
            self.refuse_what_a_block_window_cannot_carry()?;
        }
        self.streamer.set_block_window(window)
    }

    /// The blocks this engine is limited to, when it is.
    pub fn block_window(&self) -> Option<std::ops::Range<usize>> {
        self.streamer.block_window()
    }

    /// Device memory each block takes when it is resident whole.
    pub fn block_device_bytes(&self) -> Vec<usize> {
        self.streamer.block_device_bytes()
    }

    /// Device memory this engine's blocks can take on its device as the device is now.
    /// See `BlockStreamer::block_room_bytes`.
    pub fn block_room_bytes(&self) -> usize {
        self.streamer.block_room_bytes()
    }

    /// Whether a forward of this engine's checkpoint adds nothing to the hidden state
    /// but its blocks: the audio and face modules of the checkpoints that have them and
    /// an active camera add to it from buffers on one device.
    pub fn carries_only_hidden_state(&self) -> bool {
        self.s2v_spec.is_none() && self.animate_spec.is_none() && self.active_camera_nhwc_bf16.is_none()
    }

    /// Only the hidden state crosses between the devices of a block window. What a later
    /// device would need of its own is refused instead of left out: VACE, control
    /// residuals and the camera, audio and face modules add to the hidden state from
    /// buffers on one device, and context windows merge tiles there.
    fn refuse_what_a_block_window_cannot_carry(&self) -> Result<()> {
        if !self.vace_schedule_tables.is_empty() || self.modulated_block_ops.iter().any(|ops| !ops.is_empty()) {
            bail!("a block window does not carry control residuals between devices; detach the controls or run the model on one device");
        }
        if !self.carries_only_hidden_state() {
            bail!("a block window does not carry camera, audio or face conditioning between devices; run the model on one device");
        }
        if !self.window_layers.is_empty() {
            bail!("a block window does not support context windows; run the model on one device");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_wan_attention_block(
        be: &CudaBackend,
        blk: &WanBlockSpec,
        bh: Option<&WanBlockHookIds>,
        hook_rt_ref: Option<&AdapterHookRuntime>,
        hook_mid_ptr: *mut c_void,
        blk_gpu_ptr: *const c_void,
        x_target_ptr: *mut c_void,
        e0_ptr: *const u8,
        e0_b_stride: i64,
        e0_s_stride: i64,
        mod_s: usize,
        b: usize,
        b_ctx: usize,
        s_vid: usize,
        s_vid_unsplit: usize,
        s_txt: usize,
        s_clip: usize,
        d: usize,
        num_heads: usize,
        head_dim: usize,
        rot_pairs: usize,
        pe_ptr: *const f32,
        hoisted_kv_layer_base: Option<*const u8>,
        c_base: *const u8,
        txt_bytes: usize,
        clip_bytes: usize,
        norm_buf_ptr: *mut c_void,
        qkv_ff_ptr: *mut u8,
        q_buf_ptr: *mut c_void,
        k_buf_ptr: *mut c_void,
        v_stream_ptr: *mut c_void,
        attn_out_ptr: *mut c_void,
        pv_skip_eps: Option<f32>,
        pv_skip_cnt_ptr: *mut u64,
        pv_tot_cnt_ptr: *mut u64,
        lscratch: &LinearWorkspace<'_>,
        usp: Option<&Usp2dAttentionContext<'_>>,
    ) -> Result<()> {
        // A rank holds `s_vid` of the tokens one device runs, and a layer that multiplies
        // some row counts another way than others multiplies as that device would.
        let rows_vid = LinearRows::share_of(b * s_vid, b * s_vid_unsplit);
        let b_stream = be.compute_stream();
        let blk_u8 = blk_gpu_ptr as *const u8;
        let base_mod = blk_u8.add(blk.modulation_off);

        dk_layernorm_adaln_bf16(
            x_target_ptr,
            std::ptr::null(),
            std::ptr::null(),
            e0_ptr as *const c_void,
            e0_b_stride,
            e0_s_stride,
            e0_ptr.add(d * 2) as *const c_void,
            e0_b_stride,
            e0_s_stride,
            base_mod as *const c_void,
            base_mod.add(d * 2) as *const c_void,
            mod_s as i32,
            norm_buf_ptr,
            b as i32,
            s_vid as i32,
            d as i32,
            WAN_EPS,
            b_stream,
        );
        exec_linear(
            be,
            &blk.self_qkv,
            blk_gpu_ptr,
            norm_buf_ptr,
            rows_vid,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            qkv_ff_ptr as *mut c_void,
            lscratch,
        )?;
        if let (Some(rt), Some(h)) = (hook_rt_ref, bh) {
            rt.exec_site_idx_bf16(
                h.self_qkv,
                norm_buf_ptr,
                qkv_ff_ptr as *mut c_void,
                hook_mid_ptr,
                b,
                s_vid,
                std::ptr::null(),
                false,
            )?;
        }
        let qkv_s_stride = 3 * d;
        let qkv_b_stride = s_vid * qkv_s_stride;
        dk_rms_rope_2x2_strided_bf16(
            qkv_ff_ptr as *const c_void,
            qkv_b_stride as i64,
            qkv_s_stride as i64,
            blk_u8.add(blk.self_norm_q_off) as *const c_void,
            pe_ptr,
            1,
            rot_pairs as i32,
            q_buf_ptr,
            (s_vid * d) as i64,
            d as i64,
            b as i32,
            s_vid as i32,
            num_heads as i32,
            head_dim as i32,
            2,
            WAN_EPS,
            b_stream,
        );
        dk_rms_rope_2x2_strided_bf16(
            qkv_ff_ptr.add(d * 2) as *const c_void,
            qkv_b_stride as i64,
            qkv_s_stride as i64,
            blk_u8.add(blk.self_norm_k_off) as *const c_void,
            pe_ptr,
            1,
            rot_pairs as i32,
            k_buf_ptr,
            (s_vid * d) as i64,
            d as i64,
            b as i32,
            s_vid as i32,
            num_heads as i32,
            head_dim as i32,
            2,
            WAN_EPS,
            b_stream,
        );
        let mut ran_pv = false;
        if let Some(eps) = pv_skip_eps {
            ran_pv = dk_fp8_pvskip_attn_bf16(
                q_buf_ptr,
                (s_vid * d) as i64,
                d as i64,
                head_dim as i64,
                k_buf_ptr,
                (s_vid * d) as i64,
                d as i64,
                head_dim as i64,
                qkv_ff_ptr.add(2 * d * 2) as *const c_void,
                qkv_b_stride as i64,
                qkv_s_stride as i64,
                head_dim as i64,
                attn_out_ptr,
                (s_vid * d) as i64,
                d as i64,
                head_dim as i64,
                norm_buf_ptr,
                (b * s_vid + 128 * b) * d * 2 + b * s_vid * (d / 8) + b * d * 16 + 65536,
                b as i32,
                s_vid as i32,
                s_vid as i32,
                num_heads as i32,
                num_heads as i32,
                head_dim as i32,
                0,
                eps,
                pv_skip_cnt_ptr,
                pv_tot_cnt_ptr,
                b_stream,
            );
        }
        if usp.is_some() {
            // `s_vid` is this rank's share of the tokens: the others hold the rest of
            // the keys and values.
            dinkster_nn::exec_usp2d_attention_bf16_strided_out(
                q_buf_ptr,
                s_vid * d,
                d,
                k_buf_ptr,
                s_vid * d,
                d,
                qkv_ff_ptr.add(2 * d * 2) as *const c_void,
                qkv_b_stride,
                qkv_s_stride,
                attn_out_ptr,
                s_vid * d,
                d,
                b,
                s_vid,
                num_heads,
                num_heads,
                head_dim,
                false,
                usp,
            )?;
        } else if !ran_pv {
            dinkster_nn::runtime_ext::flash_attn_bf16_strided_out_pag_aware(
                q_buf_ptr,
                s_vid * d,
                d,
                k_buf_ptr,
                s_vid * d,
                d,
                qkv_ff_ptr.add(2 * d * 2) as *const c_void,
                qkv_b_stride,
                qkv_s_stride,
                attn_out_ptr,
                s_vid * d,
                d,
                b,
                s_vid,
                s_vid,
                num_heads,
                num_heads,
                head_dim,
                false,
                b_stream,
            )?;
        }
        exec_linear(
            be,
            &blk.self_o,
            blk_gpu_ptr,
            attn_out_ptr,
            rows_vid,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            norm_buf_ptr,
            lscratch,
        )?;
        if let (Some(rt), Some(h)) = (hook_rt_ref, bh) {
            rt.exec_site_idx_bf16(
                h.self_o,
                attn_out_ptr,
                norm_buf_ptr,
                hook_mid_ptr,
                b,
                s_vid,
                std::ptr::null(),
                false,
            )?;
        }
        dk_gated_residual_adaln_bf16(
            x_target_ptr,
            norm_buf_ptr,
            (s_vid * d) as i64,
            d as i64,
            e0_ptr.add(2 * d * 2) as *const c_void,
            e0_b_stride,
            e0_s_stride,
            base_mod.add(2 * d * 2) as *const c_void,
            mod_s as i32,
            b as i32,
            s_vid as i32,
            d as i32,
            b_stream,
        );

        let cross_in = if let Some(n3w) = blk.norm3_w_off {
            let n3b_ptr = blk
                .norm3_b_off
                .map(|o| blk_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            dk_layernorm_adaln_bf16(
                x_target_ptr,
                blk_u8.add(n3w) as *const c_void,
                n3b_ptr,
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                norm_buf_ptr,
                b as i32,
                s_vid as i32,
                d as i32,
                WAN_EPS,
                b_stream,
            );
            norm_buf_ptr as *const c_void
        } else {
            x_target_ptr as *const c_void
        };

        exec_linear(
            be,
            &blk.cross_q,
            blk_gpu_ptr,
            cross_in,
            rows_vid,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            qkv_ff_ptr as *mut c_void,
            lscratch,
        )?;
        if let (Some(rt), Some(h)) = (hook_rt_ref, bh) {
            rt.exec_site_idx_bf16(
                h.cross_q,
                cross_in,
                qkv_ff_ptr as *mut c_void,
                hook_mid_ptr,
                b,
                s_vid,
                std::ptr::null(),
                false,
            )?;
        }
        dk_rms_rope_2x2_strided_bf16(
            qkv_ff_ptr as *const c_void,
            (s_vid * d) as i64,
            d as i64,
            blk_u8.add(blk.cross_norm_q_off) as *const c_void,
            std::ptr::null(),
            1,
            0,
            q_buf_ptr,
            (s_vid * d) as i64,
            d as i64,
            b as i32,
            s_vid as i32,
            num_heads as i32,
            head_dim as i32,
            2,
            WAN_EPS,
            b_stream,
        );

        let (k_ctx_ptr, v_ctx_ptr) = if let Some(lb) = hoisted_kv_layer_base {
            (lb as *const c_void, lb.add(txt_bytes) as *const c_void)
        } else {
            let ctx_emb_ptr = c_base as *const c_void;
            exec_linear(
                be,
                &blk.cross_k,
                blk_gpu_ptr,
                ctx_emb_ptr,
                b_ctx * s_txt,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                qkv_ff_ptr as *mut c_void,
                lscratch,
            )?;
            if let (Some(rt), Some(h)) = (hook_rt_ref, bh) {
                rt.exec_site_idx_bf16(
                    h.cross_k,
                    ctx_emb_ptr,
                    qkv_ff_ptr as *mut c_void,
                    hook_mid_ptr,
                    b_ctx,
                    s_txt,
                    std::ptr::null(),
                    false,
                )?;
            }
            dk_rms_rope_2x2_strided_bf16(
                qkv_ff_ptr as *const c_void,
                (s_txt * d) as i64,
                d as i64,
                blk_u8.add(blk.cross_norm_k_off) as *const c_void,
                std::ptr::null(),
                1,
                0,
                k_buf_ptr,
                (s_txt * d) as i64,
                d as i64,
                b_ctx as i32,
                s_txt as i32,
                num_heads as i32,
                head_dim as i32,
                2,
                WAN_EPS,
                b_stream,
            );
            exec_linear(
                be,
                &blk.cross_v,
                blk_gpu_ptr,
                ctx_emb_ptr,
                b_ctx * s_txt,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                v_stream_ptr,
                lscratch,
            )?;
            if let (Some(rt), Some(h)) = (hook_rt_ref, bh) {
                rt.exec_site_idx_bf16(
                    h.cross_v,
                    ctx_emb_ptr,
                    v_stream_ptr,
                    hook_mid_ptr,
                    b_ctx,
                    s_txt,
                    std::ptr::null(),
                    false,
                )?;
            }
            (k_buf_ptr as *const c_void, v_stream_ptr as *const c_void)
        };

        let mut cross = dinkster_nn::current_attention_step_context();
        cross.site = dinkster_kernels::AttentionSite::TextCross;
        let _cross_attention = cross.install();
        let kv_b_stride = if b_ctx == 1 && b > 1 { 0 } else { s_txt * d };
        flash_attn_bf16_strided_out_checked(
            q_buf_ptr,
            s_vid * d,
            d,
            k_ctx_ptr,
            kv_b_stride,
            d,
            v_ctx_ptr,
            kv_b_stride,
            d,
            attn_out_ptr,
            s_vid * d,
            d,
            b,
            s_vid,
            s_txt,
            num_heads,
            num_heads,
            head_dim,
            false,
            b_stream,
        )?;

        if s_clip > 0 {
            if let (Some(ki_spec), Some(nki_off), Some(vi_spec)) =
                (&blk.cross_k_img, blk.cross_norm_k_img_off, &blk.cross_v_img)
            {
                let (ki_ptr, vi_ptr) = if let Some(lb) = hoisted_kv_layer_base {
                    let lb_i = lb.add(2 * txt_bytes);
                    (lb_i as *const c_void, lb_i.add(clip_bytes) as *const c_void)
                } else {
                    let clip_emb_ptr = c_base.add(txt_bytes) as *const c_void;
                    exec_linear(
                        be,
                        ki_spec,
                        blk_gpu_ptr,
                        clip_emb_ptr,
                        b_ctx * s_clip,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        qkv_ff_ptr as *mut c_void,
                        lscratch,
                    )?;
                    if let (Some(rt), Some(hid)) = (hook_rt_ref, bh.and_then(|h| h.cross_k_img)) {
                        rt.exec_site_idx_bf16(
                            hid,
                            clip_emb_ptr,
                            qkv_ff_ptr as *mut c_void,
                            hook_mid_ptr,
                            b_ctx,
                            s_clip,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    dk_rms_rope_2x2_strided_bf16(
                        qkv_ff_ptr as *const c_void,
                        (s_clip * d) as i64,
                        d as i64,
                        blk_u8.add(nki_off) as *const c_void,
                        std::ptr::null(),
                        1,
                        0,
                        k_buf_ptr,
                        (s_clip * d) as i64,
                        d as i64,
                        b_ctx as i32,
                        s_clip as i32,
                        num_heads as i32,
                        head_dim as i32,
                        2,
                        WAN_EPS,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        vi_spec,
                        blk_gpu_ptr,
                        clip_emb_ptr,
                        b_ctx * s_clip,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        v_stream_ptr,
                        lscratch,
                    )?;
                    if let (Some(rt), Some(hid)) = (hook_rt_ref, bh.and_then(|h| h.cross_v_img)) {
                        rt.exec_site_idx_bf16(
                            hid,
                            clip_emb_ptr,
                            v_stream_ptr,
                            hook_mid_ptr,
                            b_ctx,
                            s_clip,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    (k_buf_ptr as *const c_void, v_stream_ptr as *const c_void)
                };
                let clip_b_stride = if b_ctx == 1 && b > 1 { 0 } else { s_clip * d };
                let mut image = dinkster_nn::current_attention_step_context();
                image.site = dinkster_kernels::AttentionSite::ImageCross;
                let _image_attention = image.install();
                flash_attn_bf16_strided_out_checked(
                    q_buf_ptr,
                    s_vid * d,
                    d,
                    ki_ptr,
                    clip_b_stride,
                    d,
                    vi_ptr,
                    clip_b_stride,
                    d,
                    norm_buf_ptr,
                    s_vid * d,
                    d,
                    b,
                    s_vid,
                    s_clip,
                    num_heads,
                    num_heads,
                    head_dim,
                    false,
                    b_stream,
                )?;
                dk_add_inplace_bf16(attn_out_ptr, norm_buf_ptr, (b * s_vid * d) as i64, b_stream);
            }
        }

        exec_linear(
            be,
            &blk.cross_o,
            blk_gpu_ptr,
            attn_out_ptr,
            rows_vid,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::AddResidual,
            x_target_ptr,
            std::ptr::null(),
            std::ptr::null(),
            x_target_ptr,
            lscratch,
        )?;
        if let (Some(rt), Some(h)) = (hook_rt_ref, bh) {
            rt.exec_site_idx_bf16(
                h.cross_o,
                attn_out_ptr,
                x_target_ptr,
                hook_mid_ptr,
                b,
                s_vid,
                std::ptr::null(),
                false,
            )?;
        }

        dk_layernorm_adaln_bf16(
            x_target_ptr,
            std::ptr::null(),
            std::ptr::null(),
            e0_ptr.add(3 * d * 2) as *const c_void,
            e0_b_stride,
            e0_s_stride,
            e0_ptr.add(4 * d * 2) as *const c_void,
            e0_b_stride,
            e0_s_stride,
            base_mod.add(3 * d * 2) as *const c_void,
            base_mod.add(4 * d * 2) as *const c_void,
            mod_s as i32,
            norm_buf_ptr,
            b as i32,
            s_vid as i32,
            d as i32,
            WAN_EPS,
            b_stream,
        );
        exec_linear(
            be,
            &blk.ffn_0,
            blk_gpu_ptr,
            norm_buf_ptr,
            rows_vid,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            qkv_ff_ptr as *mut c_void,
            lscratch,
        )?;
        if let (Some(rt), Some(h)) = (hook_rt_ref, bh) {
            rt.exec_site_idx_bf16(
                h.ffn_0,
                norm_buf_ptr,
                qkv_ff_ptr as *mut c_void,
                hook_mid_ptr,
                b,
                s_vid,
                std::ptr::null(),
                false,
            )?;
        }
        let ffn2_hook_active = match (hook_rt_ref, bh) {
            (Some(rt), Some(h)) => rt.has_active_site_idx(h.ffn_2),
            _ => false,
        };
        if ffn2_hook_active {
            dk_flux_mlp_act_strided_bf16(
                qkv_ff_ptr as *const c_void,
                blk.ffn_0.out_features as i64,
                lscratch.scratch.act_buf,
                blk.ffn_2.in_features as i64,
                (b * s_vid) as i64,
                blk.ffn_2.in_features as i32,
                0,
                b_stream,
            );
            exec_linear(
                be,
                &blk.ffn_2,
                blk_gpu_ptr,
                lscratch.scratch.act_buf,
                rows_vid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                norm_buf_ptr,
                lscratch,
            )?;
            if let (Some(rt), Some(h)) = (hook_rt_ref, bh) {
                rt.exec_site_idx_bf16(
                    h.ffn_2,
                    lscratch.scratch.act_buf,
                    norm_buf_ptr,
                    hook_mid_ptr,
                    b,
                    s_vid,
                    std::ptr::null(),
                    false,
                )?;
            }
        } else {
            exec_linear(
                be,
                &blk.ffn_2,
                blk_gpu_ptr,
                qkv_ff_ptr as *const c_void,
                rows_vid,
                DType::BF16,
                InputAct::GeluTanh,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                norm_buf_ptr,
                lscratch,
            )?;
        }
        dk_gated_residual_adaln_bf16(
            x_target_ptr,
            norm_buf_ptr,
            (s_vid * d) as i64,
            d as i64,
            e0_ptr.add(5 * d * 2) as *const c_void,
            e0_b_stride,
            e0_s_stride,
            base_mod.add(5 * d * 2) as *const c_void,
            mod_s as i32,
            b as i32,
            s_vid as i32,
            d as i32,
            b_stream,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_single_window_device_ext(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_txt: usize,
        ctx_fp: u64,
        clip_fea_bf16_dev: *const c_void,
        s_clip: usize,
        vace_opt: Option<(*const c_void, DType, &[f32])>,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
        y_patch_off: f32,
        x_patch_off: f32,
        span: BlockSpan<'_>,
        split: Option<WanSplit<'_, '_>>,
    ) -> Result<()> {
        let window = self.streamer.block_window();
        span.blocks(window.clone(), self.num_layers)?;
        let BlockSpan { receive, hand_on } = span;
        if window.is_some() {
            if vace_opt.is_some() {
                bail!("a block window does not carry VACE context between devices; run the model on one device");
            }
            self.refuse_what_a_block_window_cannot_carry()?;
        }
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let stem = self.stem_head.hold_all()?;
        let (pt, ph, pw) = self.patch_size;
        let f_p = f_orig.div_ceil(pt);
        let h_p = h_orig.div_ceil(ph);
        let w_p = w_orig.div_ceil(pw);
        let s_all = f_p * h_p * w_p;
        // The tokens this call runs and how many of them are the latent's: all of them,
        // or one rank's share, which the last rank's padding fills up.
        let (tok_first, s_vid, tok_valid) = match &split {
            Some(split) => {
                self.ensure_splittable(&split.rank, b, s_all, vace_opt.is_some())?;
                (split.rank.first(), split.rank.local(), split.rank.valid())
            }
            None => (0, s_all, s_all),
        };
        // What a layer is told of a call over this rank's tokens: the rows one device
        // multiplies for all of them. The patch embedding is a dense layer, which
        // multiplies every row count the same way.
        let rows_vid = LinearRows::share_of(b * s_vid, b * s_all);
        let d = self.dim;
        let rot_pairs = self.head_dim / 2;

        let pe_ptr =
            self.ensure_pe_table(f_p, h_p, w_p, y_patch_off, x_patch_off, tok_first, s_vid)?;
        let align = |v: usize| (v + 255) & !255;

        // `timesteps_host`: `[b]` (`mod_s = 1`), `[b * f_p]` (per-frame -> expand to `s_vid`), or `[b * s_vid]` (per-token)
        let (t_expanded, mod_s) = if timesteps_host.len() <= b {
            let mut tv = Vec::with_capacity(b);
            for bi in 0..b {
                tv.push(timesteps_host[bi.min(timesteps_host.len() - 1)]);
            }
            (tv, 1usize)
        } else if timesteps_host.len() == b * f_p && f_p != s_all {
            let hw_p = h_p * w_p;
            let mut tv = Vec::with_capacity(b * s_all);
            for bi in 0..b {
                for fi in 0..f_p {
                    let v = timesteps_host[bi * f_p + fi];
                    for _ in 0..hw_p {
                        tv.push(v);
                    }
                }
            }
            (tv, s_all)
        } else if timesteps_host.len() == b * s_all {
            (timesteps_host.to_vec(), s_all)
        } else {
            bail!(
                "WanEngine: unexpected timesteps_host len {} for b={b}, f_p={f_p}, s_vid={s_all}",
                timesteps_host.len()
            );
        };
        // A rank reads the timesteps of its own tokens. Its padding repeats the last.
        let (t_expanded, mod_s) = if split.is_some() && mod_s > 1 {
            let own = (tok_first..tok_first + s_vid).map(|token| t_expanded[token.min(s_all - 1)]);
            (own.collect(), s_vid)
        } else {
            (t_expanded, mod_s)
        };

        let n_vace = vace_opt.as_ref().map(|(_, _, s)| s.len()).unwrap_or(0);
        let max_patch_in_feat = self.patch_embedding.in_features.max(
            self.vace_patch_embedding
                .as_ref()
                .map(|v| v.in_features)
                .unwrap_or(0),
        );

        let max_rows = (b * s_vid).max(b_ctx * s_txt.max(s_clip).max(1));
        let mut cur = 0usize;
        let off_x = cur;
        cur += align(b * s_vid * d * 2);
        let off_x_orig = cur;
        cur += if n_vace > 0 {
            align(b * s_vid * d * 2)
        } else {
            0
        };
        let off_vace_c = cur;
        cur += if n_vace > 0 {
            align(n_vace * b * s_vid * d * 2)
        } else {
            0
        };
        // Patches of the whole latent, whichever of them this call embeds.
        let off_patch_in = cur;
        cur += align(b * s_all * max_patch_in_feat * 2);
        let off_t_sin = cur;
        cur += align(b * mod_s * WAN_FREQ_DIM * 2);
        let off_e = cur; // [b, mod_s, d]
        cur += align(b * mod_s * d * 2);
        let off_e_silu = cur;
        cur += align(b * mod_s * d * 2);
        let off_e0 = cur; // [b, mod_s, 6 * d]
        cur += align(b * mod_s * 6 * d * 2);

        let off_norm_buf = cur;
        let norm_d = d.max(1280);
        cur += align(
            (max_rows + 128 * b) * norm_d * 2 + max_rows * (norm_d / 8) + b * norm_d * 16 + 65536,
        );
        let off_qkv_or_ff = cur; // [max_rows, max(3*d, ffn_dim)]
        cur += align(max_rows * (3 * d).max(self.ffn_dim) * 2);
        let off_q_buf = cur;
        cur += align(max_rows * d * 2);
        let off_k_buf = cur;
        cur += align(max_rows * d * 2);
        let off_v_stream = cur; // used only when `!hoisted_all_kv` for streamed cross-attn V
        cur += align(b_ctx * s_txt.max(s_clip).max(1) * d * 2);
        let off_attn_out = cur;
        cur += align(max_rows * self.head_linear.out_features.max(d) * 2);

        let max_k = self.ffn_dim.max(self.text_dim).max(d);
        // The widest output of a layer that runs on `max_rows` rows. The timestep projection
        // is wider, `6 * d`, and runs on `b * mod_s` rows: one a sample unless every token
        // has a timestep of its own.
        let max_n = (3 * d).max(self.ffn_dim);
        let mod_rows = b * mod_s;
        let off_q_i8 = cur;
        cur += if self.has_int8 {
            align(max_rows * max_k + 4096)
        } else {
            4096
        };
        let off_row_sc = cur;
        cur += if self.has_int8 {
            align(max_rows * 4 + 4096)
        } else {
            4096
        };
        let off_c_i32 = cur;
        cur += if self.has_int8 {
            align(((max_rows * max_n).max(mod_rows * 6 * d) * 4).max(48 << 20))
        } else {
            4096
        };
        let off_act_buf = cur;
        cur += if self.has_int8 {
            align(
                (max_rows * (3 * max_k + max_n).max(2 * d)).max(mod_rows * (3 * max_k + 6 * d)) * 2,
            )
        } else {
            align(max_rows * max_k * 2)
        };
        let off_hook_mid = cur;
        cur += self
            .hook_rt
            .as_ref()
            .map(|h| h.scratch_bytes_for_rows(max_rows))
            .unwrap_or(4096);
        let has_cam_active =
            self.camera_adapter.is_some() && self.active_camera_nhwc_bf16.is_some();
        let has_s2v_audio_active = self.s2v_spec.is_some() && self.active_s2v_audio_f32.is_some();
        let has_anim_face_active =
            self.animate_spec.is_some() && self.active_animate_face_f32.is_some();
        let off_cam_in = cur;
        cur += if has_cam_active {
            align(b * f_orig * h_orig * w_orig * 1536 * 2)
        } else {
            0
        };
        let off_cam_col = cur;
        cur += if has_cam_active {
            align(b * s_vid * (9 * d).max(6144) * 2)
        } else {
            0
        };
        let off_s2v_local = cur;
        cur += if has_s2v_audio_active || has_anim_face_active {
            align(b * f_p * 5 * d * 2)
        } else {
            0
        };
        let off_s2v_glob = cur;
        cur += if has_s2v_audio_active || has_anim_face_active {
            align(b * f_p * 5 * 2 * d * 2)
        } else {
            0
        };
        let off_s2v_mod = cur;
        cur += if has_s2v_audio_active || has_anim_face_active {
            align(b * f_p * (2 * d).max(5 * d) * 2)
        } else {
            0
        };

        let usp_layout = split.as_ref().map(|split| {
            let layout = Usp2dScratchLayout::plan(
                cur,
                split.rank.config,
                b,
                s_all,
                self.num_heads,
                self.head_dim,
            );
            cur = align(cur) + layout.total_bytes;
            layout
        });

        let s_base = self.ensure_scratch(cur)?;
        let hook_mid_ptr = s_base.add(off_hook_mid) as *mut c_void;
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };
        let lscratch = LinearWorkspace {
            scratch: &lscratch,
            available_bytes: off_act_buf - off_c_i32,
        };

        // 1. Hoist `text_embedding(context)` (+ all 40 layers' `K_ctx, V_ctx` when resident & unhooked)
        self.ensure_hoisted_context(
            context_bf16_dev,
            b_ctx,
            s_txt,
            clip_fea_bf16_dev,
            s_clip,
            ctx_fp,
            s_base.add(off_norm_buf) as *mut c_void,
            s_base.add(off_q_buf) as *mut c_void,
            hook_mid_ptr,
            &lscratch,
        )?;

        let stem_base = stem[0];
        let stream = self.backend.compute_stream();

        // The hidden state a stage hands to the next: the video tokens.
        let hidden = [CarriedBuf { ptr: s_base.add(off_x) as *mut c_void, bytes: b * s_vid * d * 2 }];
        if let Some(receive) = receive {
            receive(&self.backend, &hidden)?;
        } else {
            // 2. Patchify 3D `x_dev` `[B, C_in, F, H, W]` -> `patch_embedding` -> `x_buf` `[B, S_vid, dim]`
            let in_code = match x_dtype {
                DType::BF16 => 1,
                DType::F16 => 2,
                _ => 0,
            };
            dk_patchify_3d_to_bf16(
                x_dev,
                s_base.add(off_patch_in) as *mut c_void,
                b as i32,
                self.in_dim as i32,
                f_orig as i32,
                h_orig as i32,
                w_orig as i32,
                pt as i32,
                ph as i32,
                pw as i32,
                in_code,
                stream,
            );
            if tok_valid < s_vid {
                // Padding is zeros, so what a rank computes for it is the same in every pass.
                dinkster_hal::memset_async(
                    s_base.add(off_x + tok_valid * d * 2) as *mut c_void,
                    0,
                    (s_vid - tok_valid) * d * 2,
                    stream,
                )?;
            }
            exec_linear(
                &self.backend,
                &self.patch_embedding,
                stem_base,
                s_base.add(off_patch_in + tok_first * self.patch_embedding.in_features * 2)
                    as *const c_void,
                b * tok_valid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                s_base.add(off_x) as *mut c_void,
                &lscratch,
            )?;
            if let Some(ref rt) = self.hook_rt {
                rt.exec_site_idx_bf16(
                    self.stem_hook_ids.patch_emb,
                    s_base.add(off_patch_in) as *const c_void,
                    s_base.add(off_x) as *mut c_void,
                    hook_mid_ptr,
                    b,
                    s_vid,
                    std::ptr::null(),
                    false,
                )?;
            }
        }

        // 2a-ext. Optional `WanCamera` Plucker adapter, `Wan2.2-S2V` `trainable_cond_mask` + `cond_encoder` + `CausalAudioEncoder`, and `WanAnimate` `pose_patch_embedding` + `FaceEncoder`!
        if let (Some(ref cam), Some(ref cam_nhwc)) =
            (&self.camera_adapter, &self.active_camera_nhwc_bf16)
        {
            if cam_nhwc.len() == b * f_orig * h_orig * w_orig * 1536 {
                self.scratch.mem.copy_from_host_async(
                    off_cam_in,
                    bytemuck::cast_slice(cam_nhwc),
                    stream,
                )?;
                exec_wan_camera_adapter_add_bf16(
                    &self.backend,
                    cam,
                    stem_base,
                    s_base.add(off_cam_in) as *const c_void,
                    s_base.add(off_x) as *mut c_void,
                    s_base.add(off_cam_col) as *mut c_void,
                    s_base.add(off_q_buf) as *mut c_void,
                    s_base.add(off_k_buf) as *mut c_void,
                    b,
                    f_orig,
                    h_orig,
                    w_orig,
                    d,
                    lscratch.scratch,
                )?;
            }
        }
        if let Some(ref s2v) = self.s2v_spec {
            if let (Some(ref ce), Some(ref cv_f32)) =
                (&s2v.cond_encoder, &self.active_s2v_control_video_f32)
            {
                if cv_f32.len() == b * 16 * f_orig * h_orig * w_orig {
                    self.scratch.mem.copy_from_host_async(
                        off_norm_buf,
                        bytemuck::cast_slice(cv_f32),
                        stream,
                    )?;
                    dk_patchify_3d_to_bf16(
                        s_base.add(off_norm_buf) as *const c_void,
                        s_base.add(off_patch_in) as *mut c_void,
                        b as i32,
                        16,
                        f_orig as i32,
                        h_orig as i32,
                        w_orig as i32,
                        pt as i32,
                        ph as i32,
                        pw as i32,
                        0,
                        stream,
                    );
                    exec_linear(
                        &self.backend,
                        ce,
                        stem_base,
                        s_base.add(off_patch_in) as *const c_void,
                        b * s_vid,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::AddResidual,
                        s_base.add(off_x) as *mut c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        s_base.add(off_x) as *mut c_void,
                        &lscratch,
                    )?;
                }
            }
            // `WanModel_S2V.forward_orig` always adds `trainable_cond_mask[0]` onto `x`
            exec_add_cond_mask_row_bf16(
                &self.backend,
                stem_base,
                s2v.trainable_cond_mask_off,
                0,
                s_base.add(off_x) as *mut c_void,
                s_base.add(off_q_buf) as *mut c_void,
                b,
                s_vid,
                d,
            );
            if let Some(ref aud_f32) = self.active_s2v_audio_f32 {
                let (loc_bf16, glob_pre_bf16) =
                    encode_wan_s2v_audio_pre_final_bf16(s2v, aud_f32, b, f_p, d)?;
                self.scratch.mem.copy_from_host_async(
                    off_s2v_local,
                    bytemuck::cast_slice(&loc_bf16),
                    stream,
                )?;
                self.scratch.mem.copy_from_host_async(
                    off_s2v_mod,
                    bytemuck::cast_slice(&glob_pre_bf16),
                    stream,
                )?;
                exec_wan_s2v_finalize_global_audio_bf16(
                    &self.backend,
                    s2v,
                    stem_base,
                    s_base.add(off_s2v_mod) as *const c_void,
                    s_base.add(off_s2v_glob) as *mut c_void,
                    b * f_p,
                    d,
                    lscratch.scratch,
                )?;
            }
        }
        if let Some(ref anim) = self.animate_spec {
            if let (Some(ref ppe), Some((ref pose_f32, f_pose))) =
                (&anim.pose_patch_embedding, &self.active_animate_pose_f32)
            {
                if pose_f32.len() == b * 16 * (*f_pose) * h_orig * w_orig {
                    self.scratch.mem.copy_from_host_async(
                        off_norm_buf,
                        bytemuck::cast_slice(pose_f32),
                        stream,
                    )?;
                    exec_wan_animate_pose_add_bf16(
                        &self.backend,
                        ppe,
                        stem_base,
                        s_base.add(off_norm_buf) as *const c_void,
                        *f_pose,
                        s_base.add(off_x) as *mut c_void,
                        s_base.add(off_patch_in) as *mut c_void,
                        s_base.add(off_q_buf) as *mut c_void,
                        b,
                        f_p,
                        h_orig,
                        w_orig,
                        self.patch_size,
                        d,
                        lscratch.scratch,
                    )?;
                }
            }
            if let Some((ref face_f32, t_px, feat_dim)) = self.active_animate_face_f32 {
                let (pre_bf16, t3) =
                    encode_wan_animate_face_pre_proj_bf16(anim, face_f32, b, t_px, feat_dim)?;
                let zero_mot = vec![0u8; b * f_p * 5 * d * 2];
                self.scratch.mem.copy_from_host_async(
                    off_s2v_local,
                    &zero_mot,
                    stream,
                )?;
                if !pre_bf16.is_empty() {
                    self.scratch.mem.copy_from_host_async(
                        off_norm_buf,
                        bytemuck::cast_slice(&pre_bf16),
                        stream,
                    )?;
                    self.scratch.mem.copy_from_host_async(
                        off_s2v_mod,
                        bytemuck::cast_slice(&anim.face_padding_bf16),
                        stream,
                    )?;
                    exec_wan_animate_finalize_face_bf16(
                        &self.backend,
                        anim,
                        stem_base,
                        s_base.add(off_norm_buf) as *const c_void,
                        s_base.add(off_q_buf) as *mut c_void,
                        s_base.add(off_s2v_mod) as *const c_void,
                        s_base.add(off_s2v_local) as *mut c_void,
                        b,
                        t3,
                        f_p,
                        d,
                        lscratch.scratch,
                    )?;
                }
            }
        }

        // 2b. Optional VACE patchification (`vace_ctx [B, N_vace, vace_in_dim, F, H, W]` -> `c[0..N_vace] [B, S_vid, dim]`)
        if let (Some((vace_dev, vace_dt, _)), Some(ref vpe)) =
            (vace_opt, &self.vace_patch_embedding)
        {
            dinkster_hal::d2d_copy_async(
                s_base.add(off_x_orig) as *mut c_void,
                s_base.add(off_x) as *const c_void,
                b * s_vid * d * 2,
                stream,
            )?;
            let v_code = match vace_dt {
                DType::BF16 => 1,
                DType::F16 => 2,
                _ => 0,
            };
            let v_eb = vace_dt.byte_size();
            let one_stream_in_bytes = self.vace_in_dim * f_orig * h_orig * w_orig * v_eb;
            let one_patch_bytes = s_vid * vpe.in_features * 2;
            let one_c_bytes = b * s_vid * d * 2;
            for iii in 0..n_vace {
                for bi in 0..b {
                    let src_ptr = (vace_dev as *const u8)
                        .add((bi * n_vace + iii) * one_stream_in_bytes)
                        as *const c_void;
                    let dst_patch = s_base.add(off_patch_in + bi * one_patch_bytes) as *mut c_void;
                    dk_patchify_3d_to_bf16(
                        src_ptr,
                        dst_patch,
                        1,
                        self.vace_in_dim as i32,
                        f_orig as i32,
                        h_orig as i32,
                        w_orig as i32,
                        pt as i32,
                        ph as i32,
                        pw as i32,
                        v_code,
                        stream,
                    );
                }
                exec_linear(
                    &self.backend,
                    vpe,
                    stem_base,
                    s_base.add(off_patch_in) as *const c_void,
                    b * s_vid,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_vace_c + iii * one_c_bytes) as *mut c_void,
                    &lscratch,
                )?;
            }
        }

        // 3. `e = time_embedding(sinusoidal_1d(t))` -> `e0 = time_projection(silu(e))` (`[B, mod_s, 6 * dim]`)
        let t_sin_bf16 = build_flux_timestep_embedding_bf16(&t_expanded, WAN_FREQ_DIM, 1.0);
        self.scratch.mem.copy_from_host_async(
            off_t_sin,
            bytemuck::cast_slice(&t_sin_bf16),
            stream,
        )?;
        let n_mod = b * mod_s;
        // Timesteps of their own for the tokens are a rank's share of them as well.
        let rows_mod = if mod_s > 1 { LinearRows::share_of(n_mod, b * s_all) } else { n_mod.into() };
        exec_linear(
            &self.backend,
            &self.time_emb_0,
            stem_base,
            s_base.add(off_t_sin) as *const c_void,
            rows_mod,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_e_silu) as *mut c_void,
            &lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.time_0,
                s_base.add(off_t_sin) as *const c_void,
                s_base.add(off_e_silu) as *mut c_void,
                hook_mid_ptr,
                b,
                mod_s,
                std::ptr::null(),
                false,
            )?;
        }
        dk_silu_bf16(
            s_base.add(off_e_silu) as *const c_void,
            s_base.add(off_e_silu) as *mut c_void,
            (n_mod * d) as i64,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.time_emb_2,
            stem_base,
            s_base.add(off_e_silu) as *const c_void,
            rows_mod,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_e) as *mut c_void,
            &lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.time_2,
                s_base.add(off_e_silu) as *const c_void,
                s_base.add(off_e) as *mut c_void,
                hook_mid_ptr,
                b,
                mod_s,
                std::ptr::null(),
                false,
            )?;
        }
        dk_silu_bf16(
            s_base.add(off_e) as *const c_void,
            s_base.add(off_e_silu) as *mut c_void,
            (n_mod * d) as i64,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.time_proj_1,
            stem_base,
            s_base.add(off_e_silu) as *const c_void,
            rows_mod,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_e0) as *mut c_void,
            &lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.time_proj,
                s_base.add(off_e_silu) as *const c_void,
                s_base.add(off_e0) as *mut c_void,
                hook_mid_ptr,
                b,
                mod_s,
                std::ptr::null(),
                false,
            )?;
        }

        // 4. Stream / Replay all `num_layers` `WanAttentionBlock`s on `BlockStreamer`.
        let hook_mask = self
            .hook_rt
            .as_ref()
            .map(|h| h.active_hook_bitmask() & 0xFFF)
            .unwrap_or(0);
        let sig = (hook_mask << 52)
            | ((b as u64) << 48)
            | ((b_ctx as u64) << 44)
            | ((mod_s.min(2) as u64) << 42)
            | ((s_txt as u64) << 28)
            | ((s_vid as u64) << 4)
            | ((u64::from(self.hoisted_all_kv)) << 1)
            | (u64::from(s_clip > 0));
        let has_mod_ctrl = self.modulated_block_ops.iter().any(|v| !v.is_empty())
            || !self.vace_schedule_tables.is_empty()
            || has_s2v_audio_active
            || has_anim_face_active;
        // Ranks wait for each other inside their blocks, which a replayed graph cannot.
        let replayable = n_vace == 0 && !has_mod_ctrl && split.is_none();
        let graph_sig = (replayable && self.warmed_sigs.contains(&sig)).then_some(sig);

        // Made before the ranks meet: it creates the events Ring attention waits on.
        let usp = match (&split, &usp_layout) {
            (Some(split), Some(layout)) => {
                Some(split.rank.attention(&self.backend, s_base, layout)?)
            }
            _ => None,
        };
        let usp_ref = usp.as_ref();
        // A rank that fails drains its device before others may take its blocks: until
        // its peers learn of it, queued work can wait on them and reads these addresses.
        let _blocks = split.as_ref().and_then(|_| self.streamer.hold_addresses());
        let split = split;
        let rank_ref = split.as_ref().map(|split| &split.rank);

        let blocks_ref = &self.blocks;
        let block_hooks_ref = &self.block_hook_ids;
        let hook_rt_ref = self.hook_rt.as_ref();
        let vace_tables_ref = &self.vace_schedule_tables;
        let mod_ops_ref = &self.modulated_block_ops;
        let s2v_ref = self.s2v_spec.as_ref();
        let anim_ref = self.animate_spec.as_ref();
        let s2v_local_ptr = s_base.add(off_s2v_local) as *const c_void;
        let s2v_glob_ptr = s_base.add(off_s2v_glob);
        let s2v_mod_ptr = s_base.add(off_s2v_mod);
        let vace_step = if self.vace_layers > 0 {
            (self.num_layers / self.vace_layers).max(1)
        } else {
            1
        };
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let hoisted_all_kv = self.hoisted_all_kv;
        let c_base = self.ctx_cache.mem.as_ptr() as *const u8;
        let txt_bytes = align(b_ctx * s_txt * d * 2);
        let clip_bytes = align(b_ctx * s_clip * d * 2);
        let per_layer_kv_bytes = if hoisted_all_kv {
            2 * txt_bytes + if s_clip > 0 { 2 * clip_bytes } else { 0 }
        } else {
            0
        };
        let kv_start = txt_bytes + clip_bytes;

        let x_ptr = s_base.add(off_x) as *mut c_void;
        let x_orig_ptr = s_base.add(off_x_orig) as *mut c_void;
        let vace_c_base = s_base.add(off_vace_c);
        let vace_strengths_slice: &[f32] = vace_opt.as_ref().map(|(_, _, s)| *s).unwrap_or(&[]);
        let e0_ptr = s_base.add(off_e0);
        let norm_buf_ptr = s_base.add(off_norm_buf) as *mut c_void;
        let qkv_ff_ptr = s_base.add(off_qkv_or_ff);
        let q_buf_ptr = s_base.add(off_q_buf) as *mut c_void;
        let k_buf_ptr = s_base.add(off_k_buf) as *mut c_void;
        let v_stream_ptr = s_base.add(off_v_stream) as *mut c_void;
        let attn_out_ptr = s_base.add(off_attn_out) as *mut c_void;
        let pv_skip_eps = self.pv_skip_eps;
        let (pv_skip_cnt_ptr, pv_tot_cnt_ptr) = if let Some(ref v) = self.pv_skip_counts {
            (v.ptr_offset(0) as *mut u64, v.ptr_offset(8) as *mut u64)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };

        let e0_s_stride = if mod_s > 1 { (6 * d) as i64 } else { 0 };
        let e0_b_stride = (mod_s * 6 * d) as i64;

        let mut met = false;
        self.streamer.run_all(graph_sig, |li, blk_gpu_ptr, be| {
            if let (false, Some(rank)) = (met, rank_ref) {
                // Every rank has its memory and its weights before one waits in a kernel.
                rank.meet()?;
                met = true;
            }
            let blk = &blocks_ref[li];
            let bh = &block_hooks_ref[li];
            let hoisted_lb = if hoisted_all_kv {
                Some(c_base.add(kv_start + li * per_layer_kv_bytes))
            } else {
                None
            };
            Self::exec_wan_attention_block(
                be,
                blk,
                Some(bh),
                hook_rt_ref,
                hook_mid_ptr,
                blk_gpu_ptr,
                x_ptr,
                e0_ptr,
                e0_b_stride,
                e0_s_stride,
                mod_s,
                b,
                b_ctx,
                s_vid,
                s_all,
                s_txt,
                s_clip,
                d,
                num_heads,
                head_dim,
                rot_pairs,
                pe_ptr,
                hoisted_lb,
                c_base,
                txt_bytes,
                clip_bytes,
                norm_buf_ptr,
                qkv_ff_ptr,
                q_buf_ptr,
                k_buf_ptr,
                v_stream_ptr,
                attn_out_ptr,
                pv_skip_eps,
                pv_skip_cnt_ptr,
                pv_tot_cnt_ptr,
                &lscratch,
                usp_ref,
            )?;

            if n_vace > 0 {
                if let Some(ref vb) = blk.vace {
                    let b_stream = be.compute_stream();
                    let one_c_bytes = b * s_vid * d * 2;
                    for (iii, &strength) in vace_strengths_slice.iter().enumerate() {
                        let c_iii_ptr = vace_c_base.add(iii * one_c_bytes) as *mut c_void;
                        if let Some(ref bp_spec) = vb.before_proj {
                            exec_linear(
                                be,
                                bp_spec,
                                blk_gpu_ptr,
                                c_iii_ptr,
                                b * s_vid,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                1e-6,
                                EpilogueMode::None,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null(),
                                norm_buf_ptr,
                                &lscratch,
                            )?;
                            dinkster_hal::d2d_copy_async(
                                c_iii_ptr,
                                norm_buf_ptr,
                                one_c_bytes,
                                b_stream,
                            )?;
                            dk_add_inplace_bf16(
                                c_iii_ptr,
                                x_orig_ptr,
                                (b * s_vid * d) as i64,
                                b_stream,
                            );
                        }
                        Self::exec_wan_attention_block(
                            be,
                            &vb.inner,
                            None,
                            None,
                            std::ptr::null_mut(),
                            blk_gpu_ptr,
                            c_iii_ptr,
                            e0_ptr,
                            e0_b_stride,
                            e0_s_stride,
                            mod_s,
                            b,
                            b_ctx,
                            s_vid,
                            s_vid,
                            s_txt,
                            0, // VACE blocks attend over text tokens only (`context_img_len = None`)
                            d,
                            num_heads,
                            head_dim,
                            rot_pairs,
                            pe_ptr,
                            None,
                            c_base,
                            txt_bytes,
                            0,
                            norm_buf_ptr,
                            qkv_ff_ptr,
                            q_buf_ptr,
                            k_buf_ptr,
                            v_stream_ptr,
                            attn_out_ptr,
                            pv_skip_eps,
                            pv_skip_cnt_ptr,
                            pv_tot_cnt_ptr,
                            &lscratch,
                            None,
                        )?;
                        exec_linear(
                            be,
                            &vb.after_proj,
                            blk_gpu_ptr,
                            c_iii_ptr,
                            b * s_vid,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            norm_buf_ptr,
                            &lscratch,
                        )?;
                        if let Some(&tbl_ptr) = vace_tables_ref.get(iii) {
                            if !tbl_ptr.is_null() {
                                let vace_blk_idx = li / vace_step;
                                (&*tbl_ptr).accumulate_into_bf16(
                                    norm_buf_ptr,
                                    s_vid * d,
                                    x_ptr,
                                    s_vid * d,
                                    0,
                                    vace_blk_idx,
                                    b,
                                    b,
                                    f_p,
                                    h_p,
                                    w_p,
                                    d,
                                    true,
                                );
                            }
                        } else if strength.abs() > 1e-12 {
                            dk_scaled_add_bf16(
                                x_ptr,
                                norm_buf_ptr,
                                strength,
                                (b * s_vid * d) as i64,
                                b_stream,
                            );
                        }
                    }
                }
            }
            if let Some(ops) = mod_ops_ref.get(li) {
                for op in ops {
                    (&*op.table_ptr).accumulate_into_bf16(
                        op.src_bf16_addr as *const c_void,
                        s_vid * d,
                        x_ptr,
                        s_vid * d,
                        0,
                        op.block_idx,
                        b,
                        op.src_b,
                        f_p,
                        h_p,
                        w_p,
                        d,
                        true,
                    );
                }
            }
            if has_s2v_audio_active {
                if let Some(s2v) = s2v_ref {
                    if let Some(inj) = s2v.injectors.iter().find(|x| x.block_id == li) {
                        exec_wan_s2v_audio_injector_bf16(
                            be,
                            inj,
                            stem_base,
                            x_ptr,
                            s2v_local_ptr,
                            s2v_glob_ptr as *const c_void,
                            s2v_mod_ptr,
                            norm_buf_ptr,
                            q_buf_ptr,
                            k_buf_ptr,
                            qkv_ff_ptr as *mut c_void,
                            attn_out_ptr,
                            b,
                            f_p,
                            h_p * w_p,
                            d,
                            num_heads,
                            head_dim,
                            lscratch.scratch,
                        )?;
                    }
                }
            }
            if has_anim_face_active && li % 5 == 0 {
                if let Some(anim) = anim_ref {
                    if let Some(fb) = anim.fuser_blocks.get(li / 5) {
                        exec_wan_animate_face_fuser_bf16(
                            be,
                            fb,
                            stem_base,
                            x_ptr,
                            s2v_local_ptr,
                            norm_buf_ptr,
                            s2v_mod_ptr as *mut c_void,
                            q_buf_ptr,
                            s2v_glob_ptr,
                            attn_out_ptr,
                            b,
                            f_p,
                            h_p * w_p,
                            d,
                            num_heads,
                            head_dim,
                            lscratch.scratch,
                        )?;
                    }
                }
            }
            Ok(())
        })?;

        if replayable {
            self.warmed_sigs.insert(sig);
        }

        if let Some(hand_on) = hand_on {
            // The next stage copies the hidden state out of the scratch memory, which
            // stays as it is until `leave_workspace_idle`.
            self.backend.sync_compute()?;
            return hand_on(&self.backend, &hidden);
        }

        // 5. `head`: `LayerNorm(x) * (1 + head.modulation[1] + e) + (head.modulation[0] + e)` -> `head.head` -> 3D unpatchify!
        let head_mod_base = (stem_base as *const u8).add(self.head_modulation_off);
        let e_s_stride = if mod_s > 1 { d as i64 } else { 0 };
        let e_b_stride = (mod_s * d) as i64;
        dk_layernorm_adaln_bf16(
            x_ptr,
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_e) as *const c_void,
            e_b_stride,
            e_s_stride,
            s_base.add(off_e) as *const c_void,
            e_b_stride,
            e_s_stride,
            head_mod_base as *const c_void,
            head_mod_base.add(d * 2) as *const c_void,
            mod_s as i32,
            norm_buf_ptr,
            b as i32,
            s_vid as i32,
            d as i32,
            WAN_EPS,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.head_linear,
            stem_base,
            norm_buf_ptr,
            rows_vid,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            attn_out_ptr,
            &lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.head,
                norm_buf_ptr,
                attn_out_ptr,
                hook_mid_ptr,
                b,
                s_vid,
                std::ptr::null(),
                false,
            )?;
        }

        if let Some(WanSplit { rank, rows }) = split {
            rows.resize(tok_valid * self.head_linear.out_features * 2, 0);
            self.scratch.mem.copy_to_host_async(off_attn_out, rows.as_mut_slice(), stream)?;
            self.backend.sync_compute()?;
            // A request can arrive while the last queued blocks run on the device.
            self.backend.check_cancelled()?;
            rank.finish();
            return Ok(());
        }
        self.unpatchify_head_rows(attn_out_ptr, out_dev, out_dtype, b, f_orig, h_orig, w_orig);
        Ok(())
    }

    /// Writes the latent `[b, out_dim, f, h, w]` whose head rows are at `rows_bf16_dev`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn unpatchify_head_rows(
        &self,
        rows_bf16_dev: *const c_void,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
    ) {
        let (pt, ph, pw) = self.patch_size;
        let tokens = f_orig.div_ceil(pt) * h_orig.div_ceil(ph) * w_orig.div_ceil(pw);
        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            rows_bf16_dev,
            (tokens * self.head_linear.out_features) as i64,
            out_dev,
            b as i32,
            self.out_dim as i32,
            f_orig as i32,
            h_orig as i32,
            w_orig as i32,
            pt as i32,
            ph as i32,
            pw as i32,
            1, // Wan `einsum('bfhwpqrc->bcfphqwr')` `(pt, ph, pw, c)` order!
            out_code,
            self.backend.compute_stream(),
        );
    }

    /// Why this engine cannot run its part of a forward whose tokens are divided among
    /// ranks, if it cannot. Everything here either reads tokens another rank holds or
    /// stands in for the attention the ranks exchange.
    fn ensure_splittable(
        &self,
        rank: &SequenceRank<'_>,
        b: usize,
        tokens: usize,
        vace: bool,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.backend, rank.clique.backend(rank.rank)) {
            bail!("Wan rank {} does not run on its rank's device", rank.rank);
        }
        if b != 1 {
            bail!("Wan sequence splitting runs one latent at a time, not a batch of {b}");
        }
        if tokens != rank.tokens {
            bail!("The ranks divide {} tokens and the latent has {tokens}", rank.tokens);
        }
        rank.ensure_every_rank_holds_tokens()?;
        if !self.num_heads.is_multiple_of(rank.config.ulysses_degree) {
            bail!(
                "{} attention heads do not divide among {} ranks",
                self.num_heads,
                rank.config.ulysses_degree
            );
        }
        let refused = [
            (self.hook_rt.is_some(), "adapter hooks"),
            (!self.window_layers.is_empty(), "context windows"),
            (self.pv_skip_eps.is_some(), "PV-skip attention"),
            (vace || !self.vace_schedule_tables.is_empty(), "VACE"),
            (self.modulated_block_ops.iter().any(|ops| !ops.is_empty()), "control residuals"),
            (self.active_camera_nhwc_bf16.is_some(), "camera control"),
            (self.streamer.block_window().is_some(), "a model limited to a block window"),
            (self.sequence_heads.is_none(), "speech-to-video or Animate checkpoints"),
        ];
        if let Some((_, what)) = refused.iter().find(|(set, _)| *set) {
            bail!("Wan sequence splitting does not support {what}");
        }
        Ok(())
    }

    /// One rank's part of a forward of one latent whose tokens are divided among the
    /// ranks of `rank.clique`: it embeds its own tokens, runs every block on them with
    /// self-attention exchanged through `rank`, and applies the head to them. The text
    /// is this rank's own copy. Returns the head's BF16 rows for the rank's tokens that
    /// are not padding, for `unpatchify_sequence_rows`.
    ///
    /// # Safety
    /// The pointers are on this engine's device and hold what the lengths say.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_sequence_rank(
        &mut self,
        rank: SequenceRank<'_>,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        s_txt: usize,
        ctx_fp: u64,
        clip_fea_bf16_dev: *const c_void,
        s_clip: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<Vec<u8>> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        let mut rows = Vec::new();
        self.forward_single_window_device_ext(
            x_dev,
            x_dtype,
            timesteps_host,
            context_bf16_dev,
            1,
            s_txt,
            ctx_fp,
            clip_fea_bf16_dev,
            s_clip,
            None,
            std::ptr::null_mut(),
            DType::F32,
            1,
            f_orig,
            h_orig,
            w_orig,
            0.0,
            0.0,
            BlockSpan::whole(),
            Some(WanSplit { rank, rows: &mut rows }),
        )?;
        Ok(rows)
    }

    /// Writes the latent `[1, out_dim, f, h, w]` to `out_dev` from the rows the ranks of
    /// a sequence-split forward returned, joined in rank order.
    ///
    /// # Safety
    /// `out_dev` is on this engine's device and holds the latent in `out_dtype`.
    pub unsafe fn unpatchify_sequence_rows(
        &mut self,
        rows_bf16: &[u8],
        out_dev: *mut c_void,
        out_dtype: DType,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<()> {
        let (pt, ph, pw) = self.patch_size;
        let tokens = f_orig.div_ceil(pt) * h_orig.div_ceil(ph) * w_orig.div_ceil(pw);
        if rows_bf16.len() != tokens * self.head_linear.out_features * 2 {
            bail!("The ranks returned {} bytes of rows for {tokens} tokens", rows_bf16.len());
        }
        let rows_dev = self.ensure_scratch(rows_bf16.len())?;
        self.scratch.mem.copy_from_host_async(0, rows_bf16, self.backend.compute_stream())?;
        self.unpatchify_head_rows(rows_dev as *const c_void, out_dev, out_dtype, 1, f_orig, h_orig, w_orig);
        Ok(())
    }

    /// Host convenience method for CLI / Rust tests.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_host_f32(
        &mut self,
        x_bcfhw: &[f32],
        timesteps: &[f32],
        context_f32: &[f32],
        b_ctx: usize,
        s_txt: usize,
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<Vec<f32>> {
        let stream = self.backend.compute_stream();
        let ctx_bf16: Vec<bf16> = context_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let fp = crate::conditioning_key(&ctx_bf16);
        let out_elems = b * self.out_dim * f_orig * h_orig * w_orig;

        // Input, text and output share one workspace for the call.
        let align = |v: usize| (v + 255) & !255;
        let off_ctx = align(x_bcfhw.len() * 4);
        let off_out = off_ctx + align(ctx_bf16.len() * 2);
        let io = ManagedWorkspace::with_bytes(&self.backend, off_out + (out_elems * 4).max(256))?;
        io.copy_from_host_async(0, bytemuck::cast_slice(x_bcfhw), stream)?;
        io.copy_from_host_async(off_ctx, bytemuck::cast_slice(&ctx_bf16), stream)?;

        unsafe {
            self.forward_device(
                io.as_ptr(),
                DType::F32,
                timesteps,
                io.ptr_offset(off_ctx),
                b_ctx,
                s_txt,
                fp,
                std::ptr::null(),
                0,
                io.ptr_offset(off_out),
                DType::F32,
                b,
                f_orig,
                h_orig,
                w_orig,
            )?;
        }

        let mut out = vec![0.0f32; out_elems];
        io.copy_to_host_async(off_out, bytemuck::cast_slice_mut(&mut out), stream)?;
        self.backend.sync_compute()?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_vace_host_f32(
        &mut self,
        x_bcfhw: &[f32],
        timesteps: &[f32],
        context_f32: &[f32],
        b_ctx: usize,
        s_txt: usize,
        vace_context_f32: &[f32],
        vace_strengths: &[f32],
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<Vec<f32>> {
        if !self.has_vace() {
            bail!("WanEngine::forward_vace_host_f32 called on non-VACE Wan checkpoint");
        }
        let n_vace = vace_strengths.len();
        let expected_vace = b * n_vace * self.vace_in_dim * f_orig * h_orig * w_orig;
        if vace_context_f32.len() != expected_vace {
            bail!(
                "vace_context len {} != expected {}",
                vace_context_f32.len(),
                expected_vace
            );
        }
        let stream = self.backend.compute_stream();
        let ctx_bf16: Vec<bf16> = context_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let fp = crate::conditioning_key(&ctx_bf16);
        let out_elems = b * self.out_dim * f_orig * h_orig * w_orig;

        // Input, text, VACE context and output share one workspace for the call.
        let align = |v: usize| (v + 255) & !255;
        let off_ctx = align(x_bcfhw.len() * 4);
        let off_vace = off_ctx + align(ctx_bf16.len() * 2);
        let off_out = off_vace + align(vace_context_f32.len() * 4);
        let io = ManagedWorkspace::with_bytes(&self.backend, off_out + (out_elems * 4).max(256))?;
        io.copy_from_host_async(0, bytemuck::cast_slice(x_bcfhw), stream)?;
        io.copy_from_host_async(off_ctx, bytemuck::cast_slice(&ctx_bf16), stream)?;
        io.copy_from_host_async(off_vace, bytemuck::cast_slice(vace_context_f32), stream)?;

        unsafe {
            self.forward_vace_device(
                io.as_ptr(),
                DType::F32,
                timesteps,
                io.ptr_offset(off_ctx),
                b_ctx,
                s_txt,
                fp,
                std::ptr::null(),
                0,
                io.ptr_offset(off_vace),
                DType::F32,
                vace_strengths,
                io.ptr_offset(off_out),
                DType::F32,
                b,
                f_orig,
                h_orig,
                w_orig,
            )?;
        }

        let mut out = vec![0.0f32; out_elems];
        io.copy_to_host_async(off_out, bytemuck::cast_slice_mut(&mut out), stream)?;
        self.backend.sync_compute()?;
        Ok(out)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "wan_engine",
            self.stem_head.block_caps_bytes()[0],
            scratch_estimate_bytes,
            self.streamer.block_caps_bytes(),
        )
    }
}

impl ParkableStage for WanEngine {
    fn stage_name(&self) -> &str {
        "wan_engine"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let mut freed = 0usize;
        self.warmed_sigs.clear();
        freed += self.scratch.release()?;
        freed += self.pe.release()?;
        self.pe_key = None;
        freed += self.ctx_cache.release()?;
        self.cached_ctx_fp = 0;
        self.hoisted_all_kv = false;
        if let Some(w) = self.window_ws.take() {
            freed += w.mapped_vmm_bytes();
        }
        freed += self.window_sub.release()?;
        freed += self.stem_head.park_to_pinned_host()?;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = 0usize;
        mapped += self.stem_head.resume_from_pinned_host(0)?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(shift: f64, steps: usize, sampler: SamplerKind) -> Vec<u32> {
        let sigmas = simple_sample_schedule(shift, steps, sampler).unwrap();
        sigmas.iter().map(|sigma| sigma.to_bits()).collect()
    }

    /// ComfyUI's KSampler sigmas for the `simple` scheduler behind `ModelSamplingSD3`,
    /// read from ComfyUI at shift 8: 20 steps of `uni_pc`, as the Wan 2.2 TI2V template
    /// samples, and 4 steps of `euler`. UniPC is given one more interval and loses its
    /// last nonzero sigma.
    #[test]
    fn simple_schedule_matches_comfyui_model_sampling_discrete_flow() {
        let uni_pc = [
            0x3f800000u32, 0x3f7e6e77, 0x3f7caf34, 0x3f7acfb1, 0x3f78b528, 0x3f76617c,
            0x3f73d9a2, 0x3f70f661, 0x3f6dc863, 0x3f6a1a9a, 0x3f65e53c, 0x3f6124a4,
            0x3f5b7bbe, 0x3f54c957, 0x3f4cec37, 0x3f431cd3, 0x3f371dfa, 0x3f276163,
            0x3f125bdc, 0x3eeb2d53, 0,
        ];
        assert_eq!(bits(8.0, 20, SamplerKind::UniPc), uni_pc);
        let euler = [0x3f800000u32, 0x3f75c28f, 0x3f638e39, 0x3f3a2e8c, 0];
        assert_eq!(bits(8.0, 4, SamplerKind::Euler), euler);
        // A shift of one leaves the table linear in the timestep.
        assert_eq!(bits(1.0, 4, SamplerKind::Euler), [1.0f32, 0.75, 0.5, 0.25, 0.0].map(f32::to_bits));
    }
}
