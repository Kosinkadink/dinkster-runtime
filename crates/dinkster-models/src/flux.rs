//! Unified Hybrid MMDiT Engine (`FluxEngine`: `Flux.1-dev`, `Flux.1-schnell`, `Flux.2-Klein`)
//! Built on `BlockStreamer` (96 GiB full VMM residency + 24 GiB / 8 GiB async DMA streaming + per-block `CudaGraph`s),
//! ComfyUI's unified `[B, S, D/2, 2, 2]` `EmbedND` RoPE (`dk_rms_rope_2x2_strided_bf16`),
//! fused `dk_layernorm_adaln_bf16` + `dk_gated_residual_adaln_bf16`, and zero-copy strided `SingleStreamBlock`
//! `[attn | mlp_act]` fusion (eliminating 13+ GB of `torch.split` / `torch.cat` HBM traffic per step).

use crate::unet::UnetModulatedResidualOp;
use anyhow::{bail, Context, Result};
use dinkster_hal::{
    multigpu::MultiGpuCommClique, CudaBackend, DType, ManagedWorkspace, VmmAllocation,
};
use dinkster_kernels::{
    dk_copy_2d_strided_bf16, dk_flux_mlp_act_strided_bf16, dk_fp8_pvskip_attn_bf16,
    dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16, dk_fused_qk_rms_rope_2x2_inplace_bf16,
    dk_gated_residual_adaln_bf16, dk_layernorm_adaln_bf16, dk_patchify_3d_to_bf16,
    dk_rms_norm_bf16, dk_rms_rope_2x2_strided_bf16, dk_scaled_add_bf16, dk_silu_bf16,
    dk_unpatchify_3d_from_bf16, EpilogueMode, InputAct,
};
use dinkster_nn::adapter_hooks::{AdapterHookRuntime, AdapterHookSpec, LayerTargetDesc};
use dinkster_nn::multigpu_primitives::{
    exec_usp2d_attention_bf16, exec_usp2d_attention_bf16_strided_out, Usp2dAttentionContext,
    Usp2dConfig, Usp2dScratchLayout,
};
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::window_plan::{
    Canonical5DShape, CompositeWindowPlan, FamilyMediaDescriptor, GpuWindowMergeWorkspace,
    WindowPlanLayer,
};
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, BlobSink,
    BlockSpan, BlockStreamer, CarriedBuf, LinearScratch, LinearSpec, SequenceRank, StreamShare,
};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::SamplerKind;
use half::bf16;
use std::collections::HashSet;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const FLUX_LN_EPS: f32 = 1e-6;
const FLUX_QK_RMS_EPS: f32 = f32::EPSILON;

// ============================================================================
// Unified ComfyUI `EmbedND` `[num_tokens, D/2, 2, 2]` RoPE Table Builder
// (`comfy/ldm/flux/math.py:rope` + `comfy/ldm/flux/layers.py:EmbedND`)
// Shared across `Flux.1`, `Flux.2`, `Chroma`, `Wan 2.1`, and `Wan 2.2`.
// ============================================================================

pub fn build_comfy_embed_nd_2x2_f32(
    ids: &[f32], // [num_tokens * axes_dim.len()]
    num_tokens: usize,
    axes_dim: &[usize],
    theta: f64,
) -> Vec<f32> {
    let n_axes = axes_dim.len();
    assert_eq!(ids.len(), num_tokens * n_axes);
    let total_pairs: usize = axes_dim.iter().map(|&d| d / 2).sum();

    let mut axis_omegas: Vec<Vec<f64>> = Vec::with_capacity(n_axes);
    for &dim in axes_dim {
        assert!(dim % 2 == 0, "RoPE axis dim {dim} must be even");
        let pairs = dim / 2;
        let mut om = Vec::with_capacity(pairs);
        for k in 0..pairs {
            let scale = (2 * k) as f64 / (dim as f64);
            om.push(1.0 / theta.powf(scale));
        }
        axis_omegas.push(om);
    }

    let mut out = vec![0.0f32; num_tokens * total_pairs * 4];
    for t in 0..num_tokens {
        let pos_row = &ids[t * n_axes..(t + 1) * n_axes];
        let dst_tok = &mut out[t * total_pairs * 4..(t + 1) * total_pairs * 4];
        let mut p_cursor = 0usize;
        for (ax, omegas) in axis_omegas.iter().enumerate() {
            let pos = pos_row[ax] as f64;
            for &omega in omegas {
                let ang = pos * omega;
                let c = ang.cos() as f32;
                let s = ang.sin() as f32;
                let base = p_cursor * 4;
                dst_tok[base] = c;
                dst_tok[base + 1] = -s;
                dst_tok[base + 2] = s;
                dst_tok[base + 3] = c;
                p_cursor += 1;
            }
        }
    }
    out
}

/// Sinusoidal timestep embedding (`comfy/ldm/flux/layers.py:timestep_embedding`, `time_factor = 1000.0`, `[cos, sin]`).
pub fn build_flux_timestep_embedding_bf16(
    timesteps: &[f32],
    dim: usize,
    time_factor: f32,
) -> Vec<bf16> {
    let half = dim / 2;
    let ln_max = (10000.0f32).ln();
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        freqs.push((-ln_max * (i as f32) / (half as f32)).exp());
    }
    let mut out = Vec::with_capacity(timesteps.len() * dim);
    for &t_raw in timesteps {
        let t = t_raw * time_factor;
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

fn pack_rmsnorm_weight_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<usize> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.scale");
    let key = if st.contains(&w_key) {
        w_key
    } else if st.contains(&s_key) {
        s_key
    } else {
        bail!("Missing RMSNorm weight/scale at {prefix}");
    };
    Ok(builder.push_aligned(&st.read_bf16_bytes(&key)?))
}

#[derive(Debug, Clone)]
struct MlpEmbedderSpec {
    in_layer: LinearSpec,
    out_layer: LinearSpec,
}

const CHROMA_MOD_INDEX_LEN: usize = 344;

#[derive(Debug, Clone)]
struct ChromaApproximatorSpec {
    in_proj: LinearSpec,                   // [hidden_dim, 64]
    layers: Vec<(usize, MlpEmbedderSpec)>, // (rms_norm_off, MLPEmbedder(hidden_dim -> hidden_dim))
    out_proj: LinearSpec,                  // [hidden_size, hidden_dim]
    approx_hidden_dim: usize,
}

#[derive(Debug, Clone)]
enum FluxMlpSpec {
    Standard {
        fc1: LinearSpec,
        fc2: LinearSpec,
        mlp_hidden_dim: usize,
        act_type: i32, // 0 = GELU_tanh, 1 = SiLUActivation
    },
    Yak {
        gate_up: LinearSpec, // [2 * mlp_hidden_dim, hidden] (`[up; gate]` or `[gate; up]`)
        down: LinearSpec,
        mlp_hidden_dim: usize,
    },
}

#[derive(Debug, Clone)]
struct DoubleBlockSpec {
    img_mod: Option<LinearSpec>, // [6 * hidden, hidden] when !global_modulation
    txt_mod: Option<LinearSpec>,
    img_qkv: LinearSpec,
    img_q_norm_off: usize,
    img_k_norm_off: usize,
    img_proj: LinearSpec,
    img_mlp: FluxMlpSpec,
    txt_qkv: LinearSpec,
    txt_q_norm_off: usize,
    txt_k_norm_off: usize,
    txt_proj: LinearSpec,
    txt_mlp: FluxMlpSpec,
}

#[derive(Debug, Clone)]
struct SingleBlockSpec {
    modulation: Option<LinearSpec>, // [3 * hidden, hidden] when !global_modulation
    linear1: LinearSpec,            // [3 * hidden + mlp_in_dim, hidden]
    linear2: LinearSpec,            // [hidden, hidden + mlp_hidden_dim]
    q_norm_off: usize,
    k_norm_off: usize,
    mlp_hidden_dim: usize,
    act_type: i32, // 0 = GELU_tanh, 1 = SiLUActivation, 2 = Yak
}

#[derive(Debug, Clone)]
enum FluxBlockSpec {
    Double(DoubleBlockSpec),
    Single(SingleBlockSpec),
}

/// One rank's place in a forward whose text and image are divided among ranks.
struct FluxSequence<'a> {
    clique: &'a MultiGpuCommClique,
    rank: usize,
    config: Usp2dConfig,
    /// Whether the engine meets no other clique for as long as it lives, so the block
    /// graphs it records stay good for its later passes.
    fixed_clique: bool,
    /// The tokens the rank runs when the ranks divide the tokens. Without it every rank
    /// runs as many text tokens and a band of as many image rows as the others.
    share: Option<FluxShare<'a>>,
}

/// One rank's share of the text and image tokens of a forward.
struct FluxShare<'a> {
    /// Where the rank meets the others before its first block.
    rank: &'a SequenceRank<'a>,
    held: StreamShare,
    /// Text tokens of the whole prompt.
    text: usize,
    /// Receives the final layer's BF16 rows for the image tokens the rank holds.
    rows: &'a mut Vec<u8>,
}

fn detect_flux_prefix(st: &SafetensorsFile) -> Result<&'static str> {
    for cand in ["model.diffusion_model.", "diffusion_model.", ""] {
        if st.contains(&format!("{cand}img_in.weight"))
            && st.contains(&format!("{cand}double_blocks.0.img_attn.proj.weight"))
        {
            return Ok(cand);
        }
    }
    bail!("Checkpoint does not match Flux MMDiT architecture (missing img_in / double_blocks.0)")
}

/// Packed bytes of the Flux weights outside the double and single blocks.
fn stem_head_capacity(st: &SafetensorsFile, pfx: &str) -> Result<usize> {
    crate::stem_capacity(
        st,
        pfx,
        &[
            "img_in.",
            "txt_norm.",
            "txt_in.",
            "distilled_guidance_layer.",
            "time_in.",
            "vector_in.",
            "guidance_in.",
            "double_stream_modulation_img.",
            "double_stream_modulation_txt.",
            "single_stream_modulation.",
            "final_layer.",
        ],
    )
}

/// How many double and single blocks the checkpoint has.
fn block_depths(st: &SafetensorsFile, pfx: &str) -> Result<(usize, usize)> {
    let mut depth_double = 0usize;
    while st.contains(&format!(
        "{pfx}double_blocks.{depth_double}.img_attn.proj.weight"
    )) {
        depth_double += 1;
    }
    let mut depth_single = 0usize;
    while st.contains(&format!("{pfx}single_blocks.{depth_single}.linear2.weight")) {
        depth_single += 1;
    }
    if depth_double + depth_single == 0 {
        bail!("Flux checkpoint has 0 double/single blocks");
    }
    Ok((depth_double, depth_single))
}

/// Packed bytes of each double block, then each single block.
fn block_capacities(
    st: &SafetensorsFile,
    pfx: &str,
    depth_double: usize,
    depth_single: usize,
    no_block_mod: bool,
    yak_mlp: bool,
) -> Result<Vec<usize>> {
    let total_blocks = depth_double + depth_single;
    // Exact per-block byte capacities across Dense BF16, FP8, INT8 ConvRot, W4A8, NVFP4, and SVDQuant!
    let est_flux_mlp_bytes = |mlp_pfx: &str| -> Result<usize> {
        if yak_mlp {
            Ok(
                estimate_packed_linear_bytes(st, &format!("{mlp_pfx}.up_proj"), DType::BF16)?
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{mlp_pfx}.gate_proj"),
                        DType::BF16,
                    )?
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{mlp_pfx}.down_proj"),
                        DType::BF16,
                    )?,
            )
        } else {
            Ok(
                estimate_packed_linear_bytes(st, &format!("{mlp_pfx}.0"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{mlp_pfx}.2"), DType::BF16)?,
            )
        }
    };
    let mut block_caps = Vec::with_capacity(total_blocks);
    for idx in 0..total_blocks {
        let cap_b = if idx < depth_double {
            let bp = format!("{pfx}double_blocks.{idx}");
            let mut sum =
                estimate_packed_linear_bytes(st, &format!("{bp}.img_attn.qkv"), DType::BF16)?
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.img_attn.proj"),
                        DType::BF16,
                    )?
                    + est_flux_mlp_bytes(&format!("{bp}.img_mlp"))?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.txt_attn.qkv"), DType::BF16)?
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.txt_attn.proj"),
                        DType::BF16,
                    )?
                    + est_flux_mlp_bytes(&format!("{bp}.txt_mlp"))?;
            if !no_block_mod {
                sum += estimate_packed_linear_bytes(st, &format!("{bp}.img_mod.lin"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.txt_mod.lin"), DType::BF16)?;
            }
            sum + (2 << 20)
        } else {
            let si = idx - depth_double;
            let bp = format!("{pfx}single_blocks.{si}");
            let mut sum = estimate_packed_linear_bytes(st, &format!("{bp}.linear1"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{bp}.linear2"), DType::BF16)?;
            if !no_block_mod {
                sum +=
                    estimate_packed_linear_bytes(st, &format!("{bp}.modulation.lin"), DType::BF16)?;
            }
            sum + (2 << 20)
        };
        block_caps.push(cap_b);
    }
    Ok(block_caps)
}

/// A Flux.1 latent enters the model as `(z - FLUX1_LATENT_SHIFT) * FLUX1_LATENT_SCALE`
/// (ComfyUI `latent_formats.Flux`).
pub const FLUX1_LATENT_SCALE: f32 = 0.3611;
pub const FLUX1_LATENT_SHIFT: f32 = 0.1159;

/// Width of the CLIP-L pooled vector a Flux.1 prompt carries.
pub const FLUX1_POOLED_DIM: usize = 768;

/// Whether the checkpoint is a guidance-distilled Flux.1 model (Flux.1 dev and its
/// fine-tunes), which ComfyUI samples with `ModelSamplingFlux`.
pub fn is_guidance_distilled_flux1(ckpt_path: impl AsRef<Path>) -> Result<bool> {
    let st = SafetensorsFile::open(ckpt_path.as_ref())?;
    let Ok(pfx) = detect_flux_prefix(&st) else {
        return Ok(false);
    };
    Ok(st.contains(&format!("{pfx}guidance_in.in_layer.weight"))
        && st.contains(&format!("{pfx}vector_in.in_layer.weight"))
        && !st.contains(&format!("{pfx}double_stream_modulation_img.lin.weight"))
        && !st.contains(&format!("{pfx}distilled_guidance_layer.in_proj.weight")))
}

/// ComfyUI's `simple` scheduler over the table of `ModelSamplingFlux` at its default shift:
/// 10000 sigmas `e / (e + 1 / t - 1)` with `e = exp(1.15)`, sampled at `steps` evenly
/// spaced points from the last one, then zero. The table is computed in `f32` the way
/// PyTorch divides a scalar by a tensor, as the scalar times the reciprocal, so the
/// sigmas match ComfyUI's bit for bit.
pub(crate) fn guidance_distilled_simple_sigmas(steps: usize) -> Vec<f32> {
    const TABLE_LEN: usize = 10000;
    let e = 1.15f64.exp() as f32;
    let sigma = |index: usize| {
        let t = (index + 1) as f32 / TABLE_LEN as f32;
        e * (1.0 / (e + (1.0 / t - 1.0)))
    };
    let stride = TABLE_LEN as f64 / steps as f64;
    let mut sigmas: Vec<f32> = (0..steps)
        .map(|x| sigma(TABLE_LEN - 1 - (x as f64 * stride) as usize))
        .collect();
    sigmas.push(0.0);
    sigmas
}

/// The sigmas KSampler runs a guidance-distilled Flux.1 model at with the `simple` scheduler.
pub fn simple_sample_schedule(steps: usize, sampler: SamplerKind) -> Result<Vec<f32>> {
    if !(1..=1000).contains(&steps) {
        bail!("Invalid Flux step count");
    }
    let sigmas = sampler.schedule(steps, guidance_distilled_simple_sigmas);
    if sigmas[0] == sigmas[1] {
        bail!("Flux UniPC needs an extra scheduler interval; use at most 999 steps");
    }
    Ok(sigmas)
}

fn pack_flux_mlp(
    st: &SafetensorsFile,
    prefix: &str,
    mlp_silu_act: bool,
    yak_mlp: bool,
    builder: &mut impl BlobSink,
) -> Result<FluxMlpSpec> {
    if yak_mlp {
        let gate_up = pack_combined_linears(
            st,
            &[&format!("{prefix}.up_proj"), &format!("{prefix}.gate_proj")],
            DType::BF16,
            builder,
        )?;
        let down = pack_linear(
            st,
            &format!("{prefix}.down_proj"),
            DType::BF16,
            None,
            builder,
        )?;
        let mlp_hidden_dim = down.in_features;
        Ok(FluxMlpSpec::Yak {
            gate_up,
            down,
            mlp_hidden_dim,
        })
    } else {
        let fc1 = pack_linear(st, &format!("{prefix}.0"), DType::BF16, None, builder)?;
        let fc2 = pack_linear(st, &format!("{prefix}.2"), DType::BF16, None, builder)?;
        let mlp_hidden_dim = fc2.in_features;
        Ok(FluxMlpSpec::Standard {
            fc1,
            fc2,
            mlp_hidden_dim,
            act_type: i32::from(mlp_silu_act),
        })
    }
}

fn pack_double_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    global_modulation: bool,
    mlp_silu_act: bool,
    yak_mlp: bool,
    builder: &mut impl BlobSink,
) -> Result<DoubleBlockSpec> {
    let bp = format!("{pfx}double_blocks.{idx}");
    let img_mod = if global_modulation {
        None
    } else {
        Some(pack_linear(
            st,
            &format!("{bp}.img_mod.lin"),
            DType::BF16,
            None,
            builder,
        )?)
    };
    let txt_mod = if global_modulation {
        None
    } else {
        Some(pack_linear(
            st,
            &format!("{bp}.txt_mod.lin"),
            DType::BF16,
            None,
            builder,
        )?)
    };
    let img_qkv = pack_linear(
        st,
        &format!("{bp}.img_attn.qkv"),
        DType::BF16,
        None,
        builder,
    )?;
    let img_q_norm_off =
        pack_rmsnorm_weight_bf16(st, &format!("{bp}.img_attn.norm.query_norm"), builder)?;
    let img_k_norm_off =
        pack_rmsnorm_weight_bf16(st, &format!("{bp}.img_attn.norm.key_norm"), builder)?;
    let img_proj = pack_linear(
        st,
        &format!("{bp}.img_attn.proj"),
        DType::BF16,
        None,
        builder,
    )?;
    let img_mlp = pack_flux_mlp(st, &format!("{bp}.img_mlp"), mlp_silu_act, yak_mlp, builder)?;

    let txt_qkv = pack_linear(
        st,
        &format!("{bp}.txt_attn.qkv"),
        DType::BF16,
        None,
        builder,
    )?;
    let txt_q_norm_off =
        pack_rmsnorm_weight_bf16(st, &format!("{bp}.txt_attn.norm.query_norm"), builder)?;
    let txt_k_norm_off =
        pack_rmsnorm_weight_bf16(st, &format!("{bp}.txt_attn.norm.key_norm"), builder)?;
    let txt_proj = pack_linear(
        st,
        &format!("{bp}.txt_attn.proj"),
        DType::BF16,
        None,
        builder,
    )?;
    let txt_mlp = pack_flux_mlp(st, &format!("{bp}.txt_mlp"), mlp_silu_act, yak_mlp, builder)?;

    Ok(DoubleBlockSpec {
        img_mod,
        txt_mod,
        img_qkv,
        img_q_norm_off,
        img_k_norm_off,
        img_proj,
        img_mlp,
        txt_qkv,
        txt_q_norm_off,
        txt_k_norm_off,
        txt_proj,
        txt_mlp,
    })
}

fn pack_single_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    hidden_size: usize,
    global_modulation: bool,
    mlp_silu_act: bool,
    yak_mlp: bool,
    builder: &mut impl BlobSink,
) -> Result<SingleBlockSpec> {
    let bp = format!("{pfx}single_blocks.{idx}");
    let modulation = if global_modulation {
        None
    } else {
        Some(pack_linear(
            st,
            &format!("{bp}.modulation.lin"),
            DType::BF16,
            None,
            builder,
        )?)
    };
    let linear1 = pack_linear(st, &format!("{bp}.linear1"), DType::BF16, None, builder)?;
    let linear2 = pack_linear(st, &format!("{bp}.linear2"), DType::BF16, None, builder)?;
    let q_norm_off = pack_rmsnorm_weight_bf16(st, &format!("{bp}.norm.query_norm"), builder)?;
    let k_norm_off = pack_rmsnorm_weight_bf16(st, &format!("{bp}.norm.key_norm"), builder)?;
    let mlp_hidden_dim = linear2.in_features.saturating_sub(hidden_size);
    let act_type = if yak_mlp {
        2
    } else if mlp_silu_act {
        1
    } else {
        0
    };
    Ok(SingleBlockSpec {
        modulation,
        linear1,
        linear2,
        q_norm_off,
        k_norm_off,
        mlp_hidden_dim,
        act_type,
    })
}

#[derive(Debug, Clone, Copy)]
struct DoubleHookIds {
    img_mod: Option<usize>,
    txt_mod: Option<usize>,
    img_qkv: usize,
    img_proj: usize,
    img_mlp_0: usize,
    img_mlp_2: usize,
    txt_qkv: usize,
    txt_proj: usize,
    txt_mlp_0: usize,
    txt_mlp_2: usize,
}

#[derive(Debug, Clone, Copy)]
struct SingleHookIds {
    modulation: Option<usize>,
    linear1: usize,
    linear2: usize,
}

#[derive(Debug, Clone, Copy)]
enum BlockHookIds {
    Double(DoubleHookIds),
    Single(SingleHookIds),
}

#[derive(Debug, Clone, Copy)]
struct StemHeadHookIds {
    img_in: usize,
    txt_in: usize,
    time_in_0: Option<usize>,
    time_in_2: Option<usize>,
    guidance_in_0: Option<usize>,
    guidance_in_2: Option<usize>,
    vector_in_0: Option<usize>,
    vector_in_2: Option<usize>,
    global_d_img: Option<usize>,
    global_d_txt: Option<usize>,
    global_s: Option<usize>,
    final_adaln: Option<usize>,
    final_linear: usize,
}

/// Reference-latent RoPE indexing mode for `Flux.1-Kontext` & `Flux.2` multi-reference editing
/// (`comfy/ldm/flux/model.py:340-390`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KontextRefMethod {
    /// Automatic per-family default (`Offset` on `Flux.1-Kontext`, `Index` with `scale = 10.0` on `Flux.2`).
    Auto,
    /// `Flux.1-Kontext` default: `axis 0 = 1.0`, spatial `(h_off, w_off)` tiled across multiple references.
    Offset,
    /// `Flux.2` default: `axis 0 = ref_index_scale * (k + 1)` (`1.0` on `Flux.1`, `10.0` on `Flux.2`), `(h_off, w_off) = (0, 0)`.
    Index,
    /// `UXO` spatial layout: `axis 0 = 0.0`, spatial offset shifted past target `(h_orig, w_orig)`.
    Uxo,
}

impl KontextRefMethod {
    pub fn from_name(s: Option<&str>) -> Self {
        match s.unwrap_or("auto").trim().to_ascii_lowercase().as_str() {
            "offset" => Self::Offset,
            "index" | "index_timestep_zero" => Self::Index,
            "uxo" => Self::Uxo,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KontextRefDeviceSlot {
    pub dev_addr: usize,
    pub dtype: DType,
    pub b: usize,
    pub h_orig: usize,
    pub w_orig: usize,
}

/// Scratch memory whose address a pass relies on from one forward call to the next.
///
/// Tiles and lanes of one pass ask for different sizes in turn. The workspace is fitted to
/// the largest request since it was last left idle, so that a smaller request in between
/// does not move it and discard the device work recorded against its address.
pub(crate) struct PassWorkspace {
    pub(crate) mem: ManagedWorkspace,
    needed: usize,
}

impl PassWorkspace {
    pub(crate) fn new(backend: &Arc<CudaBackend>) -> Self {
        Self {
            mem: ManagedWorkspace::new(backend),
            needed: 0,
        }
    }

    /// Returns whether the address changed, in which case the contents are gone.
    pub(crate) fn fit(&mut self, bytes: usize) -> Result<bool> {
        self.needed = self.needed.max(bytes);
        self.mem.fit(self.needed)
    }

    pub(crate) fn leave_idle(&mut self) {
        self.needed = 0;
        self.mem.leave_idle();
    }

    pub(crate) fn release(&mut self) -> Result<usize> {
        self.needed = 0;
        self.mem.release()
    }
}

pub struct FluxEngine {
    backend: Arc<CudaBackend>,
    source: crate::DiskSourceStamp,
    stem_head: BlockStreamer,
    parked: bool,
    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    context_in_dim: usize,
    vec_in_dim: Option<usize>,
    guidance_embed: bool,
    global_modulation: bool,
    is_chroma: bool,
    axes_dim: Vec<usize>,
    theta: f64,
    txt_ids_dims: Vec<usize>,
    depth_double: usize,
    depth_single: usize,
    max_mlp_in_dim: usize,
    max_mlp_hidden_dim: usize,
    has_int8: bool,

    img_in: LinearSpec,
    txt_norm_off: Option<usize>,
    txt_in: LinearSpec,
    time_in: Option<MlpEmbedderSpec>,
    vector_in: Option<MlpEmbedderSpec>,
    guidance_in: Option<MlpEmbedderSpec>,
    chroma_approx: Option<ChromaApproximatorSpec>,
    global_double_mod_img: Option<LinearSpec>,
    global_double_mod_txt: Option<LinearSpec>,
    global_single_mod: Option<LinearSpec>,
    final_adaln: Option<LinearSpec>,
    final_linear: LinearSpec,

    blocks: Vec<FluxBlockSpec>,
    streamer: BlockStreamer,

    hook_targets: Vec<LayerTargetDesc>,
    stem_hook_ids: StemHeadHookIds,
    block_hook_ids: Vec<BlockHookIds>,
    hook_rt: Option<AdapterHookRuntime>,

    window_layers: Vec<WindowPlanLayer>,
    window_ws: Option<GpuWindowMergeWorkspace>,
    window_sub: PassWorkspace,
    window_step_idx: usize,
    window_last_t: Option<f32>,

    // RoPE table on the device for `(h_len, w_len, s_txt, y_off_bits, x_off_bits)`.
    pe: PassWorkspace,
    pe_key: Option<(usize, usize, usize, u32, u32, Option<(usize, usize, usize)>)>,

    scratch: PassWorkspace,
    warmed_sigs: HashSet<u64>,
    pv_skip_eps: Option<f32>,
    pv_skip_counts: Option<ManagedWorkspace>,
    /// Optional per-block ControlNet device residual slots `(bf16_dev_addr, strength)`
    control_double_slots: Vec<Option<(usize, f32)>>,
    control_single_slots: Vec<Option<(usize, f32)>>,
    modulated_double_ops: Vec<Vec<UnetModulatedResidualOp>>,
    modulated_single_ops: Vec<Vec<UnetModulatedResidualOp>>,
    /// Optional post-`txt_in` prefix tokens `(bf16_dev_addr, b_uso, s_uso)` for `USO Style Reference`.
    uso_post_txt_prefix: Option<(usize, usize, usize)>,
    /// Optional `Flux.1-Kontext` / `Flux.2` reference latent device slots + RoPE indexing method.
    kontext_refs: Vec<KontextRefDeviceSlot>,
    kontext_ref_method: KontextRefMethod,
}

impl FluxEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open Flux checkpoint {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    /// Host bytes of the checkpoint's packed weights with none on a device, the part of
    /// them in the double and single blocks, and the largest of those blocks.
    pub fn host_weight_capacity(path: &Path) -> Result<(usize, usize, usize)> {
        Ok(Self::host_plan(path)?.0)
    }

    /// What is read of the checkpoint at `path` to plan a sample before it is loaded,
    /// from one opening of it: `host_weight_capacity` and `num_heads`, the heads a
    /// sequence split divides among ranks. Every Flux variant has heads of 128.
    pub fn host_plan(path: &Path) -> Result<((usize, usize, usize), usize)> {
        let st = SafetensorsFile::open(path)?;
        let pfx = detect_flux_prefix(&st)?;
        let heads = st.meta(&format!("{pfx}img_in.weight"))?.shape[0] / 128;
        let no_block_mod = st.contains(&format!("{pfx}double_stream_modulation_img.lin.weight"))
            || st.contains(&format!("{pfx}distilled_guidance_layer.in_proj.weight"));
        let yak_mlp = st.contains(&format!("{pfx}double_blocks.0.img_mlp.gate_proj.weight"));
        let (depth_double, depth_single) = block_depths(&st, pfx)?;
        let caps = block_capacities(&st, pfx, depth_double, depth_single, no_block_mod, yak_mlp)?;
        let (total, streamed, largest) = crate::host_layout::decoder_capacity(&caps);
        let stem = crate::host_layout::mapped_blocks(&[stem_head_capacity(&st, pfx)?]);
        Ok(((stem + total, streamed, largest), heads))
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_flux_prefix(st)?;
        let is_flux2 = st.contains(&format!("{pfx}double_stream_modulation_img.lin.weight"));
        let is_chroma = st.contains(&format!("{pfx}distilled_guidance_layer.in_proj.weight"));
        let no_block_mod = is_flux2 || is_chroma;

        let (axes_dim, theta, patch_size, global_modulation, mlp_silu_act, txt_ids_dims) =
            if is_flux2 {
                (
                    vec![32usize, 32, 32, 32],
                    2000.0,
                    1usize,
                    true,
                    true,
                    vec![3usize],
                )
            } else {
                (
                    vec![16usize, 56, 56],
                    10000.0,
                    2usize,
                    false,
                    false,
                    Vec::new(),
                )
            };
        let yak_mlp = st.contains(&format!("{pfx}double_blocks.0.img_mlp.gate_proj.weight"));
        let has_txt_norm = st.contains(&format!("{pfx}txt_norm.weight"))
            || st.contains(&format!("{pfx}txt_norm.scale"));
        let txt_ids_dims = if yak_mlp && has_txt_norm {
            vec![1usize, 2]
        } else {
            txt_ids_dims
        };

        let cap = stem_head_capacity(st, pfx)?;
        let (mut specs, stem_head) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "flux.stem_head",
            &[cap],
            0,
            move |st, _, writer| {
                let img_in = pack_linear(st, &format!("{pfx}img_in"), DType::BF16, None, writer)?;

                let txt_norm_off = if has_txt_norm {
                    Some(pack_rmsnorm_weight_bf16(
                        st,
                        &format!("{pfx}txt_norm"),
                        writer,
                    )?)
                } else {
                    None
                };
                let txt_in = pack_linear(st, &format!("{pfx}txt_in"), DType::BF16, None, writer)?;

                let (time_in, chroma_approx) = if is_chroma {
                    let in_proj = pack_linear(
                        st,
                        &format!("{pfx}distilled_guidance_layer.in_proj"),
                        DType::BF16,
                        None,
                        writer,
                    )?;
                    let approx_hidden_dim = in_proj.out_features;
                    let mut layers = Vec::new();
                    let mut li = 0usize;
                    while st.contains(&format!(
                        "{pfx}distilled_guidance_layer.layers.{li}.in_layer.weight"
                    )) {
                        let norm_off = pack_rmsnorm_weight_bf16(
                            st,
                            &format!("{pfx}distilled_guidance_layer.norms.{li}"),
                            writer,
                        )?;
                        let il = pack_linear(
                            st,
                            &format!("{pfx}distilled_guidance_layer.layers.{li}.in_layer"),
                            DType::BF16,
                            None,
                            writer,
                        )?;
                        let ol = pack_linear(
                            st,
                            &format!("{pfx}distilled_guidance_layer.layers.{li}.out_layer"),
                            DType::BF16,
                            None,
                            writer,
                        )?;
                        layers.push((
                            norm_off,
                            MlpEmbedderSpec {
                                in_layer: il,
                                out_layer: ol,
                            },
                        ));
                        li += 1;
                    }
                    let out_proj = pack_linear(
                        st,
                        &format!("{pfx}distilled_guidance_layer.out_proj"),
                        DType::BF16,
                        None,
                        writer,
                    )?;
                    (
                        None,
                        Some(ChromaApproximatorSpec {
                            in_proj,
                            layers,
                            out_proj,
                            approx_hidden_dim,
                        }),
                    )
                } else {
                    (
                        Some(MlpEmbedderSpec {
                            in_layer: pack_linear(
                                st,
                                &format!("{pfx}time_in.in_layer"),
                                DType::BF16,
                                None,
                                writer,
                            )?,
                            out_layer: pack_linear(
                                st,
                                &format!("{pfx}time_in.out_layer"),
                                DType::BF16,
                                None,
                                writer,
                            )?,
                        }),
                        None,
                    )
                };
                let vector_in = if st.contains(&format!("{pfx}vector_in.in_layer.weight")) {
                    let il = pack_linear(
                        st,
                        &format!("{pfx}vector_in.in_layer"),
                        DType::BF16,
                        None,
                        writer,
                    )?;
                    let ol = pack_linear(
                        st,
                        &format!("{pfx}vector_in.out_layer"),
                        DType::BF16,
                        None,
                        writer,
                    )?;
                    Some(MlpEmbedderSpec {
                        in_layer: il,
                        out_layer: ol,
                    })
                } else {
                    None
                };
                let guidance_in = if st.contains(&format!("{pfx}guidance_in.in_layer.weight")) {
                    Some(MlpEmbedderSpec {
                        in_layer: pack_linear(
                            st,
                            &format!("{pfx}guidance_in.in_layer"),
                            DType::BF16,
                            None,
                            writer,
                        )?,
                        out_layer: pack_linear(
                            st,
                            &format!("{pfx}guidance_in.out_layer"),
                            DType::BF16,
                            None,
                            writer,
                        )?,
                    })
                } else {
                    None
                };

                let (global_double_mod_img, global_double_mod_txt, global_single_mod) =
                    if global_modulation {
                        (
                            Some(pack_linear(
                                st,
                                &format!("{pfx}double_stream_modulation_img.lin"),
                                DType::BF16,
                                None,
                                writer,
                            )?),
                            Some(pack_linear(
                                st,
                                &format!("{pfx}double_stream_modulation_txt.lin"),
                                DType::BF16,
                                None,
                                writer,
                            )?),
                            Some(pack_linear(
                                st,
                                &format!("{pfx}single_stream_modulation.lin"),
                                DType::BF16,
                                None,
                                writer,
                            )?),
                        )
                    } else {
                        (None, None, None)
                    };

                let final_adaln = if is_chroma {
                    None
                } else {
                    Some(pack_linear(
                        st,
                        &format!("{pfx}final_layer.adaLN_modulation.1"),
                        DType::BF16,
                        None,
                        writer,
                    )?)
                };
                let final_linear = pack_linear(
                    st,
                    &format!("{pfx}final_layer.linear"),
                    DType::BF16,
                    None,
                    writer,
                )?;
                Ok((
                    img_in,
                    txt_norm_off,
                    txt_in,
                    time_in,
                    chroma_approx,
                    vector_in,
                    guidance_in,
                    (
                        global_double_mod_img,
                        global_double_mod_txt,
                        global_single_mod,
                    ),
                    final_adaln,
                    final_linear,
                ))
            },
        )?;
        let (
            img_in,
            txt_norm_off,
            txt_in,
            time_in,
            chroma_approx,
            vector_in,
            guidance_in,
            (global_double_mod_img, global_double_mod_txt, global_single_mod),
            final_adaln,
            final_linear,
        ) = specs.pop().context("missing Flux stem")?;
        let hidden_size = img_in.out_features;
        let in_channels = img_in.in_features / (patch_size * patch_size);
        let head_dim: usize = axes_dim.iter().sum();
        let num_heads = hidden_size / head_dim;
        let context_in_dim = txt_in.in_features;
        let vec_in_dim = vector_in.as_ref().map(|v| v.in_layer.in_features);
        let guidance_embed = is_chroma || guidance_in.is_some();
        let out_channels = final_linear.out_features / (patch_size * patch_size);

        let (depth_double, depth_single) = block_depths(st, pfx)?;
        let block_caps =
            block_capacities(st, pfx, depth_double, depth_single, no_block_mod, yak_mlp)?;
        let (blocks, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "flux.blocks",
            &block_caps,
            0,
            move |st, idx, writer| {
                if idx < depth_double {
                    Ok(FluxBlockSpec::Double(pack_double_block(
                        st,
                        pfx,
                        idx,
                        no_block_mod,
                        mlp_silu_act,
                        yak_mlp,
                        writer,
                    )?))
                } else {
                    Ok(FluxBlockSpec::Single(pack_single_block(
                        st,
                        pfx,
                        idx - depth_double,
                        hidden_size,
                        no_block_mod,
                        mlp_silu_act,
                        yak_mlp,
                        writer,
                    )?))
                }
            },
        )?;

        let mut max_mlp_in_dim = hidden_size * 4;
        let mut max_mlp_hidden_dim = hidden_size * 4;
        let mut has_int8 = img_in.needs_quant_scratch()
            || txt_in.needs_quant_scratch()
            || final_adaln
                .as_ref()
                .map(|f| f.needs_quant_scratch())
                .unwrap_or(false)
            || chroma_approx
                .as_ref()
                .map(|ca| {
                    ca.in_proj.needs_quant_scratch()
                        || ca.out_proj.needs_quant_scratch()
                        || ca.layers.iter().any(|(_, m)| {
                            m.in_layer.needs_quant_scratch() || m.out_layer.needs_quant_scratch()
                        })
                })
                .unwrap_or(false)
            || final_linear.needs_quant_scratch();
        let check_q = |ls: &LinearSpec| ls.needs_quant_scratch();
        for blk in &blocks {
            match blk {
                FluxBlockSpec::Double(db) => {
                    has_int8 |= check_q(&db.img_qkv)
                        || check_q(&db.img_proj)
                        || check_q(&db.txt_qkv)
                        || check_q(&db.txt_proj)
                        || db.img_mod.as_ref().map(check_q).unwrap_or(false)
                        || db.txt_mod.as_ref().map(check_q).unwrap_or(false);
                    for mlp in [&db.img_mlp, &db.txt_mlp] {
                        match mlp {
                            FluxMlpSpec::Standard {
                                fc1,
                                fc2,
                                mlp_hidden_dim,
                                ..
                            } => {
                                has_int8 |= check_q(fc1) || check_q(fc2);
                                max_mlp_in_dim = max_mlp_in_dim.max(fc1.out_features);
                                max_mlp_hidden_dim = max_mlp_hidden_dim.max(*mlp_hidden_dim);
                            }
                            FluxMlpSpec::Yak {
                                gate_up,
                                down,
                                mlp_hidden_dim,
                            } => {
                                has_int8 |= check_q(gate_up) || check_q(down);
                                max_mlp_in_dim = max_mlp_in_dim.max(gate_up.out_features);
                                max_mlp_hidden_dim = max_mlp_hidden_dim.max(*mlp_hidden_dim);
                            }
                        }
                    }
                }
                FluxBlockSpec::Single(sb) => {
                    has_int8 |= check_q(&sb.linear1)
                        || check_q(&sb.linear2)
                        || sb.modulation.as_ref().map(check_q).unwrap_or(false);
                    max_mlp_in_dim =
                        max_mlp_in_dim.max(sb.linear1.out_features.saturating_sub(3 * hidden_size));
                    max_mlp_hidden_dim = max_mlp_hidden_dim.max(sb.mlp_hidden_dim);
                }
            }
        }

        // Build deterministic O(1) indexed hook targets for every linear layer in stem/head + all blocks!
        let mut hook_targets = Vec::with_capacity(16 + blocks.len() * 10);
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
        let stem_hook_ids = StemHeadHookIds {
            img_in: push_single("img_in".into(), "img_in|pos_embed.proj".into(), &img_in),
            txt_in: push_single("txt_in".into(), "txt_in|context_embedder".into(), &txt_in),
            time_in_0: time_in
                .as_ref()
                .map(|t| push_single("time_in.0".into(), "time_in.in_layer".into(), &t.in_layer)),
            time_in_2: time_in
                .as_ref()
                .map(|t| push_single("time_in.2".into(), "time_in.out_layer".into(), &t.out_layer)),
            guidance_in_0: guidance_in.as_ref().map(|g| {
                push_single(
                    "guidance_in.0".into(),
                    "guidance_in.in_layer".into(),
                    &g.in_layer,
                )
            }),
            guidance_in_2: guidance_in.as_ref().map(|g| {
                push_single(
                    "guidance_in.2".into(),
                    "guidance_in.out_layer".into(),
                    &g.out_layer,
                )
            }),
            vector_in_0: vector_in.as_ref().map(|v| {
                push_single(
                    "vector_in.0".into(),
                    "vector_in.in_layer".into(),
                    &v.in_layer,
                )
            }),
            vector_in_2: vector_in.as_ref().map(|v| {
                push_single(
                    "vector_in.2".into(),
                    "vector_in.out_layer".into(),
                    &v.out_layer,
                )
            }),
            global_d_img: global_double_mod_img.as_ref().map(|g| {
                push_single(
                    "g_d_img".into(),
                    "double_stream_modulation_img.lin".into(),
                    g,
                )
            }),
            global_d_txt: global_double_mod_txt.as_ref().map(|g| {
                push_single(
                    "g_d_txt".into(),
                    "double_stream_modulation_txt.lin".into(),
                    g,
                )
            }),
            global_s: global_single_mod
                .as_ref()
                .map(|g| push_single("g_s".into(), "single_stream_modulation.lin".into(), g)),
            final_adaln: final_adaln.as_ref().map(|fa| {
                push_single(
                    "final_adaln".into(),
                    "final_layer.adaLN_modulation.1|norm_out.linear".into(),
                    fa,
                )
            }),
            final_linear: push_single(
                "final_linear".into(),
                "final_layer.linear|proj_out".into(),
                &final_linear,
            ),
        };

        let mut block_hook_ids = Vec::with_capacity(blocks.len());
        for (bi, blk) in blocks.iter().enumerate() {
            match blk {
                FluxBlockSpec::Double(db) => {
                    let i = bi;
                    let img_mod = db.img_mod.as_ref().map(|m| {
                        let idx = hook_targets.len();
                        hook_targets.push(LayerTargetDesc::single(
                            format!("db.{i}.img_mod"),
                            format!("double_blocks.{i}.img_mod.lin"),
                            m.in_features,
                            m.out_features,
                            false,
                        ));
                        idx
                    });
                    let txt_mod = db.txt_mod.as_ref().map(|m| {
                        let idx = hook_targets.len();
                        hook_targets.push(LayerTargetDesc::single(
                            format!("db.{i}.txt_mod"),
                            format!("double_blocks.{i}.txt_mod.lin"),
                            m.in_features,
                            m.out_features,
                            false,
                        ));
                        idx
                    });
                    let img_qkv = {
                        let idx = hook_targets.len();
                        hook_targets.push(LayerTargetDesc::single(
                            format!("db.{i}.img_qkv"),
                            format!("double_blocks.{i}.img_attn.qkv|double_blocks.{i}.processor.qkv_lora1"),
                            db.img_qkv.in_features,
                            db.img_qkv.out_features,
                            false,
                        ));
                        idx
                    };
                    let img_proj = {
                        let idx = hook_targets.len();
                        hook_targets.push(LayerTargetDesc::single(
                            format!("db.{i}.img_proj"),
                            format!("double_blocks.{i}.img_attn.proj|double_blocks.{i}.processor.proj_lora1"),
                            db.img_proj.in_features,
                            db.img_proj.out_features,
                            false,
                        ));
                        idx
                    };
                    let (img_mlp_0, img_mlp_2) = match &db.img_mlp {
                        FluxMlpSpec::Standard { fc1, fc2, .. } => {
                            let i0 = hook_targets.len();
                            hook_targets.push(LayerTargetDesc::single(
                                format!("db.{i}.img_mlp.0"),
                                format!("double_blocks.{i}.img_mlp.0"),
                                fc1.in_features,
                                fc1.out_features,
                                false,
                            ));
                            let i2 = hook_targets.len();
                            hook_targets.push(LayerTargetDesc::single(
                                format!("db.{i}.img_mlp.2"),
                                format!("double_blocks.{i}.img_mlp.2"),
                                fc2.in_features,
                                fc2.out_features,
                                false,
                            ));
                            (i0, i2)
                        }
                        FluxMlpSpec::Yak {
                            gate_up,
                            down,
                            mlp_hidden_dim,
                        } => {
                            let i0 = hook_targets.len();
                            hook_targets.push(LayerTargetDesc::fused_siblings(
                                format!("db.{i}.img_mlp.gu"),
                                vec![
                                    (
                                        format!("double_blocks.{i}.img_mlp.up_proj"),
                                        *mlp_hidden_dim,
                                    ),
                                    (
                                        format!("double_blocks.{i}.img_mlp.gate_proj"),
                                        *mlp_hidden_dim,
                                    ),
                                ],
                                gate_up.in_features,
                            ));
                            let i2 = hook_targets.len();
                            hook_targets.push(LayerTargetDesc::single(
                                format!("db.{i}.img_mlp.down"),
                                format!("double_blocks.{i}.img_mlp.down_proj"),
                                down.in_features,
                                down.out_features,
                                false,
                            ));
                            (i0, i2)
                        }
                    };
                    let txt_qkv = {
                        let idx = hook_targets.len();
                        hook_targets.push(LayerTargetDesc::single(
                            format!("db.{i}.txt_qkv"),
                            format!("double_blocks.{i}.txt_attn.qkv|double_blocks.{i}.processor.qkv_lora2"),
                            db.txt_qkv.in_features,
                            db.txt_qkv.out_features,
                            false,
                        ));
                        idx
                    };
                    let txt_proj = {
                        let idx = hook_targets.len();
                        hook_targets.push(LayerTargetDesc::single(
                            format!("db.{i}.txt_proj"),
                            format!("double_blocks.{i}.txt_attn.proj|double_blocks.{i}.processor.proj_lora2"),
                            db.txt_proj.in_features,
                            db.txt_proj.out_features,
                            false,
                        ));
                        idx
                    };
                    let (txt_mlp_0, txt_mlp_2) = match &db.txt_mlp {
                        FluxMlpSpec::Standard { fc1, fc2, .. } => {
                            let i0 = hook_targets.len();
                            hook_targets.push(LayerTargetDesc::single(
                                format!("db.{i}.txt_mlp.0"),
                                format!("double_blocks.{i}.txt_mlp.0"),
                                fc1.in_features,
                                fc1.out_features,
                                false,
                            ));
                            let i2 = hook_targets.len();
                            hook_targets.push(LayerTargetDesc::single(
                                format!("db.{i}.txt_mlp.2"),
                                format!("double_blocks.{i}.txt_mlp.2"),
                                fc2.in_features,
                                fc2.out_features,
                                false,
                            ));
                            (i0, i2)
                        }
                        FluxMlpSpec::Yak {
                            gate_up,
                            down,
                            mlp_hidden_dim,
                        } => {
                            let i0 = hook_targets.len();
                            hook_targets.push(LayerTargetDesc::fused_siblings(
                                format!("db.{i}.txt_mlp.gu"),
                                vec![
                                    (
                                        format!("double_blocks.{i}.txt_mlp.up_proj"),
                                        *mlp_hidden_dim,
                                    ),
                                    (
                                        format!("double_blocks.{i}.txt_mlp.gate_proj"),
                                        *mlp_hidden_dim,
                                    ),
                                ],
                                gate_up.in_features,
                            ));
                            let i2 = hook_targets.len();
                            hook_targets.push(LayerTargetDesc::single(
                                format!("db.{i}.txt_mlp.down"),
                                format!("double_blocks.{i}.txt_mlp.down_proj"),
                                down.in_features,
                                down.out_features,
                                false,
                            ));
                            (i0, i2)
                        }
                    };
                    block_hook_ids.push(BlockHookIds::Double(DoubleHookIds {
                        img_mod,
                        txt_mod,
                        img_qkv,
                        img_proj,
                        img_mlp_0,
                        img_mlp_2,
                        txt_qkv,
                        txt_proj,
                        txt_mlp_0,
                        txt_mlp_2,
                    }));
                }
                FluxBlockSpec::Single(sb) => {
                    let si = bi - depth_double;
                    let modulation = sb.modulation.as_ref().map(|m| {
                        let idx = hook_targets.len();
                        hook_targets.push(LayerTargetDesc::single(
                            format!("sb.{si}.mod"),
                            format!("single_blocks.{si}.modulation.lin"),
                            m.in_features,
                            m.out_features,
                            false,
                        ));
                        idx
                    });
                    let linear1 = {
                        let idx = hook_targets.len();
                        hook_targets.push(LayerTargetDesc::single(
                            format!("sb.{si}.lin1"),
                            format!("single_blocks.{si}.linear1"),
                            sb.linear1.in_features,
                            sb.linear1.out_features,
                            false,
                        ));
                        idx
                    };
                    let linear2 = {
                        let idx = hook_targets.len();
                        hook_targets.push(LayerTargetDesc::single(
                            format!("sb.{si}.lin2"),
                            format!("single_blocks.{si}.linear2"),
                            sb.linear2.in_features,
                            sb.linear2.out_features,
                            false,
                        ));
                        idx
                    };
                    block_hook_ids.push(BlockHookIds::Single(SingleHookIds {
                        modulation,
                        linear1,
                        linear2,
                    }));
                }
            }
        }

        Ok(Self {
            backend: Arc::clone(backend),
            source: crate::DiskSourceStamp::capture(st.path())?,
            stem_head,
            parked: false,
            in_channels,
            out_channels,
            patch_size,
            hidden_size,
            num_heads,
            head_dim,
            context_in_dim,
            vec_in_dim,
            guidance_embed,
            global_modulation,
            is_chroma,
            axes_dim,
            theta,
            txt_ids_dims,
            depth_double,
            depth_single,
            max_mlp_in_dim,
            max_mlp_hidden_dim,
            has_int8,
            img_in,
            txt_norm_off,
            txt_in,
            time_in,
            vector_in,
            guidance_in,
            chroma_approx,
            global_double_mod_img,
            global_double_mod_txt,
            global_single_mod,
            final_adaln,
            final_linear,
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
            scratch: PassWorkspace::new(backend),
            warmed_sigs: HashSet::new(),
            pv_skip_eps: None,
            pv_skip_counts: None,
            control_double_slots: Vec::new(),
            control_single_slots: Vec::new(),
            modulated_double_ops: Vec::new(),
            modulated_single_ops: Vec::new(),
            uso_post_txt_prefix: None,
            kontext_refs: Vec::new(),
            kontext_ref_method: KontextRefMethod::Auto,
        })
    }

    pub fn is_chroma(&self) -> bool {
        self.is_chroma
    }

    pub fn depth_double(&self) -> usize {
        self.depth_double
    }

    pub fn depth_single(&self) -> usize {
        self.depth_single
    }

    /// Attaches zero-copy device ControlNet residual pointers `(bf16_dev_ptr, strength)` for double & single blocks.
    pub fn set_control_residual_slots(
        &mut self,
        double_slots: Vec<Option<(*const c_void, f32)>>,
        single_slots: Vec<Option<(*const c_void, f32)>>,
    ) {
        self.control_double_slots = double_slots
            .into_iter()
            .map(|o| o.map(|(p, s)| (p as usize, s)))
            .collect();
        self.control_single_slots = single_slots
            .into_iter()
            .map(|o| o.map(|(p, s)| (p as usize, s)))
            .collect();
        self.warmed_sigs.clear();
        self.streamer.invalidate_graphs();
    }

    pub fn add_modulated_control_ops(
        &mut self,
        double_ops: &[(usize, UnetModulatedResidualOp)],
        single_ops: &[(usize, UnetModulatedResidualOp)],
    ) {
        if self.modulated_double_ops.len() < self.depth_double {
            self.modulated_double_ops
                .resize_with(self.depth_double, Vec::new);
        }
        if self.modulated_single_ops.len() < self.depth_single {
            self.modulated_single_ops
                .resize_with(self.depth_single, Vec::new);
        }
        for &(di, op) in double_ops {
            if di < self.modulated_double_ops.len()
                && op.src_bf16_addr != 0
                && !op.table_ptr.is_null()
            {
                self.modulated_double_ops[di].push(op);
            }
        }
        for &(si, op) in single_ops {
            if si < self.modulated_single_ops.len()
                && op.src_bf16_addr != 0
                && !op.table_ptr.is_null()
            {
                self.modulated_single_ops[si].push(op);
            }
        }
        self.warmed_sigs.clear();
        self.streamer.invalidate_graphs();
    }

    /// Attaches `[b_uso, s_uso, hidden_size]` BF16 post-`txt_in` prefix tokens (`USO Style Reference`).
    /// Note: `uso_post_txt_prefix` is consumed purely in the stem (`txt_buf`) and updates `s_txt`,
    /// which is already encoded in `warmed_sigs` & `graph_sig`, so block CUDA graphs stay valid!
    pub fn set_uso_post_txt_prefix(
        &mut self,
        bf16_dev_ptr: *const c_void,
        b_uso: usize,
        s_uso: usize,
    ) {
        if bf16_dev_ptr.is_null() || b_uso == 0 || s_uso == 0 {
            self.clear_uso_post_txt_prefix();
        } else {
            self.uso_post_txt_prefix = Some((bf16_dev_ptr as usize, b_uso, s_uso));
        }
    }

    pub fn clear_uso_post_txt_prefix(&mut self) {
        self.uso_post_txt_prefix = None;
    }

    pub fn set_kontext_refs(&mut self, refs: Vec<KontextRefDeviceSlot>, method: KontextRefMethod) {
        self.kontext_refs = refs;
        self.kontext_ref_method = method;
    }

    pub fn clear_kontext_refs(&mut self) {
        self.kontext_refs.clear();
        self.kontext_ref_method = KontextRefMethod::Auto;
    }

    pub fn clear_control_residual_slots(&mut self) {
        let had = !self.control_double_slots.is_empty()
            || !self.control_single_slots.is_empty()
            || !self.modulated_double_ops.is_empty()
            || !self.modulated_single_ops.is_empty();
        if had {
            self.control_double_slots.clear();
            self.control_single_slots.clear();
            self.modulated_double_ops.clear();
            self.modulated_single_ops.clear();
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
        }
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

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    pub fn patch_size(&self) -> usize {
        self.patch_size
    }

    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    pub fn context_in_dim(&self) -> usize {
        self.context_in_dim
    }

    pub fn vec_in_dim(&self) -> Option<usize> {
        self.vec_in_dim
    }

    pub fn has_guidance_embed(&self) -> bool {
        self.guidance_embed
    }

    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }

    pub fn total_blocks(&self) -> usize {
        self.depth_double + self.depth_single
    }

    /// The checkpoint, while a fresh load of it on another device would predict what
    /// this engine does: nothing attached since loading changes its output.
    pub(crate) fn replica_source(&self) -> Option<&crate::DiskSourceStamp> {
        let slots = self.control_double_slots.iter().chain(&self.control_single_slots);
        let ops = self.modulated_double_ops.iter().chain(&self.modulated_single_ops);
        let plain = self.hook_rt.is_none()
            && self.window_layers.is_empty()
            && self.pv_skip_eps.is_none()
            && self.uso_post_txt_prefix.is_none()
            && self.kontext_refs.is_empty()
            && slots.into_iter().all(Option::is_none)
            && ops.into_iter().all(Vec::is_empty);
        plain.then_some(&self.source)
    }

    /// The host copies of the checkpoint this engine reads its weights from.
    pub fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        let mut owners: Vec<Arc<dyn dinkster_hal::HostWeightOwner>> = Vec::new();
        for host in self
            .stem_head
            .host_weight_owners()
            .chain(self.streamer.host_weight_owners())
        {
            owners.push(host);
        }
        owners
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_head.mapped_vmm_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self.pe.mem.mapped_bytes()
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

    /// Compiles and attaches zero-recalc dynamic/scheduled/conditioning-scoped LoRA hooks (`AdapterHookRuntime`).
    pub fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        if self.hook_rt.is_some() {
            self.backend.sync_compute()?;
        }
        self.warmed_sigs.clear();
        self.streamer.invalidate_graphs();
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

    /// Configures 2D Spatial MultiDiffusion / wrap-around seamless tiling on `FluxEngine`.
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

    fn ensure_pe_table(
        &mut self,
        h_len: usize,
        w_len: usize,
        s_txt: usize,
        txt_t_off: usize,
        y_patch_off: f32,
        x_patch_off: f32,
        held: Option<&StreamShare>,
    ) -> Result<*const f32> {
        let p = self.patch_size;
        let mut ref_hash = 0u64;
        if !self.kontext_refs.is_empty() {
            ref_hash = 0xcbf29ce484222325u64 ^ (self.kontext_ref_method as u64);
            for r in &self.kontext_refs {
                ref_hash = ref_hash
                    .wrapping_mul(0x100000001b3)
                    .wrapping_add(((r.h_orig as u64) << 16) ^ (r.w_orig as u64));
            }
        }
        let full_key = (
            h_len ^ ((ref_hash as usize) << 16),
            w_len ^ ((ref_hash >> 32) as usize),
            s_txt ^ (txt_t_off << 20),
            y_patch_off.to_bits(),
            x_patch_off.to_bits(),
            held.map(|held| (held.second.start, held.second.len(), held.padding)),
        );
        // Taken back before the key is trusted: a table that gave way while idle is gone.
        if !self.pe.mem.take_active() {
            self.pe_key = None;
        }
        if self.pe_key == Some(full_key) {
            return Ok(self.pe.mem.as_ptr() as *const f32);
        }
        let n_axes = self.axes_dim.len();
        // The image tokens the table covers, in rows of `w_len`: all of them, or the ones
        // a rank holds, whose padding is not rotated.
        let (img_first, img_held, s_img_target) = match held {
            Some(held) => (held.second.start, held.second.len(), held.second.len() + held.padding),
            None => (0, h_len * w_len, h_len * w_len),
        };
        let s_ref_total: usize = self
            .kontext_refs
            .iter()
            .map(|r| ((r.h_orig + (p / 2)) / p) * ((r.w_orig + (p / 2)) / p))
            .sum();
        let s_img = s_img_target + s_ref_total;
        let s_tot = s_txt + s_img;
        let mut ids = vec![0.0f32; s_tot * n_axes];

        // 1. `txt_ids`: zeros except `txt_ids_dims` (`[3]` in Flux.2 -> `txt_t_off .. txt_t_off + s_txt - 1`)
        for &ax in &self.txt_ids_dims {
            if ax < n_axes {
                for t in 0..s_txt {
                    ids[t * n_axes + ax] = (txt_t_off + t) as f32;
                }
            }
        }
        // 2. Target `img_ids`: axis 0 = 0, axis 1 = `y_patch_off + hp`, axis 2 = `x_patch_off + wp`
        for token in img_first..img_first + img_held {
            let (hp, wp, row) = (token / w_len, token % w_len, s_txt + token - img_first);
            if n_axes > 1 {
                ids[row * n_axes + 1] = y_patch_off + (hp as f32);
            }
            if n_axes > 2 {
                ids[row * n_axes + 2] = x_patch_off + (wp as f32);
            }
        }
        // 3. `Flux.1-Kontext` / `Flux.2` reference latent `kontext_ids` (`comfy/ldm/flux/model.py:340-390`):
        if !self.kontext_refs.is_empty() {
            let eff_method = match self.kontext_ref_method {
                KontextRefMethod::Auto => {
                    if self.global_modulation {
                        KontextRefMethod::Index
                    } else {
                        KontextRefMethod::Offset
                    }
                }
                other => other,
            };
            let ref_index_scale = if self.global_modulation {
                10.0f32
            } else {
                1.0f32
            };
            let mut cur_row = s_txt + s_img_target;
            let mut tile_h_px = 0usize;
            let mut tile_w_px = 0usize;
            for (ri, r) in self.kontext_refs.iter().enumerate() {
                let rh_len = (r.h_orig + (p / 2)) / p;
                let rw_len = (r.w_orig + (p / 2)) / p;
                let (idx_val, h_off_p, w_off_p) = match eff_method {
                    KontextRefMethod::Offset | KontextRefMethod::Auto => {
                        let (ho_px, wo_px) = if r.h_orig + tile_h_px > r.w_orig + tile_w_px {
                            (0usize, tile_w_px)
                        } else {
                            (tile_h_px, 0usize)
                        };
                        tile_h_px = tile_h_px.max(r.h_orig + ho_px);
                        tile_w_px = tile_w_px.max(r.w_orig + wo_px);
                        (1.0f32, (ho_px / p) as f32, (wo_px / p) as f32)
                    }
                    KontextRefMethod::Index => {
                        (ref_index_scale * ((ri + 1) as f32), 0.0f32, 0.0f32)
                    }
                    KontextRefMethod::Uxo => {
                        let ho_p = ((h_len * p + tile_h_px) / p) as f32;
                        let wo_p = ((w_len * p + tile_w_px) / p) as f32;
                        tile_h_px += r.h_orig;
                        tile_w_px += r.w_orig;
                        (0.0f32, ho_p, wo_p)
                    }
                };
                for hp in 0..rh_len {
                    for wp in 0..rw_len {
                        let row = cur_row + hp * rw_len + wp;
                        ids[row * n_axes] = idx_val;
                        if n_axes > 1 {
                            ids[row * n_axes + 1] = h_off_p + (hp as f32);
                        }
                        if n_axes > 2 {
                            ids[row * n_axes + 2] = w_off_p + (wp as f32);
                        }
                    }
                }
                cur_row += rh_len * rw_len;
            }
        }

        let pe_f32 = build_comfy_embed_nd_2x2_f32(&ids, s_tot, &self.axes_dim, self.theta);
        let needed_bytes = (pe_f32.len() * 4).max(256);
        // Block graphs replay with the table's address, which stays put across the tiles of
        // a pass and changes only when the table outgrows its memory or gave way while idle.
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

    /// Lets the pool take the scratch memory back between passes. The next pass fits it again.
    pub fn leave_workspace_idle(&mut self) {
        self.scratch.leave_idle();
        self.pe.leave_idle();
        self.window_sub.leave_idle();
        if let Some(ws) = &mut self.window_ws {
            ws.leave_idle();
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_mlp_embedder(
        backend: &CudaBackend,
        spec: &MlpEmbedderSpec,
        stem_base: *const c_void,
        in_bf16: *const c_void,
        tmp_bf16: *mut c_void,
        out_bf16: *mut c_void,
        add_to_out: bool,
        b: usize,
        lscratch: &LinearScratch,
        hook_rt: Option<&AdapterHookRuntime>,
        hook_ids: (Option<usize>, Option<usize>),
        hook_mid: *mut c_void,
    ) -> Result<()> {
        exec_linear(
            backend,
            &spec.in_layer,
            stem_base,
            in_bf16,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            tmp_bf16,
            lscratch,
        )?;
        if let (Some(rt), Some(hid0)) = (hook_rt, hook_ids.0) {
            rt.exec_site_idx_bf16(
                hid0,
                in_bf16,
                tmp_bf16,
                hook_mid,
                b,
                1,
                std::ptr::null(),
                false,
            )?;
        }
        dk_silu_bf16(
            tmp_bf16,
            tmp_bf16,
            (b * spec.in_layer.out_features) as i64,
            backend.compute_stream(),
        );
        exec_linear(
            backend,
            &spec.out_layer,
            stem_base,
            tmp_bf16,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            if add_to_out {
                EpilogueMode::AddResidual
            } else {
                EpilogueMode::None
            },
            if add_to_out {
                out_bf16
            } else {
                std::ptr::null_mut()
            },
            std::ptr::null(),
            std::ptr::null(),
            out_bf16,
            lscratch,
        )?;
        if let (Some(rt), Some(hid2)) = (hook_rt, hook_ids.1) {
            rt.exec_site_idx_bf16(
                hid2,
                tmp_bf16,
                out_bf16,
                hook_mid,
                b,
                1,
                std::ptr::null(),
                false,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_chroma_approximator(
        backend: &CudaBackend,
        approx: &ChromaApproximatorSpec,
        stem_base: *const c_void,
        scratch_vmm: &VmmAllocation,
        off_chroma_in: usize,
        chroma_h1: *mut c_void,
        chroma_h2: *mut c_void,
        chroma_h3: *mut c_void,
        chroma_mod_out: *mut c_void,
        timesteps_host: &[f32],
        guidance_host: Option<&[f32]>,
        b: usize,
        lscratch: &LinearScratch,
    ) -> Result<()> {
        let stream = backend.compute_stream();
        let rows = b * CHROMA_MOD_INDEX_LEN;
        let mod_idx_vals: Vec<f32> = (0..CHROMA_MOD_INDEX_LEN).map(|i| i as f32).collect();
        let mod_idx_bf16 = build_flux_timestep_embedding_bf16(&mod_idx_vals, 32, 1000.0);
        let mut in_vec = Vec::with_capacity(rows * 64);
        for bi in 0..b {
            let t_val = timesteps_host[bi.min(timesteps_host.len() - 1)];
            let g_val = guidance_host
                .and_then(|g| {
                    if g.is_empty() {
                        None
                    } else {
                        Some(g[bi.min(g.len() - 1)])
                    }
                })
                .unwrap_or(0.0);
            let dt = build_flux_timestep_embedding_bf16(&[t_val], 16, 1000.0);
            let dg = build_flux_timestep_embedding_bf16(&[g_val], 16, 1000.0);
            for mi in 0..CHROMA_MOD_INDEX_LEN {
                in_vec.extend_from_slice(&dt);
                in_vec.extend_from_slice(&dg);
                in_vec.extend_from_slice(&mod_idx_bf16[mi * 32..(mi + 1) * 32]);
            }
        }
        scratch_vmm.copy_from_host_async(off_chroma_in, bytemuck::cast_slice(&in_vec), stream)?;
        let chroma_in_ptr = scratch_vmm.ptr_offset(off_chroma_in) as *const c_void;

        exec_linear(
            backend,
            &approx.in_proj,
            stem_base,
            chroma_in_ptr,
            rows,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            chroma_h1,
            lscratch,
        )?;
        let ah = approx.approx_hidden_dim;
        for &(rms_off, ref mlp) in &approx.layers {
            dk_rms_norm_bf16(
                chroma_h1,
                (stem_base as *const u8).add(rms_off) as *const c_void,
                chroma_h2,
                rows as i64,
                ah as i64,
                FLUX_QK_RMS_EPS,
                0,
                stream,
            );
            Self::run_mlp_embedder(
                backend,
                mlp,
                stem_base,
                chroma_h2,
                chroma_h3,
                chroma_h1,
                true,
                rows,
                lscratch,
                None,
                (None, None),
                std::ptr::null_mut(),
            )?;
        }
        exec_linear(
            backend,
            &approx.out_proj,
            stem_base,
            chroma_h1,
            rows,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            chroma_mod_out,
            lscratch,
        )?;
        Ok(())
    }

    /// Zero-copy GPU device-pointer forward pass for `Flux.1-dev`, `Flux.1-schnell`, and `Flux.2-Klein`.
    /// Automatically dispatches GPU-native 2D Spatial MultiDiffusion / wrap-around seamless tiling when
    /// `CompositeWindowPlan` layers are configured (`O(1)` single-tile VRAM + global `(y, x)` RoPE).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        s_txt: usize,
        y_bf16_dev: *const c_void,
        guidance_host: Option<&[f32]>,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        if !self.window_layers.is_empty() {
            let in_shape = Canonical5DShape::bchw(b, self.in_channels, h_orig, w_orig);
            let out_shape = Canonical5DShape::bchw(b, self.out_channels, h_orig, w_orig);
            let plan = CompositeWindowPlan::compile(
                FamilyMediaDescriptor::flux_mmdit(),
                out_shape,
                0,
                self.window_layers.clone(),
            )?;
            if plan.is_active() {
                let (_, max_th, max_tw) = plan.max_window_dims();
                let in_eb = match x_dtype {
                    DType::BF16 | DType::F16 => 2,
                    _ => 4,
                };
                let align = |v: usize| (v + 255) & !255;
                let off_sub_in = 0usize;
                let off_sub_out = align(b * self.in_channels * max_th * max_tw * in_eb);
                let sub_needed = off_sub_out + align(b * self.out_channels * max_th * max_tw * 2);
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
                    Some(prev_t) if t0 > prev_t + 1e-5 => {
                        self.window_step_idx = 0;
                        self.window_last_t = Some(t0);
                        0
                    }
                    Some(prev_t) if (t0 - prev_t).abs() <= 1e-5 => self.window_step_idx,
                    Some(_) => {
                        self.window_step_idx = self.window_step_idx.wrapping_add(1);
                        self.window_last_t = Some(t0);
                        self.window_step_idx
                    }
                };
                let windows = plan.windows_for_step(step_i)?;
                self.window_ws.as_ref().unwrap().reset_accumulators()?;
                let sub_base = self.window_sub.mem.as_ptr() as *mut u8;
                let p = self.patch_size;

                for jw in &windows {
                    let sub_h = jw.h_indices.len();
                    let sub_w = jw.w_indices.len();
                    let sub_in_ptr = sub_base.add(off_sub_in) as *mut c_void;
                    let sub_out_ptr = sub_base.add(off_sub_out) as *mut c_void;
                    self.window_ws
                        .as_mut()
                        .unwrap()
                        .gather_joint_window_shaped(in_shape, jw, x_dev, sub_in_ptr, x_dtype)?;

                    let y_off = (jw.h_indices.first().copied().unwrap_or(0) / p) as f32;
                    let x_off = (jw.w_indices.first().copied().unwrap_or(0) / p) as f32;
                    self.forward_single_tile_device(
                        sub_in_ptr,
                        x_dtype,
                        timesteps_host,
                        context_bf16_dev,
                        s_txt,
                        y_bf16_dev,
                        guidance_host,
                        sub_out_ptr,
                        DType::BF16,
                        b,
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
        self.forward_single_tile_device(
            x_dev,
            x_dtype,
            timesteps_host,
            context_bf16_dev,
            s_txt,
            y_bf16_dev,
            guidance_host,
            out_dev,
            out_dtype,
            b,
            h_orig,
            w_orig,
            0.0,
            0.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_single_tile_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        s_txt: usize,
        y_bf16_dev: *const c_void,
        guidance_host: Option<&[f32]>,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        h_orig: usize,
        w_orig: usize,
        y_patch_off: f32,
        x_patch_off: f32,
    ) -> Result<()> {
        self.forward_tile(
            x_dev,
            x_dtype,
            timesteps_host,
            context_bf16_dev,
            s_txt,
            y_bf16_dev,
            guidance_host,
            out_dev,
            out_dtype,
            b,
            h_orig,
            w_orig,
            y_patch_off,
            x_patch_off,
            None,
            BlockSpan::whole(),
        )
    }

    /// One rank's part of a prediction for one image whose text and image tokens are
    /// divided among the ranks of `rank.clique`. `held` is the rank's
    /// `SequenceRank::stream_share` of a prompt of `text` tokens, and
    /// `context_bf16_dev` holds the text tokens of that share. The rank embeds the
    /// tokens it holds, runs every block on them with attention exchanged through
    /// `rank`, and applies the final layer. Returns its BF16 rows for the image tokens
    /// the rank holds, for `unpatchify_sequence_rows`.
    ///
    /// # Safety
    /// The pointers are on this engine's device and hold what the lengths say.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_sequence_rank(
        &mut self,
        rank: SequenceRank<'_>,
        held: StreamShare,
        text: usize,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        y_bf16_dev: *const c_void,
        guidance_host: Option<&[f32]>,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<Vec<u8>> {
        if !Arc::ptr_eq(&self.backend, rank.clique.backend(rank.rank)) {
            bail!("Flux rank {} does not run on its rank's device", rank.rank);
        }
        let p = self.patch_size;
        let image = ((h_orig + p / 2) / p) * ((w_orig + p / 2) / p);
        if rank.tokens != text + image {
            bail!("The ranks divide {} tokens and the prompt and image have {}", rank.tokens, text + image);
        }
        if !self.num_heads.is_multiple_of(rank.config.ulysses_degree) {
            bail!(
                "{} attention heads do not divide among {} ranks",
                self.num_heads,
                rank.config.ulysses_degree
            );
        }
        // Each of these reads tokens another rank holds or stands in for the attention
        // the ranks exchange.
        let refused = [
            (self.hook_rt.is_some(), "adapter hooks"),
            (!self.window_layers.is_empty(), "context windows"),
            (self.pv_skip_eps.is_some(), "PV-skip attention"),
            (self.uso_post_txt_prefix.is_some(), "style references"),
            (!self.kontext_refs.is_empty(), "reference latents"),
            (self.streamer.block_window().is_some(), "a model limited to a block window"),
            (
                self.control_double_slots.iter().chain(&self.control_single_slots).any(Option::is_some)
                    || self.modulated_double_ops.iter().chain(&self.modulated_single_ops).any(|ops| !ops.is_empty()),
                "control residuals",
            ),
        ];
        if let Some((_, what)) = refused.iter().find(|(set, _)| *set) {
            bail!("Flux sequence splitting does not support {what}");
        }
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        // A rank that fails drains its device before others may take its weights: until
        // its peers learn of it, queued work can wait on them and reads these addresses.
        let _stem = self.stem_head.hold_all()?;
        let _blocks = self.streamer.hold_addresses();
        let mut rows = Vec::new();
        let s_txt = held.first.len();
        self.forward_tile(
            x_dev,
            x_dtype,
            timesteps_host,
            context_bf16_dev,
            s_txt,
            y_bf16_dev,
            guidance_host,
            std::ptr::null_mut(),
            DType::F32,
            1,
            h_orig,
            w_orig,
            0.0,
            0.0,
            Some(FluxSequence {
                clique: rank.clique,
                rank: rank.rank,
                config: rank.config,
                fixed_clique: false,
                share: Some(FluxShare { rank: &rank, held, text, rows: &mut rows }),
            }),
            BlockSpan::whole(),
        )?;
        // A request can arrive while the last queued blocks run on the device.
        self.backend.check_cancelled()?;
        rank.finish();
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn forward_tile(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        s_txt: usize,
        y_bf16_dev: *const c_void,
        guidance_host: Option<&[f32]>,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        h_orig: usize,
        w_orig: usize,
        y_patch_off: f32,
        x_patch_off: f32,
        sequence: Option<FluxSequence<'_>>,
        span: BlockSpan<'_>,
    ) -> Result<()> {
        let window = self.streamer.block_window();
        let blocks = span.blocks(window.clone(), self.depth_double + self.depth_single)?;
        let (first_block, end_block) = (blocks.start, blocks.end);
        let BlockSpan { receive, hand_on } = span;
        if window.is_some() {
            if sequence.is_some() {
                bail!("a block window and sequence splitting cannot be combined");
            }
            self.refuse_what_a_block_window_cannot_carry()?;
        }
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let stem = self.stem_head.hold_all()?;
        let p = self.patch_size;
        let h_len = (h_orig + (p / 2)) / p;
        let w_len = (w_orig + (p / 2)) / p;
        // The image's tokens, and the ones this forward runs: all of them, or a rank's
        // share with the padding that fills it up.
        let s_img_all = h_len * w_len;
        let held = sequence.as_ref().and_then(|sequence| sequence.share.as_ref()).map(|share| &share.held);
        let s_img_target = held.map_or(s_img_all, |held| held.second.len() + held.padding);
        let s_ref_total: usize = self
            .kontext_refs
            .iter()
            .map(|r| ((r.h_orig + (p / 2)) / p) * ((r.w_orig + (p / 2)) / p))
            .sum();
        let s_img = s_img_target + s_ref_total;
        let s_txt_raw = s_txt;
        let (uso_addr, b_uso, s_uso) = self.uso_post_txt_prefix.unwrap_or((0, 0, 0));
        let s_txt = s_uso + s_txt_raw;
        let s_tot = s_txt + s_img;
        let d = self.hidden_size;
        let rot_pairs = self.head_dim / 2;

        let txt_offset = match (&sequence, held) {
            (_, Some(held)) => held.first.start,
            (Some(sequence), None) => sequence.rank * s_txt,
            (None, None) => 0,
        };
        let held = held.cloned();
        let pe_ptr = self.ensure_pe_table(
            h_len,
            w_len,
            s_txt,
            txt_offset,
            y_patch_off,
            x_patch_off,
            held.as_ref(),
        )?;
        let align = |v: usize| (v + 255) & !255;

        let max_rows = b * s_tot;
        let lin1_width = 3 * d + self.max_mlp_in_dim;
        let lin2_in_width = d + self.max_mlp_hidden_dim;

        let mut cur = 0usize;
        let off_joint_x = cur;
        cur += align(b * s_tot * d * 2);
        let off_txt_sep = cur;
        cur += if b > 1 { align(b * s_txt * d * 2) } else { 0 };
        let off_txt_raw_in = cur;
        cur += if s_uso > 0 {
            align(b * s_txt_raw * d * 2)
        } else {
            0
        };
        let off_img_sep = cur;
        cur += if b > 1 { align(b * s_img * d * 2) } else { 0 };

        // Patches of the whole image, whichever of them this forward embeds.
        let off_patch_in = cur;
        cur += align(b * s_img.max(s_img_all) * self.img_in.in_features * 2);
        let off_vec = cur;
        cur += align(b * d * 2);
        let off_silu_vec = cur;
        cur += align(b * d * 2);
        let off_t_sin = cur;
        cur += align(b * 256 * 2);
        let off_g_sin = cur;
        cur += align(b * 256 * 2);
        let off_y_zero = cur;
        cur += align(b * self.vec_in_dim.unwrap_or(256) * 2);

        let off_mod_img = cur;
        cur += align(b * 6 * d * 2);
        let off_mod_txt = cur;
        cur += align(b * 6 * d * 2);
        let off_mod_single = cur;
        cur += align(b * 3 * d * 2);
        let approx_hd = self
            .chroma_approx
            .as_ref()
            .map(|a| a.approx_hidden_dim)
            .unwrap_or(0);
        let off_chroma_mod = cur;
        cur += if self.is_chroma {
            align(b * CHROMA_MOD_INDEX_LEN * d * 2)
        } else {
            0
        };
        let off_chroma_in = cur;
        cur += if self.is_chroma {
            align(b * CHROMA_MOD_INDEX_LEN * 64 * 2)
        } else {
            0
        };
        let off_chroma_h1 = cur;
        cur += if self.is_chroma {
            align(b * CHROMA_MOD_INDEX_LEN * approx_hd * 2)
        } else {
            0
        };
        let off_chroma_h2 = cur;
        cur += if self.is_chroma {
            align(b * CHROMA_MOD_INDEX_LEN * approx_hd * 2)
        } else {
            0
        };
        let off_chroma_h3 = cur;
        cur += if self.is_chroma {
            align(b * CHROMA_MOD_INDEX_LEN * approx_hd * 2)
        } else {
            0
        };

        let off_norm_buf = cur;
        let norm_buf_bytes =
            align((max_rows + 128 * b) * d * 2 + max_rows * (d / 8) + b * d * 16 + 65536);
        cur += norm_buf_bytes;
        let off_lin1_out = cur; // [max_rows, 3*d + max_mlp_in_dim] (also serves as qkv / mlp_fc1!)
        cur += align(max_rows * lin1_width * 2);
        let off_cat_buf = cur; // [max_rows, d + max_mlp_hidden_dim] (also serves as attn_out / mlp_act!)
        cur += align(max_rows * lin2_in_width * 2);
        let off_joint_q = cur;
        cur += align(max_rows * d * 2);
        let off_joint_k = cur;
        cur += align(max_rows * d * 2);
        let off_joint_v = cur;
        cur += align(max_rows * d * 2);
        let off_proj_out = cur;
        cur += align(max_rows * self.final_linear.out_features.max(d) * 2);

        // `LinearScratch` (allocated compactly when BF16, full quantized/SVD workspace if `has_int8`)
        let max_k = lin2_in_width.max(self.context_in_dim);
        let max_n = lin1_width;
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
            align((max_rows * max_n * 4).max(48 << 20))
        } else {
            4096
        };
        let off_act_buf = cur;
        cur += if self.has_int8 {
            align(max_rows * (3 * max_k + max_n).max(2 * d) * 2)
        } else {
            align(max_rows * max_k.max(d) * 2)
        };
        let off_hook_mid = cur;
        cur += self
            .hook_rt
            .as_ref()
            .map(|h| h.scratch_bytes_for_rows(max_rows))
            .unwrap_or(4096);

        // Ranks that divide the tokens state how many there are. Ranks that divide bands
        // hold as many text tokens and image rows as each other, without padding.
        let usp_layout = sequence.as_ref().map(|sequence| {
            let cfg = sequence.config;
            let global_tokens = match &sequence.share {
                Some(share) => share.text + s_img_all,
                None => s_tot * cfg.world_size(),
            };
            let plan = |base| {
                Usp2dScratchLayout::plan(base, cfg, b, global_tokens, self.num_heads, self.head_dim)
            };
            // Ulysses keeps only the attention output, which fits where the normalized
            // input was: QKV has consumed it before attention writes its result. Ring
            // also accumulates across its steps and takes memory of its own.
            let layout = plan(off_norm_buf);
            if layout.total_bytes <= norm_buf_bytes && cfg.ring_degree == 1 {
                return (layout, global_tokens);
            }
            let layout = plan(cur);
            cur = align(cur) + layout.total_bytes;
            (layout, global_tokens)
        });

        let s_base = self.ensure_scratch(cur)?;
        let usp = match (&sequence, &usp_layout) {
            (Some(sequence), Some((layout, global_tokens))) => Some(match &sequence.share {
                Some(share) => {
                    share.rank.stream_attention(&self.backend, s_base, layout, share.text)?
                }
                // Every rank holds as many text tokens as the others and then its band,
                // and hands every head its keys in the order one rank holds them.
                None => Usp2dAttentionContext::new(
                    sequence.clique,
                    &self.backend,
                    sequence.config,
                    sequence.rank,
                    *global_tokens,
                    s_base,
                    layout,
                )?
                .with_split_prefix(s_txt)?,
            }),
            _ => None,
        };
        // A recorded graph holds the addresses of the clique it was recorded with. Ring
        // waits on events between its steps, which a replayed graph cannot, and FP8 packs
        // each transfer for the values it holds.
        let replayable = sequence.as_ref().is_none_or(|sequence| {
            sequence.fixed_clique && sequence.config.ring_degree == 1 && !sequence.config.p2p_fp8
        });
        let stem_base = stem[0];
        let stream = self.backend.compute_stream();
        let hook_mid_ptr = s_base.add(off_hook_mid) as *mut c_void;

        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };

        let depth_double_blocks = self.depth_double;
        // For `b == 1`, `txt_buf` and `img_buf` live directly inside `joint_x` (`[S_txt; S_img]`, zero transition copy)
        let txt_buf = if b == 1 {
            s_base.add(off_joint_x) as *mut c_void
        } else {
            s_base.add(off_txt_sep) as *mut c_void
        };
        let img_buf = if b == 1 {
            s_base.add(off_joint_x + s_txt * d * 2) as *mut c_void
        } else {
            s_base.add(off_img_sep) as *mut c_void
        };

        // The hidden state where a stage ends at block `at`: the text and image streams
        // until the first single block has joined them, and the joint sequence after.
        let joint_x_buf = s_base.add(off_joint_x) as *mut c_void;
        let hidden_at = |at: usize| -> Vec<CarriedBuf> {
            if b == 1 || at > depth_double_blocks {
                vec![CarriedBuf { ptr: joint_x_buf, bytes: b * s_tot * d * 2 }]
            } else {
                vec![
                    CarriedBuf { ptr: txt_buf, bytes: b * s_txt * d * 2 },
                    CarriedBuf { ptr: img_buf, bytes: b * s_img * d * 2 },
                ]
            }
        };
        if let Some(receive) = receive {
            receive(&self.backend, &hidden_at(first_block))?;
        } else {
            // 1. Patchify target `x_dev` (+ optional `Flux.1-Kontext` / `Flux.2` reference latents) -> `patch_in` -> `img_in`.
            let in_code = match x_dtype {
                DType::BF16 => 1,
                DType::F16 => 2,
                _ => 0,
            };
            let patch_feat = self.img_in.in_features;
            if self.kontext_refs.is_empty() {
                dk_patchify_3d_to_bf16(
                    x_dev,
                    s_base.add(off_patch_in) as *mut c_void,
                    b as i32,
                    self.in_channels as i32,
                    1,
                    h_orig as i32,
                    w_orig as i32,
                    1,
                    p as i32,
                    p as i32,
                    in_code,
                    stream,
                );
            } else {
                dk_patchify_3d_to_bf16(
                    x_dev,
                    s_base.add(off_norm_buf) as *mut c_void,
                    b as i32,
                    self.in_channels as i32,
                    1,
                    h_orig as i32,
                    w_orig as i32,
                    1,
                    p as i32,
                    p as i32,
                    in_code,
                    stream,
                );
                dk_copy_2d_strided_bf16(
                    s_base.add(off_norm_buf) as *const c_void,
                    (s_img_target * patch_feat) as i64,
                    patch_feat as i64,
                    s_base.add(off_patch_in) as *mut c_void,
                    (s_img * patch_feat) as i64,
                    patch_feat as i64,
                    b as i32,
                    s_img_target as i32,
                    patch_feat as i32,
                    stream,
                );
                let mut tok_off = s_img_target;
                for r in &self.kontext_refs {
                    let r_code = match r.dtype {
                        DType::BF16 => 1,
                        DType::F16 => 2,
                        _ => 0,
                    };
                    let rh_len = (r.h_orig + (p / 2)) / p;
                    let rw_len = (r.w_orig + (p / 2)) / p;
                    let s_ref = rh_len * rw_len;
                    let rb = r.b.max(1).min(b);
                    dk_patchify_3d_to_bf16(
                        r.dev_addr as *const c_void,
                        s_base.add(off_norm_buf) as *mut c_void,
                        rb as i32,
                        self.out_channels as i32,
                        1,
                        r.h_orig as i32,
                        r.w_orig as i32,
                        1,
                        p as i32,
                        p as i32,
                        r_code,
                        stream,
                    );
                    // Note: for `Flux.1-Kontext` `in_channels == out_channels == 16` (`patch_feat == 64`).
                    let r_feat = self.out_channels * p * p;
                    if r_feat != patch_feat {
                        dinkster_hal::memset_async(
                            s_base.add(off_patch_in + tok_off * patch_feat * 2) as *mut c_void,
                            0,
                            s_ref * patch_feat * 2,
                            stream,
                        )?;
                    }
                    for bi in 0..b {
                        let src_bi = bi.min(rb - 1);
                        dk_copy_2d_strided_bf16(
                            s_base.add(off_norm_buf + src_bi * s_ref * r_feat * 2) as *const c_void,
                            (s_ref * r_feat) as i64,
                            r_feat as i64,
                            s_base.add(off_patch_in + (bi * s_img + tok_off) * patch_feat * 2)
                                as *mut c_void,
                            (s_img * patch_feat) as i64,
                            patch_feat as i64,
                            1,
                            s_ref as i32,
                            r_feat.min(patch_feat) as i32,
                            stream,
                        );
                    }
                    tok_off += s_ref;
                }
            }

            // A rank embeds the image tokens it holds. Its padding is zeros, so what it
            // computes for it is the same in every pass.
            let (img_first, img_rows) = match &held {
                Some(held) => (held.second.start, held.second.len()),
                None => (0, b * s_img),
            };
            if img_rows < b * s_img {
                dinkster_hal::memset_async(
                    (img_buf as *mut u8).add(img_rows * d * 2) as *mut c_void,
                    0,
                    (b * s_img - img_rows) * d * 2,
                    stream,
                )?;
            }
            exec_linear(
                &self.backend,
                &self.img_in,
                stem_base,
                s_base.add(off_patch_in + img_first * patch_feat * 2) as *const c_void,
                img_rows,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                img_buf,
                &lscratch,
            )?;
            if let Some(ref rt) = self.hook_rt {
                rt.exec_site_idx_bf16(
                    self.stem_hook_ids.img_in,
                    s_base.add(off_patch_in) as *const c_void,
                    img_buf,
                    hook_mid_ptr,
                    b,
                    s_img,
                    std::ptr::null(),
                    false,
                )?;
            }

            // 2. `txt_norm` (optional) + `txt_in` (+ optional `USO` post-`txt_in` style prefix)
            let txt_src = if let Some(tn_off) = self.txt_norm_off {
                dk_rms_norm_bf16(
                    context_bf16_dev,
                    (stem_base as *const u8).add(tn_off) as *const c_void,
                    s_base.add(off_norm_buf) as *mut c_void,
                    (b * s_txt_raw) as i64,
                    self.context_in_dim as i64,
                    FLUX_QK_RMS_EPS,
                    0,
                    stream,
                );
                s_base.add(off_norm_buf) as *const c_void
            } else {
                context_bf16_dev
            };
            let txt_in_dst = if s_uso > 0 {
                s_base.add(off_txt_raw_in) as *mut c_void
            } else {
                txt_buf
            };
            exec_linear(
                &self.backend,
                &self.txt_in,
                stem_base,
                txt_src,
                b * s_txt_raw,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                txt_in_dst,
                &lscratch,
            )?;
            if let Some(ref rt) = self.hook_rt {
                rt.exec_site_idx_bf16(
                    self.stem_hook_ids.txt_in,
                    txt_src,
                    txt_in_dst,
                    hook_mid_ptr,
                    b,
                    s_txt_raw,
                    std::ptr::null(),
                    false,
                )?;
            }
            if s_uso > 0 {
                for bi in 0..b {
                    let uso_bi = bi.min(b_uso.saturating_sub(1));
                    let dst_u = (txt_buf as *mut u8).add(bi * s_txt * d * 2) as *mut c_void;
                    let src_u = (uso_addr as *const u8).add(uso_bi * s_uso * d * 2) as *const c_void;
                    dinkster_hal::d2d_copy_async(dst_u, src_u, s_uso * d * 2, stream)?;
                    let dst_t = (txt_buf as *mut u8).add((bi * s_txt + s_uso) * d * 2) as *mut c_void;
                    let src_t = (txt_in_dst as *const u8).add(bi * s_txt_raw * d * 2) as *const c_void;
                    dinkster_hal::d2d_copy_async(dst_t, src_t, s_txt_raw * d * 2, stream)?;
                }
            }

        }
        // 3. `vec = time_in(t_sin) + guidance_in(g_sin) + vector_in(y)` -> `silu_vec = silu(vec)` (or Chroma `Approximator`)
        if let Some(ref approx) = self.chroma_approx {
            Self::run_chroma_approximator(
                &self.backend,
                approx,
                stem_base,
                &self.scratch.mem,
                off_chroma_in,
                s_base.add(off_chroma_h1) as *mut c_void,
                s_base.add(off_chroma_h2) as *mut c_void,
                s_base.add(off_chroma_h3) as *mut c_void,
                s_base.add(off_chroma_mod) as *mut c_void,
                timesteps_host,
                guidance_host,
                b,
                &lscratch,
            )?;
        } else if let Some(ref ti_spec) = self.time_in {
            let mut t_vec = Vec::with_capacity(b);
            for bi in 0..b {
                t_vec.push(timesteps_host[bi.min(timesteps_host.len() - 1)]);
            }
            let t_sin_bf16 = build_flux_timestep_embedding_bf16(&t_vec, 256, 1000.0);
            self.scratch.mem.copy_from_host_async(
                off_t_sin,
                bytemuck::cast_slice(&t_sin_bf16),
                stream,
            )?;
            Self::run_mlp_embedder(
                &self.backend,
                ti_spec,
                stem_base,
                s_base.add(off_t_sin) as *const c_void,
                s_base.add(off_silu_vec) as *mut c_void,
                s_base.add(off_vec) as *mut c_void,
                false,
                b,
                &lscratch,
                self.hook_rt.as_ref(),
                (self.stem_hook_ids.time_in_0, self.stem_hook_ids.time_in_2),
                hook_mid_ptr,
            )?;

            if let (Some(g_spec), Some(g_slice)) = (&self.guidance_in, guidance_host) {
                if !g_slice.is_empty() {
                    let mut gv = Vec::with_capacity(b);
                    for bi in 0..b {
                        gv.push(g_slice[bi.min(g_slice.len() - 1)]);
                    }
                    let g_sin_bf16 = build_flux_timestep_embedding_bf16(&gv, 256, 1000.0);
                    self.scratch.mem.copy_from_host_async(
                        off_g_sin,
                        bytemuck::cast_slice(&g_sin_bf16),
                        stream,
                    )?;
                    Self::run_mlp_embedder(
                        &self.backend,
                        g_spec,
                        stem_base,
                        s_base.add(off_g_sin) as *const c_void,
                        s_base.add(off_silu_vec) as *mut c_void,
                        s_base.add(off_vec) as *mut c_void,
                        true,
                        b,
                        &lscratch,
                        self.hook_rt.as_ref(),
                        (
                            self.stem_hook_ids.guidance_in_0,
                            self.stem_hook_ids.guidance_in_2,
                        ),
                        hook_mid_ptr,
                    )?;
                }
            }

            if let (Some(v_spec), Some(v_dim)) = (&self.vector_in, self.vec_in_dim) {
                let y_eff = if y_bf16_dev.is_null() {
                    dinkster_hal::memset_async(
                        s_base.add(off_y_zero) as *mut c_void,
                        0,
                        b * v_dim * 2,
                        stream,
                    )?;
                    s_base.add(off_y_zero) as *const c_void
                } else {
                    y_bf16_dev
                };
                Self::run_mlp_embedder(
                    &self.backend,
                    v_spec,
                    stem_base,
                    y_eff,
                    s_base.add(off_silu_vec) as *mut c_void,
                    s_base.add(off_vec) as *mut c_void,
                    true,
                    b,
                    &lscratch,
                    self.hook_rt.as_ref(),
                    (
                        self.stem_hook_ids.vector_in_0,
                        self.stem_hook_ids.vector_in_2,
                    ),
                    hook_mid_ptr,
                )?;
            }

            // Precompute `silu(vec)` ONCE for all blocks + `final_layer`.
            dk_silu_bf16(
                s_base.add(off_vec) as *const c_void,
                s_base.add(off_silu_vec) as *mut c_void,
                (b * d) as i64,
                stream,
            );
        }

        // If `global_modulation` (Flux.2), compute shared modulations once outside the block loop!
        if self.global_modulation {
            if let Some(gm_i) = &self.global_double_mod_img {
                exec_linear(
                    &self.backend,
                    gm_i,
                    stem_base,
                    s_base.add(off_silu_vec) as *const c_void,
                    b,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_mod_img) as *mut c_void,
                    &lscratch,
                )?;
                if let (Some(ref rt), Some(hid)) = (&self.hook_rt, self.stem_hook_ids.global_d_img)
                {
                    rt.exec_site_idx_bf16(
                        hid,
                        s_base.add(off_silu_vec) as *const c_void,
                        s_base.add(off_mod_img) as *mut c_void,
                        hook_mid_ptr,
                        b,
                        1,
                        std::ptr::null(),
                        false,
                    )?;
                }
            }
            if let Some(gm_t) = &self.global_double_mod_txt {
                exec_linear(
                    &self.backend,
                    gm_t,
                    stem_base,
                    s_base.add(off_silu_vec) as *const c_void,
                    b,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_mod_txt) as *mut c_void,
                    &lscratch,
                )?;
                if let (Some(ref rt), Some(hid)) = (&self.hook_rt, self.stem_hook_ids.global_d_txt)
                {
                    rt.exec_site_idx_bf16(
                        hid,
                        s_base.add(off_silu_vec) as *const c_void,
                        s_base.add(off_mod_txt) as *mut c_void,
                        hook_mid_ptr,
                        b,
                        1,
                        std::ptr::null(),
                        false,
                    )?;
                }
            }
            if let Some(gm_s) = &self.global_single_mod {
                exec_linear(
                    &self.backend,
                    gm_s,
                    stem_base,
                    s_base.add(off_silu_vec) as *const c_void,
                    b,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_mod_single) as *mut c_void,
                    &lscratch,
                )?;
                if let (Some(ref rt), Some(hid)) = (&self.hook_rt, self.stem_hook_ids.global_s) {
                    rt.exec_site_idx_bf16(
                        hid,
                        s_base.add(off_silu_vec) as *const c_void,
                        s_base.add(off_mod_single) as *mut c_void,
                        hook_mid_ptr,
                        b,
                        1,
                        std::ptr::null(),
                        false,
                    )?;
                }
            }
        }

        // 4. Stream / Replay all `depth_double + depth_single` blocks on `BlockStreamer`.
        let hook_mask = self
            .hook_rt
            .as_ref()
            .map(|h| h.active_hook_bitmask() & 0xFFFF)
            .unwrap_or(0);
        let has_ctrl = self.control_double_slots.iter().any(|s| s.is_some())
            || self.control_single_slots.iter().any(|s| s.is_some())
            || self.modulated_double_ops.iter().any(|v| !v.is_empty())
            || self.modulated_single_ops.iter().any(|v| !v.is_empty())
            || s_uso > 0
            || !self.kontext_refs.is_empty();
        // A sequence worker has no hooks. Its local band can have the same dimensions
        // as a tile but captures peer transfers.
        let graph_kind = if usp.is_some() { 0x554C } else { hook_mask };
        let sig = (graph_kind << 48)
            | ((b as u64) << 44)
            | ((s_txt as u64) << 28)
            | ((h_len as u64) << 14)
            | (w_len as u64);
        let graph_sig = if !has_ctrl && replayable && self.warmed_sigs.contains(&sig) {
            Some(sig)
        } else {
            None
        };

        let blocks_ref = &self.blocks;
        let block_hooks_ref = &self.block_hook_ids;
        let hook_rt_ref = self.hook_rt.as_ref();
        let depth_double = self.depth_double;
        let depth_single = self.depth_single;
        let is_chroma = self.is_chroma;
        let chroma_mod_ptr = s_base.add(off_chroma_mod);
        let ctrl_double_ref = &self.control_double_slots;
        let ctrl_single_ref = &self.control_single_slots;
        let mod_double_ref = &self.modulated_double_ops;
        let mod_single_ref = &self.modulated_single_ops;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let pe_txt_ptr = pe_ptr;
        let pe_img_ptr = pe_ptr.add(s_txt * rot_pairs * 4);

        let joint_x_ptr = s_base.add(off_joint_x) as *mut c_void;
        let silu_vec_ptr = s_base.add(off_silu_vec) as *const c_void;
        let mod_img_ptr = s_base.add(off_mod_img);
        let mod_txt_ptr = s_base.add(off_mod_txt);
        let mod_single_ptr = s_base.add(off_mod_single);
        let norm_buf_ptr = s_base.add(off_norm_buf) as *mut c_void;
        let lin1_out_ptr = s_base.add(off_lin1_out);
        let cat_buf_ptr = s_base.add(off_cat_buf);
        let joint_q_ptr = s_base.add(off_joint_q);
        let joint_k_ptr = s_base.add(off_joint_k);
        let joint_v_ptr = s_base.add(off_joint_v);
        let proj_out_ptr = s_base.add(off_proj_out) as *mut c_void;
        let pv_skip_eps = self.pv_skip_eps;
        let (pv_skip_cnt_ptr, pv_tot_cnt_ptr) = if let Some(ref v) = self.pv_skip_counts {
            (v.ptr_offset(0) as *mut u64, v.ptr_offset(8) as *mut u64)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };

        let meets = sequence.as_ref().and_then(|sequence| sequence.share.as_ref()).map(|share| share.rank);
        let mut met = false;
        self.streamer
            .run_all(graph_sig, |block_idx, blk_gpu_ptr, be| {
                if let (false, Some(rank)) = (met, meets) {
                    // Every rank has its memory, its weights and the events it exchanges
                    // through before one waits in a kernel for another.
                    rank.meet()?;
                    met = true;
                }
                let b_stream = be.compute_stream();
                let blk_u8 = blk_gpu_ptr as *const u8;

                if block_idx == depth_double && b > 1 {
                    // Pack `txt_buf` `[B, S_txt, D]` and `img_buf` `[B, S_img, D]` into `joint_x` `[B, S_tot, D]`
                    dk_copy_2d_strided_bf16(
                        txt_buf,
                        (s_txt * d) as i64,
                        d as i64,
                        joint_x_ptr,
                        (s_tot * d) as i64,
                        d as i64,
                        b as i32,
                        s_txt as i32,
                        d as i32,
                        b_stream,
                    );
                    dk_copy_2d_strided_bf16(
                        img_buf,
                        (s_img * d) as i64,
                        d as i64,
                        (joint_x_ptr as *mut u8).add(s_txt * d * 2) as *mut c_void,
                        (s_tot * d) as i64,
                        d as i64,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );
                }

                match (&blocks_ref[block_idx], &block_hooks_ref[block_idx]) {
                    (FluxBlockSpec::Double(db), BlockHookIds::Double(dh)) => {
                        if let Some(im_spec) = &db.img_mod {
                            exec_linear(
                                be,
                                im_spec,
                                blk_gpu_ptr,
                                silu_vec_ptr,
                                b,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                1e-6,
                                EpilogueMode::None,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null(),
                                mod_img_ptr as *mut c_void,
                                &lscratch,
                            )?;
                            if let (Some(rt), Some(hid)) = (hook_rt_ref, dh.img_mod) {
                                rt.exec_site_idx_bf16(
                                    hid,
                                    silu_vec_ptr,
                                    mod_img_ptr as *mut c_void,
                                    hook_mid_ptr,
                                    b,
                                    1,
                                    std::ptr::null(),
                                    false,
                                )?;
                            }
                        }
                        if let Some(tm_spec) = &db.txt_mod {
                            exec_linear(
                                be,
                                tm_spec,
                                blk_gpu_ptr,
                                silu_vec_ptr,
                                b,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                1e-6,
                                EpilogueMode::None,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null(),
                                mod_txt_ptr as *mut c_void,
                                &lscratch,
                            )?;
                            if let (Some(rt), Some(hid)) = (hook_rt_ref, dh.txt_mod) {
                                rt.exec_site_idx_bf16(
                                    hid,
                                    silu_vec_ptr,
                                    mod_txt_ptr as *mut c_void,
                                    hook_mid_ptr,
                                    b,
                                    1,
                                    std::ptr::null(),
                                    false,
                                )?;
                            }
                        }

                        // `mod` layout per batch item: `[shift1, scale1, gate1, shift2, scale2, gate2]`
                        let (mod6_b_stride, img_mod_base, txt_mod_base) = if is_chroma {
                            let di_off = (3 * depth_single + 6 * block_idx) * d * 2;
                            let dt_off =
                                (3 * depth_single + 6 * depth_double + 6 * block_idx) * d * 2;
                            (
                                (CHROMA_MOD_INDEX_LEN * d) as i64,
                                chroma_mod_ptr.add(di_off) as *const u8,
                                chroma_mod_ptr.add(dt_off) as *const u8,
                            )
                        } else {
                            (
                                (6 * d) as i64,
                                mod_img_ptr as *const u8,
                                mod_txt_ptr as *const u8,
                            )
                        };
                        let img_sh1 = img_mod_base as *const c_void;
                        let img_sc1 = img_mod_base.add(d * 2) as *const c_void;
                        let img_gt1 = img_mod_base.add(2 * d * 2) as *const c_void;
                        let img_sh2 = img_mod_base.add(3 * d * 2) as *const c_void;
                        let img_sc2 = img_mod_base.add(4 * d * 2) as *const c_void;
                        let img_gt2 = img_mod_base.add(5 * d * 2) as *const c_void;

                        let txt_sh1 = txt_mod_base as *const c_void;
                        let txt_sc1 = txt_mod_base.add(d * 2) as *const c_void;
                        let txt_gt1 = txt_mod_base.add(2 * d * 2) as *const c_void;
                        let txt_sh2 = txt_mod_base.add(3 * d * 2) as *const c_void;
                        let txt_sc2 = txt_mod_base.add(4 * d * 2) as *const c_void;
                        let txt_gt2 = txt_mod_base.add(5 * d * 2) as *const c_void;

                        // 1a. Image QKV -> scatter directly into `joint_{q,k,v}[:, s_txt..s_tot]`.
                        dk_layernorm_adaln_bf16(
                            img_buf,
                            std::ptr::null(),
                            std::ptr::null(),
                            img_sh1,
                            mod6_b_stride,
                            0,
                            img_sc1,
                            mod6_b_stride,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            1,
                            norm_buf_ptr,
                            b as i32,
                            s_img as i32,
                            d as i32,
                            FLUX_LN_EPS,
                            b_stream,
                        );
                        let txt_qkv_ptr = lin1_out_ptr;
                        let img_qkv_ptr = lin1_out_ptr.add(b * s_txt * 3 * d * 2);
                        exec_linear(
                            be,
                            &db.img_qkv,
                            blk_gpu_ptr,
                            norm_buf_ptr,
                            b * s_img,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            img_qkv_ptr as *mut c_void,
                            &lscratch,
                        )?;
                        if let Some(rt) = hook_rt_ref {
                            rt.exec_site_idx_bf16(
                                dh.img_qkv,
                                norm_buf_ptr,
                                img_qkv_ptr as *mut c_void,
                                hook_mid_ptr,
                                b,
                                s_img,
                                std::ptr::null(),
                                false,
                            )?;
                        }

                        // 1b. Text QKV + single 4-warp fused dual-stream QK-RMSNorm + 2x2 RoPE + V joint pack!
                        dk_layernorm_adaln_bf16(
                            txt_buf,
                            std::ptr::null(),
                            std::ptr::null(),
                            txt_sh1,
                            mod6_b_stride,
                            0,
                            txt_sc1,
                            mod6_b_stride,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            1,
                            norm_buf_ptr,
                            b as i32,
                            s_txt as i32,
                            d as i32,
                            FLUX_LN_EPS,
                            b_stream,
                        );
                        exec_linear(
                            be,
                            &db.txt_qkv,
                            blk_gpu_ptr,
                            norm_buf_ptr,
                            b * s_txt,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            txt_qkv_ptr as *mut c_void,
                            &lscratch,
                        )?;
                        if let Some(rt) = hook_rt_ref {
                            rt.exec_site_idx_bf16(
                                dh.txt_qkv,
                                norm_buf_ptr,
                                txt_qkv_ptr as *mut c_void,
                                hook_mid_ptr,
                                b,
                                s_txt,
                                std::ptr::null(),
                                false,
                            )?;
                        }
                        let qkv_s_stride = (3 * d) as i64;
                        let img_qkv_b_stride = (s_img * 3 * d) as i64;
                        let txt_qkv_b_stride = (s_txt * 3 * d) as i64;
                        let joint_b_stride = (s_tot * d) as i64;
                        let img_joint_byte_off = s_txt * d * 2;
                        dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(
                            txt_qkv_ptr as *const c_void,
                            txt_qkv_b_stride,
                            qkv_s_stride,
                            blk_u8.add(db.txt_q_norm_off) as *const c_void,
                            blk_u8.add(db.txt_k_norm_off) as *const c_void,
                            pe_txt_ptr,
                            img_qkv_ptr as *const c_void,
                            img_qkv_b_stride,
                            qkv_s_stride,
                            blk_u8.add(db.img_q_norm_off) as *const c_void,
                            blk_u8.add(db.img_k_norm_off) as *const c_void,
                            pe_img_ptr,
                            1,
                            rot_pairs as i32,
                            joint_q_ptr as *mut c_void,
                            joint_k_ptr as *mut c_void,
                            joint_v_ptr as *mut c_void,
                            joint_b_stride,
                            b as i32,
                            s_txt as i32,
                            s_img as i32,
                            num_heads as i32,
                            head_dim as i32,
                            FLUX_QK_RMS_EPS,
                            b_stream,
                        );

                        // 1c. Joint CuTe FlashAttention-2 (or FP8 QK^T + PV-Skip Sparse Attention) `[B, S_txt + S_img, H, head_dim]`.
                        let mut ran_pv = false;
                        if let Some(eps) = pv_skip_eps {
                            ran_pv = dk_fp8_pvskip_attn_bf16(
                                joint_q_ptr as *const c_void,
                                (s_tot * d) as i64,
                                d as i64,
                                head_dim as i64,
                                joint_k_ptr as *const c_void,
                                (s_tot * d) as i64,
                                d as i64,
                                head_dim as i64,
                                joint_v_ptr as *const c_void,
                                (s_tot * d) as i64,
                                d as i64,
                                head_dim as i64,
                                cat_buf_ptr as *mut c_void,
                                (s_tot * d) as i64,
                                d as i64,
                                head_dim as i64,
                                norm_buf_ptr,
                                (b * s_tot + 128 * b) * d * 2
                                    + b * s_tot * (d / 8)
                                    + b * d * 16
                                    + 65536,
                                b as i32,
                                s_tot as i32,
                                s_tot as i32,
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
                        if let Some(uc) = &usp {
                            exec_usp2d_attention_bf16(
                                joint_q_ptr.cast(),
                                s_tot * d,
                                d,
                                joint_k_ptr.cast(),
                                s_tot * d,
                                d,
                                joint_v_ptr.cast(),
                                s_tot * d,
                                d,
                                cat_buf_ptr.cast(),
                                b,
                                s_tot,
                                num_heads,
                                num_heads,
                                head_dim,
                                false,
                                Some(uc),
                            )?;
                        } else if !ran_pv {
                            let _sink_hint =
                                dinkster_kernels::AttentionSinkHintGuard::new(s_txt as u32);
                            dinkster_nn::runtime_ext::flash_attn_bf16_pag_aware(
                                joint_q_ptr as *const c_void,
                                s_tot * d,
                                d,
                                joint_k_ptr as *const c_void,
                                s_tot * d,
                                d,
                                joint_v_ptr as *const c_void,
                                s_tot * d,
                                d,
                                cat_buf_ptr as *mut c_void,
                                b,
                                s_tot,
                                s_tot,
                                num_heads,
                                num_heads,
                                head_dim,
                                false,
                                b_stream,
                            )?;
                        }

                        // 1d. Split `txt_attn` & `img_attn` (zero-copy pointers when `b == 1`) -> proj + gated residual
                        let (txt_attn_src, img_attn_src) = if b == 1 {
                            (
                                cat_buf_ptr as *const c_void,
                                cat_buf_ptr.add(img_joint_byte_off) as *const c_void,
                            )
                        } else {
                            dk_copy_2d_strided_bf16(
                                cat_buf_ptr as *const c_void,
                                joint_b_stride,
                                d as i64,
                                joint_q_ptr as *mut c_void,
                                (s_txt * d) as i64,
                                d as i64,
                                b as i32,
                                s_txt as i32,
                                d as i32,
                                b_stream,
                            );
                            dk_copy_2d_strided_bf16(
                                cat_buf_ptr.add(img_joint_byte_off) as *const c_void,
                                joint_b_stride,
                                d as i64,
                                joint_k_ptr as *mut c_void,
                                (s_img * d) as i64,
                                d as i64,
                                b as i32,
                                s_img as i32,
                                d as i32,
                                b_stream,
                            );
                            (joint_q_ptr as *const c_void, joint_k_ptr as *const c_void)
                        };

                        // Image & Text attention projections consume `cat_buf_ptr` FIRST, freeing `cat_buf_ptr` (`[max_rows, d + max_mlp_hidden]`)
                        // to serve cleanly as `act_mid_buf` for both `img_mlp` and `txt_mlp`.
                        exec_linear(
                            be,
                            &db.img_proj,
                            blk_gpu_ptr,
                            img_attn_src,
                            b * s_img,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            proj_out_ptr,
                            &lscratch,
                        )?;
                        if let Some(rt) = hook_rt_ref {
                            rt.exec_site_idx_bf16(
                                dh.img_proj,
                                img_attn_src,
                                proj_out_ptr,
                                hook_mid_ptr,
                                b,
                                s_img,
                                std::ptr::null(),
                                false,
                            )?;
                        }
                        dk_gated_residual_adaln_bf16(
                            img_buf,
                            proj_out_ptr,
                            (s_img * d) as i64,
                            d as i64,
                            img_gt1,
                            mod6_b_stride,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            s_img as i32,
                            d as i32,
                            b_stream,
                        );

                        exec_linear(
                            be,
                            &db.txt_proj,
                            blk_gpu_ptr,
                            txt_attn_src,
                            b * s_txt,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            proj_out_ptr,
                            &lscratch,
                        )?;
                        if let Some(rt) = hook_rt_ref {
                            rt.exec_site_idx_bf16(
                                dh.txt_proj,
                                txt_attn_src,
                                proj_out_ptr,
                                hook_mid_ptr,
                                b,
                                s_txt,
                                std::ptr::null(),
                                false,
                            )?;
                        }
                        dk_gated_residual_adaln_bf16(
                            txt_buf,
                            proj_out_ptr,
                            (s_txt * d) as i64,
                            d as i64,
                            txt_gt1,
                            mod6_b_stride,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            s_txt as i32,
                            d as i32,
                            b_stream,
                        );

                        // Image MLP
                        dk_layernorm_adaln_bf16(
                            img_buf,
                            std::ptr::null(),
                            std::ptr::null(),
                            img_sh2,
                            mod6_b_stride,
                            0,
                            img_sc2,
                            mod6_b_stride,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            1,
                            norm_buf_ptr,
                            b as i32,
                            s_img as i32,
                            d as i32,
                            FLUX_LN_EPS,
                            b_stream,
                        );
                        Self::exec_flux_mlp(
                            be,
                            &db.img_mlp,
                            blk_gpu_ptr,
                            norm_buf_ptr,
                            lin1_out_ptr as *mut c_void,
                            cat_buf_ptr as *mut c_void,
                            proj_out_ptr,
                            b,
                            s_img,
                            &lscratch,
                            hook_rt_ref,
                            (dh.img_mlp_0, dh.img_mlp_2),
                            hook_mid_ptr,
                        )?;
                        dk_gated_residual_adaln_bf16(
                            img_buf,
                            proj_out_ptr,
                            (s_img * d) as i64,
                            d as i64,
                            img_gt2,
                            mod6_b_stride,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            s_img as i32,
                            d as i32,
                            b_stream,
                        );

                        // Text MLP
                        dk_layernorm_adaln_bf16(
                            txt_buf,
                            std::ptr::null(),
                            std::ptr::null(),
                            txt_sh2,
                            mod6_b_stride,
                            0,
                            txt_sc2,
                            mod6_b_stride,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            1,
                            norm_buf_ptr,
                            b as i32,
                            s_txt as i32,
                            d as i32,
                            FLUX_LN_EPS,
                            b_stream,
                        );
                        Self::exec_flux_mlp(
                            be,
                            &db.txt_mlp,
                            blk_gpu_ptr,
                            norm_buf_ptr,
                            lin1_out_ptr as *mut c_void,
                            cat_buf_ptr as *mut c_void,
                            proj_out_ptr,
                            b,
                            s_txt,
                            &lscratch,
                            hook_rt_ref,
                            (dh.txt_mlp_0, dh.txt_mlp_2),
                            hook_mid_ptr,
                        )?;
                        dk_gated_residual_adaln_bf16(
                            txt_buf,
                            proj_out_ptr,
                            (s_txt * d) as i64,
                            d as i64,
                            txt_gt2,
                            mod6_b_stride,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            s_txt as i32,
                            d as i32,
                            b_stream,
                        );
                        if let Some(Some((res_addr, scale))) = ctrl_double_ref.get(block_idx) {
                            if *res_addr != 0 && scale.abs() > 1e-12 {
                                dk_scaled_add_bf16(
                                    img_buf,
                                    (*res_addr) as *const c_void,
                                    *scale,
                                    (b * s_img * d) as i64,
                                    b_stream,
                                );
                            }
                        }
                        if let Some(ops) = mod_double_ref.get(block_idx) {
                            for op in ops {
                                if op.src_bf16_addr != 0 && !op.table_ptr.is_null() {
                                    (&*op.table_ptr).accumulate_into_bf16(
                                        op.src_bf16_addr as *const c_void,
                                        s_img * d,
                                        img_buf,
                                        s_img * d,
                                        0,
                                        op.block_idx,
                                        b,
                                        op.src_b,
                                        1,
                                        h_len,
                                        w_len,
                                        d,
                                        true,
                                    );
                                }
                            }
                        }
                        Ok(())
                    }
                    (FluxBlockSpec::Single(sb), BlockHookIds::Single(sh)) => {
                        if let Some(sm_spec) = &sb.modulation {
                            exec_linear(
                                be,
                                sm_spec,
                                blk_gpu_ptr,
                                silu_vec_ptr,
                                b,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                1e-6,
                                EpilogueMode::None,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null(),
                                mod_single_ptr as *mut c_void,
                                &lscratch,
                            )?;
                            if let (Some(rt), Some(hid)) = (hook_rt_ref, sh.modulation) {
                                rt.exec_site_idx_bf16(
                                    hid,
                                    silu_vec_ptr,
                                    mod_single_ptr as *mut c_void,
                                    hook_mid_ptr,
                                    b,
                                    1,
                                    std::ptr::null(),
                                    false,
                                )?;
                            }
                        }
                        let single_idx = block_idx - depth_double;
                        let (mod3_b_stride, s_mod_base) = if is_chroma {
                            (
                                (CHROMA_MOD_INDEX_LEN * d) as i64,
                                chroma_mod_ptr.add(3 * single_idx * d * 2) as *const u8,
                            )
                        } else {
                            ((3 * d) as i64, mod_single_ptr as *const u8)
                        };
                        let s_sh = s_mod_base as *const c_void;
                        let s_sc = s_mod_base.add(d * 2) as *const c_void;
                        let s_gt = s_mod_base.add(2 * d * 2) as *const c_void;

                        dk_layernorm_adaln_bf16(
                            joint_x_ptr,
                            std::ptr::null(),
                            std::ptr::null(),
                            s_sh,
                            mod3_b_stride,
                            0,
                            s_sc,
                            mod3_b_stride,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            1,
                            norm_buf_ptr,
                            b as i32,
                            s_tot as i32,
                            d as i32,
                            FLUX_LN_EPS,
                            b_stream,
                        );

                        // `linear1` -> `[B, S_tot, 3*d + mlp_in_dim]`
                        exec_linear(
                            be,
                            &sb.linear1,
                            blk_gpu_ptr,
                            norm_buf_ptr,
                            b * s_tot,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            lin1_out_ptr as *mut c_void,
                            &lscratch,
                        )?;
                        if let Some(rt) = hook_rt_ref {
                            rt.exec_site_idx_bf16(
                                sh.linear1,
                                norm_buf_ptr,
                                lin1_out_ptr as *mut c_void,
                                hook_mid_ptr,
                                b,
                                s_tot,
                                std::ptr::null(),
                                false,
                            )?;
                        }
                        let l1_s_stride = sb.linear1.out_features;
                        let l1_b_stride = s_tot * l1_s_stride;
                        let cat_s_stride = d + sb.mlp_hidden_dim;
                        let cat_b_stride = s_tot * cat_s_stride;

                        // Fused 4-warp Q & K RMSNorm + 2x2 RoPE: `Q` in-place in `lin1_out`, `K` compact in `joint_k_ptr`.
                        let inplace_ss_qk = (head_dim & 7) == 0 && (l1_s_stride & 7) == 0;
                        let (
                            ss_q_ptr,
                            ss_k_ptr,
                            ss_q_b_stride,
                            ss_q_s_stride,
                            ss_k_b_stride,
                            ss_k_s_stride,
                        ) = if inplace_ss_qk {
                            dk_fused_qk_rms_rope_2x2_inplace_bf16(
                                lin1_out_ptr as *mut c_void,
                                l1_b_stride as i64,
                                l1_s_stride as i64,
                                d as i32,
                                joint_k_ptr as *mut c_void,
                                blk_u8.add(sb.q_norm_off) as *const c_void,
                                blk_u8.add(sb.k_norm_off) as *const c_void,
                                pe_txt_ptr,
                                1,
                                rot_pairs as i32,
                                b as i32,
                                s_tot as i32,
                                num_heads as i32,
                                num_heads as i32,
                                head_dim as i32,
                                FLUX_QK_RMS_EPS,
                                b_stream,
                            );
                            (
                                lin1_out_ptr as *const c_void,
                                joint_k_ptr as *const c_void,
                                l1_b_stride,
                                l1_s_stride,
                                s_tot * d,
                                d,
                            )
                        } else {
                            dk_rms_rope_2x2_strided_bf16(
                                lin1_out_ptr as *const c_void,
                                l1_b_stride as i64,
                                l1_s_stride as i64,
                                blk_u8.add(sb.q_norm_off) as *const c_void,
                                pe_txt_ptr,
                                1,
                                rot_pairs as i32,
                                joint_q_ptr as *mut c_void,
                                (s_tot * d) as i64,
                                d as i64,
                                b as i32,
                                s_tot as i32,
                                num_heads as i32,
                                head_dim as i32,
                                1,
                                FLUX_QK_RMS_EPS,
                                b_stream,
                            );
                            dk_rms_rope_2x2_strided_bf16(
                                lin1_out_ptr.add(d * 2) as *const c_void,
                                l1_b_stride as i64,
                                l1_s_stride as i64,
                                blk_u8.add(sb.k_norm_off) as *const c_void,
                                pe_txt_ptr,
                                1,
                                rot_pairs as i32,
                                joint_k_ptr as *mut c_void,
                                (s_tot * d) as i64,
                                d as i64,
                                b as i32,
                                s_tot as i32,
                                num_heads as i32,
                                head_dim as i32,
                                1,
                                FLUX_QK_RMS_EPS,
                                b_stream,
                            );
                            (
                                joint_q_ptr as *const c_void,
                                joint_k_ptr as *const c_void,
                                s_tot * d,
                                d,
                                s_tot * d,
                                d,
                            )
                        };

                        // CuTe FA2 reads `Q`, `V` strided from `lin1_out`, `K` compact from `joint_k`, AND writes `attn`
                        // strided directly into `cat_buf[:, :, 0..d]` (ZERO `torch.split` AND ZERO `torch.cat`)
                        let mut ran_pv = false;
                        if let Some(eps) = pv_skip_eps {
                            ran_pv = dk_fp8_pvskip_attn_bf16(
                                ss_q_ptr,
                                ss_q_b_stride as i64,
                                ss_q_s_stride as i64,
                                head_dim as i64,
                                ss_k_ptr,
                                ss_k_b_stride as i64,
                                ss_k_s_stride as i64,
                                head_dim as i64,
                                lin1_out_ptr.add(2 * d * 2) as *const c_void,
                                l1_b_stride as i64,
                                l1_s_stride as i64,
                                head_dim as i64,
                                cat_buf_ptr as *mut c_void,
                                cat_b_stride as i64,
                                cat_s_stride as i64,
                                head_dim as i64,
                                norm_buf_ptr,
                                (b * s_tot + 128 * b) * d * 2
                                    + b * s_tot * (d / 8)
                                    + b * d * 16
                                    + 65536,
                                b as i32,
                                s_tot as i32,
                                s_tot as i32,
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
                        if let Some(uc) = &usp {
                            exec_usp2d_attention_bf16_strided_out(
                                ss_q_ptr,
                                ss_q_b_stride,
                                ss_q_s_stride,
                                ss_k_ptr,
                                ss_k_b_stride,
                                ss_k_s_stride,
                                lin1_out_ptr.add(2 * d * 2).cast(),
                                l1_b_stride,
                                l1_s_stride,
                                cat_buf_ptr.cast(),
                                cat_b_stride,
                                cat_s_stride,
                                b,
                                s_tot,
                                num_heads,
                                num_heads,
                                head_dim,
                                false,
                                Some(uc),
                            )?;
                        } else if !ran_pv {
                            let _sink_hint =
                                dinkster_kernels::AttentionSinkHintGuard::new(s_txt as u32);
                            dinkster_nn::runtime_ext::flash_attn_bf16_strided_out_pag_aware(
                                ss_q_ptr,
                                ss_q_b_stride,
                                ss_q_s_stride,
                                ss_k_ptr,
                                ss_k_b_stride,
                                ss_k_s_stride,
                                lin1_out_ptr.add(2 * d * 2) as *const c_void,
                                l1_b_stride,
                                l1_s_stride,
                                cat_buf_ptr as *mut c_void,
                                cat_b_stride,
                                cat_s_stride,
                                b,
                                s_tot,
                                s_tot,
                                num_heads,
                                num_heads,
                                head_dim,
                                false,
                                b_stream,
                            )?;
                        }

                        // Strided MLP activation reads `lin1_out + 3*d` and writes directly into `cat_buf[:, :, d..d+mlp_hidden]`.
                        dk_flux_mlp_act_strided_bf16(
                            lin1_out_ptr.add(3 * d * 2) as *const c_void,
                            l1_s_stride as i64,
                            cat_buf_ptr.add(d * 2) as *mut c_void,
                            cat_s_stride as i64,
                            (b * s_tot) as i64,
                            sb.mlp_hidden_dim as i32,
                            sb.act_type,
                            b_stream,
                        );

                        exec_linear(
                            be,
                            &sb.linear2,
                            blk_gpu_ptr,
                            cat_buf_ptr as *const c_void,
                            b * s_tot,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            proj_out_ptr,
                            &lscratch,
                        )?;
                        if let Some(rt) = hook_rt_ref {
                            rt.exec_site_idx_bf16(
                                sh.linear2,
                                cat_buf_ptr as *const c_void,
                                proj_out_ptr,
                                hook_mid_ptr,
                                b,
                                s_tot,
                                std::ptr::null(),
                                false,
                            )?;
                        }
                        dk_gated_residual_adaln_bf16(
                            joint_x_ptr,
                            proj_out_ptr,
                            (s_tot * d) as i64,
                            d as i64,
                            s_gt,
                            mod3_b_stride,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            s_tot as i32,
                            d as i32,
                            b_stream,
                        );
                        if let Some(Some((res_addr, scale))) = ctrl_single_ref.get(single_idx) {
                            if *res_addr != 0 && scale.abs() > 1e-12 {
                                for bi in 0..b {
                                    let dst_p = (joint_x_ptr as *mut u8)
                                        .add((bi * s_tot + s_txt) * d * 2)
                                        as *mut c_void;
                                    let src_p = ((*res_addr) as *const u8).add(bi * s_img * d * 2)
                                        as *const c_void;
                                    dk_scaled_add_bf16(
                                        dst_p,
                                        src_p,
                                        *scale,
                                        (s_img * d) as i64,
                                        b_stream,
                                    );
                                }
                            }
                        }
                        if let Some(ops) = mod_single_ref.get(single_idx) {
                            for op in ops {
                                if op.src_bf16_addr != 0 && !op.table_ptr.is_null() {
                                    (&*op.table_ptr).accumulate_into_bf16(
                                        op.src_bf16_addr as *const c_void,
                                        s_img * d,
                                        joint_x_ptr,
                                        s_tot * d,
                                        s_txt,
                                        op.block_idx,
                                        b,
                                        op.src_b,
                                        1,
                                        h_len,
                                        w_len,
                                        d,
                                        true,
                                    );
                                }
                            }
                        }
                        Ok(())
                    }
                    _ => unreachable!(),
                }
            })?;

        if !has_ctrl && replayable {
            self.warmed_sigs.insert(sig);
        }

        if let Some(hand_on) = hand_on {
            // The next stage copies the hidden state out of the scratch memory, which
            // stays as it is until `leave_workspace_idle`.
            self.backend.sync_compute()?;
            return hand_on(&self.backend, &hidden_at(end_block));
        }

        // 5. Extract target `img = joint_x[:, s_txt : s_txt + s_img_target, :]` -> `final_layer` -> `unpatchify`.
        let final_img_src = if b == 1 {
            s_base.add(off_joint_x + s_txt * d * 2) as *const c_void
        } else {
            dk_copy_2d_strided_bf16(
                s_base.add(off_joint_x + s_txt * d * 2) as *const c_void,
                (s_tot * d) as i64,
                d as i64,
                s_base.add(off_img_sep) as *mut c_void,
                (s_img_target * d) as i64,
                d as i64,
                b as i32,
                s_img_target as i32,
                d as i32,
                stream,
            );
            s_base.add(off_img_sep) as *const c_void
        };

        // `final_layer`: `shift, scale = adaLN_modulation(silu(vec)).chunk(2, dim=-1)` (or Chroma `mod_vectors[:, -2:, :]`)
        let (final_sh, final_sc, final_b_stride) = if let Some(ref fa_spec) = self.final_adaln {
            exec_linear(
                &self.backend,
                fa_spec,
                stem_base,
                silu_vec_ptr,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                mod_single_ptr as *mut c_void,
                &lscratch,
            )?;
            if let (Some(ref rt), Some(fa_hid)) = (&self.hook_rt, self.stem_hook_ids.final_adaln) {
                rt.exec_site_idx_bf16(
                    fa_hid,
                    silu_vec_ptr,
                    mod_single_ptr as *mut c_void,
                    hook_mid_ptr,
                    b,
                    1,
                    std::ptr::null(),
                    false,
                )?;
            }
            (
                mod_single_ptr as *const c_void,
                mod_single_ptr.add(d * 2) as *const c_void,
                (2 * d) as i64,
            )
        } else {
            let f_off = (CHROMA_MOD_INDEX_LEN - 2) * d * 2;
            (
                chroma_mod_ptr.add(f_off) as *const c_void,
                chroma_mod_ptr.add(f_off + d * 2) as *const c_void,
                (CHROMA_MOD_INDEX_LEN * d) as i64,
            )
        };
        dk_layernorm_adaln_bf16(
            final_img_src,
            std::ptr::null(),
            std::ptr::null(),
            final_sh,
            final_b_stride,
            0,
            final_sc,
            final_b_stride,
            0,
            std::ptr::null(),
            std::ptr::null(),
            1,
            norm_buf_ptr,
            b as i32,
            s_img_target as i32,
            d as i32,
            FLUX_LN_EPS,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.final_linear,
            stem_base,
            norm_buf_ptr,
            b * s_img_target,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            proj_out_ptr,
            &lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.final_linear,
                norm_buf_ptr,
                proj_out_ptr,
                hook_mid_ptr,
                b,
                s_img_target,
                std::ptr::null(),
                false,
            )?;
        }

        if let Some(FluxShare { held, rows, .. }) = sequence.and_then(|sequence| sequence.share) {
            // The rows of the image tokens the rank holds, for the first rank to join.
            rows.resize(held.second.len() * self.final_linear.out_features * 2, 0);
            self.scratch.mem.copy_to_host_async(off_proj_out, rows.as_mut_slice(), stream)?;
            return self.backend.sync_compute();
        }
        self.unpatchify_final_rows(proj_out_ptr, out_dev, out_dtype, b, h_orig, w_orig);
        Ok(())
    }

    /// Writes the latent `[b, out_channels, h, w]` whose final layer rows are at
    /// `rows_bf16_dev`.
    unsafe fn unpatchify_final_rows(
        &self,
        rows_bf16_dev: *const c_void,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        h_orig: usize,
        w_orig: usize,
    ) {
        let p = self.patch_size;
        let tokens = ((h_orig + p / 2) / p) * ((w_orig + p / 2) / p);
        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            rows_bf16_dev,
            (tokens * self.final_linear.out_features) as i64,
            out_dev,
            b as i32,
            self.out_channels as i32,
            1,
            h_orig as i32,
            w_orig as i32,
            1,
            p as i32,
            p as i32,
            0, // Flux `(c, ph, pw)` order
            out_code,
            self.backend.compute_stream(),
        );
    }

    /// Writes the latent `[1, out_channels, h, w]` to `out_dev` from the rows the ranks
    /// of a sequence-split forward returned, joined in rank order.
    ///
    /// # Safety
    /// `out_dev` is on this engine's device and holds the latent in `out_dtype`.
    pub unsafe fn unpatchify_sequence_rows(
        &mut self,
        rows_bf16: &[u8],
        out_dev: *mut c_void,
        out_dtype: DType,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<()> {
        let p = self.patch_size;
        let tokens = ((h_orig + p / 2) / p) * ((w_orig + p / 2) / p);
        if rows_bf16.len() != tokens * self.final_linear.out_features * 2 {
            bail!("The ranks returned {} bytes of rows for {tokens} tokens", rows_bf16.len());
        }
        let rows_dev = self.ensure_scratch(rows_bf16.len())?;
        self.scratch.mem.copy_from_host_async(0, rows_bf16, self.backend.compute_stream())?;
        self.unpatchify_final_rows(rows_dev as *const c_void, out_dev, out_dtype, 1, h_orig, w_orig);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_flux_mlp(
        be: &CudaBackend,
        mlp: &FluxMlpSpec,
        blk_gpu_ptr: *const c_void,
        x_in: *const c_void,
        fc1_buf: *mut c_void,
        act_mid_buf: *mut c_void,
        out_buf: *mut c_void,
        b_lanes: usize,
        s_tok: usize,
        lscratch: &LinearScratch,
        hook_rt: Option<&AdapterHookRuntime>,
        hook_ids: (usize, usize),
        hook_mid: *mut c_void,
    ) -> Result<()> {
        let rows = b_lanes * s_tok;
        match mlp {
            FluxMlpSpec::Standard {
                fc1,
                fc2,
                mlp_hidden_dim,
                act_type,
            } => {
                exec_linear(
                    be,
                    fc1,
                    blk_gpu_ptr,
                    x_in,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    fc1_buf,
                    lscratch,
                )?;
                if let Some(rt) = hook_rt {
                    rt.exec_site_idx_bf16(
                        hook_ids.0,
                        x_in,
                        fc1_buf,
                        hook_mid,
                        b_lanes,
                        s_tok,
                        std::ptr::null(),
                        false,
                    )?;
                }
                let fc2_hook_active = hook_rt
                    .map(|rt| rt.has_active_site_idx(hook_ids.1))
                    .unwrap_or(false);
                if *act_type == 0 && !fc2_hook_active {
                    // Fused InputAct::GeluTanh directly inside `exec_linear` (incl. INT8 convrot64)
                    exec_linear(
                        be,
                        fc2,
                        blk_gpu_ptr,
                        fc1_buf,
                        rows,
                        DType::BF16,
                        InputAct::GeluTanh,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        out_buf,
                        lscratch,
                    )
                } else {
                    dk_flux_mlp_act_strided_bf16(
                        fc1_buf,
                        fc1.out_features as i64,
                        act_mid_buf,
                        *mlp_hidden_dim as i64,
                        rows as i64,
                        *mlp_hidden_dim as i32,
                        *act_type,
                        be.compute_stream(),
                    );
                    exec_linear(
                        be,
                        fc2,
                        blk_gpu_ptr,
                        act_mid_buf,
                        rows,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        out_buf,
                        lscratch,
                    )?;
                    if let Some(rt) = hook_rt {
                        rt.exec_site_idx_bf16(
                            hook_ids.1,
                            act_mid_buf,
                            out_buf,
                            hook_mid,
                            b_lanes,
                            s_tok,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    Ok(())
                }
            }
            FluxMlpSpec::Yak {
                gate_up,
                down,
                mlp_hidden_dim,
            } => {
                exec_linear(
                    be,
                    gate_up,
                    blk_gpu_ptr,
                    x_in,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    fc1_buf,
                    lscratch,
                )?;
                if let Some(rt) = hook_rt {
                    rt.exec_site_idx_bf16(
                        hook_ids.0,
                        x_in,
                        fc1_buf,
                        hook_mid,
                        b_lanes,
                        s_tok,
                        std::ptr::null(),
                        false,
                    )?;
                }
                dk_flux_mlp_act_strided_bf16(
                    fc1_buf,
                    gate_up.out_features as i64,
                    act_mid_buf,
                    *mlp_hidden_dim as i64,
                    rows as i64,
                    *mlp_hidden_dim as i32,
                    2,
                    be.compute_stream(),
                );
                exec_linear(
                    be,
                    down,
                    blk_gpu_ptr,
                    act_mid_buf,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    out_buf,
                    lscratch,
                )?;
                if let Some(rt) = hook_rt {
                    rt.exec_site_idx_bf16(
                        hook_ids.1,
                        act_mid_buf,
                        out_buf,
                        hook_mid,
                        b_lanes,
                        s_tok,
                        std::ptr::null(),
                        false,
                    )?;
                }
                Ok(())
            }
        }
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

    /// `forward_device` of one tile over this engine's block window, as one stage of a
    /// forward split over devices (`dinkster_nn::run_block_pipeline`): see
    /// `forward_span_host_f32` for what a stage reads and returns. A stage that takes
    /// hidden state reads neither `x_dev` nor the text, and only the last writes `out_dev`.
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
        s_txt: usize,
        y_bf16_dev: *const c_void,
        guidance_host: Option<&[f32]>,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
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
        self.forward_tile(
            x_dev,
            x_dtype,
            timesteps_host,
            context_bf16_dev,
            s_txt,
            y_bf16_dev,
            guidance_host,
            out_dev,
            out_dtype,
            b,
            h_orig,
            w_orig,
            0.0,
            0.0,
            None,
            span,
        )
    }

    /// Device memory this engine's blocks can take on its device as the device is now.
    /// See `BlockStreamer::block_room_bytes`.
    pub fn block_room_bytes(&self) -> usize {
        self.streamer.block_room_bytes()
    }

    /// The backend this engine's weights and passes are on.
    pub fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }

    /// The blocks this engine is limited to, when it is.
    pub fn block_window(&self) -> Option<std::ops::Range<usize>> {
        self.streamer.block_window()
    }

    /// Device memory each block takes when it is resident whole.
    pub fn block_device_bytes(&self) -> Vec<usize> {
        self.streamer.block_device_bytes()
    }

    /// Only the hidden state crosses between the devices of a block window. What a later
    /// device would need of its own is refused instead of left out: control residuals and
    /// reference latents are buffers on one device, and context windows merge tiles there.
    fn refuse_what_a_block_window_cannot_carry(&self) -> Result<()> {
        let controls = self.control_double_slots.iter().any(|s| s.is_some())
            || self.control_single_slots.iter().any(|s| s.is_some())
            || self.modulated_double_ops.iter().any(|v| !v.is_empty())
            || self.modulated_single_ops.iter().any(|v| !v.is_empty());
        if controls {
            bail!("a block window does not carry control residuals between devices; detach the controls or run the model on one device");
        }
        if self.uso_post_txt_prefix.is_some() || !self.kontext_refs.is_empty() {
            bail!("a block window does not carry reference tokens between devices; run the model on one device");
        }
        if !self.window_layers.is_empty() {
            bail!("a block window does not support context windows; run the model on one device");
        }
        Ok(())
    }

    /// `forward_host_f32` over this engine's block window, as one stage of a forward split
    /// over devices (`dinkster_nn::run_block_pipeline`). The first stage embeds the inputs;
    /// a later one takes the hidden state from `span.receive`. All but the last give
    /// theirs to `span.hand_on` and return `None`; the last applies the final layer and
    /// returns the prediction. Every stage computes its own step constants from the
    /// timestep, guidance and pooled vector. With the default span and no window this is
    /// the whole forward of one tile.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_span_host_f32(
        &mut self,
        x_nchw: &[f32],
        timesteps: &[f32],
        context_f32: &[f32],
        s_txt: usize,
        y_f32: Option<&[f32]>,
        guidance: Option<&[f32]>,
        b: usize,
        h_orig: usize,
        w_orig: usize,
        span: BlockSpan<'_>,
    ) -> Result<Option<Vec<f32>>> {
        if !self.window_layers.is_empty() {
            bail!("a forward over a span of blocks does not support context windows");
        }
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        let (first, last) = (span.is_first(), span.is_last());
        let stream = self.backend.compute_stream();
        let y_bf16: Option<Vec<bf16>> =
            y_f32.map(|ys| ys.iter().map(|&v| bf16::from_f32(v)).collect());
        let out_elems = b * self.out_channels * h_orig * w_orig;

        // Input, text, pooled vector and output share one workspace for the call. A stage
        // that takes hidden state reads neither the input nor the text.
        let align = |v: usize| (v + 255) & !255;
        let off_ctx = align(x_nchw.len() * 4);
        let off_y = off_ctx + align(context_f32.len() * 2);
        let off_out = off_y + align(y_bf16.as_ref().map_or(0, |y| y.len() * 2));
        let io = ManagedWorkspace::with_bytes(&self.backend, off_out + (out_elems * 4).max(256))?;
        if first {
            let ctx_bf16: Vec<bf16> = context_f32.iter().map(|&v| bf16::from_f32(v)).collect();
            io.copy_from_host_async(0, bytemuck::cast_slice(x_nchw), stream)?;
            io.copy_from_host_async(off_ctx, bytemuck::cast_slice(&ctx_bf16), stream)?;
        }
        let y_ptr = if let Some(yb) = &y_bf16 {
            io.copy_from_host_async(off_y, bytemuck::cast_slice(yb), stream)?;
            io.ptr_offset(off_y) as *const c_void
        } else {
            std::ptr::null()
        };

        unsafe {
            self.forward_tile(
                io.as_ptr(),
                DType::F32,
                timesteps,
                io.ptr_offset(off_ctx),
                s_txt,
                y_ptr,
                guidance,
                io.ptr_offset(off_out),
                DType::F32,
                b,
                h_orig,
                w_orig,
                0.0,
                0.0,
                None,
                span,
            )?;
        }
        if !last {
            return Ok(None);
        }
        let mut out = vec![0.0f32; out_elems];
        io.copy_to_host_async(off_out, bytemuck::cast_slice_mut(&mut out), stream)?;
        self.backend.sync_compute()?;
        Ok(Some(out))
    }

    /// Host convenience method for CLI / Rust tests.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_host_f32(
        &mut self,
        x_nchw: &[f32],
        timesteps: &[f32],
        context_f32: &[f32],
        s_txt: usize,
        y_f32: Option<&[f32]>,
        guidance: Option<&[f32]>,
        b: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<Vec<f32>> {
        let stream = self.backend.compute_stream();
        let ctx_bf16: Vec<bf16> = context_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let y_bf16: Option<Vec<bf16>> =
            y_f32.map(|ys| ys.iter().map(|&v| bf16::from_f32(v)).collect());
        let out_elems = b * self.out_channels * h_orig * w_orig;

        // Input, text, pooled vector and output share one workspace for the call.
        let align = |v: usize| (v + 255) & !255;
        let off_ctx = align(x_nchw.len() * 4);
        let off_y = off_ctx + align(ctx_bf16.len() * 2);
        let off_out = off_y + align(y_bf16.as_ref().map_or(0, |y| y.len() * 2));
        let io = ManagedWorkspace::with_bytes(&self.backend, off_out + (out_elems * 4).max(256))?;
        io.copy_from_host_async(0, bytemuck::cast_slice(x_nchw), stream)?;
        io.copy_from_host_async(off_ctx, bytemuck::cast_slice(&ctx_bf16), stream)?;
        let y_ptr = if let Some(yb) = &y_bf16 {
            io.copy_from_host_async(off_y, bytemuck::cast_slice(yb), stream)?;
            io.ptr_offset(off_y) as *const c_void
        } else {
            std::ptr::null()
        };

        unsafe {
            self.forward_device(
                io.as_ptr(),
                DType::F32,
                timesteps,
                io.ptr_offset(off_ctx),
                s_txt,
                y_ptr,
                guidance,
                io.ptr_offset(off_out),
                DType::F32,
                b,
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
            "flux_engine",
            self.stem_head.block_caps_bytes()[0],
            scratch_estimate_bytes,
            self.streamer.block_caps_bytes().to_vec(),
        )
    }
}

impl ParkableStage for FluxEngine {
    fn stage_name(&self) -> &str {
        "flux_engine"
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

// ============================================================================
// Multi-GPU Flux Engine (`Guidance`, `Window` MultiDiffusion, & `Ulysses` SP)
// ============================================================================

#[derive(Clone)]
pub struct FluxConditioning {
    pub context_bf16: Arc<Vec<bf16>>,
    pub s_txt: usize,
    pub y_bf16: Option<Arc<Vec<bf16>>>,
    pub guidance: Option<f32>,
}

impl FluxConditioning {
    pub fn from_f32(
        context_f32: &[f32],
        s_txt: usize,
        y_f32: Option<&[f32]>,
        guidance: Option<f32>,
    ) -> Self {
        Self {
            context_bf16: Arc::new(context_f32.iter().map(|&v| bf16::from_f32(v)).collect()),
            s_txt,
            y_bf16: y_f32.map(|ys| Arc::new(ys.iter().map(|&v| bf16::from_f32(v)).collect())),
            guidance,
        }
    }
}

enum FluxMgpuCmd {
    EvalFull {
        x_nchw: Arc<Vec<f32>>,
        timestep: f32,
        cond: FluxConditioning,
        b: usize,
        h_orig: usize,
        w_orig: usize,
        reply: std::sync::mpsc::Sender<Result<Vec<f32>>>,
    },
    EvalWindows {
        full_x: Arc<Vec<f32>>,
        plan: Arc<CompositeWindowPlan>,
        assigned: Vec<dinkster_nn::window_plan::JointWindow>,
        timestep: f32,
        pos_cond: FluxConditioning,
        neg_cond: Option<FluxConditioning>,
        cfg_scale: f32,
        b: usize,
        reply: std::sync::mpsc::Sender<dinkster_samplers::multigpu::PackedRankWindowResponse>,
    },
    EvalUlysses {
        x_band: Vec<f32>,
        timestep: f32,
        ctx_local: Vec<bf16>,
        s_txt_local: usize,
        y_bf16: Option<Arc<Vec<bf16>>>,
        guidance: Option<f32>,
        b: usize,
        h_orig_local: usize,
        w_orig: usize,
        y_patch_off: f32,
        barrier: Arc<std::sync::Barrier>,
        reply: std::sync::mpsc::Sender<Result<Vec<f32>>>,
    },
    Shutdown,
}

pub struct FluxMultiGpuEngine {
    clique: Arc<MultiGpuCommClique>,
    senders: Vec<std::sync::mpsc::Sender<FluxMgpuCmd>>,
    handles: Vec<std::thread::JoinHandle<()>>,
    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    context_in_dim: usize,
    num_heads: usize,
    num_resident_min: usize,
    load_s: f64,
}

impl FluxMultiGpuEngine {
    pub fn load(
        num_gpus: usize,
        per_gpu_budget_bytes: usize,
        ckpt_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let t0 = std::time::Instant::now();
        if num_gpus == 0 {
            bail!("FluxMultiGpuEngine requires num_gpus >= 1");
        }
        let avail = CudaBackend::device_count();
        if avail < num_gpus {
            bail!("FluxMultiGpuEngine requested {num_gpus} GPUs, only {avail} visible");
        }
        let mut backends = Vec::with_capacity(num_gpus);
        for ord in 0..num_gpus {
            backends.push(CudaBackend::new_on_device(ord, per_gpu_budget_bytes)?);
        }
        let mut engine = Self::load_on_backends(backends, ckpt_path)?;
        engine.load_s = t0.elapsed().as_secs_f64();
        Ok(engine)
    }

    pub fn load_on_backends(
        backends: Vec<Arc<CudaBackend>>,
        ckpt_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let t0 = std::time::Instant::now();
        if !crate::distinct_gpus(&backends) {
            bail!("Flux requires distinct GPUs of one kind");
        }
        let num_gpus = backends.len();
        // 384 MiB P2P region per rank (`4 x 96 MiB` regions for zero-copy Ulysses AllToAll up to 16.8 MP)
        let clique = MultiGpuCommClique::new(backends, 8192, 384 << 20)?;
        let ckpt_buf = ckpt_path.as_ref().to_path_buf();

        let mut senders = Vec::with_capacity(num_gpus);
        let mut handles = Vec::with_capacity(num_gpus);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<(
            usize,
            Result<(usize, usize, usize, usize, usize, usize)>,
        )>();

        for rank in 0..num_gpus {
            let (tx, rx) = std::sync::mpsc::channel::<FluxMgpuCmd>();
            let r_tx = ready_tx.clone();
            let cl = Arc::clone(&clique);
            let p_buf = ckpt_buf.clone();
            let handle = std::thread::Builder::new()
                .name(format!("dk-flux-mgpu-{rank}"))
                .spawn(move || {
                    let be = Arc::clone(cl.backend(rank));
                    be.bind_thread();
                    let mut eng = match FluxEngine::load(&be, &p_buf) {
                        Ok(e) => {
                            let _ = r_tx.send((
                                rank,
                                Ok((
                                    e.in_channels,
                                    e.out_channels,
                                    e.patch_size,
                                    e.context_in_dim,
                                    e.num_heads,
                                    e.num_resident_blocks(),
                                )),
                            ));
                            e
                        }
                        Err(err) => {
                            let _ = r_tx.send((rank, Err(err)));
                            return;
                        }
                    };

                    // Per-rank I/O workspace, reused from step to step.
                    let mut io = PassWorkspace::new(&be);
                    let ensure_io = |io: &mut PassWorkspace, need: usize| -> Result<*mut u8> {
                        io.fit((need + 4095) & !4095)?;
                        Ok(io.mem.as_ptr() as *mut u8)
                    };

                    while let Ok(cmd) = rx.recv() {
                        be.bind_thread();
                        match cmd {
                            FluxMgpuCmd::EvalFull {
                                x_nchw,
                                timestep,
                                cond,
                                b,
                                h_orig,
                                w_orig,
                                reply,
                            } => {
                                let res = (|| -> Result<Vec<f32>> {
                                    let align = |v: usize| (v + 255) & !255;
                                    let out_elems = b * eng.out_channels * h_orig * w_orig;
                                    let off_x = 0usize;
                                    let off_ctx = align(x_nchw.len() * 4);
                                    let off_y = align(off_ctx + cond.context_bf16.len() * 2);
                                    let y_bytes =
                                        cond.y_bf16.as_ref().map(|y| y.len() * 2).unwrap_or(0);
                                    let off_out = align(off_y + y_bytes + 256);
                                    let total = off_out + align(out_elems * 4);
                                    let base = ensure_io(&mut io, total)?;
                                    let stream = be.compute_stream();
                                    let vref = &io.mem;
                                    vref.copy_from_host_async(
                                        off_x,
                                        bytemuck::cast_slice(&x_nchw),
                                        stream,
                                    )?;
                                    vref.copy_from_host_async(
                                        off_ctx,
                                        bytemuck::cast_slice(&cond.context_bf16),
                                        stream,
                                    )?;
                                    let y_ptr = if let Some(ref yv) = cond.y_bf16 {
                                        vref.copy_from_host_async(
                                            off_y,
                                            bytemuck::cast_slice(yv),
                                            stream,
                                        )?;
                                        unsafe { base.add(off_y) as *const c_void }
                                    } else {
                                        std::ptr::null()
                                    };
                                    let g_arr = cond.guidance.map(|g| [g]);
                                    unsafe {
                                        eng.forward_device(
                                            base.add(off_x) as *const c_void,
                                            DType::F32,
                                            &[timestep],
                                            base.add(off_ctx) as *const c_void,
                                            cond.s_txt,
                                            y_ptr,
                                            g_arr.as_ref().map(|a| a.as_slice()),
                                            base.add(off_out) as *mut c_void,
                                            DType::F32,
                                            b,
                                            h_orig,
                                            w_orig,
                                        )?;
                                    }
                                    let mut out = vec![0.0f32; out_elems];
                                    vref.copy_to_host_async(
                                        off_out,
                                        bytemuck::cast_slice_mut(&mut out),
                                        stream,
                                    )?;
                                    be.sync_compute()?;
                                    Ok(out)
                                })();
                                let _ = reply.send(res);
                            }
                            FluxMgpuCmd::EvalWindows {
                                full_x,
                                plan,
                                assigned,
                                timestep,
                                pos_cond,
                                neg_cond,
                                cfg_scale,
                                b,
                                reply,
                            } => {
                                let run = (|| -> Result<Vec<(usize, Vec<f32>, Vec<f32>)>> {
                                    let mut outs = Vec::with_capacity(assigned.len());
                                    let p = eng.patch_size;
                                    let align = |v: usize| (v + 255) & !255;
                                    for jw in &assigned {
                                        let sub_x = plan.gather_cpu_f32(&full_x, jw)?;
                                        let sub_h = jw.h_indices.len();
                                        let sub_w = jw.w_indices.len();
                                        let y_off =
                                            (jw.h_indices.first().copied().unwrap_or(0) / p) as f32;
                                        let x_off =
                                            (jw.w_indices.first().copied().unwrap_or(0) / p) as f32;
                                        let out_elems = b * eng.out_channels * sub_h * sub_w;

                                        let max_ctx_len = pos_cond.context_bf16.len().max(
                                            neg_cond
                                                .as_ref()
                                                .map(|n| n.context_bf16.len())
                                                .unwrap_or(0),
                                        );
                                        let max_y_len = pos_cond
                                            .y_bf16
                                            .as_ref()
                                            .map(|y| y.len())
                                            .unwrap_or(0)
                                            .max(
                                                neg_cond
                                                    .as_ref()
                                                    .and_then(|n| {
                                                        n.y_bf16.as_ref().map(|y| y.len())
                                                    })
                                                    .unwrap_or(0),
                                            );
                                        let off_x = 0usize;
                                        let off_ctx = align(sub_x.len() * 4);
                                        let off_y = align(off_ctx + max_ctx_len * 2);
                                        let off_out = align(off_y + max_y_len * 2 + 256);
                                        let total = off_out + align(out_elems * 4);
                                        let base = ensure_io(&mut io, total)?;
                                        let stream = be.compute_stream();
                                        let vref = &io.mem;

                                        vref.copy_from_host_async(
                                            off_x,
                                            bytemuck::cast_slice(&sub_x),
                                            stream,
                                        )?;
                                        vref.copy_from_host_async(
                                            off_ctx,
                                            bytemuck::cast_slice(&pos_cond.context_bf16),
                                            stream,
                                        )?;
                                        let y_ptr = if let Some(ref yv) = pos_cond.y_bf16 {
                                            vref.copy_from_host_async(
                                                off_y,
                                                bytemuck::cast_slice(yv),
                                                stream,
                                            )?;
                                            unsafe { base.add(off_y) as *const c_void }
                                        } else {
                                            std::ptr::null()
                                        };
                                        let g_pos = pos_cond.guidance.map(|g| [g]);
                                        unsafe {
                                            eng.forward_single_tile_device(
                                                base.add(off_x) as *const c_void,
                                                DType::F32,
                                                &[timestep],
                                                base.add(off_ctx) as *const c_void,
                                                pos_cond.s_txt,
                                                y_ptr,
                                                g_pos.as_ref().map(|a| a.as_slice()),
                                                base.add(off_out) as *mut c_void,
                                                DType::F32,
                                                b,
                                                sub_h,
                                                sub_w,
                                                y_off,
                                                x_off,
                                            )?;
                                        }
                                        let mut vp = vec![0.0f32; out_elems];
                                        vref.copy_to_host_async(
                                            off_out,
                                            bytemuck::cast_slice_mut(&mut vp),
                                            stream,
                                        )?;
                                        be.sync_compute()?;

                                        if let Some(ref nc) = neg_cond {
                                            if (cfg_scale - 1.0).abs() > 1e-6 {
                                                vref.copy_from_host_async(
                                                    off_ctx,
                                                    bytemuck::cast_slice(&nc.context_bf16),
                                                    stream,
                                                )?;
                                                let yn_ptr = if let Some(ref yv) = nc.y_bf16 {
                                                    vref.copy_from_host_async(
                                                        off_y,
                                                        bytemuck::cast_slice(yv),
                                                        stream,
                                                    )?;
                                                    unsafe { base.add(off_y) as *const c_void }
                                                } else {
                                                    std::ptr::null()
                                                };
                                                let g_neg = nc.guidance.map(|g| [g]);
                                                unsafe {
                                                    eng.forward_single_tile_device(
                                                        base.add(off_x) as *const c_void,
                                                        DType::F32,
                                                        &[timestep],
                                                        base.add(off_ctx) as *const c_void,
                                                        nc.s_txt,
                                                        yn_ptr,
                                                        g_neg.as_ref().map(|a| a.as_slice()),
                                                        base.add(off_out) as *mut c_void,
                                                        DType::F32,
                                                        b,
                                                        sub_h,
                                                        sub_w,
                                                        y_off,
                                                        x_off,
                                                    )?;
                                                }
                                                let mut vn = vec![0.0f32; out_elems];
                                                vref.copy_to_host_async(
                                                    off_out,
                                                    bytemuck::cast_slice_mut(&mut vn),
                                                    stream,
                                                )?;
                                                be.sync_compute()?;
                                                for (p_val, &u_val) in vp.iter_mut().zip(vn.iter())
                                                {
                                                    *p_val = u_val + cfg_scale * (*p_val - u_val);
                                                }
                                            }
                                        }
                                        outs.push((jw.joint_idx, vp, Vec::new()));
                                    }
                                    Ok(outs)
                                })();

                                let pkt = match run {
                                    Ok(window_outputs) => {
                                        dinkster_samplers::multigpu::PackedRankWindowResponse {
                                            rank,
                                            status_ok: true,
                                            error_message: None,
                                            window_outputs,
                                        }
                                    }
                                    Err(e) => {
                                        cl.mark_rank_failed(rank);
                                        dinkster_samplers::multigpu::PackedRankWindowResponse {
                                            rank,
                                            status_ok: false,
                                            error_message: Some(format!("{e:#}")),
                                            window_outputs: Vec::new(),
                                        }
                                    }
                                };
                                let _ = reply.send(pkt);
                            }
                            FluxMgpuCmd::EvalUlysses {
                                x_band,
                                timestep,
                                ctx_local,
                                s_txt_local,
                                y_bf16,
                                guidance,
                                b,
                                h_orig_local,
                                w_orig,
                                y_patch_off,
                                barrier,
                                reply,
                            } => {
                                let res = (|| -> Result<Vec<f32>> {
                                    let align = |v: usize| (v + 255) & !255;
                                    let out_elems = b * eng.out_channels * h_orig_local * w_orig;
                                    let off_x = 0usize;
                                    let off_ctx = align(x_band.len() * 4);
                                    let off_y = align(off_ctx + ctx_local.len() * 2);
                                    let y_bytes = y_bf16.as_ref().map(|y| y.len() * 2).unwrap_or(0);
                                    let off_out = align(off_y + y_bytes + 256);
                                    let total = off_out + align(out_elems * 4);
                                    let base = ensure_io(&mut io, total)?;
                                    let stream = be.compute_stream();
                                    let vref = &io.mem;
                                    vref.copy_from_host_async(
                                        off_x,
                                        bytemuck::cast_slice(&x_band),
                                        stream,
                                    )?;
                                    vref.copy_from_host_async(
                                        off_ctx,
                                        bytemuck::cast_slice(&ctx_local),
                                        stream,
                                    )?;
                                    let y_ptr = if let Some(ref yv) = y_bf16 {
                                        vref.copy_from_host_async(
                                            off_y,
                                            bytemuck::cast_slice(yv),
                                            stream,
                                        )?;
                                        unsafe { base.add(off_y) as *const c_void }
                                    } else {
                                        std::ptr::null()
                                    };
                                    be.sync_compute()?;
                                    barrier.wait();

                                    let g_arr = guidance.map(|g| [g]);
                                    unsafe {
                                        if eng.parked {
                                            eng.resume_on_gpu(0)?;
                                        }
                                        eng.forward_tile(
                                            base.add(off_x) as *const c_void,
                                            DType::F32,
                                            &[timestep],
                                            base.add(off_ctx) as *const c_void,
                                            s_txt_local,
                                            y_ptr,
                                            g_arr.as_ref().map(|a| a.as_slice()),
                                            base.add(off_out) as *mut c_void,
                                            DType::F32,
                                            b,
                                            h_orig_local,
                                            w_orig,
                                            y_patch_off,
                                            0.0,
                                            Some(FluxSequence {
                                                clique: &cl,
                                                rank,
                                                config: Usp2dConfig::new(cl.world_size(), 1, false)?,
                                                fixed_clique: true,
                                                share: None,
                                            }),
                                            BlockSpan::whole(),
                                        )?;
                                    }
                                    let mut out = vec![0.0f32; out_elems];
                                    vref.copy_to_host_async(
                                        off_out,
                                        bytemuck::cast_slice_mut(&mut out),
                                        stream,
                                    )?;
                                    be.sync_compute()?;
                                    barrier.wait();
                                    Ok(out)
                                })();
                                if res.is_err() {
                                    cl.mark_rank_failed(rank);
                                }
                                let _ = reply.send(res);
                            }
                            FluxMgpuCmd::Shutdown => break,
                        }
                    }
                })?;
            senders.push(tx);
            handles.push(handle);
        }
        drop(ready_tx);

        let mut in_channels = 16;
        let mut out_channels = 16;
        let mut patch_size = 2;
        let mut context_in_dim = 4096;
        let mut num_heads = 24;
        let mut num_resident_min = usize::MAX;
        let mut init_err: Option<anyhow::Error> = None;

        for _ in 0..num_gpus {
            match ready_rx.recv() {
                Ok((_, Ok((ic, oc, ps, cid, nh, nr)))) => {
                    in_channels = ic;
                    out_channels = oc;
                    patch_size = ps;
                    context_in_dim = cid;
                    num_heads = nh;
                    num_resident_min = num_resident_min.min(nr);
                }
                Ok((r, Err(e))) => {
                    if init_err.is_none() {
                        init_err = Some(e.context(format!("Flux rank {r} load failed")));
                    }
                }
                Err(e) => {
                    if init_err.is_none() {
                        init_err = Some(anyhow::anyhow!("Flux worker closed: {e}"));
                    }
                }
            }
        }
        if let Some(err) = init_err {
            for tx in &senders {
                let _ = tx.send(FluxMgpuCmd::Shutdown);
            }
            for h in handles {
                let _ = h.join();
            }
            return Err(err);
        }

        Ok(Self {
            clique,
            senders,
            handles,
            in_channels,
            out_channels,
            patch_size,
            context_in_dim,
            num_heads,
            num_resident_min: if num_resident_min == usize::MAX {
                0
            } else {
                num_resident_min
            },
            load_s: t0.elapsed().as_secs_f64(),
        })
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.senders.len()
    }

    #[inline]
    pub fn load_seconds(&self) -> f64 {
        self.load_s
    }

    #[inline]
    pub fn num_resident_blocks_min(&self) -> usize {
        self.num_resident_min
    }

    /// Evaluates one full denoising forward pass across `P` GPUs in `Guidance` (split-CFG),
    /// `Window` (MultiDiffusion tile scatter + slot-0 failure-checked packed gather),
    /// `Sequence` (2/4-rank Ulysses `AllToAll` global attention), or `Auto`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_f32(
        &self,
        mode: dinkster_samplers::multigpu::MultiGpuDiffusionMode,
        x_nchw: &[f32],
        timestep: f32,
        step_idx: usize,
        pos_cond: &FluxConditioning,
        neg_cond: Option<&FluxConditioning>,
        cfg_scale: f32,
        window_layers: &[WindowPlanLayer],
        b: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<Vec<f32>> {
        use dinkster_samplers::multigpu::MultiGpuDiffusionMode;
        let p_ranks = self.world_size();
        let out_shape = Canonical5DShape::bchw(b, self.out_channels, h_orig, w_orig);
        let plan_opt = if !window_layers.is_empty() {
            let pl = CompositeWindowPlan::compile(
                FamilyMediaDescriptor::flux_mmdit(),
                out_shape,
                0,
                window_layers.to_vec(),
            )?;
            if pl.is_active() {
                Some(Arc::new(pl))
            } else {
                None
            }
        } else {
            None
        };

        let eff_mode = match mode.with_windows(plan_opt.is_some())? {
            MultiGpuDiffusionMode::Auto => {
                if neg_cond.is_some() && (cfg_scale - 1.0).abs() > 1e-6 && p_ranks >= 2 {
                    MultiGpuDiffusionMode::Guidance
                } else if p_ranks >= 2 {
                    MultiGpuDiffusionMode::Sequence
                } else {
                    MultiGpuDiffusionMode::Guidance
                }
            }
            m => m,
        };

        match eff_mode {
            MultiGpuDiffusionMode::Window => {
                let plan = plan_opt.ok_or_else(|| {
                    anyhow::anyhow!(
                        "MultiGpuDiffusionMode::Window requires an active CompositeWindowPlan"
                    )
                })?;
                let windows = plan.windows_for_step(step_idx)?;
                let num_w = windows.len();
                let x_arc = Arc::new(x_nchw.to_vec());
                let mut rxs = Vec::with_capacity(p_ranks);

                for r in 0..p_ranks {
                    let assigned: Vec<_> = windows
                        .iter()
                        .enumerate()
                        .filter(|&(wi, _)| wi % p_ranks == r)
                        .map(|(_, w)| w.clone())
                        .collect();
                    if assigned.is_empty() {
                        continue;
                    }
                    let (rtx, rrx) = std::sync::mpsc::channel();
                    self.senders[r].send(FluxMgpuCmd::EvalWindows {
                        full_x: Arc::clone(&x_arc),
                        plan: Arc::clone(&plan),
                        assigned,
                        timestep,
                        pos_cond: pos_cond.clone(),
                        neg_cond: neg_cond.cloned(),
                        cfg_scale,
                        b,
                        reply: rtx,
                    })?;
                    rxs.push(rrx);
                }

                let mut ordered: Vec<Option<Vec<f32>>> = vec![None; num_w];
                let mut err_msg: Option<String> = None;
                for rrx in rxs {
                    let pkt = rrx.recv()?;
                    if !pkt.status_ok {
                        if err_msg.is_none() {
                            err_msg = Some(format!(
                                "Rank {} failed: {}",
                                pkt.rank,
                                pkt.error_message.unwrap_or_else(|| "unknown".into())
                            ));
                        }
                        continue;
                    }
                    for (j_idx, vp, _) in pkt.window_outputs {
                        ordered[j_idx] = Some(vp);
                    }
                }
                if let Some(m) = err_msg {
                    bail!("{m}");
                }
                if self.clique.any_rank_failed() {
                    bail!(
                        "MultiGpuCommClique slot-0 rank failure detected during Flux Window gather"
                    );
                }
                let raw_vecs: Vec<Vec<f32>> = ordered
                    .into_iter()
                    .map(|o| o.expect("totality: every joint window evaluated"))
                    .collect();
                let refs: Vec<&[f32]> = raw_vecs.iter().map(|v| v.as_slice()).collect();
                plan.fuse_cpu_f32(&windows, &refs)
            }
            MultiGpuDiffusionMode::Guidance => {
                let x_arc = Arc::new(x_nchw.to_vec());
                let submit = |rank: usize, cond: &FluxConditioning| -> Result<_> {
                    let (reply, rx) = std::sync::mpsc::channel();
                    self.senders[rank].send(FluxMgpuCmd::EvalFull {
                        x_nchw: Arc::clone(&x_arc),
                        timestep,
                        cond: cond.clone(),
                        b,
                        h_orig,
                        w_orig,
                        reply,
                    })?;
                    Ok(rx)
                };
                let positive = submit(0, pos_cond)?;
                let Some(nc) = neg_cond.filter(|_| (cfg_scale - 1.0).abs() > 1e-6) else {
                    return positive.recv()?;
                };
                // A single worker runs both branches in queue order.
                let negative = submit(usize::from(p_ranks > 1), nc)?;
                let (pos, neg) = (positive.recv(), negative.recv());
                let mut vp = pos??;
                let vn = neg??;
                for (p_val, &u_val) in vp.iter_mut().zip(vn.iter()) {
                    *p_val = u_val + cfg_scale * (*p_val - u_val);
                }
                Ok(vp)
            }
            MultiGpuDiffusionMode::Sequence => {
                let run_one_ulysses = |cond: &FluxConditioning| -> Result<Vec<f32>> {
                    let h_len = (h_orig + (self.patch_size / 2)) / self.patch_size;
                    if h_len % p_ranks != 0
                        || h_orig % p_ranks != 0
                        || cond.s_txt % p_ranks != 0
                        || self.num_heads % p_ranks != 0
                    {
                        bail!(
                            "Flux Ulysses SP={p_ranks} requires h_len ({h_len}), h_orig ({h_orig}), s_txt ({}), num_heads ({}) divisible by {p_ranks}",
                            cond.s_txt,
                            self.num_heads
                        );
                    }
                    let h_orig_local = h_orig / p_ranks;
                    let h_len_local = h_len / p_ranks;
                    let s_txt_local = cond.s_txt / p_ranks;
                    let barrier = Arc::new(std::sync::Barrier::new(p_ranks));
                    let mut rxs = Vec::with_capacity(p_ranks);

                    for r in 0..p_ranks {
                        // Slice horizontal image slab `[B, C_in, h_orig_local, w_orig]` for rank `r`
                        let mut x_band = vec![0.0f32; b * self.in_channels * h_orig_local * w_orig];
                        for bc in 0..(b * self.in_channels) {
                            let src_plane = bc * h_orig * w_orig;
                            let dst_plane = bc * h_orig_local * w_orig;
                            let r_off = r * h_orig_local * w_orig;
                            x_band[dst_plane..dst_plane + h_orig_local * w_orig].copy_from_slice(
                                &x_nchw
                                    [src_plane + r_off..src_plane + r_off + h_orig_local * w_orig],
                            );
                        }
                        // Slice text tokens `[B, s_txt_local, context_in_dim]` for rank `r`
                        let mut ctx_local =
                            vec![bf16::from_f32(0.0); b * s_txt_local * self.context_in_dim];
                        for bi in 0..b {
                            let src_b = bi * cond.s_txt * self.context_in_dim;
                            let dst_b = bi * s_txt_local * self.context_in_dim;
                            let t_off = r * s_txt_local * self.context_in_dim;
                            ctx_local[dst_b..dst_b + s_txt_local * self.context_in_dim]
                                .copy_from_slice(
                                    &cond.context_bf16[src_b + t_off
                                        ..src_b + t_off + s_txt_local * self.context_in_dim],
                                );
                        }

                        let (rtx, rrx) = std::sync::mpsc::channel();
                        self.senders[r].send(FluxMgpuCmd::EvalUlysses {
                            x_band,
                            timestep,
                            ctx_local,
                            s_txt_local,
                            y_bf16: cond.y_bf16.clone(),
                            guidance: cond.guidance,
                            b,
                            h_orig_local,
                            w_orig,
                            y_patch_off: (r * h_len_local) as f32,
                            barrier: Arc::clone(&barrier),
                            reply: rtx,
                        })?;
                        rxs.push(rrx);
                    }

                    let mut bands = Vec::with_capacity(p_ranks);
                    for rrx in rxs {
                        bands.push(rrx.recv()??);
                    }
                    let mut full_out = vec![0.0f32; b * self.out_channels * h_orig * w_orig];
                    for (r, band) in bands.iter().enumerate() {
                        for bc in 0..(b * self.out_channels) {
                            let dst_plane = bc * h_orig * w_orig;
                            let src_plane = bc * h_orig_local * w_orig;
                            let r_off = r * h_orig_local * w_orig;
                            full_out[dst_plane + r_off..dst_plane + r_off + h_orig_local * w_orig]
                                .copy_from_slice(
                                    &band[src_plane..src_plane + h_orig_local * w_orig],
                                );
                        }
                    }
                    Ok(full_out)
                };

                let mut vp = run_one_ulysses(pos_cond)?;
                if let Some(nc) = neg_cond {
                    if (cfg_scale - 1.0).abs() > 1e-6 {
                        let vn = run_one_ulysses(nc)?;
                        for (p_val, &u_val) in vp.iter_mut().zip(vn.iter()) {
                            *p_val = u_val + cfg_scale * (*p_val - u_val);
                        }
                    }
                }
                Ok(vp)
            }
            MultiGpuDiffusionMode::Ring { .. } => bail!("Flux does not support ring attention"),
            MultiGpuDiffusionMode::Blocks => {
                bail!("This Flux engine does not split weights; sample through the universal engine")
            }
            MultiGpuDiffusionMode::Auto => unreachable!(),
        }
    }
}

impl Drop for FluxMultiGpuEngine {
    fn drop(&mut self) {
        for tx in &self.senders {
            let _ = tx.send(FluxMgpuCmd::Shutdown);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_schedule_matches_comfyui_model_sampling_flux() {
        // ComfyUI `simple_scheduler` over `ModelSamplingFlux` at shift 1.15, 7 steps.
        let expected = [
            0x3f800000u32,
            0x3f732c4e,
            0x3f63391f,
            0x3f4ee24f,
            0x3f3402e3,
            0x3f0eea8b,
            0x3eb09a67,
            0,
        ];
        let sigmas = simple_sample_schedule(7, SamplerKind::Euler).unwrap();
        let bits: Vec<u32> = sigmas.iter().map(|s| s.to_bits()).collect();
        assert_eq!(bits, expected);
    }
}
