//! Unified Hybrid MMDiT Engine (`FluxEngine`: `Flux.1-dev`, `Flux.1-schnell`, `Flux.2-Klein`)
//! Built on `BlockStreamer` (96 GiB full VMM residency + 24 GiB / 8 GiB async DMA streaming + per-block `CudaGraph`s),
//! ComfyUI's unified `[B, S, D/2, 2, 2]` `EmbedND` RoPE (`dk_rms_rope_2x2_strided_bf16`),
//! fused `dk_layernorm_adaln_bf16` + `dk_gated_residual_adaln_bf16`, and zero-copy strided `SingleStreamBlock`
//! `[attn | mlp_act]` fusion (eliminating 13+ GB of `torch.split` / `torch.cat` HBM traffic per step).

use crate::unet::UnetModulatedResidualOp;
use anyhow::{bail, Context, Result};
use dinkster_hal::{
    multigpu::MultiGpuCommClique, ComputeBackend, CudaBackend, DType, VmmAllocation,
};
use dinkster_kernels::{
    dk_copy_2d_strided_bf16, dk_flux_mlp_act_strided_bf16, dk_fp8_pvskip_attn_bf16,
    dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16, dk_fused_qk_rms_rope_2x2_inplace_bf16,
    dk_gated_residual_adaln_bf16, dk_layernorm_adaln_bf16, dk_mgpu_system_barrier,
    dk_patchify_3d_to_bf16, dk_rms_norm_bf16, dk_rms_rope_2x2_strided_bf16, dk_scaled_add_bf16,
    dk_silu_bf16, dk_ulysses_scatter_heads_to_seq_p2p_bf16,
    dk_ulysses_scatter_seq_to_heads_p2p_bf16, dk_unpatchify_3d_from_bf16, flash_attn_bf16_checked,
    EpilogueMode, InputAct,
};
use dinkster_nn::adapter_hooks::{AdapterHookRuntime, AdapterHookSpec, LayerTargetDesc};
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::window_plan::{
    Canonical5DShape, CompositeWindowPlan, FamilyMediaDescriptor, GpuWindowMergeWorkspace,
    WindowPlanLayer,
};
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, BlobSink,
    BlockStreamer, LinearScratch, LinearSpec,
};
use dinkster_safetensors::SafetensorsFile;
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

pub struct FluxEngine {
    backend: Arc<CudaBackend>,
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
    window_sub_vmm: Option<VmmAllocation>,
    window_sub_cap: usize,
    window_step_idx: usize,
    window_last_t: Option<f32>,

    // Cached RoPE table on GPU for `(h_len, w_len, s_txt, y_off_bits, x_off_bits)` (growth-only capacity)
    pe_vmm: Option<VmmAllocation>,
    pe_cap_bytes: usize,
    pe_key: (usize, usize, usize, u32, u32),

    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    warmed_sigs: HashSet<u64>,
    pv_skip_eps: Option<f32>,
    pv_skip_counts_vmm: Option<VmmAllocation>,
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

        let cap = crate::stem_capacity(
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
        )?;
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
        let total_blocks = depth_double + depth_single;
        if total_blocks == 0 {
            bail!("Flux checkpoint has 0 double/single blocks");
        }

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
                        + estimate_packed_linear_bytes(
                            st,
                            &format!("{bp}.txt_attn.qkv"),
                            DType::BF16,
                        )?
                        + estimate_packed_linear_bytes(
                            st,
                            &format!("{bp}.txt_attn.proj"),
                            DType::BF16,
                        )?
                        + est_flux_mlp_bytes(&format!("{bp}.txt_mlp"))?;
                if !no_block_mod {
                    sum += estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.img_mod.lin"),
                        DType::BF16,
                    )? + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.txt_mod.lin"),
                        DType::BF16,
                    )?;
                }
                sum + (2 << 20)
            } else {
                let si = idx - depth_double;
                let bp = format!("{pfx}single_blocks.{si}");
                let mut sum =
                    estimate_packed_linear_bytes(st, &format!("{bp}.linear1"), DType::BF16)?
                        + estimate_packed_linear_bytes(st, &format!("{bp}.linear2"), DType::BF16)?;
                if !no_block_mod {
                    sum += estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.modulation.lin"),
                        DType::BF16,
                    )?;
                }
                sum + (2 << 20)
            };
            block_caps.push(cap_b);
        }
        let headroom = (1280 << 20).min(backend.vram_budget_bytes() / 3);

        let (blocks, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "flux.blocks",
            &block_caps,
            headroom,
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
            window_sub_vmm: None,
            window_sub_cap: 0,
            window_step_idx: 0,
            window_last_t: None,
            pe_vmm: None,
            pe_cap_bytes: 0,
            pe_key: (0, 0, 0, 0, 0),
            scratch_vmm: None,
            scratch_cap: 0,
            warmed_sigs: HashSet::new(),
            pv_skip_eps: None,
            pv_skip_counts_vmm: None,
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
        if eps.is_some() && self.pv_skip_counts_vmm.is_none() {
            let v = VmmAllocation::alloc(&self.backend, 4096)?;
            v.zero_async(self.backend.compute_stream())?;
            self.pv_skip_counts_vmm = Some(v);
        }
        Ok(())
    }

    pub fn reset_pv_skip_stats(&self) -> Result<()> {
        if let Some(ref v) = self.pv_skip_counts_vmm {
            v.zero_async(self.backend.compute_stream())?;
        }
        Ok(())
    }

    pub fn read_pv_skip_stats(&self) -> Result<(u64, u64)> {
        if let Some(ref v) = self.pv_skip_counts_vmm {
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

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_head.mapped_vmm_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self.pe_vmm.as_ref().map(|v| v.mapped_bytes()).unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .window_ws
                .as_ref()
                .map(|w| w.mapped_vmm_bytes())
                .unwrap_or(0)
            + self
                .window_sub_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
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
        if self.window_ws.is_some() || self.window_sub_vmm.is_some() {
            let _ = self.backend.sync_compute();
        }
        self.window_layers.clear();
        self.window_ws = None;
        self.window_sub_vmm = None;
        self.window_sub_cap = 0;
        self.window_step_idx = 0;
        self.window_last_t = None;
    }

    fn ensure_pe_table(
        &mut self,
        h_len: usize,
        w_len: usize,
        s_txt: usize,
        y_patch_off: f32,
        x_patch_off: f32,
    ) -> Result<*const f32> {
        self.ensure_pe_table_ext(h_len, w_len, s_txt, 0, y_patch_off, x_patch_off)
    }

    fn ensure_pe_table_ext(
        &mut self,
        h_len: usize,
        w_len: usize,
        s_txt: usize,
        txt_t_off: usize,
        y_patch_off: f32,
        x_patch_off: f32,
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
        );
        if self.pe_key == full_key && self.pe_vmm.is_some() {
            return Ok(self.pe_vmm.as_ref().unwrap().as_ptr() as *const f32);
        }
        let n_axes = self.axes_dim.len();
        let s_img_target = h_len * w_len;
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
        for hp in 0..h_len {
            for wp in 0..w_len {
                let row = s_txt + hp * w_len + wp;
                if n_axes > 1 {
                    ids[row * n_axes + 1] = y_patch_off + (hp as f32);
                }
                if n_axes > 2 {
                    ids[row * n_axes + 2] = x_patch_off + (wp as f32);
                }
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
        // Growth-only `pe_vmm` so `pe_ptr` keeps the exact same device address across Spatial MultiDiffusion tiles!
        if self.pe_cap_bytes < needed_bytes || self.pe_vmm.is_none() {
            if self.pe_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
            self.pe_vmm = None;
            self.pe_vmm = Some(VmmAllocation::alloc(&self.backend, needed_bytes)?);
            self.pe_cap_bytes = needed_bytes;
        }
        let vmm_ref = self.pe_vmm.as_ref().unwrap();
        vmm_ref.copy_from_host_async(
            0,
            bytemuck::cast_slice(&pe_f32),
            self.backend.compute_stream(),
        )?;
        let ptr = vmm_ref.as_ptr() as *const f32;
        self.pe_key = full_key;
        Ok(ptr)
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
            self.scratch_vmm = None;
            let alloc = VmmAllocation::alloc(&self.backend, aligned)?;
            self.scratch_cap = aligned;
            self.scratch_vmm = Some(alloc);
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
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
            self.resume_on_gpu(512 << 20)?;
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
                if self.window_sub_cap < sub_needed || self.window_sub_vmm.is_none() {
                    if self.window_sub_vmm.is_some() {
                        self.backend.sync_compute()?;
                    }
                    self.window_sub_vmm = None;
                    self.window_sub_vmm = Some(VmmAllocation::alloc(&self.backend, sub_needed)?);
                    self.window_sub_cap = sub_needed;
                }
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
                let sub_base = self.window_sub_vmm.as_ref().unwrap().as_ptr() as *mut u8;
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
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let stem = self.stem_head.hold_all()?;
        let p = self.patch_size;
        let h_len = (h_orig + (p / 2)) / p;
        let w_len = (w_orig + (p / 2)) / p;
        let s_img_target = h_len * w_len;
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

        let pe_ptr = self.ensure_pe_table(h_len, w_len, s_txt, y_patch_off, x_patch_off)?;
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

        let off_patch_in = cur;
        cur += align(b * s_img * self.img_in.in_features * 2);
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

        let s_base = self.ensure_scratch(cur)?;
        let stem_base = stem[0];
        let stream = self.backend.compute_stream();
        let hook_mid_ptr = s_base.add(off_hook_mid) as *mut c_void;

        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };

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

        exec_linear(
            &self.backend,
            &self.img_in,
            stem_base,
            s_base.add(off_patch_in) as *const c_void,
            b * s_img,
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

        // 3. `vec = time_in(t_sin) + guidance_in(g_sin) + vector_in(y)` -> `silu_vec = silu(vec)` (or Chroma `Approximator`)
        if let Some(ref approx) = self.chroma_approx {
            Self::run_chroma_approximator(
                &self.backend,
                approx,
                stem_base,
                self.scratch_vmm.as_ref().unwrap(),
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
            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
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
                    self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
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
        let sig = (hook_mask << 48)
            | ((b as u64) << 44)
            | ((s_txt as u64) << 28)
            | ((h_len as u64) << 14)
            | (w_len as u64);
        let graph_sig = if !has_ctrl && self.warmed_sigs.contains(&sig) {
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
        let (pv_skip_cnt_ptr, pv_tot_cnt_ptr) = if let Some(ref v) = self.pv_skip_counts_vmm {
            (v.ptr_offset(0) as *mut u64, v.ptr_offset(8) as *mut u64)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };

        self.streamer
            .run_all(graph_sig, |block_idx, blk_gpu_ptr, be| {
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
                        if !ran_pv {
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
                        if !ran_pv {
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

        if !has_ctrl {
            self.warmed_sigs.insert(sig);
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

        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            proj_out_ptr,
            (s_img_target * self.final_linear.out_features) as i64,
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
            stream,
        );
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
        let x_vmm = VmmAllocation::alloc(&self.backend, x_nchw.len() * 4)?;
        x_vmm.copy_from_host_async(0, bytemuck::cast_slice(x_nchw), stream)?;

        let ctx_bf16: Vec<bf16> = context_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let ctx_vmm = VmmAllocation::alloc(&self.backend, ctx_bf16.len() * 2)?;
        ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;

        let y_vmm_opt = if let Some(ys) = y_f32 {
            let yb: Vec<bf16> = ys.iter().map(|&v| bf16::from_f32(v)).collect();
            let yv = VmmAllocation::alloc(&self.backend, yb.len() * 2)?;
            yv.copy_from_host_async(0, bytemuck::cast_slice(&yb), stream)?;
            Some(yv)
        } else {
            None
        };
        let y_ptr = y_vmm_opt
            .as_ref()
            .map(|v| v.as_ptr())
            .unwrap_or(std::ptr::null());

        let out_elems = b * self.out_channels * h_orig * w_orig;
        let out_vmm = VmmAllocation::alloc(&self.backend, out_elems * 4)?;

        unsafe {
            self.forward_device(
                x_vmm.as_ptr(),
                DType::F32,
                timesteps,
                ctx_vmm.as_ptr(),
                s_txt,
                y_ptr,
                guidance,
                out_vmm.ptr_offset(0),
                DType::F32,
                b,
                h_orig,
                w_orig,
            )?;
        }

        let mut out = vec![0.0f32; out_elems];
        out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut(&mut out), stream)?;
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

    /// Evaluates Rank `rank` (`0..world_size`) of Ulysses Sequence Parallelism (`(S/P, H, D) <-> (S, H/P, D)` P2P `AllToAll`)
    /// Each rank receives its horizontal image band `[B, C_in, h_orig_local, w_orig]` and text slice `[B, s_txt_local, context_in_dim]`,
    /// runs all GEMMs, MLPs, and AdaLNs on `1 / P` tokens, and performs P2P Ulysses `AllToAll` around `CuTe FlashAttention-2`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_ulysses_rank_device(
        &mut self,
        clique: &MultiGpuCommClique,
        rank: usize,
        world_size: usize,
        x_local_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_local_bf16_dev: *const c_void,
        s_txt_local: usize,
        txt_t_off: usize,
        y_bf16_dev: *const c_void,
        guidance_host: Option<&[f32]>,
        out_local_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        h_orig_local: usize,
        w_orig: usize,
        y_patch_off: f32,
    ) -> Result<()> {
        self.backend.bind_thread();
        if self.parked {
            self.resume_on_gpu(512 << 20)?;
        }
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let stem = self.stem_head.hold_all()?;
        if self.num_heads % world_size != 0 {
            bail!(
                "Flux Ulysses SP={world_size} requires num_heads ({}) divisible by {world_size}",
                self.num_heads
            );
        }
        let p = self.patch_size;
        let h_len = (h_orig_local + (p / 2)) / p;
        let w_len = (w_orig + (p / 2)) / p;
        let s_img = h_len * w_len;
        let s_tot = s_txt_local + s_img; // local total tokens (`S / P`)
        let s_tot_global = world_size * s_tot;
        let d = self.hidden_size;
        let h_local = self.num_heads / world_size;
        let d_local = h_local * self.head_dim;
        let rot_pairs = self.head_dim / 2;

        let region_bytes = b * s_tot_global * d_local * 2;
        let region_stride = (clique.large_cap_bytes() / 4) & !255;
        if region_bytes > region_stride {
            bail!(
                "Ulysses P2P scratch too small: need {:.2} MiB/region, clique has {:.2} MiB/region",
                region_bytes as f64 / 1048576.0,
                region_stride as f64 / 1048576.0
            );
        }
        let mut peer_q_ptrs = Vec::with_capacity(world_size);
        let mut peer_k_ptrs = Vec::with_capacity(world_size);
        let mut peer_v_ptrs = Vec::with_capacity(world_size);
        let mut peer_out_ptrs = Vec::with_capacity(world_size);
        for pr in 0..world_size {
            let base = clique.large_rank_ptr(pr) as *mut u8;
            peer_q_ptrs.push(base as *mut c_void);
            peer_k_ptrs.push(base.add(region_stride) as *mut c_void);
            peer_v_ptrs.push(base.add(2 * region_stride) as *mut c_void);
            peer_out_ptrs.push(base.add(3 * region_stride) as *mut c_void);
        }
        let (bar_seq, bar_ready) = clique.barrier_ptrs(rank);

        let pe_ptr =
            self.ensure_pe_table_ext(h_len, w_len, s_txt_local, txt_t_off, y_patch_off, 0.0)?;
        let align = |v: usize| (v + 255) & !255;

        let max_rows = b * s_tot;
        let lin1_width = 3 * d + self.max_mlp_in_dim;
        let lin2_in_width = d + self.max_mlp_hidden_dim;

        let mut cur = 0usize;
        let off_joint_x = cur;
        cur += align(b * s_tot * d * 2);
        let off_txt_sep = cur;
        cur += if b > 1 {
            align(b * s_txt_local * d * 2)
        } else {
            0
        };
        let off_img_sep = cur;
        cur += if b > 1 { align(b * s_img * d * 2) } else { 0 };
        let off_patch_in = cur;
        cur += align(b * s_img * self.img_in.in_features * 2);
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
        let off_lin1_out = cur;
        cur += align(max_rows * lin1_width * 2);
        let off_cat_buf = cur;
        cur += align(max_rows * lin2_in_width * 2);
        let off_joint_q = cur;
        cur += align(max_rows * d * 2);
        let off_joint_k = cur;
        cur += align(max_rows * d * 2);
        let off_joint_v = cur;
        cur += align(max_rows * d * 2);
        let off_proj_out = cur;
        cur += align(max_rows * self.final_linear.out_features.max(d) * 2);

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

        let s_base = self.ensure_scratch(cur)?;
        let stem_base = stem[0];
        let stream = self.backend.compute_stream();
        let hook_mid_ptr = s_base.add(off_hook_mid) as *mut c_void;
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };

        let in_code = match x_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_patchify_3d_to_bf16(
            x_local_dev,
            s_base.add(off_patch_in) as *mut c_void,
            b as i32,
            self.in_channels as i32,
            1,
            h_orig_local as i32,
            w_orig as i32,
            1,
            p as i32,
            p as i32,
            in_code,
            stream,
        );

        let txt_buf = if b == 1 {
            s_base.add(off_joint_x) as *mut c_void
        } else {
            s_base.add(off_txt_sep) as *mut c_void
        };
        let img_buf = if b == 1 {
            s_base.add(off_joint_x + s_txt_local * d * 2) as *mut c_void
        } else {
            s_base.add(off_img_sep) as *mut c_void
        };

        exec_linear(
            &self.backend,
            &self.img_in,
            stem_base,
            s_base.add(off_patch_in) as *const c_void,
            b * s_img,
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

        let txt_src = if let Some(tn_off) = self.txt_norm_off {
            dk_rms_norm_bf16(
                context_local_bf16_dev,
                (stem_base as *const u8).add(tn_off) as *const c_void,
                s_base.add(off_norm_buf) as *mut c_void,
                (b * s_txt_local) as i64,
                self.context_in_dim as i64,
                FLUX_QK_RMS_EPS,
                0,
                stream,
            );
            s_base.add(off_norm_buf) as *const c_void
        } else {
            context_local_bf16_dev
        };
        exec_linear(
            &self.backend,
            &self.txt_in,
            stem_base,
            txt_src,
            b * s_txt_local,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            txt_buf,
            &lscratch,
        )?;

        if let Some(ref approx) = self.chroma_approx {
            Self::run_chroma_approximator(
                &self.backend,
                approx,
                stem_base,
                self.scratch_vmm.as_ref().unwrap(),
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
            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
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
                    self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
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

            dk_silu_bf16(
                s_base.add(off_vec) as *const c_void,
                s_base.add(off_silu_vec) as *mut c_void,
                (b * d) as i64,
                stream,
            );
        }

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
            }
        }

        let ulysses_sig = 0x554C_0000_0000_0000u64
            | ((world_size as u64) << 44)
            | ((b as u64) << 40)
            | ((s_txt_local as u64) << 26)
            | ((h_len as u64) << 13)
            | (w_len as u64);
        let graph_sig = if self.warmed_sigs.contains(&ulysses_sig) {
            Some(ulysses_sig)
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
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let pe_txt_ptr = pe_ptr;
        let pe_img_ptr = pe_ptr.add(s_txt_local * rot_pairs * 4);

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

        self.streamer
            .run_all(graph_sig, |block_idx, blk_gpu_ptr, be| {
                let b_stream = be.compute_stream();
                let blk_u8 = blk_gpu_ptr as *const u8;

                if block_idx == depth_double && b > 1 {
                    dk_copy_2d_strided_bf16(
                        txt_buf,
                        (s_txt_local * d) as i64,
                        d as i64,
                        joint_x_ptr,
                        (s_tot * d) as i64,
                        d as i64,
                        b as i32,
                        s_txt_local as i32,
                        d as i32,
                        b_stream,
                    );
                    dk_copy_2d_strided_bf16(
                        img_buf,
                        (s_img * d) as i64,
                        d as i64,
                        (joint_x_ptr as *mut u8).add(s_txt_local * d * 2) as *mut c_void,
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
                        }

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
                            lin1_out_ptr as *mut c_void,
                            &lscratch,
                        )?;
                        let qkv_s_stride = (3 * d) as i64;
                        let img_qkv_b_stride = (s_img * 3 * d) as i64;
                        let joint_b_stride = (s_tot * d) as i64;
                        let img_joint_byte_off = s_txt_local * d * 2;

                        dk_rms_rope_2x2_strided_bf16(
                            lin1_out_ptr as *const c_void,
                            img_qkv_b_stride,
                            qkv_s_stride,
                            blk_u8.add(db.img_q_norm_off) as *const c_void,
                            pe_img_ptr,
                            1,
                            rot_pairs as i32,
                            joint_q_ptr.add(img_joint_byte_off) as *mut c_void,
                            joint_b_stride,
                            d as i64,
                            b as i32,
                            s_img as i32,
                            num_heads as i32,
                            head_dim as i32,
                            1,
                            FLUX_QK_RMS_EPS,
                            b_stream,
                        );
                        dk_rms_rope_2x2_strided_bf16(
                            lin1_out_ptr.add(d * 2) as *const c_void,
                            img_qkv_b_stride,
                            qkv_s_stride,
                            blk_u8.add(db.img_k_norm_off) as *const c_void,
                            pe_img_ptr,
                            1,
                            rot_pairs as i32,
                            joint_k_ptr.add(img_joint_byte_off) as *mut c_void,
                            joint_b_stride,
                            d as i64,
                            b as i32,
                            s_img as i32,
                            num_heads as i32,
                            head_dim as i32,
                            1,
                            FLUX_QK_RMS_EPS,
                            b_stream,
                        );
                        dk_copy_2d_strided_bf16(
                            lin1_out_ptr.add(2 * d * 2) as *const c_void,
                            img_qkv_b_stride,
                            qkv_s_stride,
                            joint_v_ptr.add(img_joint_byte_off) as *mut c_void,
                            joint_b_stride,
                            d as i64,
                            b as i32,
                            s_img as i32,
                            d as i32,
                            b_stream,
                        );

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
                            s_txt_local as i32,
                            d as i32,
                            FLUX_LN_EPS,
                            b_stream,
                        );
                        exec_linear(
                            be,
                            &db.txt_qkv,
                            blk_gpu_ptr,
                            norm_buf_ptr,
                            b * s_txt_local,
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
                        let txt_qkv_b_stride = (s_txt_local * 3 * d) as i64;
                        dk_rms_rope_2x2_strided_bf16(
                            lin1_out_ptr as *const c_void,
                            txt_qkv_b_stride,
                            qkv_s_stride,
                            blk_u8.add(db.txt_q_norm_off) as *const c_void,
                            pe_txt_ptr,
                            1,
                            rot_pairs as i32,
                            joint_q_ptr as *mut c_void,
                            joint_b_stride,
                            d as i64,
                            b as i32,
                            s_txt_local as i32,
                            num_heads as i32,
                            head_dim as i32,
                            1,
                            FLUX_QK_RMS_EPS,
                            b_stream,
                        );
                        dk_rms_rope_2x2_strided_bf16(
                            lin1_out_ptr.add(d * 2) as *const c_void,
                            txt_qkv_b_stride,
                            qkv_s_stride,
                            blk_u8.add(db.txt_k_norm_off) as *const c_void,
                            pe_txt_ptr,
                            1,
                            rot_pairs as i32,
                            joint_k_ptr as *mut c_void,
                            joint_b_stride,
                            d as i64,
                            b as i32,
                            s_txt_local as i32,
                            num_heads as i32,
                            head_dim as i32,
                            1,
                            FLUX_QK_RMS_EPS,
                            b_stream,
                        );
                        dk_copy_2d_strided_bf16(
                            lin1_out_ptr.add(2 * d * 2) as *const c_void,
                            txt_qkv_b_stride,
                            qkv_s_stride,
                            joint_v_ptr as *mut c_void,
                            joint_b_stride,
                            d as i64,
                            b as i32,
                            s_txt_local as i32,
                            d as i32,
                            b_stream,
                        );

                        // Ulysses Forward AllToAll: `[B, S_local, H, head_dim] -> [B, S_global, H/P, head_dim]`
                        dk_ulysses_scatter_seq_to_heads_p2p_bf16(
                            joint_q_ptr as *const c_void,
                            joint_b_stride,
                            d as i64,
                            peer_q_ptrs.as_ptr(),
                            rank as i32,
                            world_size as i32,
                            b as i32,
                            s_tot as i32,
                            h_local as i32,
                            head_dim as i32,
                            b_stream,
                        );
                        dk_ulysses_scatter_seq_to_heads_p2p_bf16(
                            joint_k_ptr as *const c_void,
                            joint_b_stride,
                            d as i64,
                            peer_k_ptrs.as_ptr(),
                            rank as i32,
                            world_size as i32,
                            b as i32,
                            s_tot as i32,
                            h_local as i32,
                            head_dim as i32,
                            b_stream,
                        );
                        dk_ulysses_scatter_seq_to_heads_p2p_bf16(
                            joint_v_ptr as *const c_void,
                            joint_b_stride,
                            d as i64,
                            peer_v_ptrs.as_ptr(),
                            rank as i32,
                            world_size as i32,
                            b as i32,
                            s_tot as i32,
                            h_local as i32,
                            head_dim as i32,
                            b_stream,
                        );
                        dk_mgpu_system_barrier(
                            bar_seq,
                            bar_ready,
                            rank as i32,
                            world_size as i32,
                            b_stream,
                        );

                        // Global CuTe FA2 over `h_local` heads across ALL `s_tot_global` tokens!
                        flash_attn_bf16_checked(
                            peer_q_ptrs[rank] as *const c_void,
                            s_tot_global * d_local,
                            d_local,
                            peer_k_ptrs[rank] as *const c_void,
                            s_tot_global * d_local,
                            d_local,
                            peer_v_ptrs[rank] as *const c_void,
                            s_tot_global * d_local,
                            d_local,
                            norm_buf_ptr,
                            b,
                            s_tot_global,
                            s_tot_global,
                            h_local,
                            h_local,
                            head_dim,
                            false,
                            b_stream,
                        )?;

                        // Ulysses Reverse AllToAll: `[B, S_global, H/P, head_dim] -> [B, S_local, H, head_dim]`
                        dk_ulysses_scatter_heads_to_seq_p2p_bf16(
                            norm_buf_ptr as *const c_void,
                            peer_out_ptrs.as_ptr(),
                            joint_b_stride,
                            d as i64,
                            rank as i32,
                            world_size as i32,
                            b as i32,
                            s_tot as i32,
                            h_local as i32,
                            head_dim as i32,
                            b_stream,
                        );
                        dk_mgpu_system_barrier(
                            bar_seq,
                            bar_ready,
                            rank as i32,
                            world_size as i32,
                            b_stream,
                        );

                        let my_attn_out = peer_out_ptrs[rank] as *const u8;
                        let (txt_attn_src, img_attn_src) = if b == 1 {
                            (
                                my_attn_out as *const c_void,
                                my_attn_out.add(img_joint_byte_off) as *const c_void,
                            )
                        } else {
                            dk_copy_2d_strided_bf16(
                                my_attn_out as *const c_void,
                                joint_b_stride,
                                d as i64,
                                joint_q_ptr as *mut c_void,
                                (s_txt_local * d) as i64,
                                d as i64,
                                b as i32,
                                s_txt_local as i32,
                                d as i32,
                                b_stream,
                            );
                            dk_copy_2d_strided_bf16(
                                my_attn_out.add(img_joint_byte_off) as *const c_void,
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
                            b * s_txt_local,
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
                        dk_gated_residual_adaln_bf16(
                            txt_buf,
                            proj_out_ptr,
                            (s_txt_local * d) as i64,
                            d as i64,
                            txt_gt1,
                            mod6_b_stride,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            s_txt_local as i32,
                            d as i32,
                            b_stream,
                        );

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
                            s_txt_local as i32,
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
                            s_txt_local,
                            &lscratch,
                            hook_rt_ref,
                            (dh.txt_mlp_0, dh.txt_mlp_2),
                            hook_mid_ptr,
                        )?;
                        dk_gated_residual_adaln_bf16(
                            txt_buf,
                            proj_out_ptr,
                            (s_txt_local * d) as i64,
                            d as i64,
                            txt_gt2,
                            mod6_b_stride,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            s_txt_local as i32,
                            d as i32,
                            b_stream,
                        );
                        Ok(())
                    }
                    (FluxBlockSpec::Single(sb), BlockHookIds::Single(_sh)) => {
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
                        let l1_s_stride = sb.linear1.out_features;
                        let l1_b_stride = s_tot * l1_s_stride;
                        let cat_s_stride = d + sb.mlp_hidden_dim;
                        let cat_b_stride = s_tot * cat_s_stride;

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

                        // Ulysses Forward AllToAll (reading `V` strided directly from `lin1_out + 2*d`)
                        dk_ulysses_scatter_seq_to_heads_p2p_bf16(
                            joint_q_ptr as *const c_void,
                            (s_tot * d) as i64,
                            d as i64,
                            peer_q_ptrs.as_ptr(),
                            rank as i32,
                            world_size as i32,
                            b as i32,
                            s_tot as i32,
                            h_local as i32,
                            head_dim as i32,
                            b_stream,
                        );
                        dk_ulysses_scatter_seq_to_heads_p2p_bf16(
                            joint_k_ptr as *const c_void,
                            (s_tot * d) as i64,
                            d as i64,
                            peer_k_ptrs.as_ptr(),
                            rank as i32,
                            world_size as i32,
                            b as i32,
                            s_tot as i32,
                            h_local as i32,
                            head_dim as i32,
                            b_stream,
                        );
                        dk_ulysses_scatter_seq_to_heads_p2p_bf16(
                            lin1_out_ptr.add(2 * d * 2) as *const c_void,
                            l1_b_stride as i64,
                            l1_s_stride as i64,
                            peer_v_ptrs.as_ptr(),
                            rank as i32,
                            world_size as i32,
                            b as i32,
                            s_tot as i32,
                            h_local as i32,
                            head_dim as i32,
                            b_stream,
                        );
                        dk_mgpu_system_barrier(
                            bar_seq,
                            bar_ready,
                            rank as i32,
                            world_size as i32,
                            b_stream,
                        );

                        flash_attn_bf16_checked(
                            peer_q_ptrs[rank] as *const c_void,
                            s_tot_global * d_local,
                            d_local,
                            peer_k_ptrs[rank] as *const c_void,
                            s_tot_global * d_local,
                            d_local,
                            peer_v_ptrs[rank] as *const c_void,
                            s_tot_global * d_local,
                            d_local,
                            norm_buf_ptr,
                            b,
                            s_tot_global,
                            s_tot_global,
                            h_local,
                            h_local,
                            head_dim,
                            false,
                            b_stream,
                        )?;

                        dk_ulysses_scatter_heads_to_seq_p2p_bf16(
                            norm_buf_ptr as *const c_void,
                            peer_out_ptrs.as_ptr(),
                            (s_tot * d) as i64,
                            d as i64,
                            rank as i32,
                            world_size as i32,
                            b as i32,
                            s_tot as i32,
                            h_local as i32,
                            head_dim as i32,
                            b_stream,
                        );
                        dk_mgpu_system_barrier(
                            bar_seq,
                            bar_ready,
                            rank as i32,
                            world_size as i32,
                            b_stream,
                        );

                        dk_copy_2d_strided_bf16(
                            peer_out_ptrs[rank] as *const c_void,
                            (s_tot * d) as i64,
                            d as i64,
                            cat_buf_ptr as *mut c_void,
                            cat_b_stride as i64,
                            cat_s_stride as i64,
                            b as i32,
                            s_tot as i32,
                            d as i32,
                            b_stream,
                        );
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
                        Ok(())
                    }
                    _ => unreachable!(),
                }
            })?;

        self.warmed_sigs.insert(ulysses_sig);

        let final_img_src = if b == 1 {
            s_base.add(off_joint_x + s_txt_local * d * 2) as *const c_void
        } else {
            dk_copy_2d_strided_bf16(
                s_base.add(off_joint_x + s_txt_local * d * 2) as *const c_void,
                (s_tot * d) as i64,
                d as i64,
                s_base.add(off_img_sep) as *mut c_void,
                (s_img * d) as i64,
                d as i64,
                b as i32,
                s_img as i32,
                d as i32,
                stream,
            );
            s_base.add(off_img_sep) as *const c_void
        };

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
            s_img as i32,
            d as i32,
            FLUX_LN_EPS,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.final_linear,
            stem_base,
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
            proj_out_ptr,
            &lscratch,
        )?;
        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            proj_out_ptr,
            (s_img * self.final_linear.out_features) as i64,
            out_local_dev,
            b as i32,
            self.out_channels as i32,
            1,
            h_orig_local as i32,
            w_orig as i32,
            1,
            p as i32,
            p as i32,
            0,
            out_code,
            stream,
        );
        Ok(())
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
        if self.parked {
            return Ok(0);
        }
        self.backend.sync_compute()?;
        let mut freed = 0usize;
        self.warmed_sigs.clear();
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        if let Some(v) = self.pe_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.pe_cap_bytes = 0;
        self.pe_key = (0, 0, 0, 0, 0);
        if let Some(w) = self.window_ws.take() {
            freed += w.mapped_vmm_bytes();
        }
        if let Some(v) = self.window_sub_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.window_sub_cap = 0;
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
        txt_t_off: usize,
        y_bf16: Option<Arc<Vec<bf16>>>,
        guidance: Option<f32>,
        b: usize,
        h_orig_local: usize,
        w_orig: usize,
        y_patch_off: f32,
        barrier: Arc<std::sync::Barrier>,
        reply: std::sync::mpsc::Sender<Result<Vec<f32>>>,
    },
    SetWindowPlan {
        layers: Vec<WindowPlanLayer>,
        reply: std::sync::mpsc::Sender<()>,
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

                    // Persistent reusable per-rank I/O VMM buffers (`0` per-step VMM realloc)
                    let mut io_vmm: Option<VmmAllocation> = None;
                    let mut io_cap = 0usize;
                    let ensure_io = |be: &Arc<CudaBackend>,
                                     vmm: &mut Option<VmmAllocation>,
                                     cap: &mut usize,
                                     need: usize|
                     -> Result<*mut u8> {
                        let aligned = (need + 4095) & !4095;
                        if *cap < aligned || vmm.is_none() {
                            if vmm.is_some() {
                                be.sync_compute()?;
                            }
                            *vmm = None;
                            *vmm = Some(VmmAllocation::alloc(be, aligned)?);
                            *cap = aligned;
                        }
                        Ok(vmm.as_ref().unwrap().as_ptr() as *mut u8)
                    };

                    while let Ok(cmd) = rx.recv() {
                        be.bind_thread();
                        match cmd {
                            FluxMgpuCmd::SetWindowPlan { layers, reply } => {
                                eng.set_window_plan_layers(layers);
                                let _ = reply.send(());
                            }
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
                                    let base = ensure_io(&be, &mut io_vmm, &mut io_cap, total)?;
                                    let stream = be.compute_stream();
                                    let vref = io_vmm.as_ref().unwrap();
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
                                        let base = ensure_io(&be, &mut io_vmm, &mut io_cap, total)?;
                                        let stream = be.compute_stream();
                                        let vref = io_vmm.as_ref().unwrap();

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
                                txt_t_off,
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
                                    let base = ensure_io(&be, &mut io_vmm, &mut io_cap, total)?;
                                    let stream = be.compute_stream();
                                    let vref = io_vmm.as_ref().unwrap();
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
                                        eng.forward_ulysses_rank_device(
                                            &cl,
                                            rank,
                                            num_gpus,
                                            base.add(off_x) as *const c_void,
                                            DType::F32,
                                            &[timestep],
                                            base.add(off_ctx) as *const c_void,
                                            s_txt_local,
                                            txt_t_off,
                                            y_ptr,
                                            g_arr.as_ref().map(|a| a.as_slice()),
                                            base.add(off_out) as *mut c_void,
                                            DType::F32,
                                            b,
                                            h_orig_local,
                                            w_orig,
                                            y_patch_off,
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

    pub fn set_window_plan_layers(&self, layers: Vec<WindowPlanLayer>) -> Result<()> {
        let mut rxs = Vec::with_capacity(self.senders.len());
        for tx in &self.senders {
            let (rtx, rrx) = std::sync::mpsc::channel();
            tx.send(FluxMgpuCmd::SetWindowPlan {
                layers: layers.clone(),
                reply: rtx,
            })?;
            rxs.push(rrx);
        }
        for rrx in rxs {
            let _ = rrx.recv();
        }
        Ok(())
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

        let eff_mode = match mode {
            MultiGpuDiffusionMode::Auto => {
                if plan_opt.is_some() {
                    MultiGpuDiffusionMode::Window
                } else if neg_cond.is_some() && (cfg_scale - 1.0).abs() > 1e-6 && p_ranks >= 2 {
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
                if let Some(nc) = neg_cond {
                    if (cfg_scale - 1.0).abs() > 1e-6 && p_ranks >= 2 {
                        let (tx0, rx0) = std::sync::mpsc::channel();
                        let (tx1, rx1) = std::sync::mpsc::channel();
                        self.senders[0].send(FluxMgpuCmd::EvalFull {
                            x_nchw: Arc::clone(&x_arc),
                            timestep,
                            cond: pos_cond.clone(),
                            b,
                            h_orig,
                            w_orig,
                            reply: tx0,
                        })?;
                        self.senders[1].send(FluxMgpuCmd::EvalFull {
                            x_nchw: x_arc,
                            timestep,
                            cond: nc.clone(),
                            b,
                            h_orig,
                            w_orig,
                            reply: tx1,
                        })?;
                        let mut vp = rx0.recv()??;
                        let vn = rx1.recv()??;
                        for (p_val, &u_val) in vp.iter_mut().zip(vn.iter()) {
                            *p_val = u_val + cfg_scale * (*p_val - u_val);
                        }
                        return Ok(vp);
                    }
                }
                let (tx0, rx0) = std::sync::mpsc::channel();
                self.senders[0].send(FluxMgpuCmd::EvalFull {
                    x_nchw: x_arc,
                    timestep,
                    cond: pos_cond.clone(),
                    b,
                    h_orig,
                    w_orig,
                    reply: tx0,
                })?;
                rx0.recv()?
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
                            txt_t_off: r * s_txt_local,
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
