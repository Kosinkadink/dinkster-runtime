//! Extended Video & World DiT Backbones (`HunyuanVideo 1.0/1.5 + FramePack`,
//! `NVIDIA Cosmos 1.0/Predict2/Transfer1`, `Genmo Mochi-1`, and `CogVideoX 1.5`).
//!
//! All four engines are built on `BlockStreamer` (96 GiB full VMM residency + 24 GiB / 8 GiB
//! async DMA streaming), `ParkableStage` pinned-host parking, `AdapterHookRuntime` bypass LoRA
//! hooks, and `CompositeWindowPlan` spatio-temporal tiling.

use crate::flux::{build_comfy_embed_nd_2x2_f32, build_flux_timestep_embedding_bf16};
use crate::unet::UnetModulatedResidualOp;
use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_copy_2d_strided_bf16, dk_flux_mlp_act_strided_bf16,
    dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16, dk_fused_qk_rms_rope_2x2_inplace_bf16,
    dk_gated_residual_adaln_bf16, dk_geglu_bf16, dk_gelu_exact_bf16, dk_layer_norm_bf16,
    dk_layernorm_adaln_bf16, dk_negate_inplace_any, dk_patchify_3d_to_bf16,
    dk_qk_rms_rope_split_half_bf16, dk_rms_modulate_bf16, dk_rms_norm_bf16,
    dk_rms_rope_2x2_strided_bf16, dk_rms_tanh_gated_residual_bf16, dk_rope_per_head_bf16,
    dk_silu_bf16, dk_swiglu_bf16, dk_unpatchify_3d_from_bf16, flash_attn_bf16_checked,
    flash_attn_bf16_strided_out_checked, EpilogueMode, InputAct,
};
use dinkster_nn::adapter_hooks::{AdapterHookRuntime, AdapterHookSpec, LayerTargetDesc};
use dinkster_nn::orchestrator::{park_vmm_with_mirror, resume_vmm_from_mirror, ParkableStage};
use dinkster_nn::runtime_ext::{flash_attn_bf16_pag_aware, flash_attn_bf16_strided_out_pag_aware};
use dinkster_nn::window_plan::WindowPlanLayer;
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, par_copy_bytes,
    BlobBuilder, BlobSink, BlockStreamer, LinearEncoding, LinearScratch, LinearSpec,
    SliceBlobWriter,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

fn pack_bf16_tensor(st: &SafetensorsFile, key: &str, builder: &mut impl BlobSink) -> Result<usize> {
    let len = st.bf16_byte_len(key)?;
    let (off, dst) = builder.alloc_aligned_slice(len);
    st.write_bf16_into(key, dst)?;
    Ok(off)
}

fn pack_rmsnorm_any_bf16(
    st: &SafetensorsFile,
    candidates: &[String],
    builder: &mut impl BlobSink,
) -> Result<usize> {
    for cand in candidates {
        let wk = format!("{cand}.weight");
        if st.contains(&wk) {
            return pack_bf16_tensor(st, &wk, builder);
        }
        let sk = format!("{cand}.scale");
        if st.contains(&sk) {
            return pack_bf16_tensor(st, &sk, builder);
        }
        if st.contains(cand) {
            return pack_bf16_tensor(st, cand, builder);
        }
    }
    bail!("Missing RMSNorm parameter across candidates {candidates:?}")
}

fn pack_linear_any(
    st: &SafetensorsFile,
    candidates: &[String],
    builder: &mut impl BlobSink,
) -> Result<(LinearSpec, String)> {
    for cand in candidates {
        if st.contains(&format!("{cand}.weight")) || st.contains(&format!("{cand}.qweight")) {
            let sp = pack_linear(st, cand, DType::BF16, None, builder)?;
            return Ok((sp, cand.clone()));
        }
    }
    bail!("Missing linear layer across candidates {candidates:?}")
}

fn estimate_linear_any_bytes(st: &SafetensorsFile, candidates: &[String]) -> Result<usize> {
    for cand in candidates {
        if st.contains(&format!("{cand}.weight")) || st.contains(&format!("{cand}.qweight")) {
            return estimate_packed_linear_bytes(st, cand, DType::BF16);
        }
    }
    bail!("Missing linear layer for byte estimate across {candidates:?}")
}

fn upload_host_blob_to_vmm(backend: &Arc<CudaBackend>, host: &[u8]) -> Result<VmmAllocation> {
    let alloc_len = host.len().max(4096);
    let vmm = VmmAllocation::alloc(backend, alloc_len)?;
    if !host.is_empty() {
        let chunk_cap = host.len().min(32 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = backend.compute_stream();
        let mut off = 0usize;
        while off < host.len() {
            let take = (host.len() - off).min(chunk_cap);
            par_copy_bytes(&mut pinned.as_mut_slice()[..take], &host[off..off + take]);
            vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            backend.sync_compute()?;
            off += take;
        }
    }
    Ok(vmm)
}

fn pack_conv_as_linear(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<(LinearSpec, Vec<usize>)> {
    let wk = format!("{prefix}.weight");
    let meta = st.meta(&wk)?;
    if meta.shape.len() < 2 {
        bail!(
            "Expected >=2D conv/linear weight at {wk}, got {:?}",
            meta.shape
        );
    }
    let out_features = meta.shape[0];
    let in_features: usize = meta.shape[1..].iter().product();
    let w_off = pack_bf16_tensor(st, &wk, builder)?;
    let bk = format!("{prefix}.bias");
    let bias_off = if st.contains(&bk) {
        Some(pack_bf16_tensor(st, &bk, builder)?)
    } else {
        None
    };
    Ok((
        LinearSpec {
            out_features,
            in_features,
            encoding: LinearEncoding::Dense {
                dtype: DType::BF16,
                w_off,
                bias_off,
            },
        },
        meta.shape.clone(),
    ))
}

// ============================================================================
// 1. HunyuanVideo 1.0 & 1.5 (T2V / I2V / 1080p SR MeanFlow) + FramePack
// ============================================================================

#[derive(Debug, Clone)]
struct HyvMlpEmbedder {
    fc1: LinearSpec,
    fc2: LinearSpec,
}

#[derive(Debug, Clone)]
struct HyvTokenRefinerBlock {
    adaln: LinearSpec, // [2 * hidden, hidden] -> (gate_msa, gate_mlp)
    norm1_w_off: usize,
    norm1_b_off: usize,
    qkv: LinearSpec,
    proj: LinearSpec,
    norm2_w_off: usize,
    norm2_b_off: usize,
    mlp_0: LinearSpec,
    mlp_2: LinearSpec,
}

#[derive(Debug, Clone)]
struct HyvByt5Embedder {
    ln_w_off: usize,
    ln_b_off: usize,
    in_dim: usize,
    fc1: LinearSpec,
    fc2: LinearSpec,
    fc3: LinearSpec,
}

#[derive(Debug, Clone)]
struct HyvVisionEmbedder {
    ln_in_w_off: usize,
    ln_in_b_off: usize,
    in_dim: usize,
    fc1: LinearSpec,
    fc2: LinearSpec,
    ln_out_w_off: usize,
    ln_out_b_off: usize,
}

#[derive(Debug, Clone)]
struct HyvFramePackProjs {
    proj_1x: Option<LinearSpec>, // [hidden, c * 1 * 2 * 2]
    proj_2x: Option<LinearSpec>, // [hidden, c * 2 * 4 * 4]
    proj_4x: Option<LinearSpec>, // [hidden, c * 4 * 8 * 8]
}

#[derive(Debug, Clone)]
struct HyvDoubleBlockSpec {
    img_mod: LinearSpec, // [6 * hidden, hidden]
    txt_mod: LinearSpec, // [6 * hidden, hidden]
    img_qkv: LinearSpec,
    img_q_norm_off: usize,
    img_k_norm_off: usize,
    img_proj: LinearSpec,
    img_mlp_0: LinearSpec,
    img_mlp_2: LinearSpec,
    txt_qkv: LinearSpec,
    txt_q_norm_off: usize,
    txt_k_norm_off: usize,
    txt_proj: LinearSpec,
    txt_mlp_0: LinearSpec,
    txt_mlp_2: LinearSpec,
}

#[derive(Debug, Clone)]
struct HyvSingleBlockSpec {
    modulation: LinearSpec, // [3 * hidden, hidden]
    linear1: LinearSpec,    // [3 * hidden + mlp_dim, hidden]
    linear2: LinearSpec,    // [hidden, hidden + mlp_dim]
    q_norm_off: usize,
    k_norm_off: usize,
    mlp_dim: usize,
}

#[derive(Debug, Clone)]
enum HyvBlockSpec {
    Double(HyvDoubleBlockSpec),
    Single(HyvSingleBlockSpec),
}

/// Optional historical clean-latent pyramid for `HunyuanVideo FramePack` (`1x`, `2x`, `4x`).
#[derive(Debug, Clone, Default)]
pub struct HunyuanFramePackInput {
    pub clean_1x_f32: Option<Vec<f32>>,
    pub clean_1x_fhw: (usize, usize, usize),
    pub clean_2x_f32: Option<Vec<f32>>,
    pub clean_2x_fhw: (usize, usize, usize),
    pub clean_4x_f32: Option<Vec<f32>>,
    pub clean_4x_fhw: (usize, usize, usize),
}

fn detect_hyv_prefix(st: &SafetensorsFile) -> Result<&'static str> {
    for cand in [
        "model.model.",
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "",
    ] {
        if st.contains(&format!("{cand}img_in.proj.weight"))
            && st.contains(&format!("{cand}txt_in.input_embedder.weight"))
        {
            return Ok(cand);
        }
    }
    bail!("Checkpoint does not match HunyuanVideo 1.0/1.5 architecture")
}

fn pack_hyv_mlp_embedder(
    st: &SafetensorsFile,
    base: &str,
    builder: &mut impl BlobSink,
) -> Result<HyvMlpEmbedder> {
    let (fc1, _) = pack_linear_any(
        st,
        &[
            format!("{base}.in_layer"),
            format!("{base}.mlp.0"),
            format!("{base}.linear_1"),
        ],
        builder,
    )?;
    let (fc2, _) = pack_linear_any(
        st,
        &[
            format!("{base}.out_layer"),
            format!("{base}.mlp.2"),
            format!("{base}.linear_2"),
        ],
        builder,
    )?;
    Ok(HyvMlpEmbedder { fc1, fc2 })
}

fn pack_hyv_double_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    builder: &mut impl BlobSink,
) -> Result<HyvDoubleBlockSpec> {
    let bp = format!("{pfx}double_blocks.{idx}");
    let (img_mod, _) = pack_linear_any(
        st,
        &[format!("{bp}.img_mod.lin"), format!("{bp}.img_mod.linear")],
        builder,
    )?;
    let (txt_mod, _) = pack_linear_any(
        st,
        &[format!("{bp}.txt_mod.lin"), format!("{bp}.txt_mod.linear")],
        builder,
    )?;
    let (img_qkv, _) = pack_linear_any(
        st,
        &[format!("{bp}.img_attn.qkv"), format!("{bp}.img_attn_qkv")],
        builder,
    )?;
    let img_q_norm_off = pack_rmsnorm_any_bf16(
        st,
        &[
            format!("{bp}.img_attn.norm.query_norm"),
            format!("{bp}.img_attn_q_norm"),
        ],
        builder,
    )?;
    let img_k_norm_off = pack_rmsnorm_any_bf16(
        st,
        &[
            format!("{bp}.img_attn.norm.key_norm"),
            format!("{bp}.img_attn_k_norm"),
        ],
        builder,
    )?;
    let (img_proj, _) = pack_linear_any(
        st,
        &[format!("{bp}.img_attn.proj"), format!("{bp}.img_attn_proj")],
        builder,
    )?;
    let (img_mlp_0, _) = pack_linear_any(
        st,
        &[format!("{bp}.img_mlp.0"), format!("{bp}.img_mlp.fc1")],
        builder,
    )?;
    let (img_mlp_2, _) = pack_linear_any(
        st,
        &[format!("{bp}.img_mlp.2"), format!("{bp}.img_mlp.fc2")],
        builder,
    )?;

    let (txt_qkv, _) = pack_linear_any(
        st,
        &[format!("{bp}.txt_attn.qkv"), format!("{bp}.txt_attn_qkv")],
        builder,
    )?;
    let txt_q_norm_off = pack_rmsnorm_any_bf16(
        st,
        &[
            format!("{bp}.txt_attn.norm.query_norm"),
            format!("{bp}.txt_attn_q_norm"),
        ],
        builder,
    )?;
    let txt_k_norm_off = pack_rmsnorm_any_bf16(
        st,
        &[
            format!("{bp}.txt_attn.norm.key_norm"),
            format!("{bp}.txt_attn_k_norm"),
        ],
        builder,
    )?;
    let (txt_proj, _) = pack_linear_any(
        st,
        &[format!("{bp}.txt_attn.proj"), format!("{bp}.txt_attn_proj")],
        builder,
    )?;
    let (txt_mlp_0, _) = pack_linear_any(
        st,
        &[format!("{bp}.txt_mlp.0"), format!("{bp}.txt_mlp.fc1")],
        builder,
    )?;
    let (txt_mlp_2, _) = pack_linear_any(
        st,
        &[format!("{bp}.txt_mlp.2"), format!("{bp}.txt_mlp.fc2")],
        builder,
    )?;

    Ok(HyvDoubleBlockSpec {
        img_mod,
        txt_mod,
        img_qkv,
        img_q_norm_off,
        img_k_norm_off,
        img_proj,
        img_mlp_0,
        img_mlp_2,
        txt_qkv,
        txt_q_norm_off,
        txt_k_norm_off,
        txt_proj,
        txt_mlp_0,
        txt_mlp_2,
    })
}

fn pack_hyv_single_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    hidden: usize,
    builder: &mut impl BlobSink,
) -> Result<HyvSingleBlockSpec> {
    let bp = format!("{pfx}single_blocks.{idx}");
    let (modulation, _) = pack_linear_any(
        st,
        &[
            format!("{bp}.modulation.lin"),
            format!("{bp}.modulation.linear"),
        ],
        builder,
    )?;
    let linear1 = pack_linear(st, &format!("{bp}.linear1"), DType::BF16, None, builder)?;
    let linear2 = pack_linear(st, &format!("{bp}.linear2"), DType::BF16, None, builder)?;
    let q_norm_off = pack_rmsnorm_any_bf16(
        st,
        &[format!("{bp}.norm.query_norm"), format!("{bp}.q_norm")],
        builder,
    )?;
    let k_norm_off = pack_rmsnorm_any_bf16(
        st,
        &[format!("{bp}.norm.key_norm"), format!("{bp}.k_norm")],
        builder,
    )?;
    let mlp_dim = linear2.in_features.saturating_sub(hidden);
    Ok(HyvSingleBlockSpec {
        modulation,
        linear1,
        linear2,
        q_norm_off,
        k_norm_off,
        mlp_dim,
    })
}

pub struct HunyuanVideoEngine {
    backend: Arc<CudaBackend>,
    stem_vmm: VmmAllocation,
    stem_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,

    in_channels: usize,
    out_channels: usize,
    patch_size: (usize, usize, usize),
    hidden_size: usize,
    mlp_dim: usize,
    context_in_dim: usize,
    vec_in_dim: usize,
    num_heads: usize,
    head_dim: usize,
    num_double: usize,
    num_single: usize,
    is_v15: bool,
    has_int8: bool,

    img_in: LinearSpec,
    time_in: HyvMlpEmbedder,
    time_r_in: Option<HyvMlpEmbedder>,
    vector_in: Option<HyvMlpEmbedder>,
    guidance_in: Option<HyvMlpEmbedder>,

    txt_input_embedder: LinearSpec,
    txt_t_embedder: HyvMlpEmbedder,
    txt_c_embedder: HyvMlpEmbedder,
    txt_refiner_blocks: Vec<HyvTokenRefinerBlock>,

    byt5_in: Option<HyvByt5Embedder>,
    vision_in: Option<HyvVisionEmbedder>,
    cond_type_emb_off: Option<usize>, // [3, hidden_size] BF16
    framepack_projs: HyvFramePackProjs,

    final_adaln: LinearSpec,
    final_linear: LinearSpec,

    blocks: Vec<HyvBlockSpec>,
    streamer: BlockStreamer,

    hook_targets: Vec<LayerTargetDesc>,
    hook_rt: Option<AdapterHookRuntime>,
    window_layers: Vec<WindowPlanLayer>,

    pe_vmm: Option<VmmAllocation>,
    pe_cap: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,

    active_byt5_f32: Option<Arc<Vec<f32>>>,
    active_byt5_tokens: usize,
    active_framepack: Option<HunyuanFramePackInput>,
    active_time_r_sigma: Option<f32>,
    modulated_double_ops: Vec<Vec<UnetModulatedResidualOp>>,
}

unsafe impl Send for HunyuanVideoEngine {}

impl HunyuanVideoEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open HunyuanVideo checkpoint {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_hyv_prefix(st)?;
        let mut stem = BlobBuilder::with_capacity(192 << 20);

        let (img_in, img_w_shape) =
            pack_conv_as_linear(st, &format!("{pfx}img_in.proj"), &mut stem)?;
        if img_w_shape.len() != 5 {
            bail!("Expected 5D HunyuanVideo img_in.proj.weight, got {img_w_shape:?}");
        }
        let hidden_size = img_w_shape[0];
        let in_channels = img_w_shape[1];
        let patch_size = (img_w_shape[2], img_w_shape[3], img_w_shape[4]);
        let head_dim = 128usize;
        let num_heads = hidden_size / head_dim;

        let time_in = pack_hyv_mlp_embedder(st, &format!("{pfx}time_in"), &mut stem)?;
        let time_r_in = if st.contains(&format!("{pfx}time_r_in.mlp.0.weight"))
            || st.contains(&format!("{pfx}time_r_in.in_layer.weight"))
        {
            Some(pack_hyv_mlp_embedder(
                st,
                &format!("{pfx}time_r_in"),
                &mut stem,
            )?)
        } else {
            None
        };
        let vector_in = if st.contains(&format!("{pfx}vector_in.in_layer.weight"))
            || st.contains(&format!("{pfx}vector_in.mlp.0.weight"))
        {
            Some(pack_hyv_mlp_embedder(
                st,
                &format!("{pfx}vector_in"),
                &mut stem,
            )?)
        } else {
            None
        };
        let vec_in_dim = vector_in.as_ref().map(|v| v.fc1.in_features).unwrap_or(0);
        let guidance_in = if st.contains(&format!("{pfx}guidance_in.in_layer.weight"))
            || st.contains(&format!("{pfx}guidance_in.mlp.0.weight"))
        {
            Some(pack_hyv_mlp_embedder(
                st,
                &format!("{pfx}guidance_in"),
                &mut stem,
            )?)
        } else {
            None
        };

        let txt_input_embedder = pack_linear(
            st,
            &format!("{pfx}txt_in.input_embedder"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let context_in_dim = txt_input_embedder.in_features;
        let txt_t_embedder =
            pack_hyv_mlp_embedder(st, &format!("{pfx}txt_in.t_embedder"), &mut stem)?;
        let txt_c_embedder =
            pack_hyv_mlp_embedder(st, &format!("{pfx}txt_in.c_embedder"), &mut stem)?;

        let mut txt_refiner_blocks = Vec::new();
        let mut r_idx = 0usize;
        loop {
            let rp = format!("{pfx}txt_in.individual_token_refiner.blocks.{r_idx}");
            if !st.contains(&format!("{rp}.norm1.weight")) {
                break;
            }
            let adaln = pack_linear(
                st,
                &format!("{rp}.adaLN_modulation.1"),
                DType::BF16,
                None,
                &mut stem,
            )?;
            let norm1_w_off = pack_bf16_tensor(st, &format!("{rp}.norm1.weight"), &mut stem)?;
            let norm1_b_off = pack_bf16_tensor(st, &format!("{rp}.norm1.bias"), &mut stem)?;
            let (qkv, _) = pack_linear_any(
                st,
                &[format!("{rp}.self_attn.qkv"), format!("{rp}.self_attn_qkv")],
                &mut stem,
            )?;
            let (proj, _) = pack_linear_any(
                st,
                &[
                    format!("{rp}.self_attn.proj"),
                    format!("{rp}.self_attn_proj"),
                ],
                &mut stem,
            )?;
            let norm2_w_off = pack_bf16_tensor(st, &format!("{rp}.norm2.weight"), &mut stem)?;
            let norm2_b_off = pack_bf16_tensor(st, &format!("{rp}.norm2.bias"), &mut stem)?;
            let (mlp_0, _) = pack_linear_any(
                st,
                &[format!("{rp}.mlp.0"), format!("{rp}.mlp.fc1")],
                &mut stem,
            )?;
            let (mlp_2, _) = pack_linear_any(
                st,
                &[format!("{rp}.mlp.2"), format!("{rp}.mlp.fc2")],
                &mut stem,
            )?;
            txt_refiner_blocks.push(HyvTokenRefinerBlock {
                adaln,
                norm1_w_off,
                norm1_b_off,
                qkv,
                proj,
                norm2_w_off,
                norm2_b_off,
                mlp_0,
                mlp_2,
            });
            r_idx += 1;
        }

        let byt5_in = if st.contains(&format!("{pfx}byt5_in.fc1.weight")) {
            let ln_w_off =
                pack_bf16_tensor(st, &format!("{pfx}byt5_in.layernorm.weight"), &mut stem)?;
            let ln_b_off =
                pack_bf16_tensor(st, &format!("{pfx}byt5_in.layernorm.bias"), &mut stem)?;
            let fc1 = pack_linear(
                st,
                &format!("{pfx}byt5_in.fc1"),
                DType::BF16,
                None,
                &mut stem,
            )?;
            let in_dim = fc1.in_features;
            let fc2 = pack_linear(
                st,
                &format!("{pfx}byt5_in.fc2"),
                DType::BF16,
                None,
                &mut stem,
            )?;
            let fc3 = pack_linear(
                st,
                &format!("{pfx}byt5_in.fc3"),
                DType::BF16,
                None,
                &mut stem,
            )?;
            Some(HyvByt5Embedder {
                ln_w_off,
                ln_b_off,
                in_dim,
                fc1,
                fc2,
                fc3,
            })
        } else {
            None
        };

        let vision_in = if st.contains(&format!("{pfx}vision_in.proj.0.weight")) {
            let ln_in_w_off =
                pack_bf16_tensor(st, &format!("{pfx}vision_in.proj.0.weight"), &mut stem)?;
            let ln_in_b_off =
                pack_bf16_tensor(st, &format!("{pfx}vision_in.proj.0.bias"), &mut stem)?;
            let fc1 = pack_linear(
                st,
                &format!("{pfx}vision_in.proj.1"),
                DType::BF16,
                None,
                &mut stem,
            )?;
            let in_dim = fc1.in_features;
            let fc2 = pack_linear(
                st,
                &format!("{pfx}vision_in.proj.3"),
                DType::BF16,
                None,
                &mut stem,
            )?;
            let ln_out_w_off =
                pack_bf16_tensor(st, &format!("{pfx}vision_in.proj.4.weight"), &mut stem)?;
            let ln_out_b_off =
                pack_bf16_tensor(st, &format!("{pfx}vision_in.proj.4.bias"), &mut stem)?;
            Some(HyvVisionEmbedder {
                ln_in_w_off,
                ln_in_b_off,
                in_dim,
                fc1,
                fc2,
                ln_out_w_off,
                ln_out_b_off,
            })
        } else {
            None
        };

        let cond_type_emb_off = if st.contains(&format!("{pfx}cond_type_embedding.weight")) {
            Some(pack_bf16_tensor(
                st,
                &format!("{pfx}cond_type_embedding.weight"),
                &mut stem,
            )?)
        } else {
            None
        };
        let is_v15 = cond_type_emb_off.is_some() || byt5_in.is_some() || patch_size == (1, 1, 1);

        let pack_opt_conv = |names: &[String], b: &mut BlobBuilder| -> Result<Option<LinearSpec>> {
            for n in names {
                if st.contains(&format!("{n}.weight")) {
                    let (sp, _) = pack_conv_as_linear(st, n, b)?;
                    return Ok(Some(sp));
                }
            }
            Ok(None)
        };
        let framepack_projs = HyvFramePackProjs {
            proj_1x: pack_opt_conv(
                &[
                    format!("{pfx}clean_x_embedder.proj"),
                    format!("{pfx}frame_packer.proj"),
                ],
                &mut stem,
            )?,
            proj_2x: pack_opt_conv(
                &[
                    format!("{pfx}clean_x_embedder.proj_2x"),
                    format!("{pfx}frame_packer.proj_2x"),
                ],
                &mut stem,
            )?,
            proj_4x: pack_opt_conv(
                &[
                    format!("{pfx}clean_x_embedder.proj_4x"),
                    format!("{pfx}frame_packer.proj_4x"),
                ],
                &mut stem,
            )?,
        };

        let final_adaln = pack_linear(
            st,
            &format!("{pfx}final_layer.adaLN_modulation.1"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let final_linear = pack_linear(
            st,
            &format!("{pfx}final_layer.linear"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let patch_vol = patch_size.0 * patch_size.1 * patch_size.2;
        let out_channels = final_linear.out_features / patch_vol.max(1);

        let stem_vec = stem.finish_vec();
        let stem_vmm = upload_host_blob_to_vmm(backend, &stem_vec)?;

        let mut num_double = 0usize;
        while st.contains(&format!(
            "{pfx}double_blocks.{num_double}.img_attn.proj.weight"
        )) || st.contains(&format!(
            "{pfx}double_blocks.{num_double}.img_attn_proj.weight"
        )) || st.contains(&format!(
            "{pfx}double_blocks.{num_double}.img_attn.proj.qweight"
        )) || st.contains(&format!(
            "{pfx}double_blocks.{num_double}.img_attn_proj.qweight"
        )) {
            num_double += 1;
        }
        let mut num_single = 0usize;
        while st.contains(&format!("{pfx}single_blocks.{num_single}.linear1.weight"))
            || st.contains(&format!("{pfx}single_blocks.{num_single}.linear1.qweight"))
        {
            num_single += 1;
        }
        if num_double == 0 {
            bail!("HunyuanVideo checkpoint contains 0 double_blocks");
        }

        let total_blocks = num_double + num_single;
        let mut block_caps = Vec::with_capacity(total_blocks);
        for i in 0..num_double {
            let bp = format!("{pfx}double_blocks.{i}");
            let cap = estimate_linear_any_bytes(
                st,
                &[format!("{bp}.img_mod.lin"), format!("{bp}.img_mod.linear")],
            )? + estimate_linear_any_bytes(
                st,
                &[format!("{bp}.txt_mod.lin"), format!("{bp}.txt_mod.linear")],
            )? + estimate_linear_any_bytes(
                st,
                &[format!("{bp}.img_attn.qkv"), format!("{bp}.img_attn_qkv")],
            )? + estimate_linear_any_bytes(
                st,
                &[format!("{bp}.img_attn.proj"), format!("{bp}.img_attn_proj")],
            )? + estimate_linear_any_bytes(
                st,
                &[format!("{bp}.img_mlp.0"), format!("{bp}.img_mlp.fc1")],
            )? + estimate_linear_any_bytes(
                st,
                &[format!("{bp}.img_mlp.2"), format!("{bp}.img_mlp.fc2")],
            )? + estimate_linear_any_bytes(
                st,
                &[format!("{bp}.txt_attn.qkv"), format!("{bp}.txt_attn_qkv")],
            )? + estimate_linear_any_bytes(
                st,
                &[format!("{bp}.txt_attn.proj"), format!("{bp}.txt_attn_proj")],
            )? + estimate_linear_any_bytes(
                st,
                &[format!("{bp}.txt_mlp.0"), format!("{bp}.txt_mlp.fc1")],
            )? + estimate_linear_any_bytes(
                st,
                &[format!("{bp}.txt_mlp.2"), format!("{bp}.txt_mlp.fc2")],
            )? + (2 << 20);
            block_caps.push(cap);
        }
        for i in 0..num_single {
            let bp = format!("{pfx}single_blocks.{i}");
            let cap = estimate_linear_any_bytes(
                st,
                &[
                    format!("{bp}.modulation.lin"),
                    format!("{bp}.modulation.linear"),
                ],
            )? + estimate_packed_linear_bytes(st, &format!("{bp}.linear1"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{bp}.linear2"), DType::BF16)?
                + (2 << 20);
            block_caps.push(cap);
        }

        let headroom = (1280 << 20).min(backend.vram_budget_bytes() / 3);
        let (blocks, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            headroom,
            |idx, writer: &mut SliceBlobWriter<'_>| {
                if idx < num_double {
                    Ok(HyvBlockSpec::Double(pack_hyv_double_block(
                        st, pfx, idx, writer,
                    )?))
                } else {
                    Ok(HyvBlockSpec::Single(pack_hyv_single_block(
                        st,
                        pfx,
                        idx - num_double,
                        hidden_size,
                        writer,
                    )?))
                }
            },
            |idx| {
                let mut b = BlobBuilder::with_capacity(block_caps[idx]);
                let sp = if idx < num_double {
                    HyvBlockSpec::Double(pack_hyv_double_block(st, pfx, idx, &mut b)?)
                } else {
                    HyvBlockSpec::Single(pack_hyv_single_block(
                        st,
                        pfx,
                        idx - num_double,
                        hidden_size,
                        &mut b,
                    )?)
                };
                Ok((sp, b.finish_vec()))
            },
        )?;

        let mut mlp_dim = hidden_size * 4;
        let mut has_int8 = txt_input_embedder.needs_quant_scratch()
            || final_linear.needs_quant_scratch()
            || final_adaln.needs_quant_scratch();
        let mut hook_targets = Vec::new();
        for (bi, blk) in blocks.iter().enumerate() {
            match blk {
                HyvBlockSpec::Double(db) => {
                    mlp_dim = mlp_dim.max(db.img_mlp_0.out_features);
                    has_int8 |= db.img_qkv.needs_quant_scratch()
                        || db.img_proj.needs_quant_scratch()
                        || db.img_mlp_0.needs_quant_scratch()
                        || db.img_mlp_2.needs_quant_scratch()
                        || db.txt_qkv.needs_quant_scratch()
                        || db.txt_proj.needs_quant_scratch()
                        || db.txt_mlp_0.needs_quant_scratch()
                        || db.txt_mlp_2.needs_quant_scratch();
                    hook_targets.push(LayerTargetDesc::single(
                        format!("double.{bi}.img_qkv"),
                        format!("double_blocks.{bi}.img_attn.qkv"),
                        db.img_qkv.in_features,
                        db.img_qkv.out_features,
                        false,
                    ));
                    hook_targets.push(LayerTargetDesc::single(
                        format!("double.{bi}.img_proj"),
                        format!("double_blocks.{bi}.img_attn.proj"),
                        db.img_proj.in_features,
                        db.img_proj.out_features,
                        false,
                    ));
                }
                HyvBlockSpec::Single(sb) => {
                    mlp_dim = mlp_dim.max(sb.mlp_dim);
                    has_int8 |=
                        sb.linear1.needs_quant_scratch() || sb.linear2.needs_quant_scratch();
                    let si = bi - num_double;
                    hook_targets.push(LayerTargetDesc::single(
                        format!("single.{si}.linear1"),
                        format!("single_blocks.{si}.linear1"),
                        sb.linear1.in_features,
                        sb.linear1.out_features,
                        false,
                    ));
                    hook_targets.push(LayerTargetDesc::single(
                        format!("single.{si}.linear2"),
                        format!("single_blocks.{si}.linear2"),
                        sb.linear2.in_features,
                        sb.linear2.out_features,
                        false,
                    ));
                }
            }
        }

        Ok(Self {
            backend: Arc::clone(backend),
            stem_vmm,
            stem_mirror: None,
            parked: false,
            in_channels,
            out_channels,
            patch_size,
            hidden_size,
            mlp_dim,
            context_in_dim,
            vec_in_dim,
            num_heads,
            head_dim,
            num_double,
            num_single,
            is_v15,
            has_int8,
            img_in,
            time_in,
            time_r_in,
            vector_in,
            guidance_in,
            txt_input_embedder,
            txt_t_embedder,
            txt_c_embedder,
            txt_refiner_blocks,
            byt5_in,
            vision_in,
            cond_type_emb_off,
            framepack_projs,
            final_adaln,
            final_linear,
            blocks,
            streamer,
            hook_targets,
            hook_rt: None,
            window_layers: Vec::new(),
            pe_vmm: None,
            pe_cap: 0,
            scratch_vmm: None,
            scratch_cap: 0,
            active_byt5_f32: None,
            active_byt5_tokens: 0,
            active_framepack: None,
            active_time_r_sigma: None,
            modulated_double_ops: Vec::new(),
        })
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }
    pub fn out_channels(&self) -> usize {
        self.out_channels
    }
    pub fn context_in_dim(&self) -> usize {
        self.context_in_dim
    }
    pub fn vec_in_dim(&self) -> usize {
        self.vec_in_dim
    }
    pub fn patch_size(&self) -> (usize, usize, usize) {
        self.patch_size
    }
    pub fn is_v15(&self) -> bool {
        self.is_v15
    }
    pub fn has_meanflow_time_r(&self) -> bool {
        self.time_r_in.is_some()
    }
    pub fn vision_in_dim(&self) -> Option<usize> {
        self.vision_in.as_ref().map(|v| v.in_dim)
    }
    pub fn byt5_in_dim(&self) -> Option<usize> {
        self.byt5_in.as_ref().map(|v| v.in_dim)
    }
    pub fn total_blocks(&self) -> usize {
        self.num_double + self.num_single
    }
    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_vmm.mapped_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self.pe_vmm.as_ref().map(|v| v.mapped_bytes()).unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.streamer.invalidate_graphs();
        self.hook_rt = AdapterHookRuntime::compile(&self.backend, hooks, &self.hook_targets)?;
        Ok(self
            .hook_rt
            .as_ref()
            .map(|h| h.num_matched_sites())
            .unwrap_or(0))
    }

    pub fn clear_adapter_hooks(&mut self) {
        self.hook_rt = None;
        self.streamer.invalidate_graphs();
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

    pub fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.window_layers = layers;
    }

    pub fn clear_window_plan(&mut self) {
        self.window_layers.clear();
    }

    pub fn set_byt5_embeds(&mut self, embeds: Option<(Arc<Vec<f32>>, usize)>) {
        if let Some((e, s)) = embeds {
            self.active_byt5_f32 = Some(e);
            self.active_byt5_tokens = s;
        } else {
            self.active_byt5_f32 = None;
            self.active_byt5_tokens = 0;
        }
    }

    pub fn set_framepack_input(&mut self, fp: Option<HunyuanFramePackInput>) {
        self.active_framepack = fp;
    }

    pub fn set_time_r_sigma(&mut self, next_sigma: Option<f32>) {
        self.active_time_r_sigma = next_sigma;
    }

    pub fn clear_extra_conditioning(&mut self) {
        self.active_byt5_f32 = None;
        self.active_byt5_tokens = 0;
        self.active_framepack = None;
        self.active_time_r_sigma = None;
        self.modulated_double_ops.clear();
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.streamer.invalidate_graphs();
            self.scratch_vmm = None;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    fn ensure_pe(&mut self, ids: &[f32], total_tok: usize) -> Result<*const f32> {
        let pe = build_comfy_embed_nd_2x2_f32(ids, total_tok, &[16, 56, 56], 256.0);
        let bytes = (pe.len() * 4).max(256);
        if self.pe_cap < bytes || self.pe_vmm.is_none() {
            if self.pe_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.streamer.invalidate_graphs();
            self.pe_vmm = None;
            self.pe_vmm = Some(VmmAllocation::alloc(&self.backend, bytes)?);
            self.pe_cap = bytes;
        }
        let v = self.pe_vmm.as_ref().unwrap();
        v.copy_from_host_async(0, bytemuck::cast_slice(&pe), self.backend.compute_stream())?;
        Ok(v.as_ptr() as *const f32)
    }

    unsafe fn run_mlp_embedder(
        backend: &CudaBackend,
        emb: &HyvMlpEmbedder,
        base: *const c_void,
        in_bf16: *const c_void,
        rows: usize,
        tmp_bf16: *mut c_void,
        out_bf16: *mut c_void,
        lscratch: &LinearScratch,
    ) -> Result<()> {
        exec_linear(
            backend,
            &emb.fc1,
            base,
            in_bf16,
            rows,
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
        dk_silu_bf16(
            tmp_bf16,
            tmp_bf16,
            (rows * emb.fc1.out_features) as i64,
            backend.compute_stream(),
        );
        exec_linear(
            backend,
            &emb.fc2,
            base,
            tmp_bf16,
            rows,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            out_bf16,
            lscratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        in_c_actual: usize,
        timesteps_host: &[f32],
        guidance_val: f32,
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_txt_qwen_or_llama: usize,
        pooled_bf16_dev: *const c_void,
        clip_vision_bf16_dev: *const c_void,
        s_vision: usize,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
        tile_yx_patch_offset: (f32, f32),
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(512 << 20)?;
        }
        let (pt, ph, pw) = self.patch_size;
        let f_p = f_orig.div_ceil(pt);
        let h_p = h_orig.div_ceil(ph);
        let w_p = w_orig.div_ceil(pw);
        let s_vid_target = f_p * h_p * w_p;
        let d = self.hidden_size;
        let rot_pairs = self.head_dim / 2;

        // Compute FramePack optional clean-latent token counts & RoPE ids
        let mut fp_tokens_1x = 0usize;
        let mut fp_tokens_2x = 0usize;
        let mut fp_tokens_4x = 0usize;
        let mut fp_grid_1x = (0, 0, 0);
        let mut fp_grid_2x = (0, 0, 0);
        let mut fp_grid_4x = (0, 0, 0);
        if let Some(ref fp) = self.active_framepack {
            if fp.clean_1x_f32.is_some() {
                let (tf, th, tw) = fp.clean_1x_fhw;
                fp_grid_1x = (tf.div_ceil(pt), th.div_ceil(ph), tw.div_ceil(pw));
                fp_tokens_1x = fp_grid_1x.0 * fp_grid_1x.1 * fp_grid_1x.2;
            }
            if fp.clean_2x_f32.is_some() {
                let (tf, th, tw) = fp.clean_2x_fhw;
                fp_grid_2x = (
                    tf.div_ceil(2 * pt),
                    th.div_ceil(2 * ph),
                    tw.div_ceil(2 * pw),
                );
                fp_tokens_2x = fp_grid_2x.0 * fp_grid_2x.1 * fp_grid_2x.2;
            }
            if fp.clean_4x_f32.is_some() {
                let (tf, th, tw) = fp.clean_4x_fhw;
                fp_grid_4x = (
                    tf.div_ceil(4 * pt),
                    th.div_ceil(4 * ph),
                    tw.div_ceil(4 * pw),
                );
                fp_tokens_4x = fp_grid_4x.0 * fp_grid_4x.1 * fp_grid_4x.2;
            }
        }
        let s_fp = fp_tokens_1x + fp_tokens_2x + fp_tokens_4x;
        let s_img = s_vid_target + s_fp;

        let s_byt5 = if self.byt5_in.is_some() && self.active_byt5_f32.is_some() {
            self.active_byt5_tokens
        } else {
            0
        };
        let s_vis = if self.vision_in.is_some() && !clip_vision_bf16_dev.is_null() {
            s_vision
        } else {
            0
        };
        let s_txt_total = s_vis + s_byt5 + s_txt_qwen_or_llama;
        let s_joint = s_txt_total + s_img;

        // Build 3D EmbedND ids: `[txt_ids (zeros) | target_img_ids | framepack_ids]`
        let mut ids = Vec::with_capacity(s_joint * 3);
        ids.resize(s_txt_total * 3, 0.0f32);
        for ft in 0..f_p {
            for hp in 0..h_p {
                for wp in 0..w_p {
                    ids.push(ft as f32);
                    ids.push(tile_yx_patch_offset.0 + (hp as f32));
                    ids.push(tile_yx_patch_offset.1 + (wp as f32));
                }
            }
        }
        let mut push_fp_ids = |grid: (usize, usize, usize), t_start: i32, stride_s: f32| {
            for ft in 0..grid.0 {
                for hp in 0..grid.1 {
                    for wp in 0..grid.2 {
                        ids.push((t_start + (ft as i32)) as f32);
                        ids.push((hp as f32) * stride_s);
                        ids.push((wp as f32) * stride_s);
                    }
                }
            }
        };
        if fp_tokens_1x > 0 {
            push_fp_ids(fp_grid_1x, -(fp_grid_1x.0 as i32), 1.0);
        }
        if fp_tokens_2x > 0 {
            push_fp_ids(fp_grid_2x, -3, 2.0);
        }
        if fp_tokens_4x > 0 {
            push_fp_ids(fp_grid_4x, -19, 4.0);
        }
        let pe_ptr = self.ensure_pe(&ids, s_joint)?;

        let align = |v: usize| (v + 255) & !255;
        let max_rows = (b * s_joint)
            .max(b * s_img)
            .max(b * s_txt_total.max(1))
            .max(16);
        let max_patch_feat = self.img_in.in_features.max(self.out_channels * 4 * 8 * 8);
        let lin1_dim = 3 * d + self.mlp_dim;

        let mut cur = 0usize;
        let off_pad_x = cur;
        cur += if in_c_actual < self.in_channels {
            align(b * self.in_channels * f_orig * h_orig * w_orig * 2)
        } else {
            0
        };
        let off_patch_in = cur;
        cur += align(b * s_img.max(1) * max_patch_feat * 2);
        let off_img = cur;
        cur += align(b * s_img.max(1) * d * 2);
        let off_txt = cur;
        cur += align(b * s_txt_total.max(1) * d * 2);
        let off_joint = cur;
        cur += align(b * s_joint.max(1) * d * 2);
        let off_vec = cur;
        cur += align(b * d * 2);
        let off_vec_silu = cur;
        cur += align(b * d * 2);
        let off_img_mod = cur;
        cur += align(b * 6 * d * 2);
        let off_txt_mod = cur;
        cur += align(b * 6 * d * 2);
        let off_norm_a = cur;
        cur += align(max_rows * d.max(self.context_in_dim).max(1472) * 2);
        let off_norm_b = cur;
        cur += align(max_rows * d * 2);
        let off_img_qkv = cur;
        cur += align(max_rows * lin1_dim * 2);
        let off_txt_qkv = cur;
        cur += align(b * s_txt_total.max(1) * (3 * d).max(self.mlp_dim) * 2);
        let off_jq = cur;
        cur += align(b * s_joint.max(1) * d * 2);
        let off_jk = cur;
        cur += align(b * s_joint.max(1) * d * 2);
        let off_jv = cur;
        cur += align(b * s_joint.max(1) * d * 2);
        let off_jout = cur;
        cur += align(b * s_joint.max(1) * (d + self.mlp_dim) * 2);
        let off_misc = cur;
        cur += align(b * 16 * d.max(self.context_in_dim) * 2);

        let max_k = (d + self.mlp_dim)
            .max(self.context_in_dim)
            .max(max_patch_feat);
        let max_n = lin1_dim.max(6 * d);
        let off_qi8 = cur;
        cur += if self.has_int8 {
            align(max_rows * max_k + 4096)
        } else {
            4096
        };
        let off_rsc = cur;
        cur += if self.has_int8 {
            align(max_rows * 4 + 4096)
        } else {
            4096
        };
        let off_ci32 = cur;
        cur += if self.has_int8 {
            align((max_rows * max_n * 4).max(32 << 20))
        } else {
            4096
        };
        let off_act = cur;
        cur += align(max_rows * max_k * 2 + 4096);

        let s_base = self.ensure_scratch(cur)?;
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_qi8) as *mut i8,
            row_scales: s_base.add(off_rsc) as *mut f32,
            c_i32: s_base.add(off_ci32) as *mut i32,
            act_buf: s_base.add(off_act) as *mut c_void,
        };
        let stream = self.backend.compute_stream();
        let stem_ptr = self.stem_vmm.as_ptr();
        let stem_u8 = stem_ptr as *const u8;

        // 1. Patchify input video (zero-padding extra conditioning channels on 65-ch 1.5 T2V/I2V or 98-ch 1.5 SR / 33-ch 1.0 I2V if raw noisy latent was passed)
        let (eff_x_ptr, eff_x_code) = if in_c_actual == self.in_channels {
            let code = match x_dtype {
                DType::BF16 => 1,
                DType::F16 => 2,
                _ => 0,
            };
            (x_dev, code)
        } else if in_c_actual < self.in_channels {
            let fhw = f_orig * h_orig * w_orig;
            let pad_ptr = s_base.add(off_pad_x);
            std::ptr::drop_in_place(&mut ());
            // Zero the entire `[b, in_channels, F, H, W]` BF16 buffer, then copy `in_c_actual` noisy channels (and set ch 97 = 1.0 on 98-ch 1.5 SR)
            let zero_vec = vec![0u8; b * self.in_channels * fhw * 2];
            self.scratch_vmm
                .as_ref()
                .unwrap()
                .copy_from_host_async(off_pad_x, &zero_vec, stream)?;
            // Cast/copy `x_dev` into `off_norm_a` as BF16 `[b * in_c_actual, fhw]`
            match x_dtype {
                DType::BF16 => {
                    dinkster_hal::d2d_copy_async(
                        s_base.add(off_norm_a) as *mut c_void,
                        x_dev,
                        b * in_c_actual * fhw * 2,
                        stream,
                    )?;
                }
                DType::F16 => {
                    dinkster_kernels::dk_cast_f16_to_bf16(
                        x_dev,
                        s_base.add(off_norm_a) as *mut c_void,
                        (b * in_c_actual * fhw) as i64,
                        stream,
                    );
                }
                _ => {
                    dinkster_kernels::dk_cast_f32_to_bf16(
                        x_dev as *const f32,
                        s_base.add(off_norm_a) as *mut c_void,
                        (b * in_c_actual * fhw) as i64,
                        stream,
                    );
                }
            }
            for bi in 0..b {
                dinkster_hal::d2d_copy_async(
                    pad_ptr.add(bi * self.in_channels * fhw * 2) as *mut c_void,
                    s_base.add(off_norm_a + bi * in_c_actual * fhw * 2) as *const c_void,
                    in_c_actual * fhw * 2,
                    stream,
                )?;
                if self.in_channels == 98 {
                    let ones = vec![bf16::from_f32(1.0); fhw];
                    self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                        off_pad_x + (bi * 98 + 97) * fhw * 2,
                        bytemuck::cast_slice(&ones),
                        stream,
                    )?;
                }
            }
            (pad_ptr as *const c_void, 1)
        } else {
            bail!(
                "HunyuanVideoEngine expected {} input channels, got {}",
                self.in_channels,
                in_c_actual
            );
        };

        dk_patchify_3d_to_bf16(
            eff_x_ptr,
            s_base.add(off_patch_in) as *mut c_void,
            b as i32,
            self.in_channels as i32,
            f_orig as i32,
            h_orig as i32,
            w_orig as i32,
            pt as i32,
            ph as i32,
            pw as i32,
            eff_x_code,
            stream,
        );
        // Project into `off_norm_a`, then scatter per-batch into `[b, s_img, d]` (`off_img`) when `s_fp > 0`
        let img_dst_initial = if s_fp == 0 {
            s_base.add(off_img) as *mut c_void
        } else {
            s_base.add(off_norm_a) as *mut c_void
        };
        exec_linear(
            &self.backend,
            &self.img_in,
            stem_ptr,
            s_base.add(off_patch_in) as *const c_void,
            b * s_vid_target,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            img_dst_initial,
            &lscratch,
        )?;
        if s_fp > 0 {
            dk_copy_2d_strided_bf16(
                s_base.add(off_norm_a) as *const c_void,
                (s_vid_target * d) as i64,
                d as i64,
                s_base.add(off_img) as *mut c_void,
                (s_img * d) as i64,
                d as i64,
                b as i32,
                s_vid_target as i32,
                d as i32,
                stream,
            );
            // Append FramePack 1x / 2x / 4x clean latent embeddings
            if let Some(fp) = self.active_framepack.clone() {
                let mut tok_cursor = s_vid_target;
                let stages = [
                    (
                        fp.clean_1x_f32.as_ref(),
                        fp.clean_1x_fhw,
                        (pt, ph, pw),
                        fp_tokens_1x,
                        self.framepack_projs.proj_1x.as_ref(),
                        1usize,
                    ),
                    (
                        fp.clean_2x_f32.as_ref(),
                        fp.clean_2x_fhw,
                        (2 * pt, 2 * ph, 2 * pw),
                        fp_tokens_2x,
                        self.framepack_projs.proj_2x.as_ref(),
                        2usize,
                    ),
                    (
                        fp.clean_4x_f32.as_ref(),
                        fp.clean_4x_fhw,
                        (4 * pt, 4 * ph, 4 * pw),
                        fp_tokens_4x,
                        self.framepack_projs.proj_4x.as_ref(),
                        4usize,
                    ),
                ];
                for (lat_opt, (cf, ch, cw), (kpt, kph, kpw), n_tok, proj_opt, scale_ds) in stages {
                    if let Some(lat) = lat_opt {
                        if n_tok == 0 {
                            continue;
                        }
                        if let Some(proj_sp) = proj_opt {
                            let c_fp = proj_sp.in_features / (kpt * kph * kpw);
                            let bf: Vec<bf16> = lat.iter().map(|&v| bf16::from_f32(v)).collect();
                            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                                off_norm_b,
                                bytemuck::cast_slice(&bf),
                                stream,
                            )?;
                            dk_patchify_3d_to_bf16(
                                s_base.add(off_norm_b) as *const c_void,
                                s_base.add(off_patch_in) as *mut c_void,
                                1,
                                c_fp as i32,
                                cf as i32,
                                ch as i32,
                                cw as i32,
                                kpt as i32,
                                kph as i32,
                                kpw as i32,
                                1,
                                stream,
                            );
                            exec_linear(
                                &self.backend,
                                proj_sp,
                                stem_ptr,
                                s_base.add(off_patch_in) as *const c_void,
                                n_tok,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                1e-6,
                                EpilogueMode::None,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null(),
                                s_base.add(off_norm_a) as *mut c_void,
                                &lscratch,
                            )?;
                        } else {
                            // Zero-shot FramePack pyramid via 3D average-downsample + `img_in` projection
                            let df = cf.div_ceil(scale_ds);
                            let dh = ch.div_ceil(scale_ds);
                            let dw = cw.div_ceil(scale_ds);
                            let c_lat = self.out_channels;
                            let mut pooled =
                                vec![bf16::from_f32(0.0); self.in_channels * df * dh * dw];
                            for ci in 0..c_lat.min(lat.len() / (cf * ch * cw).max(1)) {
                                for ti in 0..df {
                                    for yi in 0..dh {
                                        for xi in 0..dw {
                                            let mut acc = 0.0f32;
                                            let mut cnt = 0usize;
                                            for dt in 0..scale_ds {
                                                for dy in 0..scale_ds {
                                                    for dx in 0..scale_ds {
                                                        let st_t = (ti * scale_ds + dt).min(cf - 1);
                                                        let st_y = (yi * scale_ds + dy).min(ch - 1);
                                                        let st_x = (xi * scale_ds + dx).min(cw - 1);
                                                        acc += lat[((ci * cf + st_t) * ch + st_y)
                                                            * cw
                                                            + st_x];
                                                        cnt += 1;
                                                    }
                                                }
                                            }
                                            pooled[((ci * df + ti) * dh + yi) * dw + xi] =
                                                bf16::from_f32(acc / (cnt.max(1) as f32));
                                        }
                                    }
                                }
                            }
                            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                                off_norm_b,
                                bytemuck::cast_slice(&pooled),
                                stream,
                            )?;
                            dk_patchify_3d_to_bf16(
                                s_base.add(off_norm_b) as *const c_void,
                                s_base.add(off_patch_in) as *mut c_void,
                                1,
                                self.in_channels as i32,
                                df as i32,
                                dh as i32,
                                dw as i32,
                                pt as i32,
                                ph as i32,
                                pw as i32,
                                1,
                                stream,
                            );
                            exec_linear(
                                &self.backend,
                                &self.img_in,
                                stem_ptr,
                                s_base.add(off_patch_in) as *const c_void,
                                n_tok,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                1e-6,
                                EpilogueMode::None,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null(),
                                s_base.add(off_norm_a) as *mut c_void,
                                &lscratch,
                            )?;
                        }
                        dk_copy_2d_strided_bf16(
                            s_base.add(off_norm_a) as *const c_void,
                            0,
                            d as i64,
                            s_base.add(off_img + tok_cursor * d * 2) as *mut c_void,
                            (s_img * d) as i64,
                            d as i64,
                            b as i32,
                            n_tok as i32,
                            d as i32,
                            stream,
                        );
                        tok_cursor += n_tok;
                    }
                }
            }
        }

        // 2. Timestep + optional `time_r_in` (1.5 SR MeanFlow) + `vector_in` + `guidance_in` -> `vec` `[b, d]`
        let mut t_b = Vec::with_capacity(b);
        for bi in 0..b {
            let raw = timesteps_host[bi.min(timesteps_host.len() - 1)];
            t_b.push(if raw <= 1.0001 { raw * 1000.0 } else { raw });
        }
        let t_sin = build_flux_timestep_embedding_bf16(&t_b, 256, 1.0);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_misc,
            bytemuck::cast_slice(&t_sin),
            stream,
        )?;
        Self::run_mlp_embedder(
            &self.backend,
            &self.time_in,
            stem_ptr,
            s_base.add(off_misc) as *const c_void,
            b,
            s_base.add(off_norm_a) as *mut c_void,
            s_base.add(off_vec) as *mut c_void,
            &lscratch,
        )?;
        if let Some(ref tr) = self.time_r_in {
            let r_sig = self.active_time_r_sigma.unwrap_or(0.0);
            let r_t = if r_sig <= 1.0001 {
                r_sig * 1000.0
            } else {
                r_sig
            };
            let r_sin = build_flux_timestep_embedding_bf16(&vec![r_t; b], 256, 1.0);
            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                off_misc + align(b * 256 * 2),
                bytemuck::cast_slice(&r_sin),
                stream,
            )?;
            Self::run_mlp_embedder(
                &self.backend,
                tr,
                stem_ptr,
                s_base.add(off_misc + align(b * 256 * 2)) as *const c_void,
                b,
                s_base.add(off_norm_a) as *mut c_void,
                s_base.add(off_norm_b) as *mut c_void,
                &lscratch,
            )?;
            dk_add_inplace_bf16(
                s_base.add(off_vec) as *mut c_void,
                s_base.add(off_norm_b) as *const c_void,
                (b * d) as i64,
                stream,
            );
        }
        if let Some(ref vin) = self.vector_in {
            let p_ptr = if !pooled_bf16_dev.is_null() {
                if b_ctx == b {
                    pooled_bf16_dev
                } else {
                    dk_copy_2d_strided_bf16(
                        pooled_bf16_dev,
                        0,
                        self.vec_in_dim as i64,
                        s_base.add(off_norm_b) as *mut c_void,
                        self.vec_in_dim as i64,
                        self.vec_in_dim as i64,
                        b as i32,
                        1,
                        self.vec_in_dim as i32,
                        stream,
                    );
                    s_base.add(off_norm_b) as *const c_void
                }
            } else {
                let z = vec![bf16::from_f32(0.0); b * self.vec_in_dim];
                self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                    off_norm_b,
                    bytemuck::cast_slice(&z),
                    stream,
                )?;
                s_base.add(off_norm_b) as *const c_void
            };
            Self::run_mlp_embedder(
                &self.backend,
                vin,
                stem_ptr,
                p_ptr,
                b,
                s_base.add(off_norm_a) as *mut c_void,
                s_base.add(off_vec_silu) as *mut c_void,
                &lscratch,
            )?;
            dk_add_inplace_bf16(
                s_base.add(off_vec) as *mut c_void,
                s_base.add(off_vec_silu) as *const c_void,
                (b * d) as i64,
                stream,
            );
        }
        if let Some(ref gin) = self.guidance_in {
            let g_sin = build_flux_timestep_embedding_bf16(&vec![guidance_val; b], 256, 1000.0);
            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                off_misc + 2 * align(b * 256 * 2),
                bytemuck::cast_slice(&g_sin),
                stream,
            )?;
            Self::run_mlp_embedder(
                &self.backend,
                gin,
                stem_ptr,
                s_base.add(off_misc + 2 * align(b * 256 * 2)) as *const c_void,
                b,
                s_base.add(off_norm_a) as *mut c_void,
                s_base.add(off_vec_silu) as *mut c_void,
                &lscratch,
            )?;
            dk_add_inplace_bf16(
                s_base.add(off_vec) as *mut c_void,
                s_base.add(off_vec_silu) as *const c_void,
                (b * d) as i64,
                stream,
            );
        }
        dk_silu_bf16(
            s_base.add(off_vec) as *const c_void,
            s_base.add(off_vec_silu) as *mut c_void,
            (b * d) as i64,
            stream,
        );

        // 3. `txt_in` (`TokenRefiner` 2 blocks + optional `byt5_in` + `vision_in` + `cond_type_embedding`)
        let s_q = s_txt_qwen_or_llama;
        if s_q > 0 {
            let ctx_in = if b_ctx == b {
                context_bf16_dev
            } else {
                dk_copy_2d_strided_bf16(
                    context_bf16_dev,
                    0,
                    self.context_in_dim as i64,
                    s_base.add(off_norm_a) as *mut c_void,
                    (s_q * self.context_in_dim) as i64,
                    self.context_in_dim as i64,
                    b as i32,
                    s_q as i32,
                    self.context_in_dim as i32,
                    stream,
                );
                s_base.add(off_norm_a) as *const c_void
            };
            // Compute mean-pooled raw `ctx_in` `[b, context_in_dim]` on host/device:
            // download `[b_ctx, s_q, context_in_dim]` once or reduce via uniform 1/s_q vector GEMV.
            let ones_avg = vec![bf16::from_f32(1.0 / (s_q as f32)); s_q];
            let avg_off = off_misc + 3 * align(b * 256 * 2);
            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                avg_off,
                bytemuck::cast_slice(&ones_avg),
                stream,
            )?;
            for bi in 0..b {
                // `ctx_mean[bi] [1, context_in_dim] = avg [1, s_q] @ ctx_in[bi] [s_q, context_in_dim]`
                // `ctx_in[bi]` is row-major `[s_q, context_in_dim]`, which is col-major `[context_in_dim, s_q]`;
                // `exec_linear` expects `[out, in]`, so transpose `ctx_in[bi]` to `[context_in_dim, s_q]` via `dk_transpose_to_bf16`!
                dinkster_kernels::dk_transpose_to_bf16(
                    (ctx_in as *const u8).add(bi * s_q * self.context_in_dim * 2) as *const c_void,
                    s_base.add(off_img_qkv) as *mut c_void,
                    s_q as i64,
                    self.context_in_dim as i64,
                    1,
                    stream,
                );
                let mean_sp = LinearSpec {
                    out_features: self.context_in_dim,
                    in_features: s_q,
                    encoding: LinearEncoding::Dense {
                        dtype: DType::BF16,
                        w_off: 0,
                        bias_off: None,
                    },
                };
                exec_linear(
                    &self.backend,
                    &mean_sp,
                    s_base.add(off_img_qkv) as *const c_void,
                    s_base.add(avg_off) as *const c_void,
                    1,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_txt_mod + bi * self.context_in_dim * 2) as *mut c_void,
                    &lscratch,
                )?;
            }

            // `c_ref = txt_t_embedder(t_sin) + txt_c_embedder(ctx_mean)` -> `off_img_mod [b, d]`
            Self::run_mlp_embedder(
                &self.backend,
                &self.txt_t_embedder,
                stem_ptr,
                s_base.add(off_misc) as *const c_void,
                b,
                s_base.add(off_norm_b) as *mut c_void,
                s_base.add(off_img_mod) as *mut c_void,
                &lscratch,
            )?;
            Self::run_mlp_embedder(
                &self.backend,
                &self.txt_c_embedder,
                stem_ptr,
                s_base.add(off_txt_mod) as *const c_void,
                b,
                s_base.add(off_norm_b) as *mut c_void,
                s_base.add(off_jq) as *mut c_void,
                &lscratch,
            )?;
            dk_add_inplace_bf16(
                s_base.add(off_img_mod) as *mut c_void,
                s_base.add(off_jq) as *const c_void,
                (b * d) as i64,
                stream,
            );
            dk_silu_bf16(
                s_base.add(off_img_mod) as *const c_void,
                s_base.add(off_img_mod) as *mut c_void,
                (b * d) as i64,
                stream,
            );

            // Project `txt_q = txt_input_embedder(ctx_in)` into `off_jk [b, s_q, d]`
            exec_linear(
                &self.backend,
                &self.txt_input_embedder,
                stem_ptr,
                ctx_in,
                b * s_q,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                s_base.add(off_jk) as *mut c_void,
                &lscratch,
            )?;

            for rblk in &self.txt_refiner_blocks {
                // `gates = adaln(silu(c_ref))` -> `[b, 2 * d]` (`gate_msa`, `gate_mlp`)
                exec_linear(
                    &self.backend,
                    &rblk.adaln,
                    stem_ptr,
                    s_base.add(off_img_mod) as *const c_void,
                    b,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_txt_mod) as *mut c_void,
                    &lscratch,
                )?;
                dk_layer_norm_bf16(
                    s_base.add(off_jk) as *const c_void,
                    stem_u8.add(rblk.norm1_w_off) as *const c_void,
                    stem_u8.add(rblk.norm1_b_off) as *const c_void,
                    s_base.add(off_norm_b) as *mut c_void,
                    (b * s_q) as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &rblk.qkv,
                    stem_ptr,
                    s_base.add(off_norm_b) as *const c_void,
                    b * s_q,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_txt_qkv) as *mut c_void,
                    &lscratch,
                )?;
                let qkv_s = 3 * d;
                let qkv_b = s_q * qkv_s;
                flash_attn_bf16_checked(
                    s_base.add(off_txt_qkv) as *const c_void,
                    qkv_b,
                    qkv_s,
                    s_base.add(off_txt_qkv + d * 2) as *const c_void,
                    qkv_b,
                    qkv_s,
                    s_base.add(off_txt_qkv + 2 * d * 2) as *const c_void,
                    qkv_b,
                    qkv_s,
                    s_base.add(off_jq) as *mut c_void,
                    b,
                    s_q,
                    s_q,
                    self.num_heads,
                    self.num_heads,
                    self.head_dim,
                    false,
                    stream,
                )?;
                exec_linear(
                    &self.backend,
                    &rblk.proj,
                    stem_ptr,
                    s_base.add(off_jq) as *const c_void,
                    b * s_q,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_norm_b) as *mut c_void,
                    &lscratch,
                )?;
                dk_gated_residual_adaln_bf16(
                    s_base.add(off_jk) as *mut c_void,
                    s_base.add(off_norm_b) as *const c_void,
                    (s_q * d) as i64,
                    d as i64,
                    s_base.add(off_txt_mod) as *const c_void,
                    (2 * d) as i64,
                    0,
                    std::ptr::null(),
                    1,
                    b as i32,
                    s_q as i32,
                    d as i32,
                    stream,
                );

                dk_layer_norm_bf16(
                    s_base.add(off_jk) as *const c_void,
                    stem_u8.add(rblk.norm2_w_off) as *const c_void,
                    stem_u8.add(rblk.norm2_b_off) as *const c_void,
                    s_base.add(off_norm_b) as *mut c_void,
                    (b * s_q) as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &rblk.mlp_0,
                    stem_ptr,
                    s_base.add(off_norm_b) as *const c_void,
                    b * s_q,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_txt_qkv) as *mut c_void,
                    &lscratch,
                )?;
                dk_silu_bf16(
                    s_base.add(off_txt_qkv) as *const c_void,
                    s_base.add(off_txt_qkv) as *mut c_void,
                    (b * s_q * rblk.mlp_0.out_features) as i64,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &rblk.mlp_2,
                    stem_ptr,
                    s_base.add(off_txt_qkv) as *const c_void,
                    b * s_q,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_norm_b) as *mut c_void,
                    &lscratch,
                )?;
                dk_gated_residual_adaln_bf16(
                    s_base.add(off_jk) as *mut c_void,
                    s_base.add(off_norm_b) as *const c_void,
                    (s_q * d) as i64,
                    d as i64,
                    s_base.add(off_txt_mod + d * 2) as *const c_void,
                    (2 * d) as i64,
                    0,
                    std::ptr::null(),
                    1,
                    b as i32,
                    s_q as i32,
                    d as i32,
                    stream,
                );
            }
            if let Some(cte_off) = self.cond_type_emb_off {
                // Add `cond_type_embedding[0]` across `[b * s_q, d]`
                dk_copy_2d_strided_bf16(
                    stem_u8.add(cte_off) as *const c_void,
                    0,
                    0,
                    s_base.add(off_norm_b) as *mut c_void,
                    (s_q * d) as i64,
                    d as i64,
                    b as i32,
                    s_q as i32,
                    d as i32,
                    stream,
                );
                dk_add_inplace_bf16(
                    s_base.add(off_jk) as *mut c_void,
                    s_base.add(off_norm_b) as *const c_void,
                    (b * s_q * d) as i64,
                    stream,
                );
            }
            // Scatter `txt_q` into `[s_vis + s_byt5 .. s_txt_total]` of `off_txt`
            dk_copy_2d_strided_bf16(
                s_base.add(off_jk) as *const c_void,
                (s_q * d) as i64,
                d as i64,
                s_base.add(off_txt + (s_vis + s_byt5) * d * 2) as *mut c_void,
                (s_txt_total * d) as i64,
                d as i64,
                b as i32,
                s_q as i32,
                d as i32,
                stream,
            );
        }

        if s_byt5 > 0 {
            if let (Some(ref bt), Some(ref raw_f32)) = (&self.byt5_in, &self.active_byt5_f32) {
                let bf: Vec<bf16> = raw_f32.iter().map(|&v| bf16::from_f32(v)).collect();
                self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                    off_norm_a,
                    bytemuck::cast_slice(&bf),
                    stream,
                )?;
                let b_bt = (bf.len() / (s_byt5 * bt.in_dim).max(1)).max(1);
                dk_layer_norm_bf16(
                    s_base.add(off_norm_a) as *const c_void,
                    stem_u8.add(bt.ln_w_off) as *const c_void,
                    stem_u8.add(bt.ln_b_off) as *const c_void,
                    s_base.add(off_norm_a) as *mut c_void,
                    (b_bt * s_byt5) as i64,
                    bt.in_dim as i64,
                    1e-6,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &bt.fc1,
                    stem_ptr,
                    s_base.add(off_norm_a) as *const c_void,
                    b_bt * s_byt5,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_norm_b) as *mut c_void,
                    &lscratch,
                )?;
                dk_gelu_exact_bf16(
                    s_base.add(off_norm_b) as *const c_void,
                    s_base.add(off_norm_b) as *mut c_void,
                    (b_bt * s_byt5 * d) as i64,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &bt.fc2,
                    stem_ptr,
                    s_base.add(off_norm_b) as *const c_void,
                    b_bt * s_byt5,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_jq) as *mut c_void,
                    &lscratch,
                )?;
                dk_gelu_exact_bf16(
                    s_base.add(off_jq) as *const c_void,
                    s_base.add(off_jq) as *mut c_void,
                    (b_bt * s_byt5 * d) as i64,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &bt.fc3,
                    stem_ptr,
                    s_base.add(off_jq) as *const c_void,
                    b_bt * s_byt5,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_norm_b) as *mut c_void,
                    &lscratch,
                )?;
                if let Some(cte_off) = self.cond_type_emb_off {
                    dk_copy_2d_strided_bf16(
                        stem_u8.add(cte_off + d * 2) as *const c_void,
                        0,
                        0,
                        s_base.add(off_jq) as *mut c_void,
                        (s_byt5 * d) as i64,
                        d as i64,
                        b_bt as i32,
                        s_byt5 as i32,
                        d as i32,
                        stream,
                    );
                    dk_add_inplace_bf16(
                        s_base.add(off_norm_b) as *mut c_void,
                        s_base.add(off_jq) as *const c_void,
                        (b_bt * s_byt5 * d) as i64,
                        stream,
                    );
                }
                dk_copy_2d_strided_bf16(
                    s_base.add(off_norm_b) as *const c_void,
                    if b_bt == b { (s_byt5 * d) as i64 } else { 0 },
                    d as i64,
                    s_base.add(off_txt + s_vis * d * 2) as *mut c_void,
                    (s_txt_total * d) as i64,
                    d as i64,
                    b as i32,
                    s_byt5 as i32,
                    d as i32,
                    stream,
                );
            }
        }

        if s_vis > 0 {
            if let Some(ref vis) = self.vision_in {
                dk_layer_norm_bf16(
                    clip_vision_bf16_dev,
                    stem_u8.add(vis.ln_in_w_off) as *const c_void,
                    stem_u8.add(vis.ln_in_b_off) as *const c_void,
                    s_base.add(off_norm_a) as *mut c_void,
                    (b_ctx * s_vis) as i64,
                    vis.in_dim as i64,
                    1e-6,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &vis.fc1,
                    stem_ptr,
                    s_base.add(off_norm_a) as *const c_void,
                    b_ctx * s_vis,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_norm_b) as *mut c_void,
                    &lscratch,
                )?;
                dk_gelu_exact_bf16(
                    s_base.add(off_norm_b) as *const c_void,
                    s_base.add(off_norm_b) as *mut c_void,
                    (b_ctx * s_vis * vis.fc1.out_features) as i64,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &vis.fc2,
                    stem_ptr,
                    s_base.add(off_norm_b) as *const c_void,
                    b_ctx * s_vis,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_jq) as *mut c_void,
                    &lscratch,
                )?;
                dk_layer_norm_bf16(
                    s_base.add(off_jq) as *const c_void,
                    stem_u8.add(vis.ln_out_w_off) as *const c_void,
                    stem_u8.add(vis.ln_out_b_off) as *const c_void,
                    s_base.add(off_norm_b) as *mut c_void,
                    (b_ctx * s_vis) as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
                if let Some(cte_off) = self.cond_type_emb_off {
                    dk_copy_2d_strided_bf16(
                        stem_u8.add(cte_off + 2 * d * 2) as *const c_void,
                        0,
                        0,
                        s_base.add(off_jq) as *mut c_void,
                        (s_vis * d) as i64,
                        d as i64,
                        b_ctx as i32,
                        s_vis as i32,
                        d as i32,
                        stream,
                    );
                    dk_add_inplace_bf16(
                        s_base.add(off_norm_b) as *mut c_void,
                        s_base.add(off_jq) as *const c_void,
                        (b_ctx * s_vis * d) as i64,
                        stream,
                    );
                }
                dk_copy_2d_strided_bf16(
                    s_base.add(off_norm_b) as *const c_void,
                    if b_ctx == b { (s_vis * d) as i64 } else { 0 },
                    d as i64,
                    s_base.add(off_txt) as *mut c_void,
                    (s_txt_total * d) as i64,
                    d as i64,
                    b as i32,
                    s_vis as i32,
                    d as i32,
                    stream,
                );
            }
        }

        // 4. Stream all `num_double` + `num_single` blocks via `BlockStreamer`
        let blocks_ref = &self.blocks;
        let num_double = self.num_double;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let pe_txt = pe_ptr;
        let pe_img = pe_ptr.add(s_txt_total * rot_pairs * 4);

        let img_ptr = s_base.add(off_img) as *mut c_void;
        let txt_ptr = s_base.add(off_txt) as *mut c_void;
        let joint_ptr = s_base.add(off_joint) as *mut c_void;
        let vec_silu_ptr = s_base.add(off_vec_silu) as *const c_void;
        let imod_ptr = s_base.add(off_img_mod);
        let tmod_ptr = s_base.add(off_txt_mod);
        let norm_a_ptr = s_base.add(off_norm_a) as *mut c_void;
        let norm_b_ptr = s_base.add(off_norm_b) as *mut c_void;
        let iqkv_ptr = s_base.add(off_img_qkv);
        let tqkv_ptr = s_base.add(off_txt_qkv);
        let jq_ptr = s_base.add(off_jq) as *mut c_void;
        let jk_ptr = s_base.add(off_jk) as *mut c_void;
        let jv_ptr = s_base.add(off_jv) as *mut c_void;
        let jout_ptr = s_base.add(off_jout);

        self.streamer.run_all(None, |bi, blk_ptr, be| {
            let b_stream = be.compute_stream();
            let blk_u8 = blk_ptr as *const u8;
            match &blocks_ref[bi] {
                HyvBlockSpec::Double(db) => {
                    exec_linear(
                        be,
                        &db.img_mod,
                        blk_ptr,
                        vec_silu_ptr,
                        b,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        imod_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    exec_linear(
                        be,
                        &db.txt_mod,
                        blk_ptr,
                        vec_silu_ptr,
                        b,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        tmod_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    dk_layernorm_adaln_bf16(
                        img_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        imod_ptr as *const c_void,
                        (6 * d) as i64,
                        0,
                        imod_ptr.add(d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_a_ptr,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        1e-6,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &db.img_qkv,
                        blk_ptr,
                        norm_a_ptr,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        iqkv_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    dk_layernorm_adaln_bf16(
                        txt_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        tmod_ptr as *const c_void,
                        (6 * d) as i64,
                        0,
                        tmod_ptr.add(d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_b_ptr,
                        b as i32,
                        s_txt_total as i32,
                        d as i32,
                        1e-6,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &db.txt_qkv,
                        blk_ptr,
                        norm_b_ptr,
                        b * s_txt_total,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        tqkv_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(
                        tqkv_ptr as *const c_void,
                        (s_txt_total * 3 * d) as i64,
                        (3 * d) as i64,
                        blk_u8.add(db.txt_q_norm_off) as *const c_void,
                        blk_u8.add(db.txt_k_norm_off) as *const c_void,
                        pe_txt,
                        iqkv_ptr as *const c_void,
                        (s_img * 3 * d) as i64,
                        (3 * d) as i64,
                        blk_u8.add(db.img_q_norm_off) as *const c_void,
                        blk_u8.add(db.img_k_norm_off) as *const c_void,
                        pe_img,
                        1,
                        rot_pairs as i32,
                        jq_ptr,
                        jk_ptr,
                        jv_ptr,
                        (s_joint * d) as i64,
                        b as i32,
                        s_txt_total as i32,
                        s_img as i32,
                        num_heads as i32,
                        head_dim as i32,
                        f32::EPSILON,
                        b_stream,
                    );
                    flash_attn_bf16_pag_aware(
                        jq_ptr,
                        s_joint * d,
                        d,
                        jk_ptr,
                        s_joint * d,
                        d,
                        jv_ptr,
                        s_joint * d,
                        d,
                        jout_ptr as *mut c_void,
                        b,
                        s_joint,
                        s_joint,
                        num_heads,
                        num_heads,
                        head_dim,
                        false,
                        b_stream,
                    )?;

                    // Unpack `[txt | img]` attention outputs
                    dk_copy_2d_strided_bf16(
                        jout_ptr as *const c_void,
                        (s_joint * d) as i64,
                        d as i64,
                        norm_b_ptr,
                        (s_txt_total * d) as i64,
                        d as i64,
                        b as i32,
                        s_txt_total as i32,
                        d as i32,
                        b_stream,
                    );
                    dk_copy_2d_strided_bf16(
                        jout_ptr.add(s_txt_total * d * 2) as *const c_void,
                        (s_joint * d) as i64,
                        d as i64,
                        norm_a_ptr,
                        (s_img * d) as i64,
                        d as i64,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );

                    exec_linear(
                        be,
                        &db.img_proj,
                        blk_ptr,
                        norm_a_ptr,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        jq_ptr,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        img_ptr,
                        jq_ptr,
                        (s_img * d) as i64,
                        d as i64,
                        imod_ptr.add(2 * d * 2) as *const c_void,
                        (6 * d) as i64,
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
                        blk_ptr,
                        norm_b_ptr,
                        b * s_txt_total,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        jk_ptr,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        txt_ptr,
                        jk_ptr,
                        (s_txt_total * d) as i64,
                        d as i64,
                        tmod_ptr.add(2 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_txt_total as i32,
                        d as i32,
                        b_stream,
                    );

                    // Image MLP (`GELU(tanh)`)
                    dk_layernorm_adaln_bf16(
                        img_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        imod_ptr.add(3 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        imod_ptr.add(4 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_a_ptr,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        1e-6,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &db.img_mlp_0,
                        blk_ptr,
                        norm_a_ptr,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        iqkv_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    exec_linear(
                        be,
                        &db.img_mlp_2,
                        blk_ptr,
                        iqkv_ptr as *const c_void,
                        b * s_img,
                        DType::BF16,
                        InputAct::GeluTanh,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        norm_a_ptr,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        img_ptr,
                        norm_a_ptr,
                        (s_img * d) as i64,
                        d as i64,
                        imod_ptr.add(5 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );

                    // Text MLP (`GELU(tanh)`)
                    dk_layernorm_adaln_bf16(
                        txt_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        tmod_ptr.add(3 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        tmod_ptr.add(4 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_b_ptr,
                        b as i32,
                        s_txt_total as i32,
                        d as i32,
                        1e-6,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &db.txt_mlp_0,
                        blk_ptr,
                        norm_b_ptr,
                        b * s_txt_total,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        tqkv_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    exec_linear(
                        be,
                        &db.txt_mlp_2,
                        blk_ptr,
                        tqkv_ptr as *const c_void,
                        b * s_txt_total,
                        DType::BF16,
                        InputAct::GeluTanh,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        norm_b_ptr,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        txt_ptr,
                        norm_b_ptr,
                        (s_txt_total * d) as i64,
                        d as i64,
                        tmod_ptr.add(5 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_txt_total as i32,
                        d as i32,
                        b_stream,
                    );

                    // Pack `joint = cat([txt, img], dim=1)` right after last double block when `num_single > 0`
                    if bi + 1 == num_double && blocks_ref.len() > num_double {
                        dk_copy_2d_strided_bf16(
                            txt_ptr,
                            (s_txt_total * d) as i64,
                            d as i64,
                            joint_ptr,
                            (s_joint * d) as i64,
                            d as i64,
                            b as i32,
                            s_txt_total as i32,
                            d as i32,
                            b_stream,
                        );
                        dk_copy_2d_strided_bf16(
                            img_ptr,
                            (s_img * d) as i64,
                            d as i64,
                            (joint_ptr as *mut u8).add(s_txt_total * d * 2) as *mut c_void,
                            (s_joint * d) as i64,
                            d as i64,
                            b as i32,
                            s_img as i32,
                            d as i32,
                            b_stream,
                        );
                    }
                }
                HyvBlockSpec::Single(sb) => {
                    exec_linear(
                        be,
                        &sb.modulation,
                        blk_ptr,
                        vec_silu_ptr,
                        b,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        imod_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    dk_layernorm_adaln_bf16(
                        joint_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        imod_ptr as *const c_void,
                        (3 * d) as i64,
                        0,
                        imod_ptr.add(d * 2) as *const c_void,
                        (3 * d) as i64,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_a_ptr,
                        b as i32,
                        s_joint as i32,
                        d as i32,
                        1e-6,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &sb.linear1,
                        blk_ptr,
                        norm_a_ptr,
                        b * s_joint,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        iqkv_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    let l1_s = sb.linear1.out_features;
                    let l1_b = s_joint * l1_s;
                    let l2_s = d + sb.mlp_dim;
                    dk_fused_qk_rms_rope_2x2_inplace_bf16(
                        iqkv_ptr as *mut c_void,
                        l1_b as i64,
                        l1_s as i64,
                        d as i32,
                        jk_ptr,
                        blk_u8.add(sb.q_norm_off) as *const c_void,
                        blk_u8.add(sb.k_norm_off) as *const c_void,
                        pe_ptr,
                        1,
                        rot_pairs as i32,
                        b as i32,
                        s_joint as i32,
                        num_heads as i32,
                        num_heads as i32,
                        head_dim as i32,
                        f32::EPSILON,
                        b_stream,
                    );
                    flash_attn_bf16_strided_out_pag_aware(
                        iqkv_ptr as *const c_void,
                        l1_b,
                        l1_s,
                        jk_ptr,
                        s_joint * d,
                        d,
                        iqkv_ptr.add(2 * d * 2) as *const c_void,
                        l1_b,
                        l1_s,
                        jout_ptr as *mut c_void,
                        s_joint * l2_s,
                        l2_s,
                        b,
                        s_joint,
                        s_joint,
                        num_heads,
                        num_heads,
                        head_dim,
                        false,
                        b_stream,
                    )?;
                    dk_flux_mlp_act_strided_bf16(
                        iqkv_ptr.add(3 * d * 2) as *const c_void,
                        l1_s as i64,
                        jout_ptr.add(d * 2) as *mut c_void,
                        l2_s as i64,
                        (b * s_joint) as i64,
                        sb.mlp_dim as i32,
                        0, // GELU_tanh
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &sb.linear2,
                        blk_ptr,
                        jout_ptr as *const c_void,
                        b * s_joint,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        norm_a_ptr,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        joint_ptr,
                        norm_a_ptr,
                        (s_joint * d) as i64,
                        d as i64,
                        imod_ptr.add(2 * d * 2) as *const c_void,
                        (3 * d) as i64,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_joint as i32,
                        d as i32,
                        b_stream,
                    );
                }
            }
            Ok(())
        })?;

        // 5. Slice `s_vid_target` visual tokens -> `final_layer` -> 3D unpatchify (`c_innermost = 0`)
        let final_in_ptr = if self.num_single > 0 {
            dk_copy_2d_strided_bf16(
                (joint_ptr as *const u8).add(s_txt_total * d * 2) as *const c_void,
                (s_joint * d) as i64,
                d as i64,
                norm_b_ptr,
                (s_vid_target * d) as i64,
                d as i64,
                b as i32,
                s_vid_target as i32,
                d as i32,
                stream,
            );
            norm_b_ptr as *const c_void
        } else if s_fp > 0 {
            dk_copy_2d_strided_bf16(
                img_ptr,
                (s_img * d) as i64,
                d as i64,
                norm_b_ptr,
                (s_vid_target * d) as i64,
                d as i64,
                b as i32,
                s_vid_target as i32,
                d as i32,
                stream,
            );
            norm_b_ptr as *const c_void
        } else {
            img_ptr as *const c_void
        };

        exec_linear(
            &self.backend,
            &self.final_adaln,
            stem_ptr,
            vec_silu_ptr,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            imod_ptr as *mut c_void,
            &lscratch,
        )?;
        dk_layernorm_adaln_bf16(
            final_in_ptr,
            std::ptr::null(),
            std::ptr::null(),
            imod_ptr as *const c_void,
            (2 * d) as i64,
            0,
            imod_ptr.add(d * 2) as *const c_void,
            (2 * d) as i64,
            0,
            std::ptr::null(),
            std::ptr::null(),
            1,
            norm_a_ptr,
            b as i32,
            s_vid_target as i32,
            d as i32,
            1e-6,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.final_linear,
            stem_ptr,
            norm_a_ptr,
            b * s_vid_target,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            jq_ptr,
            &lscratch,
        )?;
        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            jq_ptr,
            (s_vid_target * self.final_linear.out_features) as i64,
            out_dev,
            b as i32,
            self.out_channels as i32,
            f_orig as i32,
            h_orig as i32,
            w_orig as i32,
            pt as i32,
            ph as i32,
            pw as i32,
            0, // HunyuanVideo `[B, T, H, W, C, pt, ph, pw]` -> `c_innermost = 0`
            out_code,
            stream,
        );
        Ok(())
    }
}

impl ParkableStage for HunyuanVideoEngine {
    fn stage_name(&self) -> &str {
        if self.is_v15 {
            "HunyuanVideo-1.5"
        } else {
            "HunyuanVideo-1.0"
        }
    }
    fn is_parked(&self) -> bool {
        self.parked
    }
    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        self.backend.sync_compute()?;
        let mut freed =
            park_vmm_with_mirror(&self.backend, &mut self.stem_vmm, &mut self.stem_mirror)?;
        freed += self.streamer.park_to_pinned_host()?;
        if let Some(v) = self.pe_vmm.take() {
            freed += v.mapped_bytes();
            self.pe_cap = 0;
        }
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
            self.scratch_cap = 0;
        }
        self.parked = true;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(0);
        }
        let mut mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.stem_vmm, &self.stem_mirror)?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}

// ============================================================================
// 2. NVIDIA Cosmos 1.0 (GeneralDIT EDM), Predict2 (MiniTrainDIT RFLOW) & Transfer1
// ============================================================================

#[derive(Debug, Clone)]
struct CosmosAdaLnLora {
    w1: LinearSpec, // [lora_dim, dim]
    w2: LinearSpec, // [chunks * dim, lora_dim]
}

#[derive(Debug, Clone)]
struct CosmosBlockSpec {
    sa_adaln: CosmosAdaLnLora,
    sa_qkv: LinearSpec, // fused [3 * dim, dim]
    sa_q_norm_off: usize,
    sa_k_norm_off: usize,
    sa_out: LinearSpec,

    ca_adaln: CosmosAdaLnLora,
    ca_q: LinearSpec,
    ca_q_norm_off: usize,
    ca_k: LinearSpec,
    ca_k_norm_off: usize,
    ca_v: LinearSpec,
    ca_out: LinearSpec,

    mlp_adaln: CosmosAdaLnLora,
    mlp_1: LinearSpec,
    mlp_2: LinearSpec,
}

fn detect_cosmos_schema(st: &SafetensorsFile) -> Result<(&'static str, bool)> {
    for pfx in [
        "net.",
        "model.diffusion_model.net.",
        "diffusion_model.net.",
        "model.net.",
        "model.diffusion_model.",
        "diffusion_model.",
        "",
    ] {
        if st.contains(&format!("{pfx}x_embedder.proj.1.weight")) {
            let is_predict2 = st.contains(&format!("{pfx}blocks.0.self_attn.q_proj.weight"))
                || st.contains(&format!("{pfx}blocks.0.self_attn.q_proj.qweight"));
            if is_predict2
                || st.contains(&format!(
                    "{pfx}blocks.block0.blocks.0.block.attn.to_q.0.weight"
                ))
                || st.contains(&format!(
                    "{pfx}blocks.block0.blocks.0.block.attn.to_q.0.qweight"
                ))
            {
                return Ok((pfx, is_predict2));
            }
        }
    }
    bail!("Checkpoint does not match NVIDIA Cosmos 1.0 or Predict2 architecture")
}

fn pack_cosmos_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    is_predict2: bool,
    builder: &mut impl BlobSink,
) -> Result<CosmosBlockSpec> {
    if is_predict2 {
        let bp = format!("{pfx}blocks.{idx}");
        let sa_adaln = CosmosAdaLnLora {
            w1: pack_linear(
                st,
                &format!("{bp}.adaln_modulation_self_attn.1"),
                DType::BF16,
                None,
                builder,
            )?,
            w2: pack_linear(
                st,
                &format!("{bp}.adaln_modulation_self_attn.2"),
                DType::BF16,
                None,
                builder,
            )?,
        };
        let sa_qkv = pack_combined_linears(
            st,
            &[
                &format!("{bp}.self_attn.q_proj"),
                &format!("{bp}.self_attn.k_proj"),
                &format!("{bp}.self_attn.v_proj"),
            ],
            DType::BF16,
            builder,
        )?;
        let sa_q_norm_off =
            pack_bf16_tensor(st, &format!("{bp}.self_attn.q_norm.weight"), builder)?;
        let sa_k_norm_off =
            pack_bf16_tensor(st, &format!("{bp}.self_attn.k_norm.weight"), builder)?;
        let sa_out = pack_linear(
            st,
            &format!("{bp}.self_attn.output_proj"),
            DType::BF16,
            None,
            builder,
        )?;

        let ca_adaln = CosmosAdaLnLora {
            w1: pack_linear(
                st,
                &format!("{bp}.adaln_modulation_cross_attn.1"),
                DType::BF16,
                None,
                builder,
            )?,
            w2: pack_linear(
                st,
                &format!("{bp}.adaln_modulation_cross_attn.2"),
                DType::BF16,
                None,
                builder,
            )?,
        };
        let ca_q = pack_linear(
            st,
            &format!("{bp}.cross_attn.q_proj"),
            DType::BF16,
            None,
            builder,
        )?;
        let ca_q_norm_off =
            pack_bf16_tensor(st, &format!("{bp}.cross_attn.q_norm.weight"), builder)?;
        let ca_k = pack_linear(
            st,
            &format!("{bp}.cross_attn.k_proj"),
            DType::BF16,
            None,
            builder,
        )?;
        let ca_k_norm_off =
            pack_bf16_tensor(st, &format!("{bp}.cross_attn.k_norm.weight"), builder)?;
        let ca_v = pack_linear(
            st,
            &format!("{bp}.cross_attn.v_proj"),
            DType::BF16,
            None,
            builder,
        )?;
        let ca_out = pack_linear(
            st,
            &format!("{bp}.cross_attn.output_proj"),
            DType::BF16,
            None,
            builder,
        )?;

        let mlp_adaln = CosmosAdaLnLora {
            w1: pack_linear(
                st,
                &format!("{bp}.adaln_modulation_mlp.1"),
                DType::BF16,
                None,
                builder,
            )?,
            w2: pack_linear(
                st,
                &format!("{bp}.adaln_modulation_mlp.2"),
                DType::BF16,
                None,
                builder,
            )?,
        };
        let mlp_1 = pack_linear(st, &format!("{bp}.mlp.layer1"), DType::BF16, None, builder)?;
        let mlp_2 = pack_linear(st, &format!("{bp}.mlp.layer2"), DType::BF16, None, builder)?;
        Ok(CosmosBlockSpec {
            sa_adaln,
            sa_qkv,
            sa_q_norm_off,
            sa_k_norm_off,
            sa_out,
            ca_adaln,
            ca_q,
            ca_q_norm_off,
            ca_k,
            ca_k_norm_off,
            ca_v,
            ca_out,
            mlp_adaln,
            mlp_1,
            mlp_2,
        })
    } else {
        let bp = format!("{pfx}blocks.block{idx}.blocks");
        let sa_adaln = CosmosAdaLnLora {
            w1: pack_linear(
                st,
                &format!("{bp}.0.adaLN_modulation.1"),
                DType::BF16,
                None,
                builder,
            )?,
            w2: pack_linear(
                st,
                &format!("{bp}.0.adaLN_modulation.2"),
                DType::BF16,
                None,
                builder,
            )?,
        };
        let sa_qkv = pack_combined_linears(
            st,
            &[
                &format!("{bp}.0.block.attn.to_q.0"),
                &format!("{bp}.0.block.attn.to_k.0"),
                &format!("{bp}.0.block.attn.to_v.0"),
            ],
            DType::BF16,
            builder,
        )?;
        let sa_q_norm_off =
            pack_bf16_tensor(st, &format!("{bp}.0.block.attn.to_q.1.weight"), builder)?;
        let sa_k_norm_off =
            pack_bf16_tensor(st, &format!("{bp}.0.block.attn.to_k.1.weight"), builder)?;
        let sa_out = pack_linear(
            st,
            &format!("{bp}.0.block.attn.to_out.0"),
            DType::BF16,
            None,
            builder,
        )?;

        let ca_adaln = CosmosAdaLnLora {
            w1: pack_linear(
                st,
                &format!("{bp}.1.adaLN_modulation.1"),
                DType::BF16,
                None,
                builder,
            )?,
            w2: pack_linear(
                st,
                &format!("{bp}.1.adaLN_modulation.2"),
                DType::BF16,
                None,
                builder,
            )?,
        };
        let ca_q = pack_linear(
            st,
            &format!("{bp}.1.block.attn.to_q.0"),
            DType::BF16,
            None,
            builder,
        )?;
        let ca_q_norm_off =
            pack_bf16_tensor(st, &format!("{bp}.1.block.attn.to_q.1.weight"), builder)?;
        let ca_k = pack_linear(
            st,
            &format!("{bp}.1.block.attn.to_k.0"),
            DType::BF16,
            None,
            builder,
        )?;
        let ca_k_norm_off =
            pack_bf16_tensor(st, &format!("{bp}.1.block.attn.to_k.1.weight"), builder)?;
        let ca_v = pack_linear(
            st,
            &format!("{bp}.1.block.attn.to_v.0"),
            DType::BF16,
            None,
            builder,
        )?;
        let ca_out = pack_linear(
            st,
            &format!("{bp}.1.block.attn.to_out.0"),
            DType::BF16,
            None,
            builder,
        )?;

        let mlp_adaln = CosmosAdaLnLora {
            w1: pack_linear(
                st,
                &format!("{bp}.2.adaLN_modulation.1"),
                DType::BF16,
                None,
                builder,
            )?,
            w2: pack_linear(
                st,
                &format!("{bp}.2.adaLN_modulation.2"),
                DType::BF16,
                None,
                builder,
            )?,
        };
        let mlp_1 = pack_linear(
            st,
            &format!("{bp}.2.block.layer1"),
            DType::BF16,
            None,
            builder,
        )?;
        let mlp_2 = pack_linear(
            st,
            &format!("{bp}.2.block.layer2"),
            DType::BF16,
            None,
            builder,
        )?;
        Ok(CosmosBlockSpec {
            sa_adaln,
            sa_qkv,
            sa_q_norm_off,
            sa_k_norm_off,
            sa_out,
            ca_adaln,
            ca_q,
            ca_q_norm_off,
            ca_k,
            ca_k_norm_off,
            ca_v,
            ca_out,
            mlp_adaln,
            mlp_1,
            mlp_2,
        })
    }
}

pub struct CosmosEngine {
    backend: Arc<CudaBackend>,
    stem_vmm: VmmAllocation,
    stem_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,

    is_predict2: bool,
    raw_in_channels: usize, // e.g. 17 (`16 + padding_mask`) or 18 (`16 + mask + padding_mask`)
    out_channels: usize,    // 16
    patch_size: (usize, usize, usize),
    dim: usize,
    ffn_dim: usize,
    context_dim: usize,
    adaln_lora_dim: usize,
    num_heads: usize,
    head_dim: usize,
    num_blocks: usize,
    has_int8: bool,

    x_embedder: LinearSpec,
    t_linear_1: LinearSpec,
    t_linear_2: LinearSpec,
    affline_norm_off: usize,
    final_adaln: CosmosAdaLnLora,
    final_linear: LinearSpec,

    // Optional `extra_pos_embedder` host tables `[len, dim]` F32 (`Cosmos 1.0`)
    extra_pos_t: Option<(Vec<f32>, usize)>,
    extra_pos_h: Option<(Vec<f32>, usize)>,
    extra_pos_w: Option<(Vec<f32>, usize)>,

    blocks: Vec<CosmosBlockSpec>,
    streamer: BlockStreamer,
    hook_targets: Vec<LayerTargetDesc>,
    hook_rt: Option<AdapterHookRuntime>,
    window_layers: Vec<WindowPlanLayer>,

    rope_extra_vmm: Option<VmmAllocation>,
    rope_extra_cap: usize,
    rope_extra_key: (usize, usize, usize, u32),
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,

    /// Optional per-block residuals for `Cosmos Transfer1` DiT ControlNet branches.
    transfer_residuals: Vec<Vec<UnetModulatedResidualOp>>,
}

unsafe impl Send for CosmosEngine {}

impl CosmosEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!("Failed to open Cosmos checkpoint {:?}", ckpt_path.as_ref())
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let (pfx, is_predict2) = detect_cosmos_schema(st)?;
        let mut stem = BlobBuilder::with_capacity(192 << 20);

        let x_embedder = pack_linear(
            st,
            &format!("{pfx}x_embedder.proj.1"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let dim = x_embedder.out_features;
        let head_dim = 128usize;
        let num_heads = dim / head_dim;

        let t_linear_1 = pack_linear(
            st,
            &format!("{pfx}t_embedder.1.linear_1"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let t_linear_2 = pack_linear(
            st,
            &format!("{pfx}t_embedder.1.linear_2"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let affline_norm_off = pack_rmsnorm_any_bf16(
            st,
            &[
                format!("{pfx}affline_norm"),
                format!("{pfx}t_embedding_norm"),
            ],
            &mut stem,
        )?;

        let final_adaln = CosmosAdaLnLora {
            w1: pack_linear(
                st,
                &format!("{pfx}final_layer.adaLN_modulation.1"),
                DType::BF16,
                None,
                &mut stem,
            )?,
            w2: pack_linear(
                st,
                &format!("{pfx}final_layer.adaLN_modulation.2"),
                DType::BF16,
                None,
                &mut stem,
            )?,
        };
        let adaln_lora_dim = final_adaln.w1.out_features;
        let final_linear = pack_linear(
            st,
            &format!("{pfx}final_layer.linear"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let patch_size = (1usize, 2usize, 2usize);
        let patch_vol = patch_size.0 * patch_size.1 * patch_size.2;
        let out_channels = final_linear.out_features / patch_vol;
        let raw_in_channels = x_embedder.in_features / patch_vol;

        let read_pos_axis = |axis: &str| -> Result<Option<(Vec<f32>, usize)>> {
            let k = format!("{pfx}extra_pos_embedder.pos_emb_{axis}");
            if !st.contains(&k) {
                return Ok(None);
            }
            let m = st.meta(&k)?;
            let v = st.read_f32_vec(&k)?;
            Ok(Some((v, m.shape[0])))
        };
        let extra_pos_t = read_pos_axis("t")?;
        let extra_pos_h = read_pos_axis("h")?;
        let extra_pos_w = read_pos_axis("w")?;

        let stem_vec = stem.finish_vec();
        let stem_vmm = upload_host_blob_to_vmm(backend, &stem_vec)?;

        let mut num_blocks = 0usize;
        if is_predict2 {
            while st.contains(&format!("{pfx}blocks.{num_blocks}.self_attn.q_proj.weight"))
                || st.contains(&format!(
                    "{pfx}blocks.{num_blocks}.self_attn.q_proj.qweight"
                ))
            {
                num_blocks += 1;
            }
        } else {
            while st.contains(&format!(
                "{pfx}blocks.block{num_blocks}.blocks.0.block.attn.to_q.0.weight"
            )) || st.contains(&format!(
                "{pfx}blocks.block{num_blocks}.blocks.0.block.attn.to_q.0.qweight"
            )) {
                num_blocks += 1;
            }
        }
        if num_blocks == 0 {
            bail!("Cosmos checkpoint contains 0 blocks");
        }

        let mut block_caps = Vec::with_capacity(num_blocks);
        for i in 0..num_blocks {
            let cap = if is_predict2 {
                let bp = format!("{pfx}blocks.{i}");
                estimate_packed_linear_bytes(st, &format!("{bp}.self_attn.q_proj"), DType::BF16)?
                    * 4
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.cross_attn.q_proj"),
                        DType::BF16,
                    )? * 4
                    + estimate_packed_linear_bytes(st, &format!("{bp}.mlp.layer1"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.mlp.layer2"), DType::BF16)?
                    + (32 << 20)
            } else {
                let bp = format!("{pfx}blocks.block{i}.blocks");
                estimate_packed_linear_bytes(st, &format!("{bp}.0.block.attn.to_q.0"), DType::BF16)?
                    * 4
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.1.block.attn.to_q.0"),
                        DType::BF16,
                    )? * 4
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.2.block.layer1"),
                        DType::BF16,
                    )?
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.2.block.layer2"),
                        DType::BF16,
                    )?
                    + (32 << 20)
            };
            block_caps.push(cap);
        }

        let headroom = (1280 << 20).min(backend.vram_budget_bytes() / 3);
        let (blocks, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            headroom,
            |idx, writer: &mut SliceBlobWriter<'_>| {
                pack_cosmos_block(st, pfx, idx, is_predict2, writer)
            },
            |idx| {
                let mut b = BlobBuilder::with_capacity(block_caps[idx]);
                let sp = pack_cosmos_block(st, pfx, idx, is_predict2, &mut b)?;
                Ok((sp, b.finish_vec()))
            },
        )?;

        let context_dim = blocks[0].ca_k.in_features;
        let ffn_dim = blocks[0].mlp_1.out_features;
        let mut has_int8 = x_embedder.needs_quant_scratch()
            || t_linear_1.needs_quant_scratch()
            || t_linear_2.needs_quant_scratch()
            || final_linear.needs_quant_scratch();
        let mut hook_targets = Vec::new();
        for (bi, blk) in blocks.iter().enumerate() {
            has_int8 |= blk.sa_qkv.needs_quant_scratch()
                || blk.sa_out.needs_quant_scratch()
                || blk.ca_q.needs_quant_scratch()
                || blk.ca_k.needs_quant_scratch()
                || blk.ca_v.needs_quant_scratch()
                || blk.ca_out.needs_quant_scratch()
                || blk.mlp_1.needs_quant_scratch()
                || blk.mlp_2.needs_quant_scratch();
            hook_targets.push(LayerTargetDesc::single(
                format!("blk.{bi}.sa_out"),
                format!("blocks.{bi}.self_attn.output_proj"),
                blk.sa_out.in_features,
                blk.sa_out.out_features,
                false,
            ));
        }

        Ok(Self {
            backend: Arc::clone(backend),
            stem_vmm,
            stem_mirror: None,
            parked: false,
            is_predict2,
            raw_in_channels,
            out_channels,
            patch_size,
            dim,
            ffn_dim,
            context_dim,
            adaln_lora_dim,
            num_heads,
            head_dim,
            num_blocks,
            has_int8,
            x_embedder,
            t_linear_1,
            t_linear_2,
            affline_norm_off,
            final_adaln,
            final_linear,
            extra_pos_t,
            extra_pos_h,
            extra_pos_w,
            blocks,
            streamer,
            hook_targets,
            hook_rt: None,
            window_layers: Vec::new(),
            rope_extra_vmm: None,
            rope_extra_cap: 0,
            rope_extra_key: (0, 0, 0, 0),
            scratch_vmm: None,
            scratch_cap: 0,
            transfer_residuals: Vec::new(),
        })
    }

    pub fn is_predict2(&self) -> bool {
        self.is_predict2
    }
    pub fn raw_in_channels(&self) -> usize {
        self.raw_in_channels
    }
    pub fn out_channels(&self) -> usize {
        self.out_channels
    }
    pub fn context_dim(&self) -> usize {
        self.context_dim
    }
    pub fn total_blocks(&self) -> usize {
        self.num_blocks
    }
    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_vmm.mapped_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self
                .rope_extra_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.streamer.invalidate_graphs();
        self.hook_rt = AdapterHookRuntime::compile(&self.backend, hooks, &self.hook_targets)?;
        Ok(self
            .hook_rt
            .as_ref()
            .map(|h| h.num_matched_sites())
            .unwrap_or(0))
    }

    pub fn clear_adapter_hooks(&mut self) {
        self.hook_rt = None;
        self.streamer.invalidate_graphs();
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

    pub fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.window_layers = layers;
    }

    pub fn clear_window_plan(&mut self) {
        self.window_layers.clear();
    }

    pub fn add_transfer_residuals(&mut self, ops: &[(usize, UnetModulatedResidualOp)]) {
        if self.transfer_residuals.len() < self.num_blocks {
            self.transfer_residuals
                .resize_with(self.num_blocks, Vec::new);
        }
        for &(bi, op) in ops {
            if bi < self.transfer_residuals.len()
                && op.src_bf16_addr != 0
                && !op.table_ptr.is_null()
            {
                self.transfer_residuals[bi].push(op);
            }
        }
    }

    pub fn clear_transfer_residuals(&mut self) {
        self.transfer_residuals.clear();
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.streamer.invalidate_graphs();
            self.scratch_vmm = None;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    /// Builds NTK-extrapolated `[44, 42, 42]` split-half `(cos, sin)` tables (`[s_vid, 64]` F32 each)
    /// plus optional RMS-normalized `extra_pos_emb` (`[s_vid, dim]` BF16).
    fn ensure_rope_and_extra_pos(
        &mut self,
        f_p: usize,
        h_p: usize,
        w_p: usize,
        fps: f32,
    ) -> Result<(*const f32, *const f32, Option<*const c_void>)> {
        let key = (f_p, h_p, w_p, fps.to_bits());
        let s_vid = f_p * h_p * w_p;
        let pairs = self.head_dim / 2; // 64
        let align = |v: usize| (v + 255) & !255;
        let off_cos = 0usize;
        let off_sin = align(s_vid * pairs * 4);
        let off_extra = off_sin + align(s_vid * pairs * 4);
        let has_extra =
            self.extra_pos_t.is_some() && self.extra_pos_h.is_some() && self.extra_pos_w.is_some();
        let total = off_extra
            + if has_extra {
                align(s_vid * self.dim * 2)
            } else {
                0
            };

        if self.rope_extra_key == key && self.rope_extra_vmm.is_some() {
            let base = self.rope_extra_vmm.as_ref().unwrap().as_ptr() as *const u8;
            unsafe {
                let ep = if has_extra {
                    Some(base.add(off_extra) as *const c_void)
                } else {
                    None
                };
                return Ok((
                    base.add(off_cos) as *const f32,
                    base.add(off_sin) as *const f32,
                    ep,
                ));
            }
        }

        // `[44, 42, 42]` `(T, H, W)` NTK-extrapolated frequencies
        let is_14b = self.dim >= 5120;
        let ratios = if is_14b {
            [2.0f64, 2.0f64, 2.0f64]
        } else {
            [2.0f64, 1.0f64, 1.0f64]
        };
        let dims = [44usize, 42usize, 42usize];
        let mut omegas = [Vec::new(), Vec::new(), Vec::new()];
        for ax in 0..3 {
            let dd = dims[ax] as f64;
            let ntk = ratios[ax].powf(dd / (dd - 2.0));
            let theta = 10000.0 * ntk;
            let p_ax = dims[ax] / 2;
            for k in 0..p_ax {
                omegas[ax].push(1.0 / theta.powf((2 * k) as f64 / dd));
            }
        }
        let fps_scale = if !self.is_predict2 && fps > 0.0 {
            24.0f64 / (fps as f64)
        } else {
            1.0f64
        };

        let mut cos_tab = Vec::with_capacity(s_vid * pairs);
        let mut sin_tab = Vec::with_capacity(s_vid * pairs);
        for ft in 0..f_p {
            let pt_val = (ft as f64) * fps_scale;
            for hp in 0..h_p {
                let ph_val = hp as f64;
                for wp in 0..w_p {
                    let pw_val = wp as f64;
                    for &om in &omegas[0] {
                        let a = pt_val * om;
                        cos_tab.push(a.cos() as f32);
                        sin_tab.push(a.sin() as f32);
                    }
                    for &om in &omegas[1] {
                        let a = ph_val * om;
                        cos_tab.push(a.cos() as f32);
                        sin_tab.push(a.sin() as f32);
                    }
                    for &om in &omegas[2] {
                        let a = pw_val * om;
                        cos_tab.push(a.cos() as f32);
                        sin_tab.push(a.sin() as f32);
                    }
                }
            }
        }

        let mut extra_bf16 = Vec::new();
        if has_extra {
            let (ref et, lt) = self.extra_pos_t.as_ref().unwrap();
            let (ref eh, lh) = self.extra_pos_h.as_ref().unwrap();
            let (ref ew, lw) = self.extra_pos_w.as_ref().unwrap();
            let d = self.dim;
            extra_bf16.reserve(s_vid * d);
            let mut row = vec![0.0f32; d];
            for ft in 0..f_p {
                let rt = &et[ft.min(lt - 1) * d..][..d];
                for hp in 0..h_p {
                    let rh = &eh[hp.min(lh - 1) * d..][..d];
                    for wp in 0..w_p {
                        let rw = &ew[wp.min(lw - 1) * d..][..d];
                        let mut sq = 0.0f32;
                        for c in 0..d {
                            let v = rt[c] + rh[c] + rw[c];
                            row[c] = v;
                            sq += v * v;
                        }
                        let inv_rms = 1.0 / (sq / (d as f32) + 1e-6).sqrt();
                        for &v in &row {
                            extra_bf16.push(bf16::from_f32(v * inv_rms));
                        }
                    }
                }
            }
        }

        if self.rope_extra_cap < total.max(256) || self.rope_extra_vmm.is_none() {
            if self.rope_extra_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.streamer.invalidate_graphs();
            self.rope_extra_vmm = None;
            self.rope_extra_vmm = Some(VmmAllocation::alloc(&self.backend, total.max(256))?);
            self.rope_extra_cap = total.max(256);
        }
        let v = self.rope_extra_vmm.as_ref().unwrap();
        let stream = self.backend.compute_stream();
        v.copy_from_host_async(off_cos, bytemuck::cast_slice(&cos_tab), stream)?;
        v.copy_from_host_async(off_sin, bytemuck::cast_slice(&sin_tab), stream)?;
        if has_extra {
            v.copy_from_host_async(off_extra, bytemuck::cast_slice(&extra_bf16), stream)?;
        }
        self.rope_extra_key = key;
        let base = v.as_ptr() as *const u8;
        unsafe {
            let ep = if has_extra {
                Some(base.add(off_extra) as *const c_void)
            } else {
                None
            };
            Ok((
                base.add(off_cos) as *const f32,
                base.add(off_sin) as *const f32,
                ep,
            ))
        }
    }

    unsafe fn run_adaln_lora(
        be: &CudaBackend,
        adaln: &CosmosAdaLnLora,
        base: *const c_void,
        affline_silu: *const c_void,
        adaln_lora_3d: *const c_void,
        b: usize,
        chunks: usize,
        dim: usize,
        mid_buf: *mut c_void,
        out_mod: *mut c_void,
        lscratch: &LinearScratch,
    ) -> Result<()> {
        exec_linear(
            be,
            &adaln.w1,
            base,
            affline_silu,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            mid_buf,
            lscratch,
        )?;
        exec_linear(
            be,
            &adaln.w2,
            base,
            mid_buf,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            out_mod,
            lscratch,
        )?;
        if chunks == 3 {
            dk_add_inplace_bf16(
                out_mod,
                adaln_lora_3d,
                (b * 3 * dim) as i64,
                be.compute_stream(),
            );
        } else {
            // Final layer uses `adaln_lora_B_3D[:, : 2 * dim]`
            for bi in 0..b {
                dk_add_inplace_bf16(
                    (out_mod as *mut u8).add(bi * 2 * dim * 2) as *mut c_void,
                    (adaln_lora_3d as *const u8).add(bi * 3 * dim * 2) as *const c_void,
                    (2 * dim) as i64,
                    be.compute_stream(),
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        in_c_actual: usize,
        timesteps_host: &[f32],
        fps: f32,
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_txt: usize,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(512 << 20)?;
        }
        let (pt, ph, pw) = self.patch_size;
        let f_p = f_orig.div_ceil(pt);
        let h_p = h_orig.div_ceil(ph);
        let w_p = w_orig.div_ceil(pw);
        let s_vid = f_p * h_p * w_p;
        let d = self.dim;

        let (cos_ptr, sin_ptr, extra_pos_opt) =
            self.ensure_rope_and_extra_pos(f_p, h_p, w_p, fps)?;

        let align = |v: usize| (v + 255) & !255;
        let max_rows = (b * s_vid).max(b_ctx * s_txt.max(1)).max(16);
        let mut cur = 0usize;
        let off_pad_x = cur;
        cur += if in_c_actual < self.raw_in_channels {
            align(b * self.raw_in_channels * f_orig * h_orig * w_orig * 2)
        } else {
            0
        };
        let off_patch_in = cur;
        cur += align(b * s_vid * self.x_embedder.in_features * 2);
        let off_x = cur;
        cur += align(b * s_vid * d * 2);
        let off_t_sin = cur;
        cur += align(b * d * 2);
        let off_affline_silu = cur;
        cur += align(b * d * 2);
        let off_lora_3d = cur;
        cur += align(b * 3 * d * 2);
        let off_mod = cur;
        cur += align(b * 3 * d * 2);
        let off_lora_mid = cur;
        cur += align(b * self.adaln_lora_dim * 2);
        let off_norm = cur;
        cur += align(max_rows * d.max(self.context_dim) * 2);
        let off_qkv_ff = cur;
        cur += align(max_rows * (3 * d).max(self.ffn_dim) * 2);
        let off_q = cur;
        cur += align(max_rows * d * 2);
        let off_k = cur;
        cur += align(max_rows * d * 2);
        let off_v = cur;
        cur += align(b_ctx * s_txt.max(1) * d * 2);
        let off_attn_out = cur;
        cur += align(max_rows * d * 2);

        let max_k = self.ffn_dim.max(d).max(self.context_dim);
        let max_n = self.ffn_dim.max(3 * d);
        let off_qi8 = cur;
        cur += if self.has_int8 {
            align(max_rows * max_k + 4096)
        } else {
            4096
        };
        let off_rsc = cur;
        cur += if self.has_int8 {
            align(max_rows * 4 + 4096)
        } else {
            4096
        };
        let off_ci32 = cur;
        cur += if self.has_int8 {
            align((max_rows * max_n * 4).max(32 << 20))
        } else {
            4096
        };
        let off_act = cur;
        cur += align(max_rows * max_k * 2 + 4096);

        let s_base = self.ensure_scratch(cur)?;
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_qi8) as *mut i8,
            row_scales: s_base.add(off_rsc) as *mut f32,
            c_i32: s_base.add(off_ci32) as *mut i32,
            act_buf: s_base.add(off_act) as *mut c_void,
        };
        let stream = self.backend.compute_stream();
        let stem_ptr = self.stem_vmm.as_ptr();
        let stem_u8 = stem_ptr as *const u8;

        // 1. Append zero `padding_mask` channel(s) when caller passed 16-ch noisy latent into `concat_padding_mask=True` 17-ch/18-ch Cosmos
        let (eff_x_ptr, eff_x_code) = if in_c_actual == self.raw_in_channels {
            let code = match x_dtype {
                DType::BF16 => 1,
                DType::F16 => 2,
                _ => 0,
            };
            (x_dev, code)
        } else if in_c_actual < self.raw_in_channels {
            let fhw = f_orig * h_orig * w_orig;
            let zeros = vec![0u8; b * self.raw_in_channels * fhw * 2];
            self.scratch_vmm
                .as_ref()
                .unwrap()
                .copy_from_host_async(off_pad_x, &zeros, stream)?;
            match x_dtype {
                DType::BF16 => {
                    dinkster_hal::d2d_copy_async(
                        s_base.add(off_norm) as *mut c_void,
                        x_dev,
                        b * in_c_actual * fhw * 2,
                        stream,
                    )?;
                }
                DType::F16 => {
                    dinkster_kernels::dk_cast_f16_to_bf16(
                        x_dev,
                        s_base.add(off_norm) as *mut c_void,
                        (b * in_c_actual * fhw) as i64,
                        stream,
                    );
                }
                _ => {
                    dinkster_kernels::dk_cast_f32_to_bf16(
                        x_dev as *const f32,
                        s_base.add(off_norm) as *mut c_void,
                        (b * in_c_actual * fhw) as i64,
                        stream,
                    );
                }
            }
            for bi in 0..b {
                dinkster_hal::d2d_copy_async(
                    s_base.add(off_pad_x + bi * self.raw_in_channels * fhw * 2) as *mut c_void,
                    s_base.add(off_norm + bi * in_c_actual * fhw * 2) as *const c_void,
                    in_c_actual * fhw * 2,
                    stream,
                )?;
            }
            (s_base.add(off_pad_x) as *const c_void, 1)
        } else {
            bail!(
                "CosmosEngine expected <= {} channels, got {}",
                self.raw_in_channels,
                in_c_actual
            );
        };

        // `PatchEmbed`: `b c (t r) (h m) (w n) -> b t h w (c r m n)` (`c_innermost = 0`)
        dk_patchify_3d_to_bf16(
            eff_x_ptr,
            s_base.add(off_patch_in) as *mut c_void,
            b as i32,
            self.raw_in_channels as i32,
            f_orig as i32,
            h_orig as i32,
            w_orig as i32,
            pt as i32,
            ph as i32,
            pw as i32,
            eff_x_code,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.x_embedder,
            stem_ptr,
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
            s_base.add(off_x) as *mut c_void,
            &lscratch,
        )?;

        // 2. `t_embedder`: sinusoidal `Timesteps(dim)` `[cos, sin]` -> `adaln_lora_B_3D` & `SiLU(affline_norm(t_sin))`
        let mut t_b = Vec::with_capacity(b);
        for bi in 0..b {
            t_b.push(timesteps_host[bi.min(timesteps_host.len() - 1)]);
        }
        let t_sin = build_flux_timestep_embedding_bf16(&t_b, d, 1.0);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_t_sin,
            bytemuck::cast_slice(&t_sin),
            stream,
        )?;
        exec_linear(
            &self.backend,
            &self.t_linear_1,
            stem_ptr,
            s_base.add(off_t_sin) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_norm) as *mut c_void,
            &lscratch,
        )?;
        dk_silu_bf16(
            s_base.add(off_norm) as *const c_void,
            s_base.add(off_norm) as *mut c_void,
            (b * d) as i64,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.t_linear_2,
            stem_ptr,
            s_base.add(off_norm) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_lora_3d) as *mut c_void,
            &lscratch,
        )?;
        dk_rms_norm_bf16(
            s_base.add(off_t_sin) as *const c_void,
            stem_u8.add(self.affline_norm_off) as *const c_void,
            s_base.add(off_affline_silu) as *mut c_void,
            b as i64,
            d as i64,
            1e-6,
            0,
            stream,
        );
        dk_silu_bf16(
            s_base.add(off_affline_silu) as *const c_void,
            s_base.add(off_affline_silu) as *mut c_void,
            (b * d) as i64,
            stream,
        );

        // If caller passed 4096-dim T5-XXL context to a 1024-dim Cosmos 1.0 cross-attention model, slice first `context_dim` cols
        let s_txt_eff = s_txt.max(1);
        let blocks_ref = &self.blocks;
        let transfer_ref = &self.transfer_residuals;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;

        let x_ptr = s_base.add(off_x) as *mut c_void;
        let aff_ptr = s_base.add(off_affline_silu) as *const c_void;
        let lora3_ptr = s_base.add(off_lora_3d) as *const c_void;
        let mod_ptr = s_base.add(off_mod);
        let mid_ptr = s_base.add(off_lora_mid) as *mut c_void;
        let norm_ptr = s_base.add(off_norm) as *mut c_void;
        let qkv_ff_ptr = s_base.add(off_qkv_ff);
        let q_ptr = s_base.add(off_q) as *mut c_void;
        let k_ptr = s_base.add(off_k) as *mut c_void;
        let v_ptr = s_base.add(off_v) as *mut c_void;
        let attn_out_ptr = s_base.add(off_attn_out) as *mut c_void;

        self.streamer.run_all(None, |bi, blk_ptr, be| {
            let b_stream = be.compute_stream();
            let blk = &blocks_ref[bi];
            let blk_u8 = blk_ptr as *const u8;

            // Per-block `x += extra_pos_emb` (`Cosmos 1.0`)
            if let Some(ep_ptr) = extra_pos_opt {
                for lane in 0..b {
                    dk_add_inplace_bf16(
                        (x_ptr as *mut u8).add(lane * s_vid * d * 2) as *mut c_void,
                        ep_ptr,
                        (s_vid * d) as i64,
                        b_stream,
                    );
                }
            }

            // (A) Self-Attention (`FA`)
            Self::run_adaln_lora(
                be,
                &blk.sa_adaln,
                blk_ptr,
                aff_ptr,
                lora3_ptr,
                b,
                3,
                d,
                mid_ptr,
                mod_ptr as *mut c_void,
                &lscratch,
            )?;
            dk_layernorm_adaln_bf16(
                x_ptr,
                std::ptr::null(),
                std::ptr::null(),
                mod_ptr as *const c_void,
                (3 * d) as i64,
                0,
                mod_ptr.add(d * 2) as *const c_void,
                (3 * d) as i64,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                norm_ptr,
                b as i32,
                s_vid as i32,
                d as i32,
                1e-6,
                b_stream,
            );
            exec_linear(
                be,
                &blk.sa_qkv,
                blk_ptr,
                norm_ptr,
                b * s_vid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                qkv_ff_ptr as *mut c_void,
                &lscratch,
            )?;
            let qkv_s = 3 * d;
            for lane in 0..b {
                let l_base = qkv_ff_ptr.add(lane * s_vid * qkv_s * 2);
                dk_qk_rms_rope_split_half_bf16(
                    l_base as *mut c_void,
                    qkv_s as i64,
                    l_base.add(d * 2) as *mut c_void,
                    qkv_s as i64,
                    blk_u8.add(blk.sa_q_norm_off) as *const c_void,
                    blk_u8.add(blk.sa_k_norm_off) as *const c_void,
                    cos_ptr,
                    sin_ptr,
                    s_vid as i64,
                    num_heads as i32,
                    num_heads as i32,
                    head_dim as i32,
                    head_dim as i32,
                    1e-6,
                    0,
                    b_stream,
                );
            }
            flash_attn_bf16_strided_out_pag_aware(
                qkv_ff_ptr as *const c_void,
                s_vid * qkv_s,
                qkv_s,
                qkv_ff_ptr.add(d * 2) as *const c_void,
                s_vid * qkv_s,
                qkv_s,
                qkv_ff_ptr.add(2 * d * 2) as *const c_void,
                s_vid * qkv_s,
                qkv_s,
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
            exec_linear(
                be,
                &blk.sa_out,
                blk_ptr,
                attn_out_ptr,
                b * s_vid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                norm_ptr,
                &lscratch,
            )?;
            dk_gated_residual_adaln_bf16(
                x_ptr,
                norm_ptr,
                (s_vid * d) as i64,
                d as i64,
                mod_ptr.add(2 * d * 2) as *const c_void,
                (3 * d) as i64,
                0,
                std::ptr::null(),
                1,
                b as i32,
                s_vid as i32,
                d as i32,
                b_stream,
            );

            // (B) Cross-Attention (`CA`)
            Self::run_adaln_lora(
                be,
                &blk.ca_adaln,
                blk_ptr,
                aff_ptr,
                lora3_ptr,
                b,
                3,
                d,
                mid_ptr,
                mod_ptr as *mut c_void,
                &lscratch,
            )?;
            dk_layernorm_adaln_bf16(
                x_ptr,
                std::ptr::null(),
                std::ptr::null(),
                mod_ptr as *const c_void,
                (3 * d) as i64,
                0,
                mod_ptr.add(d * 2) as *const c_void,
                (3 * d) as i64,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                norm_ptr,
                b as i32,
                s_vid as i32,
                d as i32,
                1e-6,
                b_stream,
            );
            exec_linear(
                be,
                &blk.ca_q,
                blk_ptr,
                norm_ptr,
                b * s_vid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                q_ptr,
                &lscratch,
            )?;
            dk_qk_rms_rope_split_half_bf16(
                q_ptr,
                d as i64,
                std::ptr::null_mut(),
                0,
                blk_u8.add(blk.ca_q_norm_off) as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                (b * s_vid) as i64,
                num_heads as i32,
                0,
                head_dim as i32,
                0,
                1e-6,
                0,
                b_stream,
            );

            exec_linear(
                be,
                &blk.ca_k,
                blk_ptr,
                context_bf16_dev,
                b_ctx * s_txt_eff,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                k_ptr,
                &lscratch,
            )?;
            dk_qk_rms_rope_split_half_bf16(
                k_ptr,
                d as i64,
                std::ptr::null_mut(),
                0,
                blk_u8.add(blk.ca_k_norm_off) as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                (b_ctx * s_txt_eff) as i64,
                num_heads as i32,
                0,
                head_dim as i32,
                0,
                1e-6,
                0,
                b_stream,
            );
            exec_linear(
                be,
                &blk.ca_v,
                blk_ptr,
                context_bf16_dev,
                b_ctx * s_txt_eff,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                v_ptr,
                &lscratch,
            )?;
            let kv_b_stride = if b_ctx == 1 && b > 1 {
                0
            } else {
                s_txt_eff * d
            };
            flash_attn_bf16_strided_out_checked(
                q_ptr,
                s_vid * d,
                d,
                k_ptr,
                kv_b_stride,
                d,
                v_ptr,
                kv_b_stride,
                d,
                attn_out_ptr,
                s_vid * d,
                d,
                b,
                s_vid,
                s_txt_eff,
                num_heads,
                num_heads,
                head_dim,
                false,
                b_stream,
            )?;
            exec_linear(
                be,
                &blk.ca_out,
                blk_ptr,
                attn_out_ptr,
                b * s_vid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                norm_ptr,
                &lscratch,
            )?;
            dk_gated_residual_adaln_bf16(
                x_ptr,
                norm_ptr,
                (s_vid * d) as i64,
                d as i64,
                mod_ptr.add(2 * d * 2) as *const c_void,
                (3 * d) as i64,
                0,
                std::ptr::null(),
                1,
                b as i32,
                s_vid as i32,
                d as i32,
                b_stream,
            );

            // (C) Exact GELU MLP
            Self::run_adaln_lora(
                be,
                &blk.mlp_adaln,
                blk_ptr,
                aff_ptr,
                lora3_ptr,
                b,
                3,
                d,
                mid_ptr,
                mod_ptr as *mut c_void,
                &lscratch,
            )?;
            dk_layernorm_adaln_bf16(
                x_ptr,
                std::ptr::null(),
                std::ptr::null(),
                mod_ptr as *const c_void,
                (3 * d) as i64,
                0,
                mod_ptr.add(d * 2) as *const c_void,
                (3 * d) as i64,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                norm_ptr,
                b as i32,
                s_vid as i32,
                d as i32,
                1e-6,
                b_stream,
            );
            exec_linear(
                be,
                &blk.mlp_1,
                blk_ptr,
                norm_ptr,
                b * s_vid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                qkv_ff_ptr as *mut c_void,
                &lscratch,
            )?;
            dk_gelu_exact_bf16(
                qkv_ff_ptr as *const c_void,
                qkv_ff_ptr as *mut c_void,
                (b * s_vid * blk.mlp_1.out_features) as i64,
                b_stream,
            );
            exec_linear(
                be,
                &blk.mlp_2,
                blk_ptr,
                qkv_ff_ptr as *const c_void,
                b * s_vid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                norm_ptr,
                &lscratch,
            )?;
            dk_gated_residual_adaln_bf16(
                x_ptr,
                norm_ptr,
                (s_vid * d) as i64,
                d as i64,
                mod_ptr.add(2 * d * 2) as *const c_void,
                (3 * d) as i64,
                0,
                std::ptr::null(),
                1,
                b as i32,
                s_vid as i32,
                d as i32,
                b_stream,
            );

            if let Some(ops) = transfer_ref.get(bi) {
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
            Ok(())
        })?;

        // 4. `FinalLayer` + `c_innermost = 1` `(p1 p2 t C)` unpatchify!
        Self::run_adaln_lora(
            &self.backend,
            &self.final_adaln,
            stem_ptr,
            aff_ptr,
            lora3_ptr,
            b,
            2,
            d,
            mid_ptr,
            mod_ptr as *mut c_void,
            &lscratch,
        )?;
        dk_layernorm_adaln_bf16(
            x_ptr,
            std::ptr::null(),
            std::ptr::null(),
            mod_ptr as *const c_void,
            (2 * d) as i64,
            0,
            mod_ptr.add(d * 2) as *const c_void,
            (2 * d) as i64,
            0,
            std::ptr::null(),
            std::ptr::null(),
            1,
            norm_ptr,
            b as i32,
            s_vid as i32,
            d as i32,
            1e-6,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.final_linear,
            stem_ptr,
            norm_ptr,
            b * s_vid,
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
        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            attn_out_ptr,
            (s_vid * self.final_linear.out_features) as i64,
            out_dev,
            b as i32,
            self.out_channels as i32,
            f_orig as i32,
            h_orig as i32,
            w_orig as i32,
            pt as i32,
            ph as i32,
            pw as i32,
            1, // Cosmos `(B T) (H W) (p1 p2 t C) -> B C (T t) (H p1) (W p2)` (`c_innermost = 1`)
            out_code,
            stream,
        );
        Ok(())
    }
}

impl ParkableStage for CosmosEngine {
    fn stage_name(&self) -> &str {
        if self.is_predict2 {
            "Cosmos-Predict2"
        } else {
            "Cosmos-1.0"
        }
    }
    fn is_parked(&self) -> bool {
        self.parked
    }
    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        self.backend.sync_compute()?;
        let mut freed =
            park_vmm_with_mirror(&self.backend, &mut self.stem_vmm, &mut self.stem_mirror)?;
        freed += self.streamer.park_to_pinned_host()?;
        if let Some(v) = self.rope_extra_vmm.take() {
            freed += v.mapped_bytes();
            self.rope_extra_cap = 0;
            self.rope_extra_key = (0, 0, 0, 0);
        }
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
            self.scratch_cap = 0;
        }
        self.parked = true;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(0);
        }
        let mut mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.stem_vmm, &self.stem_mirror)?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}

// ============================================================================
// 3. Genmo Mochi-1 (`AsymmDiTJoint`: Asymmetric 3072/1536 Joint Video DiT)
// ============================================================================

#[derive(Debug, Clone)]
struct MochiBlockSpec {
    update_y: bool,
    mod_x: LinearSpec, // [4 * dim_x, dim_x]
    mod_y: LinearSpec, // [4 * dim_y, dim_x] or [dim_y, dim_x] on last block
    qkv_x: LinearSpec, // [3 * dim_x, dim_x]
    qkv_y: LinearSpec, // [3 * dim_x, dim_y]
    q_norm_x_off: usize,
    k_norm_x_off: usize,
    q_norm_y_off: usize,
    k_norm_y_off: usize,
    proj_x: LinearSpec,
    proj_y: Option<LinearSpec>,
    mlp_x_w1: LinearSpec, // [2 * ffn_x, dim_x]
    mlp_x_w2: LinearSpec, // [dim_x, ffn_x]
    mlp_y: Option<(LinearSpec, LinearSpec)>,
}

fn detect_mochi_prefix(st: &SafetensorsFile) -> Result<&'static str> {
    for cand in [
        "model.diffusion_model.",
        "diffusion_model.",
        "model.",
        "transformer.",
        "",
    ] {
        if st.contains(&format!("{cand}t5_yproj.weight"))
            && st.contains(&format!("{cand}pos_frequencies"))
        {
            return Ok(cand);
        }
    }
    bail!("Checkpoint does not match Genmo Mochi-1 AsymmDiTJoint architecture")
}

fn pack_mochi_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    builder: &mut impl BlobSink,
) -> Result<MochiBlockSpec> {
    let bp = format!("{pfx}blocks.{idx}");
    let mod_x = pack_linear(st, &format!("{bp}.mod_x"), DType::BF16, None, builder)?;
    let mod_y = pack_linear(st, &format!("{bp}.mod_y"), DType::BF16, None, builder)?;
    let qkv_x = pack_linear(st, &format!("{bp}.attn.qkv_x"), DType::BF16, None, builder)?;
    let qkv_y = pack_linear(st, &format!("{bp}.attn.qkv_y"), DType::BF16, None, builder)?;
    let q_norm_x_off = pack_bf16_tensor(st, &format!("{bp}.attn.q_norm_x.weight"), builder)?;
    let k_norm_x_off = pack_bf16_tensor(st, &format!("{bp}.attn.k_norm_x.weight"), builder)?;
    let q_norm_y_off = pack_bf16_tensor(st, &format!("{bp}.attn.q_norm_y.weight"), builder)?;
    let k_norm_y_off = pack_bf16_tensor(st, &format!("{bp}.attn.k_norm_y.weight"), builder)?;
    let proj_x = pack_linear(st, &format!("{bp}.attn.proj_x"), DType::BF16, None, builder)?;
    let update_y = st.contains(&format!("{bp}.attn.proj_y.weight"))
        || st.contains(&format!("{bp}.attn.proj_y.qweight"));
    let proj_y = if update_y {
        Some(pack_linear(
            st,
            &format!("{bp}.attn.proj_y"),
            DType::BF16,
            None,
            builder,
        )?)
    } else {
        None
    };
    let mlp_x_w1 = pack_linear(st, &format!("{bp}.mlp_x.w1"), DType::BF16, None, builder)?;
    let mlp_x_w2 = pack_linear(st, &format!("{bp}.mlp_x.w2"), DType::BF16, None, builder)?;
    let mlp_y = if update_y {
        Some((
            pack_linear(st, &format!("{bp}.mlp_y.w1"), DType::BF16, None, builder)?,
            pack_linear(st, &format!("{bp}.mlp_y.w2"), DType::BF16, None, builder)?,
        ))
    } else {
        None
    };
    Ok(MochiBlockSpec {
        update_y,
        mod_x,
        mod_y,
        qkv_x,
        qkv_y,
        q_norm_x_off,
        k_norm_x_off,
        q_norm_y_off,
        k_norm_y_off,
        proj_x,
        proj_y,
        mlp_x_w1,
        mlp_x_w2,
        mlp_y,
    })
}

pub struct Mochi1Engine {
    backend: Arc<CudaBackend>,
    stem_vmm: VmmAllocation,
    stem_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,

    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    dim_x: usize,
    dim_y: usize,
    ffn_x: usize,
    ffn_y: usize,
    t5_dim: usize,
    num_heads: usize,
    head_dim: usize,
    depth: usize,
    has_int8: bool,

    x_embedder: LinearSpec,
    t_mlp_0: LinearSpec,
    t_mlp_2: LinearSpec,
    pool_to_kv: LinearSpec,
    pool_to_q: LinearSpec,
    pool_to_out: LinearSpec,
    t5_yproj: LinearSpec,
    final_mod: LinearSpec,
    final_linear: LinearSpec,
    pos_frequencies: Vec<f32>, // [3, num_heads, head_dim / 2]

    blocks: Vec<MochiBlockSpec>,
    streamer: BlockStreamer,
    hook_targets: Vec<LayerTargetDesc>,
    hook_rt: Option<AdapterHookRuntime>,
    window_layers: Vec<WindowPlanLayer>,

    rope_vmm: Option<VmmAllocation>,
    rope_cap: usize,
    rope_key: (usize, usize, usize),
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

unsafe impl Send for Mochi1Engine {}

impl Mochi1Engine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!("Failed to open Mochi-1 checkpoint {:?}", ckpt_path.as_ref())
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_mochi_prefix(st)?;
        let mut stem = BlobBuilder::with_capacity(192 << 20);

        let (x_embedder, xw_shape) =
            pack_conv_as_linear(st, &format!("{pfx}x_embedder.proj"), &mut stem)?;
        let dim_x = xw_shape[0];
        let in_channels = xw_shape[1];
        let patch_size = xw_shape[2];
        let head_dim = 128usize;
        let num_heads = dim_x / head_dim;

        let t_mlp_0 = pack_linear(
            st,
            &format!("{pfx}t_embedder.mlp.0"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let t_mlp_2 = pack_linear(
            st,
            &format!("{pfx}t_embedder.mlp.2"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let pool_to_kv = pack_linear(
            st,
            &format!("{pfx}t5_y_embedder.to_kv"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let pool_to_q = pack_linear(
            st,
            &format!("{pfx}t5_y_embedder.to_q"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let pool_to_out = pack_linear(
            st,
            &format!("{pfx}t5_y_embedder.to_out"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let t5_yproj = pack_linear(st, &format!("{pfx}t5_yproj"), DType::BF16, None, &mut stem)?;
        let dim_y = t5_yproj.out_features;
        let t5_dim = t5_yproj.in_features;
        let final_mod = pack_linear(
            st,
            &format!("{pfx}final_layer.mod"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let final_linear = pack_linear(
            st,
            &format!("{pfx}final_layer.linear"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let out_channels = final_linear.out_features / (patch_size * patch_size);
        let pos_frequencies = st.read_f32_vec(&format!("{pfx}pos_frequencies"))?;

        let stem_vec = stem.finish_vec();
        let stem_vmm = upload_host_blob_to_vmm(backend, &stem_vec)?;

        let mut depth = 0usize;
        while st.contains(&format!("{pfx}blocks.{depth}.attn.qkv_x.weight"))
            || st.contains(&format!("{pfx}blocks.{depth}.attn.qkv_x.qweight"))
        {
            depth += 1;
        }
        if depth == 0 {
            bail!("Mochi-1 checkpoint contains 0 blocks");
        }

        let mut block_caps = Vec::with_capacity(depth);
        for i in 0..depth {
            let bp = format!("{pfx}blocks.{i}");
            let mut cap = estimate_packed_linear_bytes(st, &format!("{bp}.mod_x"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{bp}.mod_y"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{bp}.attn.qkv_x"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{bp}.attn.qkv_y"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{bp}.attn.proj_x"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{bp}.mlp_x.w1"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{bp}.mlp_x.w2"), DType::BF16)?;
            if st.contains(&format!("{bp}.attn.proj_y.weight"))
                || st.contains(&format!("{bp}.attn.proj_y.qweight"))
            {
                cap += estimate_packed_linear_bytes(st, &format!("{bp}.attn.proj_y"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.mlp_y.w1"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.mlp_y.w2"), DType::BF16)?;
            }
            block_caps.push(cap + (2 << 20));
        }

        let headroom = (1280 << 20).min(backend.vram_budget_bytes() / 3);
        let (blocks, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            headroom,
            |idx, writer: &mut SliceBlobWriter<'_>| pack_mochi_block(st, pfx, idx, writer),
            |idx| {
                let mut b = BlobBuilder::with_capacity(block_caps[idx]);
                let sp = pack_mochi_block(st, pfx, idx, &mut b)?;
                Ok((sp, b.finish_vec()))
            },
        )?;

        let ffn_x = blocks[0].mlp_x_w2.in_features;
        let ffn_y = blocks[0]
            .mlp_y
            .as_ref()
            .map(|(_, w2)| w2.in_features)
            .unwrap_or(dim_y);
        let has_int8 = blocks
            .iter()
            .any(|b| b.qkv_x.needs_quant_scratch() || b.mlp_x_w1.needs_quant_scratch());
        let mut hook_targets = Vec::with_capacity(depth);
        for (bi, blk) in blocks.iter().enumerate() {
            hook_targets.push(LayerTargetDesc::single(
                format!("blk.{bi}.qkv_x"),
                format!("blocks.{bi}.attn.qkv_x"),
                blk.qkv_x.in_features,
                blk.qkv_x.out_features,
                false,
            ));
        }

        Ok(Self {
            backend: Arc::clone(backend),
            stem_vmm,
            stem_mirror: None,
            parked: false,
            in_channels,
            out_channels,
            patch_size,
            dim_x,
            dim_y,
            ffn_x,
            ffn_y,
            t5_dim,
            num_heads,
            head_dim,
            depth,
            has_int8,
            x_embedder,
            t_mlp_0,
            t_mlp_2,
            pool_to_kv,
            pool_to_q,
            pool_to_out,
            t5_yproj,
            final_mod,
            final_linear,
            pos_frequencies,
            blocks,
            streamer,
            hook_targets,
            hook_rt: None,
            window_layers: Vec::new(),
            rope_vmm: None,
            rope_cap: 0,
            rope_key: (0, 0, 0),
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }
    pub fn out_channels(&self) -> usize {
        self.out_channels
    }
    pub fn context_dim(&self) -> usize {
        self.t5_dim
    }
    pub fn patch_size(&self) -> usize {
        self.patch_size
    }
    pub fn total_blocks(&self) -> usize {
        self.depth
    }
    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_vmm.mapped_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self
                .rope_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.streamer.invalidate_graphs();
        self.hook_rt = AdapterHookRuntime::compile(&self.backend, hooks, &self.hook_targets)?;
        Ok(self
            .hook_rt
            .as_ref()
            .map(|h| h.num_matched_sites())
            .unwrap_or(0))
    }

    pub fn clear_adapter_hooks(&mut self) {
        self.hook_rt = None;
        self.streamer.invalidate_graphs();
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

    pub fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.window_layers = layers;
    }

    pub fn clear_window_plan(&mut self) {
        self.window_layers.clear();
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.streamer.invalidate_graphs();
            self.scratch_vmm = None;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    fn ensure_mixed_rope(
        &mut self,
        t: usize,
        ph: usize,
        pw: usize,
    ) -> Result<(*const f32, *const f32)> {
        let key = (t, ph, pw);
        let n = t * ph * pw;
        let pairs = self.head_dim / 2;
        let elems = n * self.num_heads * pairs;
        let align = |v: usize| (v + 255) & !255;
        let off_cos = 0usize;
        let off_sin = align(elems * 4);
        let total = (off_sin + align(elems * 4)).max(256);

        if self.rope_key == key && self.rope_vmm.is_some() {
            let base = self.rope_vmm.as_ref().unwrap().as_ptr() as *const u8;
            unsafe {
                return Ok((
                    base.add(off_cos) as *const f32,
                    base.add(off_sin) as *const f32,
                ));
            }
        }

        let scale = (36864.0f64 / ((ph * pw).max(1) as f64)).sqrt();
        let centers = |start: f64, stop: f64, num: usize| -> Vec<f64> {
            let step = (stop - start) / (num.max(1) as f64);
            (0..num)
                .map(|i| start + ((i as f64) + 0.5) * step)
                .collect()
        };
        let hs = centers(-(ph as f64) * scale * 0.5, (ph as f64) * scale * 0.5, ph);
        let ws = centers(-(pw as f64) * scale * 0.5, (pw as f64) * scale * 0.5, pw);

        let hf = self.num_heads * pairs;
        let mut cos_tab = Vec::with_capacity(elems);
        let mut sin_tab = Vec::with_capacity(elems);
        for ti in 0..t {
            let pt = ti as f64;
            for &py in &hs {
                for &px in &ws {
                    for h_i in 0..self.num_heads {
                        for p_i in 0..pairs {
                            let idx = h_i * pairs + p_i;
                            let ang = pt * (self.pos_frequencies[idx] as f64)
                                + py * (self.pos_frequencies[hf + idx] as f64)
                                + px * (self.pos_frequencies[2 * hf + idx] as f64);
                            cos_tab.push(ang.cos() as f32);
                            sin_tab.push(ang.sin() as f32);
                        }
                    }
                }
            }
        }

        if self.rope_cap < total || self.rope_vmm.is_none() {
            if self.rope_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.streamer.invalidate_graphs();
            self.rope_vmm = None;
            self.rope_vmm = Some(VmmAllocation::alloc(&self.backend, total)?);
            self.rope_cap = total;
        }
        let v = self.rope_vmm.as_ref().unwrap();
        let stream = self.backend.compute_stream();
        v.copy_from_host_async(off_cos, bytemuck::cast_slice(&cos_tab), stream)?;
        v.copy_from_host_async(off_sin, bytemuck::cast_slice(&sin_tab), stream)?;
        self.rope_key = key;
        let base = v.as_ptr() as *const u8;
        unsafe {
            Ok((
                base.add(off_cos) as *const f32,
                base.add(off_sin) as *const f32,
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        sigmas_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_txt: usize,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(512 << 20)?;
        }
        let ps = self.patch_size;
        let h_p = h_orig.div_ceil(ps);
        let w_p = w_orig.div_ceil(ps);
        let s_vid = f_orig * h_p * w_p;
        let s_y = s_txt.max(1);
        let s_joint = s_vid + s_y;
        let dx = self.dim_x;
        let dy = self.dim_y;

        let (cos_ptr, sin_ptr) = self.ensure_mixed_rope(f_orig, h_p, w_p)?;
        let align = |v: usize| (v + 255) & !255;
        let max_rows = (b * s_joint).max(b * (s_y + 1)).max(16);

        let mut cur = 0usize;
        let off_patch_in = cur;
        cur += align(b * s_vid * self.x_embedder.in_features * 2);
        let off_x = cur;
        cur += align(b * s_vid * dx * 2);
        let off_y = cur;
        cur += align(b * s_y * dy * 2);
        let off_c_silu = cur;
        cur += align(b * dx * 2);
        let off_mod_x = cur;
        cur += align(b * 4 * dx * 2);
        let off_mod_y = cur;
        cur += align(b * 4 * dy * 2);
        let off_norm_x = cur;
        cur += align(max_rows * dx.max(self.t5_dim) * 2);
        let off_norm_y = cur;
        cur += align(b * (s_y + 1) * self.t5_dim.max(dy) * 2);
        let off_qkv_x = cur;
        cur += align(max_rows * (3 * dx).max(2 * self.ffn_x).max(2 * self.t5_dim) * 2);
        let off_qkv_y = cur;
        cur += align(b * s_y * (3 * dx).max(2 * self.ffn_y) * 2);
        let off_jq = cur;
        cur += align(b * s_joint * dx * 2);
        let off_jk = cur;
        cur += align(b * s_joint * dx * 2);
        let off_jv = cur;
        cur += align(b * s_joint * dx * 2);
        let off_jout = cur;
        cur += align(b * s_joint * dx * 2);

        let max_k = self.ffn_x.max(self.t5_dim).max(dx);
        let max_n = (3 * dx).max(2 * self.ffn_x).max(2 * self.t5_dim);
        let off_qi8 = cur;
        cur += if self.has_int8 {
            align(max_rows * max_k + 4096)
        } else {
            4096
        };
        let off_rsc = cur;
        cur += if self.has_int8 {
            align(max_rows * 4 + 4096)
        } else {
            4096
        };
        let off_ci32 = cur;
        cur += if self.has_int8 {
            align((max_rows * max_n * 4).max(32 << 20))
        } else {
            4096
        };
        let off_act = cur;
        cur += align(max_rows * max_k * 2 + 4096);

        let s_base = self.ensure_scratch(cur)?;
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_qi8) as *mut i8,
            row_scales: s_base.add(off_rsc) as *mut f32,
            c_i32: s_base.add(off_ci32) as *mut i32,
            act_buf: s_base.add(off_act) as *mut c_void,
        };
        let stream = self.backend.compute_stream();
        let stem_ptr = self.stem_vmm.as_ptr();

        // 1. Patchify `(B, C, T, H, W)` per-frame (`pt = 1, ph = 2, pw = 2`)
        let in_code = match x_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_patchify_3d_to_bf16(
            x_dev,
            s_base.add(off_patch_in) as *mut c_void,
            b as i32,
            self.in_channels as i32,
            f_orig as i32,
            h_orig as i32,
            w_orig as i32,
            1,
            ps as i32,
            ps as i32,
            in_code,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.x_embedder,
            stem_ptr,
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
            s_base.add(off_x) as *mut c_void,
            &lscratch,
        )?;

        // 2. `c_t = t_embedder((1.0 - sigma) * 1000.0)`
        let mut t_inv = Vec::with_capacity(b);
        for bi in 0..b {
            let sig = sigmas_host[bi.min(sigmas_host.len() - 1)];
            t_inv.push(1.0 - sig);
        }
        let t_sin = build_flux_timestep_embedding_bf16(&t_inv, 256, 1000.0);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_mod_x,
            bytemuck::cast_slice(&t_sin),
            stream,
        )?;
        exec_linear(
            &self.backend,
            &self.t_mlp_0,
            stem_ptr,
            s_base.add(off_mod_x) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_norm_x) as *mut c_void,
            &lscratch,
        )?;
        dk_silu_bf16(
            s_base.add(off_norm_x) as *const c_void,
            s_base.add(off_norm_x) as *mut c_void,
            (b * dx) as i64,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.t_mlp_2,
            stem_ptr,
            s_base.add(off_norm_x) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_c_silu) as *mut c_void,
            &lscratch,
        )?;

        // 3. `t5_yproj` -> `y_feat [b, s_y, dy]` AND `AttentionPool` (`t5_y_embedder`) -> `+ c_t` -> `SiLU(c)`
        let ctx_b = if b_ctx == b {
            context_bf16_dev
        } else {
            dk_copy_2d_strided_bf16(
                context_bf16_dev,
                0,
                self.t5_dim as i64,
                s_base.add(off_norm_x) as *mut c_void,
                (s_y * self.t5_dim) as i64,
                self.t5_dim as i64,
                b as i32,
                s_y as i32,
                self.t5_dim as i32,
                stream,
            );
            s_base.add(off_norm_x) as *const c_void
        };
        exec_linear(
            &self.backend,
            &self.t5_yproj,
            stem_ptr,
            ctx_b,
            b * s_y,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_y) as *mut c_void,
            &lscratch,
        )?;

        // `AttentionPool`: build `[x_mean, x]` `[b, 1 + s_y, t5_dim]` in `off_norm_y`
        let ones_avg = vec![bf16::from_f32(1.0 / (s_y as f32)); s_y];
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_mod_y,
            bytemuck::cast_slice(&ones_avg),
            stream,
        )?;
        for bi in 0..b {
            let src_bi = (ctx_b as *const u8).add(bi * s_y * self.t5_dim * 2) as *const c_void;
            let dst_bi = s_base.add(off_norm_y + bi * (s_y + 1) * self.t5_dim * 2);
            dinkster_kernels::dk_transpose_to_bf16(
                src_bi,
                s_base.add(off_qkv_x) as *mut c_void,
                s_y as i64,
                self.t5_dim as i64,
                1,
                stream,
            );
            let mean_sp = LinearSpec {
                out_features: self.t5_dim,
                in_features: s_y,
                encoding: LinearEncoding::Dense {
                    dtype: DType::BF16,
                    w_off: 0,
                    bias_off: None,
                },
            };
            exec_linear(
                &self.backend,
                &mean_sp,
                s_base.add(off_qkv_x) as *const c_void,
                s_base.add(off_mod_y) as *const c_void,
                1,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                dst_bi as *mut c_void,
                &lscratch,
            )?;
            dinkster_hal::d2d_copy_async(
                dst_bi.add(self.t5_dim * 2) as *mut c_void,
                src_bi,
                s_y * self.t5_dim * 2,
                stream,
            )?;
        }
        exec_linear(
            &self.backend,
            &self.pool_to_kv,
            stem_ptr,
            s_base.add(off_norm_y) as *const c_void,
            b * (s_y + 1),
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_qkv_x) as *mut c_void,
            &lscratch,
        )?;
        // Gather `x[:, 0]` -> `off_jq [b, t5_dim]`
        dk_copy_2d_strided_bf16(
            s_base.add(off_norm_y) as *const c_void,
            ((s_y + 1) * self.t5_dim) as i64,
            self.t5_dim as i64,
            s_base.add(off_jq) as *mut c_void,
            self.t5_dim as i64,
            self.t5_dim as i64,
            b as i32,
            1,
            self.t5_dim as i32,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.pool_to_q,
            stem_ptr,
            s_base.add(off_jq) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_jk) as *mut c_void,
            &lscratch,
        )?;
        // `AttentionPool` uses `num_heads = 8`, `head_dim = t5_dim / 8` (= 512 on T5-XXL); compute exact FP32 1-query SDPA via `dk_masked_biased_sdpa_bf16` or 8-head dot product
        // Note `head_dim = 512 = 4 * 128`, and since `AttentionPool` has `Sq = 1`, we can run exact FP32 host/device 8-head SDPA cleanly on `[b, 1 + s_y, 2 * t5_dim]`
        {
            self.backend.sync_compute()?;
            let mut q_bf = vec![bf16::from_f32(0.0); b * self.t5_dim];
            let mut kv_bf = vec![bf16::from_f32(0.0); b * (s_y + 1) * 2 * self.t5_dim];
            self.scratch_vmm.as_ref().unwrap().copy_to_host_async(
                off_jk,
                bytemuck::cast_slice_mut(&mut q_bf),
                stream,
            )?;
            self.scratch_vmm.as_ref().unwrap().copy_to_host_async(
                off_qkv_x,
                bytemuck::cast_slice_mut(&mut kv_bf),
                stream,
            )?;
            self.backend.sync_compute()?;
            let ph_cnt = 8usize;
            let ph_dim = self.t5_dim / ph_cnt;
            let sc = 1.0f32 / (ph_dim as f32).sqrt();
            let mut pooled_bf = vec![bf16::from_f32(0.0); b * self.t5_dim];
            for bi in 0..b {
                for hi in 0..ph_cnt {
                    let q_h = &q_bf[bi * self.t5_dim + hi * ph_dim..][..ph_dim];
                    let mut scores = vec![0.0f32; s_y + 1];
                    let mut max_s = f32::NEG_INFINITY;
                    for ki in 0..(s_y + 1) {
                        let k_h = &kv_bf[(bi * (s_y + 1) + ki) * 2 * self.t5_dim + hi * ph_dim..]
                            [..ph_dim];
                        let mut dot = 0.0f32;
                        for di in 0..ph_dim {
                            dot += q_h[di].to_f32() * k_h[di].to_f32();
                        }
                        scores[ki] = dot * sc;
                        max_s = max_s.max(scores[ki]);
                    }
                    let mut sum_e = 0.0f32;
                    for sv in &mut scores {
                        *sv = (*sv - max_s).exp();
                        sum_e += *sv;
                    }
                    for di in 0..ph_dim {
                        let mut acc = 0.0f32;
                        for ki in 0..(s_y + 1) {
                            let v_val = kv_bf[(bi * (s_y + 1) + ki) * 2 * self.t5_dim
                                + self.t5_dim
                                + hi * ph_dim
                                + di]
                                .to_f32();
                            acc += (scores[ki] / sum_e.max(1e-12)) * v_val;
                        }
                        pooled_bf[bi * self.t5_dim + hi * ph_dim + di] = bf16::from_f32(acc);
                    }
                }
            }
            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                off_jq,
                bytemuck::cast_slice(&pooled_bf),
                stream,
            )?;
        }
        exec_linear(
            &self.backend,
            &self.pool_to_out,
            stem_ptr,
            s_base.add(off_jq) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::AddResidual,
            s_base.add(off_c_silu) as *mut c_void,
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_c_silu) as *mut c_void,
            &lscratch,
        )?;
        dk_silu_bf16(
            s_base.add(off_c_silu) as *const c_void,
            s_base.add(off_c_silu) as *mut c_void,
            (b * dx) as i64,
            stream,
        );

        // 4. Stream 48 `AsymmetricJointBlock`s
        let blocks_ref = &self.blocks;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let ffn_x = self.ffn_x;
        let ffn_y = self.ffn_y;

        let x_ptr = s_base.add(off_x) as *mut c_void;
        let y_ptr = s_base.add(off_y) as *mut c_void;
        let c_ptr = s_base.add(off_c_silu) as *const c_void;
        let mod_x_ptr = s_base.add(off_mod_x);
        let mod_y_ptr = s_base.add(off_mod_y);
        let norm_x_ptr = s_base.add(off_norm_x) as *mut c_void;
        let norm_y_ptr = s_base.add(off_norm_y) as *mut c_void;
        let qkv_x_ptr = s_base.add(off_qkv_x);
        let qkv_y_ptr = s_base.add(off_qkv_y);
        let jq_ptr = s_base.add(off_jq);
        let jk_ptr = s_base.add(off_jk);
        let jv_ptr = s_base.add(off_jv);
        let jout_ptr = s_base.add(off_jout);

        self.streamer.run_all(None, |bi, blk_ptr, be| {
            let b_stream = be.compute_stream();
            let blk = &blocks_ref[bi];
            let blk_u8 = blk_ptr as *const u8;

            exec_linear(
                be,
                &blk.mod_x,
                blk_ptr,
                c_ptr,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                mod_x_ptr as *mut c_void,
                &lscratch,
            )?;
            exec_linear(
                be,
                &blk.mod_y,
                blk_ptr,
                c_ptr,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                mod_y_ptr as *mut c_void,
                &lscratch,
            )?;
            let mod_y_stride = if blk.update_y {
                (4 * dy) as i64
            } else {
                dy as i64
            };

            dk_rms_modulate_bf16(
                x_ptr,
                std::ptr::null(),
                mod_x_ptr as *const c_void,
                (4 * dx) as i64,
                norm_x_ptr,
                b as i32,
                s_vid as i32,
                dx as i32,
                1e-6,
                b_stream,
            );
            exec_linear(
                be,
                &blk.qkv_x,
                blk_ptr,
                norm_x_ptr,
                b * s_vid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                qkv_x_ptr as *mut c_void,
                &lscratch,
            )?;

            dk_rms_modulate_bf16(
                y_ptr,
                std::ptr::null(),
                mod_y_ptr as *const c_void,
                mod_y_stride,
                norm_y_ptr,
                b as i32,
                s_y as i32,
                dy as i32,
                1e-6,
                b_stream,
            );
            exec_linear(
                be,
                &blk.qkv_y,
                blk_ptr,
                norm_y_ptr,
                b * s_y,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                qkv_y_ptr as *mut c_void,
                &lscratch,
            )?;

            // Unpack `[q_x, q_y]`, `[k_x, k_y]`, `[v_x, v_y]` (note Mochi `view(B, S, 3, H, D).unbind(2)` == `[q(dx), k(dx), v(dx)]`),
            // apply per-head `RMSNorm(128, eps=1e-5)` + per-head learned RoPE on `x`
            dk_qk_rms_rope_split_half_bf16(
                qkv_x_ptr as *mut c_void,
                (3 * dx) as i64,
                qkv_x_ptr.add(dx * 2) as *mut c_void,
                (3 * dx) as i64,
                blk_u8.add(blk.q_norm_x_off) as *const c_void,
                blk_u8.add(blk.k_norm_x_off) as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                (b * s_vid) as i64,
                num_heads as i32,
                num_heads as i32,
                head_dim as i32,
                0,
                1e-5,
                0,
                b_stream,
            );
            dk_qk_rms_rope_split_half_bf16(
                qkv_y_ptr as *mut c_void,
                (3 * dx) as i64,
                qkv_y_ptr.add(dx * 2) as *mut c_void,
                (3 * dx) as i64,
                blk_u8.add(blk.q_norm_y_off) as *const c_void,
                blk_u8.add(blk.k_norm_y_off) as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                (b * s_y) as i64,
                num_heads as i32,
                num_heads as i32,
                head_dim as i32,
                0,
                1e-5,
                0,
                b_stream,
            );

            for (comp, dst) in [(0usize, jq_ptr), (1usize, jk_ptr), (2usize, jv_ptr)] {
                dk_copy_2d_strided_bf16(
                    qkv_x_ptr.add(comp * dx * 2) as *const c_void,
                    (s_vid * 3 * dx) as i64,
                    (3 * dx) as i64,
                    dst as *mut c_void,
                    (s_joint * dx) as i64,
                    dx as i64,
                    b as i32,
                    s_vid as i32,
                    dx as i32,
                    b_stream,
                );
                if comp < 2 {
                    for lane in 0..b {
                        // Apply per-head adjacent RoPE on `x` slice `[s_vid, num_heads, head_dim]`
                        // Copy contiguous `[s_vid, dx]` -> `norm_x_ptr`, rotate in-place, copy back to strided `dst`
                        let lane_ptr = dst.add((lane * s_joint) * dx * 2);
                        dinkster_hal::d2d_copy_async(
                            norm_x_ptr,
                            lane_ptr as *const c_void,
                            s_vid * dx * 2,
                            b_stream,
                        )?;
                        dk_rope_per_head_bf16(
                            norm_x_ptr,
                            cos_ptr,
                            sin_ptr,
                            s_vid as i64,
                            num_heads as i32,
                            head_dim as i32,
                            0,
                            b_stream,
                        );
                        dinkster_hal::d2d_copy_async(
                            lane_ptr as *mut c_void,
                            norm_x_ptr as *const c_void,
                            s_vid * dx * 2,
                            b_stream,
                        )?;
                    }
                }
                dk_copy_2d_strided_bf16(
                    qkv_y_ptr.add(comp * dx * 2) as *const c_void,
                    (s_y * 3 * dx) as i64,
                    (3 * dx) as i64,
                    dst.add(s_vid * dx * 2) as *mut c_void,
                    (s_joint * dx) as i64,
                    dx as i64,
                    b as i32,
                    s_y as i32,
                    dx as i32,
                    b_stream,
                );
            }

            flash_attn_bf16_pag_aware(
                jq_ptr as *const c_void,
                s_joint * dx,
                dx,
                jk_ptr as *const c_void,
                s_joint * dx,
                dx,
                jv_ptr as *const c_void,
                s_joint * dx,
                dx,
                jout_ptr as *mut c_void,
                b,
                s_joint,
                s_joint,
                num_heads,
                num_heads,
                head_dim,
                false,
                b_stream,
            )?;

            dk_copy_2d_strided_bf16(
                jout_ptr as *const c_void,
                (s_joint * dx) as i64,
                dx as i64,
                norm_x_ptr,
                (s_vid * dx) as i64,
                dx as i64,
                b as i32,
                s_vid as i32,
                dx as i32,
                b_stream,
            );
            exec_linear(
                be,
                &blk.proj_x,
                blk_ptr,
                norm_x_ptr,
                b * s_vid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                jq_ptr as *mut c_void,
                &lscratch,
            )?;
            dk_rms_tanh_gated_residual_bf16(
                x_ptr,
                jq_ptr as *const c_void,
                std::ptr::null(),
                mod_x_ptr.add(dx * 2) as *const c_void,
                (4 * dx) as i64,
                b as i32,
                s_vid as i32,
                dx as i32,
                1e-6,
                b_stream,
            );

            // Visual SwiGLU FFN (`x, gate = w1(x).chunk(2); w2(silu(x) * gate)` -> `dk_swiglu_bf16`!)
            dk_rms_modulate_bf16(
                x_ptr,
                std::ptr::null(),
                mod_x_ptr.add(2 * dx * 2) as *const c_void,
                (4 * dx) as i64,
                norm_x_ptr,
                b as i32,
                s_vid as i32,
                dx as i32,
                1e-6,
                b_stream,
            );
            exec_linear(
                be,
                &blk.mlp_x_w1,
                blk_ptr,
                norm_x_ptr,
                b * s_vid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                qkv_x_ptr as *mut c_void,
                &lscratch,
            )?;
            dk_swiglu_bf16(
                qkv_x_ptr as *const c_void,
                jq_ptr as *mut c_void,
                (b * s_vid) as i64,
                ffn_x as i64,
                b_stream,
            );
            exec_linear(
                be,
                &blk.mlp_x_w2,
                blk_ptr,
                jq_ptr as *const c_void,
                b * s_vid,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                norm_x_ptr,
                &lscratch,
            )?;
            dk_rms_tanh_gated_residual_bf16(
                x_ptr,
                norm_x_ptr,
                std::ptr::null(),
                mod_x_ptr.add(3 * dx * 2) as *const c_void,
                (4 * dx) as i64,
                b as i32,
                s_vid as i32,
                dx as i32,
                1e-6,
                b_stream,
            );

            if let (Some(ref py), Some((ref my1, ref my2))) = (&blk.proj_y, &blk.mlp_y) {
                dk_copy_2d_strided_bf16(
                    jout_ptr.add(s_vid * dx * 2) as *const c_void,
                    (s_joint * dx) as i64,
                    dx as i64,
                    jq_ptr as *mut c_void,
                    (s_y * dx) as i64,
                    dx as i64,
                    b as i32,
                    s_y as i32,
                    dx as i32,
                    b_stream,
                );
                exec_linear(
                    be,
                    py,
                    blk_ptr,
                    jq_ptr as *const c_void,
                    b * s_y,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    norm_y_ptr,
                    &lscratch,
                )?;
                dk_rms_tanh_gated_residual_bf16(
                    y_ptr,
                    norm_y_ptr,
                    std::ptr::null(),
                    mod_y_ptr.add(dy * 2) as *const c_void,
                    (4 * dy) as i64,
                    b as i32,
                    s_y as i32,
                    dy as i32,
                    1e-6,
                    b_stream,
                );
                dk_rms_modulate_bf16(
                    y_ptr,
                    std::ptr::null(),
                    mod_y_ptr.add(2 * dy * 2) as *const c_void,
                    (4 * dy) as i64,
                    norm_y_ptr,
                    b as i32,
                    s_y as i32,
                    dy as i32,
                    1e-6,
                    b_stream,
                );
                exec_linear(
                    be,
                    my1,
                    blk_ptr,
                    norm_y_ptr,
                    b * s_y,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    qkv_y_ptr as *mut c_void,
                    &lscratch,
                )?;
                dk_swiglu_bf16(
                    qkv_y_ptr as *const c_void,
                    jq_ptr as *mut c_void,
                    (b * s_y) as i64,
                    ffn_y as i64,
                    b_stream,
                );
                exec_linear(
                    be,
                    my2,
                    blk_ptr,
                    jq_ptr as *const c_void,
                    b * s_y,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    norm_y_ptr,
                    &lscratch,
                )?;
                dk_rms_tanh_gated_residual_bf16(
                    y_ptr,
                    norm_y_ptr,
                    std::ptr::null(),
                    mod_y_ptr.add(3 * dy * 2) as *const c_void,
                    (4 * dy) as i64,
                    b as i32,
                    s_y as i32,
                    dy as i32,
                    1e-6,
                    b_stream,
                );
            }
            Ok(())
        })?;

        // 5. `FinalLayer` + `c_innermost = 1` `(p1 p2 c)` unpatchify + `-x` negation!
        exec_linear(
            &self.backend,
            &self.final_mod,
            stem_ptr,
            c_ptr,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            mod_x_ptr as *mut c_void,
            &lscratch,
        )?;
        dk_layernorm_adaln_bf16(
            x_ptr,
            std::ptr::null(),
            std::ptr::null(),
            mod_x_ptr as *const c_void,
            (2 * dx) as i64,
            0,
            mod_x_ptr.add(dx * 2) as *const c_void,
            (2 * dx) as i64,
            0,
            std::ptr::null(),
            std::ptr::null(),
            1,
            norm_x_ptr,
            b as i32,
            s_vid as i32,
            dx as i32,
            1e-6,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.final_linear,
            stem_ptr,
            norm_x_ptr,
            b * s_vid,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            jq_ptr as *mut c_void,
            &lscratch,
        )?;
        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            jq_ptr as *const c_void,
            (s_vid * self.final_linear.out_features) as i64,
            out_dev,
            b as i32,
            self.out_channels as i32,
            f_orig as i32,
            h_orig as i32,
            w_orig as i32,
            1,
            ps as i32,
            ps as i32,
            1,
            out_code,
            stream,
        );
        dk_negate_inplace_any(
            out_dev,
            (b * self.out_channels * f_orig * h_orig * w_orig) as i64,
            out_code,
            stream,
        );
        Ok(())
    }
}

impl ParkableStage for Mochi1Engine {
    fn stage_name(&self) -> &str {
        "Mochi-1"
    }
    fn is_parked(&self) -> bool {
        self.parked
    }
    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        self.backend.sync_compute()?;
        let mut freed =
            park_vmm_with_mirror(&self.backend, &mut self.stem_vmm, &mut self.stem_mirror)?;
        freed += self.streamer.park_to_pinned_host()?;
        if let Some(v) = self.rope_vmm.take() {
            freed += v.mapped_bytes();
            self.rope_cap = 0;
            self.rope_key = (0, 0, 0);
        }
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
            self.scratch_cap = 0;
        }
        self.parked = true;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(0);
        }
        let mut mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.stem_vmm, &self.stem_mirror)?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}

// ============================================================================
// 4. CogVideoX 5B / 1.5 5B (`CogVideoXTransformer3DModel`: 6-chunk LayerNormZero Joint DiT)
// ============================================================================

#[derive(Debug, Clone)]
struct CogVideoXBlockSpec {
    norm1_linear: LinearSpec, // [6 * dim, time_embed_dim] -> (v_shift, v_scale, v_gate, t_shift, t_scale, t_gate)
    norm1_ln_w: usize,
    norm1_ln_b: usize,
    qkv: LinearSpec,                // fused [3 * dim, dim]
    norm_q: Option<(usize, usize)>, // (w_off, b_off) LayerNorm(head_dim)
    norm_k: Option<(usize, usize)>,
    to_out: LinearSpec,
    norm2_linear: LinearSpec, // [6 * dim, time_embed_dim]
    norm2_ln_w: usize,
    norm2_ln_b: usize,
    ff_0: LinearSpec,
    ff_2: LinearSpec,
    is_geglu: bool,
}

fn detect_cogvideox_prefix(st: &SafetensorsFile) -> Result<&'static str> {
    for cand in [
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "",
    ] {
        if st.contains(&format!("{cand}patch_embed.text_proj.weight"))
            && st.contains(&format!("{cand}transformer_blocks.0.norm1.linear.weight"))
        {
            return Ok(cand);
        }
    }
    bail!("Checkpoint does not match CogVideoX 5B / 1.5 architecture")
}

fn pack_cogvideox_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    builder: &mut impl BlobSink,
) -> Result<CogVideoXBlockSpec> {
    let bp = format!("{pfx}transformer_blocks.{idx}");
    let norm1_linear = pack_linear(
        st,
        &format!("{bp}.norm1.linear"),
        DType::BF16,
        None,
        builder,
    )?;
    let norm1_ln_w = pack_bf16_tensor(st, &format!("{bp}.norm1.norm.weight"), builder)?;
    let norm1_ln_b = pack_bf16_tensor(st, &format!("{bp}.norm1.norm.bias"), builder)?;
    let qkv = pack_combined_linears(
        st,
        &[
            &format!("{bp}.attn1.to_q"),
            &format!("{bp}.attn1.to_k"),
            &format!("{bp}.attn1.to_v"),
        ],
        DType::BF16,
        builder,
    )?;
    let norm_q = if st.contains(&format!("{bp}.attn1.norm_q.weight")) {
        Some((
            pack_bf16_tensor(st, &format!("{bp}.attn1.norm_q.weight"), builder)?,
            pack_bf16_tensor(st, &format!("{bp}.attn1.norm_q.bias"), builder)?,
        ))
    } else {
        None
    };
    let norm_k = if st.contains(&format!("{bp}.attn1.norm_k.weight")) {
        Some((
            pack_bf16_tensor(st, &format!("{bp}.attn1.norm_k.weight"), builder)?,
            pack_bf16_tensor(st, &format!("{bp}.attn1.norm_k.bias"), builder)?,
        ))
    } else {
        None
    };
    let to_out = pack_linear(
        st,
        &format!("{bp}.attn1.to_out.0"),
        DType::BF16,
        None,
        builder,
    )?;
    let norm2_linear = pack_linear(
        st,
        &format!("{bp}.norm2.linear"),
        DType::BF16,
        None,
        builder,
    )?;
    let norm2_ln_w = pack_bf16_tensor(st, &format!("{bp}.norm2.norm.weight"), builder)?;
    let norm2_ln_b = pack_bf16_tensor(st, &format!("{bp}.norm2.norm.bias"), builder)?;
    let ff_0 = pack_linear(
        st,
        &format!("{bp}.ff.net.0.proj"),
        DType::BF16,
        None,
        builder,
    )?;
    let ff_2 = pack_linear(st, &format!("{bp}.ff.net.2"), DType::BF16, None, builder)?;
    let is_geglu = ff_0.out_features == 2 * ff_2.in_features;
    Ok(CogVideoXBlockSpec {
        norm1_linear,
        norm1_ln_w,
        norm1_ln_b,
        qkv,
        norm_q,
        norm_k,
        to_out,
        norm2_linear,
        norm2_ln_w,
        norm2_ln_b,
        ff_0,
        ff_2,
        is_geglu,
    })
}

pub struct CogVideoX15Engine {
    backend: Arc<CudaBackend>,
    stem_vmm: VmmAllocation,
    stem_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,

    in_channels: usize,
    out_channels: usize,
    patch_size: (usize, usize, usize),
    dim: usize,
    time_embed_dim: usize,
    ff_dim: usize,
    text_dim: usize,
    num_heads: usize,
    head_dim: usize,
    num_layers: usize,
    has_int8: bool,

    patch_proj: LinearSpec,
    text_proj: LinearSpec,
    time_1: LinearSpec,
    time_2: LinearSpec,
    norm_final_w: usize,
    norm_final_b: usize,
    norm_out_linear: LinearSpec,
    norm_out_w: usize,
    norm_out_b: usize,
    proj_out: LinearSpec,

    blocks: Vec<CogVideoXBlockSpec>,
    streamer: BlockStreamer,
    hook_targets: Vec<LayerTargetDesc>,
    hook_rt: Option<AdapterHookRuntime>,
    window_layers: Vec<WindowPlanLayer>,

    pe_vmm: Option<VmmAllocation>,
    pe_cap: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

unsafe impl Send for CogVideoX15Engine {}

impl CogVideoX15Engine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open CogVideoX checkpoint {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_cogvideox_prefix(st)?;
        let mut stem = BlobBuilder::with_capacity(128 << 20);

        let (patch_proj, pw_shape) =
            pack_conv_as_linear(st, &format!("{pfx}patch_embed.proj"), &mut stem)?;
        let dim = pw_shape[0];
        let in_channels = pw_shape[1];
        let patch_size = if pw_shape.len() == 5 {
            (pw_shape[2], pw_shape[3], pw_shape[4])
        } else {
            (1, pw_shape[2], pw_shape[3])
        };
        let head_dim = 64usize;
        let num_heads = dim / head_dim;

        let text_proj = pack_linear(
            st,
            &format!("{pfx}patch_embed.text_proj"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let text_dim = text_proj.in_features;
        let time_1 = pack_linear(
            st,
            &format!("{pfx}time_embedding.linear_1"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let time_2 = pack_linear(
            st,
            &format!("{pfx}time_embedding.linear_2"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let time_embed_dim = time_2.out_features;

        let norm_final_w = pack_bf16_tensor(st, &format!("{pfx}norm_final.weight"), &mut stem)?;
        let norm_final_b = pack_bf16_tensor(st, &format!("{pfx}norm_final.bias"), &mut stem)?;
        let norm_out_linear = pack_linear(
            st,
            &format!("{pfx}norm_out.linear"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let norm_out_w = pack_bf16_tensor(st, &format!("{pfx}norm_out.norm.weight"), &mut stem)?;
        let norm_out_b = pack_bf16_tensor(st, &format!("{pfx}norm_out.norm.bias"), &mut stem)?;
        let proj_out = pack_linear(st, &format!("{pfx}proj_out"), DType::BF16, None, &mut stem)?;
        let patch_vol = patch_size.0 * patch_size.1 * patch_size.2;
        let out_channels = proj_out.out_features / patch_vol.max(1);

        let stem_vec = stem.finish_vec();
        let stem_vmm = upload_host_blob_to_vmm(backend, &stem_vec)?;

        let mut num_layers = 0usize;
        while st.contains(&format!(
            "{pfx}transformer_blocks.{num_layers}.attn1.to_q.weight"
        )) || st.contains(&format!(
            "{pfx}transformer_blocks.{num_layers}.attn1.to_q.qweight"
        )) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("CogVideoX checkpoint contains 0 transformer_blocks");
        }

        let mut block_caps = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let bp = format!("{pfx}transformer_blocks.{i}");
            let cap = estimate_packed_linear_bytes(st, &format!("{bp}.norm1.linear"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{bp}.attn1.to_q"), DType::BF16)? * 4
                + estimate_packed_linear_bytes(st, &format!("{bp}.norm2.linear"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{bp}.ff.net.0.proj"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{bp}.ff.net.2"), DType::BF16)?
                + (2 << 20);
            block_caps.push(cap);
        }

        let headroom = (1280 << 20).min(backend.vram_budget_bytes() / 3);
        let (blocks, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            headroom,
            |idx, writer: &mut SliceBlobWriter<'_>| pack_cogvideox_block(st, pfx, idx, writer),
            |idx| {
                let mut b = BlobBuilder::with_capacity(block_caps[idx]);
                let sp = pack_cogvideox_block(st, pfx, idx, &mut b)?;
                Ok((sp, b.finish_vec()))
            },
        )?;

        let ff_dim = blocks[0].ff_0.out_features;
        let has_int8 = blocks
            .iter()
            .any(|b| b.qkv.needs_quant_scratch() || b.ff_0.needs_quant_scratch());
        let mut hook_targets = Vec::with_capacity(num_layers);
        for (bi, blk) in blocks.iter().enumerate() {
            hook_targets.push(LayerTargetDesc::single(
                format!("blk.{bi}.to_out"),
                format!("transformer_blocks.{bi}.attn1.to_out.0"),
                blk.to_out.in_features,
                blk.to_out.out_features,
                false,
            ));
        }

        Ok(Self {
            backend: Arc::clone(backend),
            stem_vmm,
            stem_mirror: None,
            parked: false,
            in_channels,
            out_channels,
            patch_size,
            dim,
            time_embed_dim,
            ff_dim,
            text_dim,
            num_heads,
            head_dim,
            num_layers,
            has_int8,
            patch_proj,
            text_proj,
            time_1,
            time_2,
            norm_final_w,
            norm_final_b,
            norm_out_linear,
            norm_out_w,
            norm_out_b,
            proj_out,
            blocks,
            streamer,
            hook_targets,
            hook_rt: None,
            window_layers: Vec::new(),
            pe_vmm: None,
            pe_cap: 0,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }
    pub fn out_channels(&self) -> usize {
        self.out_channels
    }
    pub fn context_dim(&self) -> usize {
        self.text_dim
    }
    pub fn patch_size(&self) -> (usize, usize, usize) {
        self.patch_size
    }
    pub fn total_blocks(&self) -> usize {
        self.num_layers
    }
    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_vmm.mapped_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self.pe_vmm.as_ref().map(|v| v.mapped_bytes()).unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.streamer.invalidate_graphs();
        self.hook_rt = AdapterHookRuntime::compile(&self.backend, hooks, &self.hook_targets)?;
        Ok(self
            .hook_rt
            .as_ref()
            .map(|h| h.num_matched_sites())
            .unwrap_or(0))
    }

    pub fn clear_adapter_hooks(&mut self) {
        self.hook_rt = None;
        self.streamer.invalidate_graphs();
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

    pub fn set_window_plan_layers(&mut self, layers: Vec<WindowPlanLayer>) {
        self.window_layers = layers;
    }

    pub fn clear_window_plan(&mut self) {
        self.window_layers.clear();
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.streamer.invalidate_graphs();
            self.scratch_vmm = None;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    fn ensure_pe(
        &mut self,
        s_txt: usize,
        f_p: usize,
        h_p: usize,
        w_p: usize,
    ) -> Result<*const f32> {
        let s_joint = s_txt + f_p * h_p * w_p;
        let mut ids = Vec::with_capacity(s_joint * 3);
        ids.resize(s_txt * 3, 0.0f32);
        for ft in 0..f_p {
            for hp in 0..h_p {
                for wp in 0..w_p {
                    ids.push(ft as f32);
                    ids.push(hp as f32);
                    ids.push(wp as f32);
                }
            }
        }
        // `[16, 24, 24]` = 64 head_dim 3D RoPE (`theta = 10000`)
        let pe = build_comfy_embed_nd_2x2_f32(&ids, s_joint, &[16, 24, 24], 10000.0);
        let bytes = (pe.len() * 4).max(256);
        if self.pe_cap < bytes || self.pe_vmm.is_none() {
            if self.pe_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.streamer.invalidate_graphs();
            self.pe_vmm = None;
            self.pe_vmm = Some(VmmAllocation::alloc(&self.backend, bytes)?);
            self.pe_cap = bytes;
        }
        let v = self.pe_vmm.as_ref().unwrap();
        v.copy_from_host_async(0, bytemuck::cast_slice(&pe), self.backend.compute_stream())?;
        Ok(v.as_ptr() as *const f32)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_txt: usize,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(512 << 20)?;
        }
        let (pt, ph, pw) = self.patch_size;
        let f_p = f_orig.div_ceil(pt);
        let h_p = h_orig.div_ceil(ph);
        let w_p = w_orig.div_ceil(pw);
        let s_vid = f_p * h_p * w_p;
        let s_t = s_txt.max(1);
        let s_joint = s_t + s_vid;
        let d = self.dim;
        let rot_pairs = self.head_dim / 2;

        let pe_ptr = self.ensure_pe(s_t, f_p, h_p, w_p)?;
        let align = |v: usize| (v + 255) & !255;
        let max_rows = (b * s_joint).max(16);

        let mut cur = 0usize;
        let off_patch_in = cur;
        cur += align(b * s_vid * self.patch_proj.in_features * 2);
        let off_vid = cur;
        cur += align(b * s_vid * d * 2);
        let off_txt = cur;
        cur += align(b * s_t * d * 2);
        let off_temb_silu = cur;
        cur += align(b * self.time_embed_dim.max(d) * 2);
        let off_mod = cur;
        cur += align(b * 6 * d * 2);
        let off_norm = cur;
        cur += align(max_rows * d.max(self.text_dim) * 2);
        let off_qkv_ff = cur;
        cur += align(max_rows * (3 * d).max(self.ff_dim) * 2);
        let off_q = cur;
        cur += align(max_rows * d * 2);
        let off_k = cur;
        cur += align(max_rows * d * 2);
        let off_attn_out = cur;
        cur += align(max_rows * d * 2);

        let max_k = self.ff_dim.max(self.text_dim).max(d);
        let max_n = (6 * d).max(self.ff_dim).max(3 * d);
        let off_qi8 = cur;
        cur += if self.has_int8 {
            align(max_rows * max_k + 4096)
        } else {
            4096
        };
        let off_rsc = cur;
        cur += if self.has_int8 {
            align(max_rows * 4 + 4096)
        } else {
            4096
        };
        let off_ci32 = cur;
        cur += if self.has_int8 {
            align((max_rows * max_n * 4).max(32 << 20))
        } else {
            4096
        };
        let off_act = cur;
        cur += align(max_rows * max_k * 2 + 4096);

        let s_base = self.ensure_scratch(cur)?;
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_qi8) as *mut i8,
            row_scales: s_base.add(off_rsc) as *mut f32,
            c_i32: s_base.add(off_ci32) as *mut i32,
            act_buf: s_base.add(off_act) as *mut c_void,
        };
        let stream = self.backend.compute_stream();
        let stem_ptr = self.stem_vmm.as_ptr();
        let stem_u8 = stem_ptr as *const u8;

        let in_code = match x_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_patchify_3d_to_bf16(
            x_dev,
            s_base.add(off_patch_in) as *mut c_void,
            b as i32,
            self.in_channels as i32,
            f_orig as i32,
            h_orig as i32,
            w_orig as i32,
            pt as i32,
            ph as i32,
            pw as i32,
            in_code,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.patch_proj,
            stem_ptr,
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
            s_base.add(off_vid) as *mut c_void,
            &lscratch,
        )?;

        let ctx_b = if b_ctx == b {
            context_bf16_dev
        } else {
            dk_copy_2d_strided_bf16(
                context_bf16_dev,
                0,
                self.text_dim as i64,
                s_base.add(off_norm) as *mut c_void,
                (s_t * self.text_dim) as i64,
                self.text_dim as i64,
                b as i32,
                s_t as i32,
                self.text_dim as i32,
                stream,
            );
            s_base.add(off_norm) as *const c_void
        };
        exec_linear(
            &self.backend,
            &self.text_proj,
            stem_ptr,
            ctx_b,
            b * s_t,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_txt) as *mut c_void,
            &lscratch,
        )?;

        let mut t_b = Vec::with_capacity(b);
        for bi in 0..b {
            t_b.push(timesteps_host[bi.min(timesteps_host.len() - 1)]);
        }
        let t_sin = build_flux_timestep_embedding_bf16(&t_b, self.time_1.in_features, 1.0);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_mod,
            bytemuck::cast_slice(&t_sin),
            stream,
        )?;
        exec_linear(
            &self.backend,
            &self.time_1,
            stem_ptr,
            s_base.add(off_mod) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_norm) as *mut c_void,
            &lscratch,
        )?;
        dk_silu_bf16(
            s_base.add(off_norm) as *const c_void,
            s_base.add(off_norm) as *mut c_void,
            (b * self.time_1.out_features) as i64,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.time_2,
            stem_ptr,
            s_base.add(off_norm) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_temb_silu) as *mut c_void,
            &lscratch,
        )?;
        dk_silu_bf16(
            s_base.add(off_temb_silu) as *const c_void,
            s_base.add(off_temb_silu) as *mut c_void,
            (b * self.time_embed_dim) as i64,
            stream,
        );

        let blocks_ref = &self.blocks;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;

        let vid_ptr = s_base.add(off_vid) as *mut c_void;
        let txt_ptr = s_base.add(off_txt) as *mut c_void;
        let temb_ptr = s_base.add(off_temb_silu) as *const c_void;
        let mod_ptr = s_base.add(off_mod);
        let norm_ptr = s_base.add(off_norm);
        let qkv_ff_ptr = s_base.add(off_qkv_ff);
        let q_ptr = s_base.add(off_q) as *mut c_void;
        let k_ptr = s_base.add(off_k) as *mut c_void;
        let attn_out_ptr = s_base.add(off_attn_out);

        self.streamer.run_all(None, |bi, blk_ptr, be| {
            let b_stream = be.compute_stream();
            let blk = &blocks_ref[bi];
            let blk_u8 = blk_ptr as *const u8;

            // `norm1` (`CogVideoXLayerNormZero`: `(v_shift, v_scale, v_gate, t_shift, t_scale, t_gate)`)
            exec_linear(
                be,
                &blk.norm1_linear,
                blk_ptr,
                temb_ptr,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                mod_ptr as *mut c_void,
                &lscratch,
            )?;
            // Pack `[norm_txt | norm_vid]` into `norm_ptr [b, s_joint, d]`
            dk_layernorm_adaln_bf16(
                txt_ptr,
                blk_u8.add(blk.norm1_ln_w) as *const c_void,
                blk_u8.add(blk.norm1_ln_b) as *const c_void,
                mod_ptr.add(3 * d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                mod_ptr.add(4 * d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                attn_out_ptr as *mut c_void,
                b as i32,
                s_t as i32,
                d as i32,
                1e-5,
                b_stream,
            );
            dk_copy_2d_strided_bf16(
                attn_out_ptr as *const c_void,
                (s_t * d) as i64,
                d as i64,
                norm_ptr as *mut c_void,
                (s_joint * d) as i64,
                d as i64,
                b as i32,
                s_t as i32,
                d as i32,
                b_stream,
            );
            dk_layernorm_adaln_bf16(
                vid_ptr,
                blk_u8.add(blk.norm1_ln_w) as *const c_void,
                blk_u8.add(blk.norm1_ln_b) as *const c_void,
                mod_ptr as *const c_void,
                (6 * d) as i64,
                0,
                mod_ptr.add(d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                attn_out_ptr as *mut c_void,
                b as i32,
                s_vid as i32,
                d as i32,
                1e-5,
                b_stream,
            );
            dk_copy_2d_strided_bf16(
                attn_out_ptr as *const c_void,
                (s_vid * d) as i64,
                d as i64,
                norm_ptr.add(s_t * d * 2) as *mut c_void,
                (s_joint * d) as i64,
                d as i64,
                b as i32,
                s_vid as i32,
                d as i32,
                b_stream,
            );

            exec_linear(
                be,
                &blk.qkv,
                blk_ptr,
                norm_ptr as *const c_void,
                b * s_joint,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                qkv_ff_ptr as *mut c_void,
                &lscratch,
            )?;
            let qkv_s = 3 * d;
            // Extract Q and K, apply optional per-head LayerNorm(head_dim) + 2x2 3D RoPE
            dk_copy_2d_strided_bf16(
                qkv_ff_ptr as *const c_void,
                (s_joint * qkv_s) as i64,
                qkv_s as i64,
                q_ptr,
                (s_joint * d) as i64,
                d as i64,
                b as i32,
                s_joint as i32,
                d as i32,
                b_stream,
            );
            dk_copy_2d_strided_bf16(
                qkv_ff_ptr.add(d * 2) as *const c_void,
                (s_joint * qkv_s) as i64,
                qkv_s as i64,
                k_ptr,
                (s_joint * d) as i64,
                d as i64,
                b as i32,
                s_joint as i32,
                d as i32,
                b_stream,
            );
            if let Some((qw, qb)) = blk.norm_q {
                dk_layer_norm_bf16(
                    q_ptr,
                    blk_u8.add(qw) as *const c_void,
                    blk_u8.add(qb) as *const c_void,
                    q_ptr,
                    (b * s_joint * num_heads) as i64,
                    head_dim as i64,
                    1e-6,
                    b_stream,
                );
            }
            if let Some((kw, kb)) = blk.norm_k {
                dk_layer_norm_bf16(
                    k_ptr,
                    blk_u8.add(kw) as *const c_void,
                    blk_u8.add(kb) as *const c_void,
                    k_ptr,
                    (b * s_joint * num_heads) as i64,
                    head_dim as i64,
                    1e-6,
                    b_stream,
                );
            }
            dk_rms_rope_2x2_strided_bf16(
                q_ptr,
                (s_joint * d) as i64,
                d as i64,
                std::ptr::null(),
                pe_ptr,
                1,
                rot_pairs as i32,
                q_ptr,
                (s_joint * d) as i64,
                d as i64,
                b as i32,
                s_joint as i32,
                num_heads as i32,
                head_dim as i32,
                0, // norm_mode = 0 (RoPE only!)
                1e-6,
                b_stream,
            );
            dk_rms_rope_2x2_strided_bf16(
                k_ptr,
                (s_joint * d) as i64,
                d as i64,
                std::ptr::null(),
                pe_ptr,
                1,
                rot_pairs as i32,
                k_ptr,
                (s_joint * d) as i64,
                d as i64,
                b as i32,
                s_joint as i32,
                num_heads as i32,
                head_dim as i32,
                0,
                1e-6,
                b_stream,
            );

            flash_attn_bf16_strided_out_pag_aware(
                q_ptr,
                s_joint * d,
                d,
                k_ptr,
                s_joint * d,
                d,
                qkv_ff_ptr.add(2 * d * 2) as *const c_void,
                s_joint * qkv_s,
                qkv_s,
                attn_out_ptr as *mut c_void,
                s_joint * d,
                d,
                b,
                s_joint,
                s_joint,
                num_heads,
                num_heads,
                head_dim,
                false,
                b_stream,
            )?;
            exec_linear(
                be,
                &blk.to_out,
                blk_ptr,
                attn_out_ptr as *const c_void,
                b * s_joint,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                norm_ptr as *mut c_void,
                &lscratch,
            )?;
            dk_gated_residual_adaln_bf16(
                txt_ptr,
                norm_ptr as *const c_void,
                (s_joint * d) as i64,
                d as i64,
                mod_ptr.add(5 * d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                std::ptr::null(),
                1,
                b as i32,
                s_t as i32,
                d as i32,
                b_stream,
            );
            dk_gated_residual_adaln_bf16(
                vid_ptr,
                norm_ptr.add(s_t * d * 2) as *const c_void,
                (s_joint * d) as i64,
                d as i64,
                mod_ptr.add(2 * d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                std::ptr::null(),
                1,
                b as i32,
                s_vid as i32,
                d as i32,
                b_stream,
            );

            // `norm2` + `ff`
            exec_linear(
                be,
                &blk.norm2_linear,
                blk_ptr,
                temb_ptr,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                mod_ptr as *mut c_void,
                &lscratch,
            )?;
            dk_layernorm_adaln_bf16(
                txt_ptr,
                blk_u8.add(blk.norm2_ln_w) as *const c_void,
                blk_u8.add(blk.norm2_ln_b) as *const c_void,
                mod_ptr.add(3 * d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                mod_ptr.add(4 * d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                attn_out_ptr as *mut c_void,
                b as i32,
                s_t as i32,
                d as i32,
                1e-5,
                b_stream,
            );
            dk_copy_2d_strided_bf16(
                attn_out_ptr as *const c_void,
                (s_t * d) as i64,
                d as i64,
                norm_ptr as *mut c_void,
                (s_joint * d) as i64,
                d as i64,
                b as i32,
                s_t as i32,
                d as i32,
                b_stream,
            );
            dk_layernorm_adaln_bf16(
                vid_ptr,
                blk_u8.add(blk.norm2_ln_w) as *const c_void,
                blk_u8.add(blk.norm2_ln_b) as *const c_void,
                mod_ptr as *const c_void,
                (6 * d) as i64,
                0,
                mod_ptr.add(d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                attn_out_ptr as *mut c_void,
                b as i32,
                s_vid as i32,
                d as i32,
                1e-5,
                b_stream,
            );
            dk_copy_2d_strided_bf16(
                attn_out_ptr as *const c_void,
                (s_vid * d) as i64,
                d as i64,
                norm_ptr.add(s_t * d * 2) as *mut c_void,
                (s_joint * d) as i64,
                d as i64,
                b as i32,
                s_vid as i32,
                d as i32,
                b_stream,
            );

            exec_linear(
                be,
                &blk.ff_0,
                blk_ptr,
                norm_ptr as *const c_void,
                b * s_joint,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                qkv_ff_ptr as *mut c_void,
                &lscratch,
            )?;
            let ff_in_ptr = if blk.is_geglu {
                dk_geglu_bf16(
                    qkv_ff_ptr as *const c_void,
                    q_ptr,
                    (b * s_joint) as i64,
                    blk.ff_2.in_features as i32,
                    b_stream,
                );
                q_ptr as *const c_void
            } else {
                dk_gelu_exact_bf16(
                    qkv_ff_ptr as *const c_void,
                    qkv_ff_ptr as *mut c_void,
                    (b * s_joint * blk.ff_0.out_features) as i64,
                    b_stream,
                );
                qkv_ff_ptr as *const c_void
            };
            exec_linear(
                be,
                &blk.ff_2,
                blk_ptr,
                ff_in_ptr,
                b * s_joint,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                norm_ptr as *mut c_void,
                &lscratch,
            )?;
            dk_gated_residual_adaln_bf16(
                txt_ptr,
                norm_ptr as *const c_void,
                (s_joint * d) as i64,
                d as i64,
                mod_ptr.add(5 * d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                std::ptr::null(),
                1,
                b as i32,
                s_t as i32,
                d as i32,
                b_stream,
            );
            dk_gated_residual_adaln_bf16(
                vid_ptr,
                norm_ptr.add(s_t * d * 2) as *const c_void,
                (s_joint * d) as i64,
                d as i64,
                mod_ptr.add(2 * d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                std::ptr::null(),
                1,
                b as i32,
                s_vid as i32,
                d as i32,
                b_stream,
            );
            Ok(())
        })?;

        // `norm_final` -> `norm_out` -> `proj_out` -> unpatchify (`c_innermost = 1`)
        dk_layer_norm_bf16(
            vid_ptr,
            stem_u8.add(self.norm_final_w) as *const c_void,
            stem_u8.add(self.norm_final_b) as *const c_void,
            vid_ptr,
            (b * s_vid) as i64,
            d as i64,
            1e-5,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.norm_out_linear,
            stem_ptr,
            temb_ptr,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            mod_ptr as *mut c_void,
            &lscratch,
        )?;
        // Note `AdaLayerNorm` in diffusers `CogVideoX`: `shift, scale = linear(silu(temb)).chunk(2)`
        dk_layernorm_adaln_bf16(
            vid_ptr,
            stem_u8.add(self.norm_out_w) as *const c_void,
            stem_u8.add(self.norm_out_b) as *const c_void,
            mod_ptr as *const c_void,
            (2 * d) as i64,
            0,
            mod_ptr.add(d * 2) as *const c_void,
            (2 * d) as i64,
            0,
            std::ptr::null(),
            std::ptr::null(),
            1,
            norm_ptr as *mut c_void,
            b as i32,
            s_vid as i32,
            d as i32,
            1e-5,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.proj_out,
            stem_ptr,
            norm_ptr as *const c_void,
            b * s_vid,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            attn_out_ptr as *mut c_void,
            &lscratch,
        )?;
        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            attn_out_ptr as *const c_void,
            (s_vid * self.proj_out.out_features) as i64,
            out_dev,
            b as i32,
            self.out_channels as i32,
            f_orig as i32,
            h_orig as i32,
            w_orig as i32,
            pt as i32,
            ph as i32,
            pw as i32,
            1,
            out_code,
            stream,
        );
        Ok(())
    }
}

impl ParkableStage for CogVideoX15Engine {
    fn stage_name(&self) -> &str {
        "CogVideoX-1.5"
    }
    fn is_parked(&self) -> bool {
        self.parked
    }
    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        self.backend.sync_compute()?;
        let mut freed =
            park_vmm_with_mirror(&self.backend, &mut self.stem_vmm, &mut self.stem_mirror)?;
        freed += self.streamer.park_to_pinned_host()?;
        if let Some(v) = self.pe_vmm.take() {
            freed += v.mapped_bytes();
            self.pe_cap = 0;
        }
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
            self.scratch_cap = 0;
        }
        self.parked = true;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(0);
        }
        let mut mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.stem_vmm, &self.stem_mirror)?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}
