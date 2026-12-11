//! Flagship Image MMDiT & Sparse-MoE DiT Engines:
//! 1. `Sd3MmditEngine` (`SD3.0 2B`, `SD3.5 Medium` `MMDiT-X` dual image self-attention, `SD3.5 Large` & `Turbo` 8B)
//! 2. `HiDreamEngine` (`HiDream-I1 Full / Dev / Fast` & `HiDream-E1 / E1.1` 17B Sparse-MoE MMDiT)
//!
//! Both engines execute on `BlockStreamer` (96 GiB full VMM residency + 24 GiB / 8 GiB async DMA streaming +
//! per-block `CUgraph` capture), `exec_linear` (transparently supporting `BF16`, `FP16`, `FP8`, `FP8+SVD`,
//! `MXFP8`, `NVFP4`, `INT8`, `GGUF`, and `MixedSiblings`), `AdapterHookRuntime` dynamic LoRA hooks,
//! `ParkableStage` zero-fragmentation hugepage mirroring, `SkipLayerGuidance` (`BlockStreamer` block skip),
//! and `PerturbedAttentionGuidance` (`flash_attn_bf16_pag_aware`).

use crate::flux::{build_comfy_embed_nd_2x2_f32, build_flux_timestep_embedding_bf16};
use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_bias_add_residual_bf16, dk_copy_2d_strided_bf16,
    dk_gated_residual_adaln_bf16, dk_gelu_tanh_bf16, dk_layernorm_adaln_bf16,
    dk_negate_inplace_any, dk_patchify_3d_ex_to_bf16, dk_rms_norm_bf16,
    dk_rms_rope_2x2_strided_bf16, dk_silu_bf16, dk_swiglu_bf16, dk_unpatchify_3d_from_bf16,
    EpilogueMode, InputAct,
};
use dinkster_nn::adapter_hooks::{AdapterHookRuntime, AdapterHookSpec, LayerTargetDesc};
use dinkster_nn::orchestrator::{
    park_vmm_with_mirror, resume_vmm_from_mirror, ExactFootprint, ParkableStage,
};
use dinkster_nn::runtime_ext::flash_attn_bf16_pag_aware;
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, par_copy_bytes,
    BlobBuilder, BlobSink, BlockStreamer, LinearEncoding, LinearScratch, LinearSpec,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::collections::HashSet;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const SD3_LN_EPS: f32 = 1e-6;
const SD3_QK_RMS_EPS: f32 = 1e-6;
const HIDREAM_LN_EPS: f32 = 1e-6;
const HIDREAM_RMS_EPS: f32 = 1e-5;

fn upload_stem_vmm(backend: &Arc<CudaBackend>, stem_bytes: &[u8]) -> Result<VmmAllocation> {
    let vmm = VmmAllocation::alloc(backend, stem_bytes.len().max(4096))?;
    if !stem_bytes.is_empty() {
        let chunk_cap = stem_bytes.len().min(32 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = backend.compute_stream();
        let mut off = 0usize;
        while off < stem_bytes.len() {
            let take = (stem_bytes.len() - off).min(chunk_cap);
            par_copy_bytes(
                &mut pinned.as_mut_slice()[..take],
                &stem_bytes[off..off + take],
            );
            vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            backend.sync_compute()?;
            off += take;
        }
    }
    Ok(vmm)
}

fn pack_optional_rmsnorm_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<Option<usize>> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.scale");
    if st.contains(&w_key) {
        Ok(Some(builder.push_aligned(&st.read_bf16_bytes(&w_key)?)))
    } else if st.contains(&s_key) {
        Ok(Some(builder.push_aligned(&st.read_bf16_bytes(&s_key)?)))
    } else {
        Ok(None)
    }
}

/// Packs a `Conv2d(in_ch, out_ch, k=p, s=p)` patch-embedding weight `[out_ch, in_ch, p, p]` (and optional bias)
/// as a standard `[out_ch, in_ch * p * p]` BF16 linear so `exec_linear` runs over `dk_patchify_3d_ex_to_bf16(..., c_innermost=0)`.
fn pack_conv2d_patch_embed_as_linear(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    let w_key = format!("{prefix}.weight");
    let meta = st.meta(&w_key)?;
    if meta.shape.len() == 2 {
        return pack_linear(st, prefix, DType::BF16, None, builder);
    }
    if meta.shape.len() != 4 {
        bail!(
            "Expected 2D or 4D patch embed weight at {w_key}, got {:?}",
            meta.shape
        );
    }
    let out_features = meta.shape[0];
    let in_features = meta.shape[1] * meta.shape[2] * meta.shape[3];
    let w_bytes = st.read_bf16_bytes(&w_key)?;
    let weight_offset = builder.push_aligned(&w_bytes);
    let b_key = format!("{prefix}.bias");
    let bias_off = if st.contains(&b_key) {
        Some(builder.push_aligned(&st.read_bf16_bytes(&b_key)?))
    } else {
        None
    };
    Ok(LinearSpec {
        out_features,
        in_features,
        encoding: LinearEncoding::Dense {
            dtype: DType::BF16,
            w_off: weight_offset,
            bias_off,
        },
    })
}

fn archive_has_quant_weights(st: &SafetensorsFile) -> bool {
    st.tensor_names().any(|k| {
        st.meta(k)
            .map(|m| !matches!(m.dtype, DType::BF16 | DType::F16 | DType::F32))
            .unwrap_or(false)
    })
}

// ============================================================================
// 1. `Sd3MmditEngine` (`SD3.0 2B`, `SD3.5 Medium` `MMDiT-X`, `SD3.5 Large` / `Turbo`)
// ============================================================================

#[derive(Debug, Clone)]
struct Sd3MlpEmbedder {
    fc0: LinearSpec,
    fc2: LinearSpec,
}

#[derive(Debug, Clone)]
struct Sd3SelfAttn2Spec {
    qkv: LinearSpec,
    ln_q_off: Option<usize>,
    ln_k_off: Option<usize>,
    proj: LinearSpec,
}

#[derive(Debug, Clone)]
struct Sd3JointBlockSpec {
    x_adaln: LinearSpec, // [6*D, D] (MMDiT) or [9*D, D] (MMDiT-X dual self-attn)
    x_qkv: LinearSpec,
    x_ln_q_off: Option<usize>,
    x_ln_k_off: Option<usize>,
    x_proj: LinearSpec,
    x_mlp_fc1: LinearSpec,
    x_mlp_fc2: LinearSpec,
    x_attn2: Option<Sd3SelfAttn2Spec>,

    ctx_pre_only: bool,
    ctx_adaln: LinearSpec, // [2*D, D] when `pre_only`, else [6*D, D]
    ctx_qkv: LinearSpec,
    ctx_ln_q_off: Option<usize>,
    ctx_ln_k_off: Option<usize>,
    ctx_proj: Option<LinearSpec>,
    ctx_mlp_fc1: Option<LinearSpec>,
    ctx_mlp_fc2: Option<LinearSpec>,
}

#[derive(Debug, Clone, Copy)]
struct Sd3BlockHooks {
    x_adaln: usize,
    x_qkv: usize,
    x_proj: usize,
    x_mlp_fc1: usize,
    x_mlp_fc2: usize,
    x_attn2_qkv: Option<usize>,
    x_attn2_proj: Option<usize>,
    ctx_adaln: usize,
    ctx_qkv: usize,
    ctx_proj: Option<usize>,
    ctx_mlp_fc1: Option<usize>,
    ctx_mlp_fc2: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct Sd3StemHooks {
    x_embedder: usize,
    context_embedder: usize,
    t_fc0: usize,
    t_fc2: usize,
    y_fc0: Option<usize>,
    y_fc2: Option<usize>,
    final_adaln: usize,
    final_linear: usize,
}

pub fn detect_sd3_prefix(st: &SafetensorsFile) -> Option<&'static str> {
    for cand in [
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "",
    ] {
        if st.contains(&format!("{cand}x_embedder.proj.weight"))
            && st.contains(&format!("{cand}joint_blocks.0.x_block.attn.qkv.weight"))
            && st.contains(&format!("{cand}context_embedder.weight"))
        {
            return Some(cand);
        }
    }
    None
}

/// Generates ComfyUI's fallback 2D sinusoidal positional embedding (`val_center = 7.5, val_magnitude = 7.5`).
fn build_sd3_2d_sincos_pos_embed_bf16(h_p: usize, w_p: usize, dim: usize) -> Vec<bf16> {
    let half_d = dim / 2;
    let quarter_d = half_d / 2;
    let mut omegas = Vec::with_capacity(quarter_d);
    for i in 0..quarter_d {
        omegas.push(1.0f64 / 10000.0f64.powf((i as f64) / (quarter_d as f64)));
    }
    let mut out = vec![bf16::from_f32(0.0); h_p * w_p * dim];
    for yi in 0..h_p {
        let gy = if h_p > 1 {
            7.5 - 7.5 + 15.0 * (yi as f64) / ((h_p - 1) as f64)
        } else {
            7.5
        };
        for xi in 0..w_p {
            let gx = if w_p > 1 {
                7.5 - 7.5 + 15.0 * (xi as f64) / ((w_p - 1) as f64)
            } else {
                7.5
            };
            let row = &mut out[(yi * w_p + xi) * dim..(yi * w_p + xi + 1) * dim];
            for (k, &w) in omegas.iter().enumerate() {
                row[k] = bf16::from_f32((gy * w).sin() as f32);
                row[quarter_d + k] = bf16::from_f32((gy * w).cos() as f32);
                row[half_d + k] = bf16::from_f32((gx * w).sin() as f32);
                row[half_d + quarter_d + k] = bf16::from_f32((gx * w).cos() as f32);
            }
        }
    }
    out
}

pub struct Sd3MmditEngine {
    backend: Arc<CudaBackend>,
    stem_head_vmm: VmmAllocation,
    stem_head_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,

    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    context_in_dim: usize,
    adm_in_channels: Option<usize>,
    depth: usize,
    has_dual_self_attn: bool,
    has_quant: bool,

    pos_embed_grid_bf16: Option<(usize, Vec<u16>)>, // (grid_m, [grid_m * grid_m * hidden_size] BF16 bits)
    pos_crop_vmm: Option<VmmAllocation>,
    pos_crop_key: (usize, usize, usize, usize),

    x_embedder: LinearSpec,
    context_embedder: LinearSpec,
    t_embedder: Sd3MlpEmbedder,
    y_embedder: Option<Sd3MlpEmbedder>,
    final_adaln: LinearSpec,
    final_linear: LinearSpec,

    blocks: Vec<Sd3JointBlockSpec>,
    streamer: BlockStreamer,

    hook_targets: Vec<LayerTargetDesc>,
    stem_hooks: Sd3StemHooks,
    block_hooks: Vec<Sd3BlockHooks>,
    hook_rt: Option<AdapterHookRuntime>,

    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    warmed_sigs: HashSet<u64>,
}

impl Sd3MmditEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open SD3 checkpoint {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_sd3_prefix(st)
            .context("Checkpoint does not match SD3 / SD3.5 MMDiT architecture")?;
        let has_quant = archive_has_quant_weights(st);

        let xm = st.meta(&format!("{pfx}x_embedder.proj.weight"))?;
        let (hidden_size, in_channels, patch_size) = match xm.shape.as_slice() {
            &[d, c, ph, _] => (d, c, ph),
            &[d, cp2] => (d, cp2 / 4, 2),
            other => bail!("Unexpected SD3 x_embedder.proj.weight shape {:?}", other),
        };
        let head_dim = 64usize;
        let num_heads = hidden_size / head_dim;

        let pos_embed_grid_bf16 = if st.contains(&format!("{pfx}pos_embed")) {
            let pm = st.meta(&format!("{pfx}pos_embed"))?;
            let n_patches = if pm.shape.len() == 3 {
                pm.shape[1]
            } else {
                pm.shape[0]
            };
            let grid_m = (n_patches as f64).sqrt().round() as usize;
            if grid_m * grid_m != n_patches {
                bail!("SD3 pos_embed patch count {n_patches} is not a perfect square");
            }
            let raw = st.read_bf16_bytes(&format!("{pfx}pos_embed"))?;
            let u16_vec: Vec<u16> = bytemuck::cast_slice::<u8, u16>(&raw).to_vec();
            Some((grid_m, u16_vec))
        } else {
            None
        };

        let mut stem_builder = BlobBuilder::with_capacity(64 << 20);
        let mut hook_targets = Vec::new();
        let push_single =
            |targets: &mut Vec<LayerTargetDesc>, name: String, sp: &LinearSpec| -> usize {
                let id = targets.len();
                targets.push(LayerTargetDesc::single(
                    name.clone(),
                    name,
                    sp.in_features,
                    sp.out_features,
                    false,
                ));
                id
            };

        let x_embedder = pack_conv2d_patch_embed_as_linear(
            st,
            &format!("{pfx}x_embedder.proj"),
            &mut stem_builder,
        )?;
        let hk_x_emb = push_single(
            &mut hook_targets,
            "x_embedder.proj".to_string(),
            &x_embedder,
        );

        let context_embedder = pack_linear(
            st,
            &format!("{pfx}context_embedder"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let context_in_dim = context_embedder.in_features;
        let hk_ctx_emb = push_single(
            &mut hook_targets,
            "context_embedder".to_string(),
            &context_embedder,
        );

        let t_fc0 = pack_linear(
            st,
            &format!("{pfx}t_embedder.mlp.0"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let t_fc2 = pack_linear(
            st,
            &format!("{pfx}t_embedder.mlp.2"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let hk_t0 = push_single(&mut hook_targets, "t_embedder.mlp.0".to_string(), &t_fc0);
        let hk_t2 = push_single(&mut hook_targets, "t_embedder.mlp.2".to_string(), &t_fc2);
        let t_embedder = Sd3MlpEmbedder {
            fc0: t_fc0,
            fc2: t_fc2,
        };

        let (adm_in_channels, y_embedder, hk_y0, hk_y2) =
            if st.contains(&format!("{pfx}y_embedder.mlp.0.weight")) {
                let y0 = pack_linear(
                    st,
                    &format!("{pfx}y_embedder.mlp.0"),
                    DType::BF16,
                    None,
                    &mut stem_builder,
                )?;
                let y2 = pack_linear(
                    st,
                    &format!("{pfx}y_embedder.mlp.2"),
                    DType::BF16,
                    None,
                    &mut stem_builder,
                )?;
                let adm = y0.in_features;
                let h0 = push_single(&mut hook_targets, "y_embedder.mlp.0".to_string(), &y0);
                let h2 = push_single(&mut hook_targets, "y_embedder.mlp.2".to_string(), &y2);
                (
                    Some(adm),
                    Some(Sd3MlpEmbedder { fc0: y0, fc2: y2 }),
                    Some(h0),
                    Some(h2),
                )
            } else {
                (None, None, None, None)
            };

        let final_adaln = pack_linear(
            st,
            &format!("{pfx}final_layer.adaLN_modulation.1"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let final_linear = pack_linear(
            st,
            &format!("{pfx}final_layer.linear"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let out_channels = final_linear.out_features / (patch_size * patch_size);
        let hk_fa = push_single(
            &mut hook_targets,
            "final_layer.adaLN_modulation.1".to_string(),
            &final_adaln,
        );
        let hk_fl = push_single(
            &mut hook_targets,
            "final_layer.linear".to_string(),
            &final_linear,
        );
        let stem_hooks = Sd3StemHooks {
            x_embedder: hk_x_emb,
            context_embedder: hk_ctx_emb,
            t_fc0: hk_t0,
            t_fc2: hk_t2,
            y_fc0: hk_y0,
            y_fc2: hk_y2,
            final_adaln: hk_fa,
            final_linear: hk_fl,
        };

        let stem_vec = stem_builder.finish_vec();
        let stem_head_vmm = upload_stem_vmm(backend, &stem_vec)?;

        let mut depth = 0usize;
        while st.contains(&format!(
            "{pfx}joint_blocks.{depth}.x_block.attn.qkv.weight"
        )) {
            depth += 1;
        }
        if depth == 0 {
            bail!("SD3 checkpoint contains 0 joint_blocks");
        }

        let mut max_blk_bytes = 0usize;
        for bi in 0..depth {
            let bp = format!("{pfx}joint_blocks.{bi}");
            let mut est = 4096usize;
            for sub in [
                "x_block.adaLN_modulation.1",
                "x_block.attn.qkv",
                "x_block.attn.proj",
                "x_block.mlp.fc1",
                "x_block.mlp.fc2",
                "x_block.attn2.qkv",
                "x_block.attn2.proj",
                "context_block.adaLN_modulation.1",
                "context_block.attn.qkv",
                "context_block.attn.proj",
                "context_block.mlp.fc1",
                "context_block.mlp.fc2",
            ] {
                let p = format!("{bp}.{sub}");
                if st.contains(&format!("{p}.weight")) {
                    est += estimate_packed_linear_bytes(st, &p, DType::BF16)? + 512;
                }
            }
            max_blk_bytes = max_blk_bytes.max(est);
        }

        let headroom = (1536 << 20).min(backend.vram_budget_bytes() / 4);
        let mut host_blobs = Vec::with_capacity(depth);
        let mut blocks = Vec::with_capacity(depth);
        let mut block_hooks = Vec::with_capacity(depth);
        let mut has_dual_self_attn = false;

        for bi in 0..depth {
            let bp = format!("{pfx}joint_blocks.{bi}");
            let mut w = BlobBuilder::with_capacity(max_blk_bytes + 65536);

            let x_adaln = pack_linear(
                st,
                &format!("{bp}.x_block.adaLN_modulation.1"),
                DType::BF16,
                None,
                &mut w,
            )?;
            let x_qkv = pack_linear(
                st,
                &format!("{bp}.x_block.attn.qkv"),
                DType::BF16,
                None,
                &mut w,
            )?;
            let x_ln_q_off =
                pack_optional_rmsnorm_bf16(st, &format!("{bp}.x_block.attn.ln_q"), &mut w)?;
            let x_ln_k_off =
                pack_optional_rmsnorm_bf16(st, &format!("{bp}.x_block.attn.ln_k"), &mut w)?;
            let x_proj = pack_linear(
                st,
                &format!("{bp}.x_block.attn.proj"),
                DType::BF16,
                None,
                &mut w,
            )?;
            let x_mlp_fc1 = pack_linear(
                st,
                &format!("{bp}.x_block.mlp.fc1"),
                DType::BF16,
                None,
                &mut w,
            )?;
            let x_mlp_fc2 = pack_linear(
                st,
                &format!("{bp}.x_block.mlp.fc2"),
                DType::BF16,
                None,
                &mut w,
            )?;

            let (x_attn2, hk_a2_qkv, hk_a2_proj) = if st
                .contains(&format!("{bp}.x_block.attn2.qkv.weight"))
            {
                has_dual_self_attn = true;
                let qkv2 = pack_linear(
                    st,
                    &format!("{bp}.x_block.attn2.qkv"),
                    DType::BF16,
                    None,
                    &mut w,
                )?;
                let lq2 =
                    pack_optional_rmsnorm_bf16(st, &format!("{bp}.x_block.attn2.ln_q"), &mut w)?;
                let lk2 =
                    pack_optional_rmsnorm_bf16(st, &format!("{bp}.x_block.attn2.ln_k"), &mut w)?;
                let pr2 = pack_linear(
                    st,
                    &format!("{bp}.x_block.attn2.proj"),
                    DType::BF16,
                    None,
                    &mut w,
                )?;
                let hq = push_single(
                    &mut hook_targets,
                    format!("joint_blocks.{bi}.x_block.attn2.qkv"),
                    &qkv2,
                );
                let hp = push_single(
                    &mut hook_targets,
                    format!("joint_blocks.{bi}.x_block.attn2.proj"),
                    &pr2,
                );
                (
                    Some(Sd3SelfAttn2Spec {
                        qkv: qkv2,
                        ln_q_off: lq2,
                        ln_k_off: lk2,
                        proj: pr2,
                    }),
                    Some(hq),
                    Some(hp),
                )
            } else {
                (None, None, None)
            };

            let ctx_adaln = pack_linear(
                st,
                &format!("{bp}.context_block.adaLN_modulation.1"),
                DType::BF16,
                None,
                &mut w,
            )?;
            let ctx_qkv = pack_linear(
                st,
                &format!("{bp}.context_block.attn.qkv"),
                DType::BF16,
                None,
                &mut w,
            )?;
            let ctx_ln_q_off =
                pack_optional_rmsnorm_bf16(st, &format!("{bp}.context_block.attn.ln_q"), &mut w)?;
            let ctx_ln_k_off =
                pack_optional_rmsnorm_bf16(st, &format!("{bp}.context_block.attn.ln_k"), &mut w)?;

            let ctx_pre_only = !st.contains(&format!("{bp}.context_block.attn.proj.weight"));
            let (ctx_proj, ctx_mlp_fc1, ctx_mlp_fc2, hk_cp, hk_cf1, hk_cf2) = if ctx_pre_only {
                (None, None, None, None, None, None)
            } else {
                let cp = pack_linear(
                    st,
                    &format!("{bp}.context_block.attn.proj"),
                    DType::BF16,
                    None,
                    &mut w,
                )?;
                let cf1 = pack_linear(
                    st,
                    &format!("{bp}.context_block.mlp.fc1"),
                    DType::BF16,
                    None,
                    &mut w,
                )?;
                let cf2 = pack_linear(
                    st,
                    &format!("{bp}.context_block.mlp.fc2"),
                    DType::BF16,
                    None,
                    &mut w,
                )?;
                let hcp = push_single(
                    &mut hook_targets,
                    format!("joint_blocks.{bi}.context_block.attn.proj"),
                    &cp,
                );
                let hf1 = push_single(
                    &mut hook_targets,
                    format!("joint_blocks.{bi}.context_block.mlp.fc1"),
                    &cf1,
                );
                let hf2 = push_single(
                    &mut hook_targets,
                    format!("joint_blocks.{bi}.context_block.mlp.fc2"),
                    &cf2,
                );
                (
                    Some(cp),
                    Some(cf1),
                    Some(cf2),
                    Some(hcp),
                    Some(hf1),
                    Some(hf2),
                )
            };

            host_blobs.push(w.finish_vec());

            let hk_xa = push_single(
                &mut hook_targets,
                format!("joint_blocks.{bi}.x_block.adaLN_modulation.1"),
                &x_adaln,
            );
            let hk_xq = push_single(
                &mut hook_targets,
                format!("joint_blocks.{bi}.x_block.attn.qkv"),
                &x_qkv,
            );
            let hk_xp = push_single(
                &mut hook_targets,
                format!("joint_blocks.{bi}.x_block.attn.proj"),
                &x_proj,
            );
            let hk_xf1 = push_single(
                &mut hook_targets,
                format!("joint_blocks.{bi}.x_block.mlp.fc1"),
                &x_mlp_fc1,
            );
            let hk_xf2 = push_single(
                &mut hook_targets,
                format!("joint_blocks.{bi}.x_block.mlp.fc2"),
                &x_mlp_fc2,
            );
            let hk_ca = push_single(
                &mut hook_targets,
                format!("joint_blocks.{bi}.context_block.adaLN_modulation.1"),
                &ctx_adaln,
            );
            let hk_cq = push_single(
                &mut hook_targets,
                format!("joint_blocks.{bi}.context_block.attn.qkv"),
                &ctx_qkv,
            );

            blocks.push(Sd3JointBlockSpec {
                x_adaln,
                x_qkv,
                x_ln_q_off,
                x_ln_k_off,
                x_proj,
                x_mlp_fc1,
                x_mlp_fc2,
                x_attn2,
                ctx_pre_only,
                ctx_adaln,
                ctx_qkv,
                ctx_ln_q_off,
                ctx_ln_k_off,
                ctx_proj,
                ctx_mlp_fc1,
                ctx_mlp_fc2,
            });
            block_hooks.push(Sd3BlockHooks {
                x_adaln: hk_xa,
                x_qkv: hk_xq,
                x_proj: hk_xp,
                x_mlp_fc1: hk_xf1,
                x_mlp_fc2: hk_xf2,
                x_attn2_qkv: hk_a2_qkv,
                x_attn2_proj: hk_a2_proj,
                ctx_adaln: hk_ca,
                ctx_qkv: hk_cq,
                ctx_proj: hk_cp,
                ctx_mlp_fc1: hk_cf1,
                ctx_mlp_fc2: hk_cf2,
            });
        }
        let streamer = BlockStreamer::build(backend, host_blobs, headroom)?;

        Ok(Self {
            backend: Arc::clone(backend),
            stem_head_vmm,
            stem_head_mirror: None,
            parked: false,
            in_channels,
            out_channels,
            patch_size,
            hidden_size,
            num_heads,
            head_dim,
            context_in_dim,
            adm_in_channels,
            depth,
            has_dual_self_attn,
            has_quant,
            pos_embed_grid_bf16,
            pos_crop_vmm: None,
            pos_crop_key: (0, 0, 0, 0),
            x_embedder,
            context_embedder,
            t_embedder,
            y_embedder,
            final_adaln,
            final_linear,
            blocks,
            streamer,
            hook_targets,
            stem_hooks,
            block_hooks,
            hook_rt: None,
            scratch_vmm: None,
            scratch_cap: 0,
            warmed_sigs: HashSet::new(),
        })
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
    pub fn adm_in_channels(&self) -> Option<usize> {
        self.adm_in_channels
    }
    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }
    pub fn total_blocks(&self) -> usize {
        self.depth
    }
    pub fn has_dual_self_attn(&self) -> bool {
        self.has_dual_self_attn
    }
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_head_vmm.mapped_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self
                .pos_crop_vmm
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
        if self.hook_rt.is_some() {
            self.backend.sync_compute()?;
        }
        self.warmed_sigs.clear();
        self.streamer.invalidate_graphs();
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

    fn ensure_cropped_pos_embed(
        &mut self,
        h_p: usize,
        w_p: usize,
        y_off_p: usize,
        x_off_p: usize,
        full_hp: usize,
        full_wp: usize,
    ) -> Result<*const c_void> {
        let key = (
            h_p ^ (full_hp << 16),
            w_p ^ (full_wp << 16),
            y_off_p,
            x_off_p,
        );
        if self.pos_crop_key == key && self.pos_crop_vmm.is_some() {
            return Ok(self.pos_crop_vmm.as_ref().unwrap().as_ptr());
        }
        let d = self.hidden_size;
        let bytes_vec: Vec<u8> = if let Some((grid_m, ref grid_u16)) = self.pos_embed_grid_bf16 {
            let top_base = grid_m.saturating_sub(full_hp) / 2;
            let left_base = grid_m.saturating_sub(full_wp) / 2;
            let mut crop = vec![0u16; h_p * w_p * d];
            for yi in 0..h_p {
                let gy = (top_base + y_off_p + yi).min(grid_m - 1);
                for xi in 0..w_p {
                    let gx = (left_base + x_off_p + xi).min(grid_m - 1);
                    let src_off = (gy * grid_m + gx) * d;
                    let dst_off = (yi * w_p + xi) * d;
                    crop[dst_off..dst_off + d].copy_from_slice(&grid_u16[src_off..src_off + d]);
                }
            }
            bytemuck::cast_slice::<u16, u8>(&crop).to_vec()
        } else {
            let full = build_sd3_2d_sincos_pos_embed_bf16(full_hp.max(h_p), full_wp.max(w_p), d);
            let fw = full_wp.max(w_p);
            let mut crop = Vec::with_capacity(h_p * w_p * d);
            for yi in 0..h_p {
                let gy = (y_off_p + yi).min(full_hp.max(h_p) - 1);
                for xi in 0..w_p {
                    let gx = (x_off_p + xi).min(fw - 1);
                    let s = (gy * fw + gx) * d;
                    crop.extend_from_slice(&full[s..s + d]);
                }
            }
            bytemuck::cast_slice::<bf16, u8>(&crop).to_vec()
        };

        let needed = bytes_vec.len().max(256);
        let cur_cap = self
            .pos_crop_vmm
            .as_ref()
            .map(|v| v.len_bytes())
            .unwrap_or(0);
        if cur_cap < needed {
            if self.pos_crop_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
            self.pos_crop_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
        }
        let vmm = self.pos_crop_vmm.as_ref().unwrap();
        vmm.copy_from_host_async(0, &bytes_vec, self.backend.compute_stream())?;
        self.pos_crop_key = key;
        Ok(vmm.as_ptr())
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
            self.scratch_vmm = None;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32], // DiscreteFlow `sigma * 1000.0`
        context_bf16_dev: *const c_void,
        s_txt: usize,
        y_bf16_dev: *const c_void,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        h_orig: usize,
        w_orig: usize,
        tile_yx_patch_off: (f32, f32),
        full_spatial_hw: Option<(usize, usize)>,
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(512 << 20)?;
        }
        let p = self.patch_size;
        let h_p = h_orig / p;
        let w_p = w_orig / p;
        if h_p == 0 || w_p == 0 {
            bail!("SD3 spatial size ({h_orig}, {w_orig}) smaller than patch_size {p}");
        }
        let (fh, fw) = full_spatial_hw.unwrap_or((h_orig, w_orig));
        let pos_ptr = self.ensure_cropped_pos_embed(
            h_p,
            w_p,
            tile_yx_patch_off.0.max(0.0).round() as usize,
            tile_yx_patch_off.1.max(0.0).round() as usize,
            (fh / p).max(h_p),
            (fw / p).max(w_p),
        )?;

        let s_img = h_p * w_p;
        let s_tot = s_txt + s_img;
        let d = self.hidden_size;
        let mlp_d = 4 * d;
        let align = |v: usize| (v + 255) & !255;

        let max_rows = b * s_tot.max(s_img);
        let max_k = mlp_d.max(self.context_in_dim).max(3 * d);
        let max_n = (9 * d).max(mlp_d);

        let mut cur = 0usize;
        let off_x_buf = cur;
        cur += align(b * s_img * d * 2);
        let off_ctx_buf = cur;
        cur += align(b * s_txt.max(1) * d * 2);
        let off_patch_in = cur;
        cur += align(b * s_img * self.x_embedder.in_features * 2);
        let off_t_sin = cur;
        cur += align(b * 256 * 2);
        let off_c_vec = cur;
        cur += align(b * d * 2);
        let off_silu_c = cur;
        cur += align(b * d * 2);
        let off_y_zero = cur;
        cur += align(b * self.adm_in_channels.unwrap_or(256) * 2);

        let off_mod_x = cur;
        cur += align(b * 9 * d * 2);
        let off_mod_ctx = cur;
        cur += align(b * 6 * d * 2);

        let off_norm1 = cur;
        cur += align(max_rows * d * 2);
        let off_norm2 = cur;
        cur += align(max_rows * d * 2);
        let off_qkv_ctx = cur;
        cur += align(b * s_txt.max(1) * 3 * d * 2);
        let off_qkv_x = cur;
        cur += align(b * s_img * 3 * d * 2);
        let off_joint_q = cur;
        cur += align(b * s_tot * d * 2);
        let off_joint_k = cur;
        cur += align(b * s_tot * d * 2);
        let off_joint_v = cur;
        cur += align(b * s_tot * d * 2);
        let off_attn_out = cur;
        cur += align(b * s_tot * d * 2);
        let off_proj_out = cur;
        cur += align(max_rows * d * 2);
        let off_mlp_mid = cur;
        cur += align(max_rows * mlp_d * 2);

        let off_q_i8 = cur;
        cur += if self.has_quant {
            align(max_rows * max_k + 4096)
        } else {
            4096
        };
        let off_row_sc = cur;
        cur += if self.has_quant {
            align(max_rows * 4 + 4096)
        } else {
            4096
        };
        let off_c_i32 = cur;
        cur += if self.has_quant {
            align((max_rows * max_n * 4).max(32 << 20))
        } else {
            4096
        };
        let off_act_buf = cur;
        cur += align(max_rows * max_k.max(2 * d) * 2 + 65536);
        let off_hook_mid = cur;
        cur += self
            .hook_rt
            .as_ref()
            .map(|h| h.scratch_bytes_for_rows(max_rows))
            .unwrap_or(4096);

        let s_base = self.ensure_scratch(cur)?;
        let stem_base = self.stem_head_vmm.as_ptr();
        let stream = self.backend.compute_stream();
        let hook_mid = s_base.add(off_hook_mid) as *mut c_void;
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };

        // 1. Patchify `[B, C, H, W]` -> `x_embedder` + center-cropped `[1, S_img, D]` `pos_embed`.
        let in_code = match x_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_patchify_3d_ex_to_bf16(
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
            0,
            in_code,
            stream,
        );
        let x_buf = s_base.add(off_x_buf) as *mut c_void;
        exec_linear(
            &self.backend,
            &self.x_embedder,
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
            x_buf,
            &lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hooks.x_embedder,
                s_base.add(off_patch_in) as *const c_void,
                x_buf,
                hook_mid,
                b,
                s_img,
                std::ptr::null(),
                false,
            )?;
        }
        for bi in 0..b {
            let x_bi = (x_buf as *mut u8).add(bi * s_img * d * 2) as *mut c_void;
            dk_add_inplace_bf16(x_bi, pos_ptr, (s_img * d) as i64, stream);
        }

        // 2. `context_embedder(context)`
        let ctx_buf = s_base.add(off_ctx_buf) as *mut c_void;
        if s_txt > 0 {
            exec_linear(
                &self.backend,
                &self.context_embedder,
                stem_base,
                context_bf16_dev,
                b * s_txt,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ctx_buf,
                &lscratch,
            )?;
            if let Some(ref rt) = self.hook_rt {
                rt.exec_site_idx_bf16(
                    self.stem_hooks.context_embedder,
                    context_bf16_dev,
                    ctx_buf,
                    hook_mid,
                    b,
                    s_txt,
                    std::ptr::null(),
                    false,
                )?;
            }
        }

        // 3. `c = t_embedder(t_sin) + y_embedder(y)` -> `silu_c = silu(c)`
        let mut t_vec = Vec::with_capacity(b);
        for bi in 0..b {
            let tr = timesteps_host[bi.min(timesteps_host.len() - 1)];
            let t_scaled = if tr <= 1.0001 { tr * 1000.0 } else { tr };
            t_vec.push(t_scaled);
        }
        let t_sin = build_flux_timestep_embedding_bf16(&t_vec, 256, 1.0);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_t_sin,
            bytemuck::cast_slice(&t_sin),
            stream,
        )?;
        let c_vec = s_base.add(off_c_vec) as *mut c_void;
        let silu_c = s_base.add(off_silu_c) as *mut c_void;
        exec_linear(
            &self.backend,
            &self.t_embedder.fc0,
            stem_base,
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
            silu_c,
            &lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hooks.t_fc0,
                s_base.add(off_t_sin) as *const c_void,
                silu_c,
                hook_mid,
                b,
                1,
                std::ptr::null(),
                false,
            )?;
        }
        dk_silu_bf16(silu_c, silu_c, (b * d) as i64, stream);
        exec_linear(
            &self.backend,
            &self.t_embedder.fc2,
            stem_base,
            silu_c,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            c_vec,
            &lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hooks.t_fc2,
                silu_c,
                c_vec,
                hook_mid,
                b,
                1,
                std::ptr::null(),
                false,
            )?;
        }

        if let (Some(ref ye), Some(adm_c)) = (&self.y_embedder, self.adm_in_channels) {
            let y_eff = if y_bf16_dev.is_null() {
                dinkster_hal::memset_async(
                    s_base.add(off_y_zero) as *mut c_void,
                    0,
                    b * adm_c * 2,
                    stream,
                )?;
                s_base.add(off_y_zero) as *const c_void
            } else {
                y_bf16_dev
            };
            exec_linear(
                &self.backend,
                &ye.fc0,
                stem_base,
                y_eff,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                silu_c,
                &lscratch,
            )?;
            if let (Some(ref rt), Some(hy0)) = (&self.hook_rt, self.stem_hooks.y_fc0) {
                rt.exec_site_idx_bf16(hy0, y_eff, silu_c, hook_mid, b, 1, std::ptr::null(), false)?;
            }
            dk_silu_bf16(silu_c, silu_c, (b * d) as i64, stream);
            exec_linear(
                &self.backend,
                &ye.fc2,
                stem_base,
                silu_c,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::AddResidual,
                c_vec,
                std::ptr::null(),
                std::ptr::null(),
                c_vec,
                &lscratch,
            )?;
            if let (Some(ref rt), Some(hy2)) = (&self.hook_rt, self.stem_hooks.y_fc2) {
                rt.exec_site_idx_bf16(hy2, silu_c, c_vec, hook_mid, b, 1, std::ptr::null(), false)?;
            }
        }
        dk_silu_bf16(c_vec, silu_c, (b * d) as i64, stream);

        // 4. Stream all `joint_blocks` on `BlockStreamer`
        let hook_mask = self
            .hook_rt
            .as_ref()
            .map(|h| h.active_hook_bitmask() & 0xFFFF)
            .unwrap_or(0);
        let sig = (hook_mask << 48)
            | ((b as u64) << 44)
            | ((s_txt as u64) << 28)
            | ((h_p as u64) << 14)
            | (w_p as u64);
        let graph_sig = if self.warmed_sigs.contains(&sig) {
            Some(sig)
        } else {
            None
        };

        let blocks_ref = &self.blocks;
        let bhooks_ref = &self.block_hooks;
        let hook_rt_ref = self.hook_rt.as_ref();
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;

        let mod_x_ptr = s_base.add(off_mod_x);
        let mod_ctx_ptr = s_base.add(off_mod_ctx);
        let norm1_ptr = s_base.add(off_norm1) as *mut c_void;
        let norm2_ptr = s_base.add(off_norm2) as *mut c_void;
        let qkv_ctx_ptr = s_base.add(off_qkv_ctx);
        let qkv_x_ptr = s_base.add(off_qkv_x);
        let joint_q_ptr = s_base.add(off_joint_q);
        let joint_k_ptr = s_base.add(off_joint_k);
        let joint_v_ptr = s_base.add(off_joint_v);
        let attn_out_ptr = s_base.add(off_attn_out);
        let proj_out_ptr = s_base.add(off_proj_out) as *mut c_void;
        let mlp_mid_ptr = s_base.add(off_mlp_mid) as *mut c_void;

        // Split `[rows, 3*D]` QKV into `[rows, D]` Q, K, V (with optional per-head `RMSNorm(64)` on Q and K)
        let split_qkv_into = |be: &CudaBackend,
                              qkv_src: *const u8,
                              rows_b: usize,
                              seq_s: usize,
                              ln_q: Option<*const c_void>,
                              ln_k: Option<*const c_void>,
                              dst_q: *mut u8,
                              dst_k: *mut u8,
                              dst_v: *mut u8,
                              dst_b_stride_elems: usize,
                              dst_tok_off_elems: usize| {
            let st_s = be.compute_stream();
            for comp in 0..3usize {
                let dst_base = match comp {
                    0 => dst_q,
                    1 => dst_k,
                    _ => dst_v,
                };
                dk_copy_2d_strided_bf16(
                    qkv_src.add(comp * d * 2) as *const c_void,
                    (seq_s * 3 * d) as i64,
                    (3 * d) as i64,
                    dst_base.add(dst_tok_off_elems * 2) as *mut c_void,
                    dst_b_stride_elems as i64,
                    d as i64,
                    rows_b as i32,
                    seq_s as i32,
                    d as i32,
                    st_s,
                );
            }
            if let Some(wq) = ln_q {
                for bi in 0..rows_b {
                    let qp =
                        dst_q.add((bi * dst_b_stride_elems + dst_tok_off_elems) * 2) as *mut c_void;
                    dk_rms_norm_bf16(
                        qp,
                        wq,
                        qp,
                        (seq_s * num_heads) as i64,
                        head_dim as i64,
                        SD3_QK_RMS_EPS,
                        0,
                        st_s,
                    );
                }
            }
            if let Some(wk) = ln_k {
                for bi in 0..rows_b {
                    let kp =
                        dst_k.add((bi * dst_b_stride_elems + dst_tok_off_elems) * 2) as *mut c_void;
                    dk_rms_norm_bf16(
                        kp,
                        wk,
                        kp,
                        (seq_s * num_heads) as i64,
                        head_dim as i64,
                        SD3_QK_RMS_EPS,
                        0,
                        st_s,
                    );
                }
            }
        };

        self.streamer.run_all(graph_sig, |bi, blk_ptr, be| {
            let b_stream = be.compute_stream();
            let blk = &blocks_ref[bi];
            let bh = &bhooks_ref[bi];
            let blk_u8 = blk_ptr as *const u8;

            // `x_adaln` (`6*D` or `9*D`) and `ctx_adaln` (`2*D` or `6*D`)
            exec_linear(
                be,
                &blk.x_adaln,
                blk_ptr,
                silu_c,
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
            if let Some(rt) = hook_rt_ref {
                rt.exec_site_idx_bf16(
                    bh.x_adaln,
                    silu_c,
                    mod_x_ptr as *mut c_void,
                    hook_mid,
                    b,
                    1,
                    std::ptr::null(),
                    false,
                )?;
            }
            let x_mod_stride = blk.x_adaln.out_features as i64;
            let x_sh1 = mod_x_ptr as *const c_void;
            let x_sc1 = mod_x_ptr.add(d * 2) as *const c_void;
            let x_gt1 = mod_x_ptr.add(2 * d * 2) as *const c_void;
            let x_sh2 = mod_x_ptr.add(3 * d * 2) as *const c_void;
            let x_sc2 = mod_x_ptr.add(4 * d * 2) as *const c_void;
            let x_gt2 = mod_x_ptr.add(5 * d * 2) as *const c_void;

            // Image `x_block` modulated `norm1` -> `qkv` -> `joint_{q,k,v}[:, s_txt..s_tot]`
            dk_layernorm_adaln_bf16(
                x_buf,
                std::ptr::null(),
                std::ptr::null(),
                x_sh1,
                x_mod_stride,
                0,
                x_sc1,
                x_mod_stride,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                norm1_ptr,
                b as i32,
                s_img as i32,
                d as i32,
                SD3_LN_EPS,
                b_stream,
            );
            exec_linear(
                be,
                &blk.x_qkv,
                blk_ptr,
                norm1_ptr,
                b * s_img,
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
            if let Some(rt) = hook_rt_ref {
                rt.exec_site_idx_bf16(
                    bh.x_qkv,
                    norm1_ptr,
                    qkv_x_ptr as *mut c_void,
                    hook_mid,
                    b,
                    s_img,
                    std::ptr::null(),
                    false,
                )?;
            }
            split_qkv_into(
                be,
                qkv_x_ptr,
                b,
                s_img,
                blk.x_ln_q_off.map(|o| blk_u8.add(o) as *const c_void),
                blk.x_ln_k_off.map(|o| blk_u8.add(o) as *const c_void),
                joint_q_ptr,
                joint_k_ptr,
                joint_v_ptr,
                s_tot * d,
                s_txt * d,
            );

            // Context `context_block` `norm1` -> `qkv` -> `joint_{q,k,v}[:, 0..s_txt]`
            let c_mod_stride = blk.ctx_adaln.out_features as i64;
            if s_txt > 0 {
                exec_linear(
                    be,
                    &blk.ctx_adaln,
                    blk_ptr,
                    silu_c,
                    b,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    mod_ctx_ptr as *mut c_void,
                    &lscratch,
                )?;
                if let Some(rt) = hook_rt_ref {
                    rt.exec_site_idx_bf16(
                        bh.ctx_adaln,
                        silu_c,
                        mod_ctx_ptr as *mut c_void,
                        hook_mid,
                        b,
                        1,
                        std::ptr::null(),
                        false,
                    )?;
                }
                let c_sh1 = mod_ctx_ptr as *const c_void;
                let c_sc1 = mod_ctx_ptr.add(d * 2) as *const c_void;
                dk_layernorm_adaln_bf16(
                    ctx_buf,
                    std::ptr::null(),
                    std::ptr::null(),
                    c_sh1,
                    c_mod_stride,
                    0,
                    c_sc1,
                    c_mod_stride,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    norm1_ptr,
                    b as i32,
                    s_txt as i32,
                    d as i32,
                    SD3_LN_EPS,
                    b_stream,
                );
                exec_linear(
                    be,
                    &blk.ctx_qkv,
                    blk_ptr,
                    norm1_ptr,
                    b * s_txt,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    qkv_ctx_ptr as *mut c_void,
                    &lscratch,
                )?;
                if let Some(rt) = hook_rt_ref {
                    rt.exec_site_idx_bf16(
                        bh.ctx_qkv,
                        norm1_ptr,
                        qkv_ctx_ptr as *mut c_void,
                        hook_mid,
                        b,
                        s_txt,
                        std::ptr::null(),
                        false,
                    )?;
                }
                split_qkv_into(
                    be,
                    qkv_ctx_ptr,
                    b,
                    s_txt,
                    blk.ctx_ln_q_off.map(|o| blk_u8.add(o) as *const c_void),
                    blk.ctx_ln_k_off.map(|o| blk_u8.add(o) as *const c_void),
                    joint_q_ptr,
                    joint_k_ptr,
                    joint_v_ptr,
                    s_tot * d,
                    0,
                );
            }

            // Joint `[context, x]` SDPA (`PAG`-aware)
            let _sink_hint = dinkster_kernels::AttentionSinkHintGuard::new(s_txt as u32);
            flash_attn_bf16_pag_aware(
                joint_q_ptr as *const c_void,
                s_tot * d,
                d,
                joint_k_ptr as *const c_void,
                s_tot * d,
                d,
                joint_v_ptr as *const c_void,
                s_tot * d,
                d,
                attn_out_ptr as *mut c_void,
                b,
                s_tot,
                s_tot,
                num_heads,
                num_heads,
                head_dim,
                false,
                b_stream,
            )?;

            // Extract image slice `attn_out[:, s_txt..s_tot]` -> `x_proj` -> `x += gate_msa * x_proj`
            let x_attn_src = if b == 1 {
                attn_out_ptr.add(s_txt * d * 2) as *const c_void
            } else {
                dk_copy_2d_strided_bf16(
                    attn_out_ptr.add(s_txt * d * 2) as *const c_void,
                    (s_tot * d) as i64,
                    d as i64,
                    norm1_ptr,
                    (s_img * d) as i64,
                    d as i64,
                    b as i32,
                    s_img as i32,
                    d as i32,
                    b_stream,
                );
                norm1_ptr as *const c_void
            };
            exec_linear(
                be,
                &blk.x_proj,
                blk_ptr,
                x_attn_src,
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
                    bh.x_proj,
                    x_attn_src,
                    proj_out_ptr,
                    hook_mid,
                    b,
                    s_img,
                    std::ptr::null(),
                    false,
                )?;
            }

            // Optional `MMDiT-X` (`SD3.5 Medium` layers `0..12`) parallel pure-image `attn2`!
            // Note: `attn2` modulates the ORIGINAL pre-`attn1` `x_buf` (`norm1(x) * (1 + scale_msa2) + shift_msa2`)
            // BEFORE `gate_msa * attn1` is added onto `x_buf` (`mmdit.py:555-588`)!
            if let Some(ref a2) = blk.x_attn2 {
                let x_sh_a2 = mod_x_ptr.add(6 * d * 2) as *const c_void;
                let x_sc_a2 = mod_x_ptr.add(7 * d * 2) as *const c_void;
                let x_gt_a2 = mod_x_ptr.add(8 * d * 2) as *const c_void;
                dk_layernorm_adaln_bf16(
                    x_buf,
                    std::ptr::null(),
                    std::ptr::null(),
                    x_sh_a2,
                    x_mod_stride,
                    0,
                    x_sc_a2,
                    x_mod_stride,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    norm2_ptr,
                    b as i32,
                    s_img as i32,
                    d as i32,
                    SD3_LN_EPS,
                    b_stream,
                );
                // First add `gate_msa * attn1_proj` onto `x_buf` now that `norm2_ptr` has captured pre-attn1 `x_buf`!
                dk_gated_residual_adaln_bf16(
                    x_buf,
                    proj_out_ptr,
                    (s_img * d) as i64,
                    d as i64,
                    x_gt1,
                    x_mod_stride,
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
                    &a2.qkv,
                    blk_ptr,
                    norm2_ptr,
                    b * s_img,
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
                if let (Some(rt), Some(hq2)) = (hook_rt_ref, bh.x_attn2_qkv) {
                    rt.exec_site_idx_bf16(
                        hq2,
                        norm2_ptr,
                        qkv_x_ptr as *mut c_void,
                        hook_mid,
                        b,
                        s_img,
                        std::ptr::null(),
                        false,
                    )?;
                }
                split_qkv_into(
                    be,
                    qkv_x_ptr,
                    b,
                    s_img,
                    a2.ln_q_off.map(|o| blk_u8.add(o) as *const c_void),
                    a2.ln_k_off.map(|o| blk_u8.add(o) as *const c_void),
                    joint_q_ptr,
                    joint_k_ptr,
                    joint_v_ptr,
                    s_img * d,
                    0,
                );
                flash_attn_bf16_pag_aware(
                    joint_q_ptr as *const c_void,
                    s_img * d,
                    d,
                    joint_k_ptr as *const c_void,
                    s_img * d,
                    d,
                    joint_v_ptr as *const c_void,
                    s_img * d,
                    d,
                    norm1_ptr,
                    b,
                    s_img,
                    s_img,
                    num_heads,
                    num_heads,
                    head_dim,
                    false,
                    b_stream,
                )?;
                exec_linear(
                    be,
                    &a2.proj,
                    blk_ptr,
                    norm1_ptr,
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
                if let (Some(rt), Some(hp2)) = (hook_rt_ref, bh.x_attn2_proj) {
                    rt.exec_site_idx_bf16(
                        hp2,
                        norm1_ptr,
                        proj_out_ptr,
                        hook_mid,
                        b,
                        s_img,
                        std::ptr::null(),
                        false,
                    )?;
                }
                dk_gated_residual_adaln_bf16(
                    x_buf,
                    proj_out_ptr,
                    (s_img * d) as i64,
                    d as i64,
                    x_gt_a2,
                    x_mod_stride,
                    0,
                    std::ptr::null(),
                    1,
                    b as i32,
                    s_img as i32,
                    d as i32,
                    b_stream,
                );
            } else {
                dk_gated_residual_adaln_bf16(
                    x_buf,
                    proj_out_ptr,
                    (s_img * d) as i64,
                    d as i64,
                    x_gt1,
                    x_mod_stride,
                    0,
                    std::ptr::null(),
                    1,
                    b as i32,
                    s_img as i32,
                    d as i32,
                    b_stream,
                );
            }

            // `x_block` MLP (`GELU_tanh`)
            dk_layernorm_adaln_bf16(
                x_buf,
                std::ptr::null(),
                std::ptr::null(),
                x_sh2,
                x_mod_stride,
                0,
                x_sc2,
                x_mod_stride,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                norm1_ptr,
                b as i32,
                s_img as i32,
                d as i32,
                SD3_LN_EPS,
                b_stream,
            );
            exec_linear(
                be,
                &blk.x_mlp_fc1,
                blk_ptr,
                norm1_ptr,
                b * s_img,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                mlp_mid_ptr,
                &lscratch,
            )?;
            if let Some(rt) = hook_rt_ref {
                rt.exec_site_idx_bf16(
                    bh.x_mlp_fc1,
                    norm1_ptr,
                    mlp_mid_ptr,
                    hook_mid,
                    b,
                    s_img,
                    std::ptr::null(),
                    false,
                )?;
            }
            dk_gelu_tanh_bf16(
                mlp_mid_ptr,
                mlp_mid_ptr,
                (b * s_img * mlp_d) as i64,
                b_stream,
            );
            exec_linear(
                be,
                &blk.x_mlp_fc2,
                blk_ptr,
                mlp_mid_ptr,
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
                    bh.x_mlp_fc2,
                    mlp_mid_ptr,
                    proj_out_ptr,
                    hook_mid,
                    b,
                    s_img,
                    std::ptr::null(),
                    false,
                )?;
            }
            dk_gated_residual_adaln_bf16(
                x_buf,
                proj_out_ptr,
                (s_img * d) as i64,
                d as i64,
                x_gt2,
                x_mod_stride,
                0,
                std::ptr::null(),
                1,
                b as i32,
                s_img as i32,
                d as i32,
                b_stream,
            );

            // `context_block` post-attention (`!ctx_pre_only`)
            if !blk.ctx_pre_only && s_txt > 0 {
                let c_gt1 = mod_ctx_ptr.add(2 * d * 2) as *const c_void;
                let c_sh2 = mod_ctx_ptr.add(3 * d * 2) as *const c_void;
                let c_sc2 = mod_ctx_ptr.add(4 * d * 2) as *const c_void;
                let c_gt2 = mod_ctx_ptr.add(5 * d * 2) as *const c_void;

                let c_attn_src = if b == 1 {
                    attn_out_ptr as *const c_void
                } else {
                    dk_copy_2d_strided_bf16(
                        attn_out_ptr as *const c_void,
                        (s_tot * d) as i64,
                        d as i64,
                        norm1_ptr,
                        (s_txt * d) as i64,
                        d as i64,
                        b as i32,
                        s_txt as i32,
                        d as i32,
                        b_stream,
                    );
                    norm1_ptr as *const c_void
                };
                let cp_spec = blk.ctx_proj.as_ref().unwrap();
                exec_linear(
                    be,
                    cp_spec,
                    blk_ptr,
                    c_attn_src,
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
                if let (Some(rt), Some(hcp)) = (hook_rt_ref, bh.ctx_proj) {
                    rt.exec_site_idx_bf16(
                        hcp,
                        c_attn_src,
                        proj_out_ptr,
                        hook_mid,
                        b,
                        s_txt,
                        std::ptr::null(),
                        false,
                    )?;
                }
                dk_gated_residual_adaln_bf16(
                    ctx_buf,
                    proj_out_ptr,
                    (s_txt * d) as i64,
                    d as i64,
                    c_gt1,
                    c_mod_stride,
                    0,
                    std::ptr::null(),
                    1,
                    b as i32,
                    s_txt as i32,
                    d as i32,
                    b_stream,
                );

                dk_layernorm_adaln_bf16(
                    ctx_buf,
                    std::ptr::null(),
                    std::ptr::null(),
                    c_sh2,
                    c_mod_stride,
                    0,
                    c_sc2,
                    c_mod_stride,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    norm1_ptr,
                    b as i32,
                    s_txt as i32,
                    d as i32,
                    SD3_LN_EPS,
                    b_stream,
                );
                let cf1 = blk.ctx_mlp_fc1.as_ref().unwrap();
                let cf2 = blk.ctx_mlp_fc2.as_ref().unwrap();
                exec_linear(
                    be,
                    cf1,
                    blk_ptr,
                    norm1_ptr,
                    b * s_txt,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    mlp_mid_ptr,
                    &lscratch,
                )?;
                if let (Some(rt), Some(hf1)) = (hook_rt_ref, bh.ctx_mlp_fc1) {
                    rt.exec_site_idx_bf16(
                        hf1,
                        norm1_ptr,
                        mlp_mid_ptr,
                        hook_mid,
                        b,
                        s_txt,
                        std::ptr::null(),
                        false,
                    )?;
                }
                dk_gelu_tanh_bf16(
                    mlp_mid_ptr,
                    mlp_mid_ptr,
                    (b * s_txt * cf1.out_features) as i64,
                    b_stream,
                );
                exec_linear(
                    be,
                    cf2,
                    blk_ptr,
                    mlp_mid_ptr,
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
                if let (Some(rt), Some(hf2)) = (hook_rt_ref, bh.ctx_mlp_fc2) {
                    rt.exec_site_idx_bf16(
                        hf2,
                        mlp_mid_ptr,
                        proj_out_ptr,
                        hook_mid,
                        b,
                        s_txt,
                        std::ptr::null(),
                        false,
                    )?;
                }
                dk_gated_residual_adaln_bf16(
                    ctx_buf,
                    proj_out_ptr,
                    (s_txt * d) as i64,
                    d as i64,
                    c_gt2,
                    c_mod_stride,
                    0,
                    std::ptr::null(),
                    1,
                    b as i32,
                    s_txt as i32,
                    d as i32,
                    b_stream,
                );
            }
            Ok(())
        })?;
        self.warmed_sigs.insert(sig);

        // 5. `final_layer`: `shift, scale = adaLN(silu_c)` -> `linear` -> `unpatchify`
        exec_linear(
            &self.backend,
            &self.final_adaln,
            stem_base,
            silu_c,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            mod_ctx_ptr as *mut c_void,
            &lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hooks.final_adaln,
                silu_c,
                mod_ctx_ptr as *mut c_void,
                hook_mid,
                b,
                1,
                std::ptr::null(),
                false,
            )?;
        }
        dk_layernorm_adaln_bf16(
            x_buf,
            std::ptr::null(),
            std::ptr::null(),
            mod_ctx_ptr as *const c_void,
            (2 * d) as i64,
            0,
            mod_ctx_ptr.add(d * 2) as *const c_void,
            (2 * d) as i64,
            0,
            std::ptr::null(),
            std::ptr::null(),
            1,
            norm1_ptr,
            b as i32,
            s_img as i32,
            d as i32,
            SD3_LN_EPS,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.final_linear,
            stem_base,
            norm1_ptr,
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
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hooks.final_linear,
                norm1_ptr,
                proj_out_ptr,
                hook_mid,
                b,
                s_img,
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
            (s_img * self.final_linear.out_features) as i64,
            out_dev,
            b as i32,
            self.out_channels as i32,
            1,
            h_orig as i32,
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

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "sd3_mmdit",
            self.stem_head_vmm.len_bytes() + self.streamer.mapped_vmm_bytes(),
            scratch_estimate_bytes,
            Vec::new(),
        )
    }
}

impl ParkableStage for Sd3MmditEngine {
    fn stage_name(&self) -> &str {
        "sd3_mmdit"
    }
    fn is_parked(&self) -> bool {
        self.parked
    }
    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        self.backend.sync_compute()?;
        self.warmed_sigs.clear();
        let mut freed = 0usize;
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        if let Some(v) = self.pos_crop_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.pos_crop_key = (0, 0, 0, 0);
        freed += self.streamer.park_to_pinned_host()?;
        freed += park_vmm_with_mirror(
            &self.backend,
            &mut self.stem_head_vmm,
            &mut self.stem_head_mirror,
        )?;
        self.parked = true;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = resume_vmm_from_mirror(
            &self.backend,
            &mut self.stem_head_vmm,
            &self.stem_head_mirror,
        )?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}

// ============================================================================
// 2. `HiDreamEngine` (`HiDream-I1 Full / Dev / Fast` & `HiDream-E1 / E1.1` 17B MoE)
// ============================================================================

const HIDREAM_LLAMA_LAYERS_48: [usize; 48] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31,
];

#[derive(Debug, Clone)]
struct HiDreamSwiGluSpec {
    w13: LinearSpec, // `[2 * hidden, dim]` (`[w1 (gate); w3 (up)]`)
    w2: LinearSpec,  // `[dim, hidden]`
    inter_dim: usize,
}

#[derive(Debug, Clone)]
struct HiDreamMoeSpec {
    gate: LinearSpec, // `[num_experts (4), dim]`
    experts: Vec<HiDreamSwiGluSpec>,
    shared: HiDreamSwiGluSpec,
}

#[derive(Debug, Clone)]
struct HiDreamDoubleBlockSpec {
    adaln: LinearSpec, // `[12 * dim, dim]`
    qkv_i: LinearSpec,
    q_rms_i_off: usize,
    k_rms_i_off: usize,
    out_i: LinearSpec,
    qkv_t: LinearSpec,
    q_rms_t_off: usize,
    k_rms_t_off: usize,
    out_t: LinearSpec,
    ff_t: HiDreamSwiGluSpec,
    ff_i: HiDreamMoeSpec,
}

#[derive(Debug, Clone)]
struct HiDreamSingleBlockSpec {
    adaln: LinearSpec, // `[6 * dim, dim]`
    qkv: LinearSpec,
    q_rms_off: usize,
    k_rms_off: usize,
    out: LinearSpec,
    ff_i: HiDreamMoeSpec,
}

#[derive(Debug, Clone)]
enum HiDreamBlockSpec {
    Double(HiDreamDoubleBlockSpec),
    Single(HiDreamSingleBlockSpec),
}

pub fn detect_hidream_prefix(st: &SafetensorsFile) -> Option<&'static str> {
    for cand in ["model.diffusion_model.", "diffusion_model.", ""] {
        if st.contains(&format!(
            "{cand}double_stream_blocks.0.block.attn1.to_q.weight"
        )) && st.contains(&format!("{cand}caption_projection.0.linear.weight"))
        {
            return Some(cand);
        }
    }
    None
}

fn pack_hidream_swiglu(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<HiDreamSwiGluSpec> {
    let w13 = pack_combined_linears(
        st,
        &[&format!("{prefix}.w1"), &format!("{prefix}.w3")],
        DType::BF16,
        builder,
    )?;
    let w2 = pack_linear(st, &format!("{prefix}.w2"), DType::BF16, None, builder)?;
    let inter_dim = w2.in_features;
    Ok(HiDreamSwiGluSpec { w13, w2, inter_dim })
}

fn pack_hidream_moe(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<HiDreamMoeSpec> {
    let gate = pack_linear(st, &format!("{prefix}.gate"), DType::BF16, None, builder)?;
    let num_experts = gate.out_features;
    let mut experts = Vec::with_capacity(num_experts);
    for ei in 0..num_experts {
        experts.push(pack_hidream_swiglu(
            st,
            &format!("{prefix}.experts.{ei}"),
            builder,
        )?);
    }
    let shared = pack_hidream_swiglu(st, &format!("{prefix}.shared_experts"), builder)?;
    Ok(HiDreamMoeSpec {
        gate,
        experts,
        shared,
    })
}

pub struct HiDreamEngine {
    backend: Arc<CudaBackend>,
    stem_head_vmm: VmmAllocation,
    stem_head_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,

    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    context_in_dim: usize,
    pooled_in_dim: usize,
    num_double: usize,
    num_single: usize,
    max_expert_inter: usize,
    has_quant: bool,

    x_embedder: LinearSpec,
    t_lin1: LinearSpec,
    t_lin2: LinearSpec,
    p_lin1: LinearSpec,
    p_lin2: LinearSpec,
    caption_projections: Vec<LinearSpec>, // 49 linears (`0..47` Llama layers, `48` T5-XXL)
    final_adaln: LinearSpec,
    final_linear: LinearSpec,

    blocks: Vec<HiDreamBlockSpec>,
    streamer: BlockStreamer,

    hook_targets: Vec<LayerTargetDesc>,
    hook_rt: Option<AdapterHookRuntime>,

    /// Optional `HiDream-E1` edit conditioning latent `(dev_addr, dtype, b, h, w)` concatenated along width `W`.
    edit_image_cond: Option<(usize, DType, usize, usize, usize)>,

    pe_vmm: Option<VmmAllocation>,
    pe_cap_bytes: usize,
    pe_key: (usize, usize, usize),

    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl HiDreamEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!("Failed to open HiDream checkpoint {:?}", ckpt_path.as_ref())
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_hidream_prefix(st)
            .context("Checkpoint does not match HiDream-I1 / E1 architecture")?;
        let has_quant = archive_has_quant_weights(st);

        let mut stem_builder = BlobBuilder::with_capacity(512 << 20);
        let x_embedder = pack_conv2d_patch_embed_as_linear(
            st,
            &format!("{pfx}x_embedder.proj"),
            &mut stem_builder,
        )?;
        let hidden_size = x_embedder.out_features; // 2560
        let head_dim = 128usize;
        let num_heads = hidden_size / head_dim; // 20
        let patch_size = 2usize;
        let in_channels = x_embedder.in_features / (patch_size * patch_size); // 16

        let t_lin1 = pack_linear(
            st,
            &format!("{pfx}t_embedder.timestep_embedder.linear_1"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let t_lin2 = pack_linear(
            st,
            &format!("{pfx}t_embedder.timestep_embedder.linear_2"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let p_lin1 = pack_linear(
            st,
            &format!("{pfx}p_embedder.pooled_embedder.linear_1"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let p_lin2 = pack_linear(
            st,
            &format!("{pfx}p_embedder.pooled_embedder.linear_2"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let pooled_in_dim = p_lin1.in_features; // 2048

        let mut caption_projections = Vec::new();
        let mut ci = 0usize;
        while st.contains(&format!("{pfx}caption_projection.{ci}.linear.weight")) {
            caption_projections.push(pack_linear(
                st,
                &format!("{pfx}caption_projection.{ci}.linear"),
                DType::BF16,
                None,
                &mut stem_builder,
            )?);
            ci += 1;
        }
        if caption_projections.is_empty() {
            bail!("HiDream checkpoint missing caption_projection.*.linear.weight");
        }
        let context_in_dim = caption_projections[0].in_features; // 4096

        let final_adaln = pack_linear(
            st,
            &format!("{pfx}final_layer.adaLN_modulation.1"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let final_linear = pack_linear(
            st,
            &format!("{pfx}final_layer.linear"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let out_channels = final_linear.out_features / (patch_size * patch_size);
        let stem_head_vmm = upload_stem_vmm(backend, &stem_builder.finish_vec())?;

        let mut num_double = 0usize;
        while st.contains(&format!(
            "{pfx}double_stream_blocks.{num_double}.block.attn1.to_q.weight"
        )) {
            num_double += 1;
        }
        let mut num_single = 0usize;
        while st.contains(&format!(
            "{pfx}single_stream_blocks.{num_single}.block.attn1.to_q.weight"
        )) {
            num_single += 1;
        }
        let total_blocks = num_double + num_single;
        if total_blocks == 0 {
            bail!("HiDream checkpoint has 0 transformer blocks");
        }

        // Estimate worst-case packed block size (Double block has 4 routed + 1 shared + dense ff_t + 8 attn + 12*D adaln)
        let mut max_blk_bytes = 0usize;
        for bi in 0..num_double {
            let bp = format!("{pfx}double_stream_blocks.{bi}.block");
            let mut est = 16384usize;
            for sub in [
                "adaLN_modulation.1",
                "attn1.to_q",
                "attn1.to_k",
                "attn1.to_v",
                "attn1.to_out",
                "attn1.to_q_t",
                "attn1.to_k_t",
                "attn1.to_v_t",
                "attn1.to_out_t",
                "ff_t.w1",
                "ff_t.w2",
                "ff_t.w3",
                "ff_i.gate",
                "ff_i.shared_experts.w1",
                "ff_i.shared_experts.w2",
                "ff_i.shared_experts.w3",
            ] {
                let p = format!("{bp}.{sub}");
                if st.contains(&format!("{p}.weight")) {
                    est += estimate_packed_linear_bytes(st, &p, DType::BF16)? + 512;
                }
            }
            for ei in 0..4 {
                for w_nm in ["w1", "w2", "w3"] {
                    let p = format!("{bp}.ff_i.experts.{ei}.{w_nm}");
                    if st.contains(&format!("{p}.weight")) {
                        est += estimate_packed_linear_bytes(st, &p, DType::BF16)? + 512;
                    }
                }
            }
            max_blk_bytes = max_blk_bytes.max(est);
        }

        let headroom = (2048 << 20).min(backend.vram_budget_bytes() / 4);
        let mut host_blobs = Vec::with_capacity(total_blocks);
        let mut blocks = Vec::with_capacity(total_blocks);
        let mut max_expert_inter = 6912usize;

        for bi in 0..num_double {
            let bp = format!("{pfx}double_stream_blocks.{bi}.block");
            let mut w = BlobBuilder::with_capacity(max_blk_bytes + (2 << 20));
            let adaln = pack_linear(
                st,
                &format!("{bp}.adaLN_modulation.1"),
                DType::BF16,
                None,
                &mut w,
            )?;
            let qkv_i = pack_combined_linears(
                st,
                &[
                    &format!("{bp}.attn1.to_q"),
                    &format!("{bp}.attn1.to_k"),
                    &format!("{bp}.attn1.to_v"),
                ],
                DType::BF16,
                &mut w,
            )?;
            let q_rms_i_off =
                pack_optional_rmsnorm_bf16(st, &format!("{bp}.attn1.q_rms_norm"), &mut w)?
                    .context("Missing q_rms_norm in HiDream double block")?;
            let k_rms_i_off =
                pack_optional_rmsnorm_bf16(st, &format!("{bp}.attn1.k_rms_norm"), &mut w)?
                    .context("Missing k_rms_norm in HiDream double block")?;
            let out_i = pack_linear(st, &format!("{bp}.attn1.to_out"), DType::BF16, None, &mut w)?;

            let qkv_t = pack_combined_linears(
                st,
                &[
                    &format!("{bp}.attn1.to_q_t"),
                    &format!("{bp}.attn1.to_k_t"),
                    &format!("{bp}.attn1.to_v_t"),
                ],
                DType::BF16,
                &mut w,
            )?;
            let q_rms_t_off =
                pack_optional_rmsnorm_bf16(st, &format!("{bp}.attn1.q_rms_norm_t"), &mut w)?
                    .context("Missing q_rms_norm_t in HiDream double block")?;
            let k_rms_t_off =
                pack_optional_rmsnorm_bf16(st, &format!("{bp}.attn1.k_rms_norm_t"), &mut w)?
                    .context("Missing k_rms_norm_t in HiDream double block")?;
            let out_t = pack_linear(
                st,
                &format!("{bp}.attn1.to_out_t"),
                DType::BF16,
                None,
                &mut w,
            )?;

            let ff_t = pack_hidream_swiglu(st, &format!("{bp}.ff_t"), &mut w)?;
            let ff_i = pack_hidream_moe(st, &format!("{bp}.ff_i"), &mut w)?;
            max_expert_inter = max_expert_inter
                .max(ff_t.inter_dim)
                .max(ff_i.shared.inter_dim);
            for ex in &ff_i.experts {
                max_expert_inter = max_expert_inter.max(ex.inter_dim);
            }
            host_blobs.push(w.finish_vec());
            blocks.push(HiDreamBlockSpec::Double(HiDreamDoubleBlockSpec {
                adaln,
                qkv_i,
                q_rms_i_off,
                k_rms_i_off,
                out_i,
                qkv_t,
                q_rms_t_off,
                k_rms_t_off,
                out_t,
                ff_t,
                ff_i,
            }));
        }

        for si in 0..num_single {
            let bp = format!("{pfx}single_stream_blocks.{si}.block");
            let mut w = BlobBuilder::with_capacity(max_blk_bytes + (2 << 20));
            let adaln = pack_linear(
                st,
                &format!("{bp}.adaLN_modulation.1"),
                DType::BF16,
                None,
                &mut w,
            )?;
            let qkv = pack_combined_linears(
                st,
                &[
                    &format!("{bp}.attn1.to_q"),
                    &format!("{bp}.attn1.to_k"),
                    &format!("{bp}.attn1.to_v"),
                ],
                DType::BF16,
                &mut w,
            )?;
            let q_rms_off =
                pack_optional_rmsnorm_bf16(st, &format!("{bp}.attn1.q_rms_norm"), &mut w)?
                    .context("Missing q_rms_norm in HiDream single block")?;
            let k_rms_off =
                pack_optional_rmsnorm_bf16(st, &format!("{bp}.attn1.k_rms_norm"), &mut w)?
                    .context("Missing k_rms_norm in HiDream single block")?;
            let out = pack_linear(st, &format!("{bp}.attn1.to_out"), DType::BF16, None, &mut w)?;
            let ff_i = pack_hidream_moe(st, &format!("{bp}.ff_i"), &mut w)?;
            host_blobs.push(w.finish_vec());
            blocks.push(HiDreamBlockSpec::Single(HiDreamSingleBlockSpec {
                adaln,
                qkv,
                q_rms_off,
                k_rms_off,
                out,
                ff_i,
            }));
        }
        let streamer = BlockStreamer::build(backend, host_blobs, headroom)?;

        Ok(Self {
            backend: Arc::clone(backend),
            stem_head_vmm,
            stem_head_mirror: None,
            parked: false,
            in_channels,
            out_channels,
            patch_size,
            hidden_size,
            num_heads,
            head_dim,
            context_in_dim,
            pooled_in_dim,
            num_double,
            num_single,
            max_expert_inter,
            has_quant,
            x_embedder,
            t_lin1,
            t_lin2,
            p_lin1,
            p_lin2,
            caption_projections,
            final_adaln,
            final_linear,
            blocks,
            streamer,
            hook_targets: Vec::new(),
            hook_rt: None,
            edit_image_cond: None,
            pe_vmm: None,
            pe_cap_bytes: 0,
            pe_key: (0, 0, 0),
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
    pub fn patch_size(&self) -> usize {
        self.patch_size
    }
    pub fn context_in_dim(&self) -> usize {
        self.context_in_dim
    }
    pub fn pooled_in_dim(&self) -> usize {
        self.pooled_in_dim
    }
    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }
    pub fn total_blocks(&self) -> usize {
        self.num_double + self.num_single
    }
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_head_vmm.mapped_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self.pe_vmm.as_ref().map(|v| v.mapped_bytes()).unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn set_edit_image_cond(
        &mut self,
        dev_addr: usize,
        dtype: DType,
        b: usize,
        h: usize,
        w: usize,
    ) {
        self.edit_image_cond = Some((dev_addr, dtype, b, h, w));
    }

    pub fn clear_edit_image_cond(&mut self) {
        self.edit_image_cond = None;
    }

    pub fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.hook_rt = AdapterHookRuntime::compile(&self.backend, hooks, &self.hook_targets)?;
        Ok(self
            .hook_rt
            .as_ref()
            .map(|h| h.num_matched_sites())
            .unwrap_or(0))
    }

    pub fn clear_adapter_hooks(&mut self) {
        self.hook_rt = None;
    }

    fn ensure_pe_table(&mut self, p_h: usize, p_w: usize, s_txt_max: usize) -> Result<*const f32> {
        let key = (p_h, p_w, s_txt_max);
        if self.pe_key == key && self.pe_vmm.is_some() {
            return Ok(self.pe_vmm.as_ref().unwrap().as_ptr() as *const f32);
        }
        // HiDream RoPE: `axes_dims_rope = [64, 32, 32]`, `theta = 10000.0`, IMAGE FIRST `[img_ids, txt_ids]`!
        let s_img = p_h * p_w;
        let s_tot = s_img + s_txt_max;
        let mut ids = vec![0.0f32; s_tot * 3];
        for yi in 0..p_h {
            for xi in 0..p_w {
                let row = yi * p_w + xi;
                ids[row * 3] = 0.0;
                ids[row * 3 + 1] = yi as f32;
                ids[row * 3 + 2] = xi as f32;
            }
        }
        let pe = build_comfy_embed_nd_2x2_f32(&ids, s_tot, &[64, 32, 32], 10000.0);
        let needed = (pe.len() * 4).max(256);
        if self.pe_cap_bytes < needed || self.pe_vmm.is_none() {
            if self.pe_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.streamer.invalidate_graphs();
            self.pe_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.pe_cap_bytes = needed;
        }
        let vmm = self.pe_vmm.as_ref().unwrap();
        vmm.copy_from_host_async(0, bytemuck::cast_slice(&pe), self.backend.compute_stream())?;
        self.pe_key = key;
        Ok(vmm.as_ptr() as *const f32)
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.streamer.invalidate_graphs();
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_swiglu_spec(
        be: &CudaBackend,
        spec: &HiDreamSwiGluSpec,
        base_ptr: *const c_void,
        x_in: *const c_void,
        rows: usize,
        mid_2x: *mut c_void,
        mid_1x: *mut c_void,
        out: *mut c_void,
        add_to_out: bool,
        lscratch: &LinearScratch,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        exec_linear(
            be,
            &spec.w13,
            base_ptr,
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
            mid_2x,
            lscratch,
        )?;
        dk_swiglu_bf16(
            mid_2x,
            mid_1x,
            rows as i64,
            spec.inter_dim as i64,
            be.compute_stream(),
        );
        exec_linear(
            be,
            &spec.w2,
            base_ptr,
            mid_1x,
            rows,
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
                out
            } else {
                std::ptr::null_mut()
            },
            std::ptr::null(),
            std::ptr::null(),
            out,
            lscratch,
        )
    }

    /// Executes HiDream's 4-expert top-2 SwiGLU MoE (`norm_topk_prob = false`) + 1 unconditional `shared_experts`:
    /// `ff_i(x) = shared_experts(x) + sum_{k in top2(softmax(gate(x)))} w_k * expert_k(x)`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_moe_ffn(
        be: &CudaBackend,
        moe: &HiDreamMoeSpec,
        blk_ptr: *const c_void,
        x_norm_dev: *const c_void, // [rows, D] BF16
        rows: usize,
        d: usize,
        gate_out_dev: *mut c_void,   // [rows, 4] BF16
        expert_out_dev: *mut c_void, // [rows, D] BF16
        mid_2x: *mut c_void,
        mid_1x: *mut c_void,
        out_dev: *mut c_void, // [rows, D] BF16
        lscratch: &LinearScratch,
    ) -> Result<()> {
        let stream = be.compute_stream();
        // 1. Unconditional `shared_experts(x)` -> `out_dev`
        Self::exec_swiglu_spec(
            be,
            &moe.shared,
            blk_ptr,
            x_norm_dev,
            rows,
            mid_2x,
            mid_1x,
            out_dev,
            false,
            lscratch,
        )?;

        // 2. Router `gate(x)` `[rows, E]` -> top-2 softmax routing -> sparse batched expert GEMMs.
        // With `E == 4` experts and `top_k == 2` (`50%` density), downloading `[rows, 4]` (`rows * 8` bytes),
        // bucketing token indices per expert, running only active tokens per expert on GPU, and scattering back
        // executes exact top-2 sparse FLOPs (`2x` fewer GEMM rows than dense 4-expert evaluation).
        let n_exp = moe.experts.len();
        exec_linear(
            be,
            &moe.gate,
            blk_ptr,
            x_norm_dev,
            rows,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            gate_out_dev,
            lscratch,
        )?;
        let mut gate_host = vec![0u16; rows * n_exp];
        let mut x_host = vec![0u16; rows * d];
        let mut out_host = vec![0u16; rows * d];
        be.d2h_copy_sync(
            bytemuck::cast_slice_mut::<u16, u8>(&mut gate_host),
            gate_out_dev,
        )?;
        be.d2h_copy_sync(bytemuck::cast_slice_mut::<u16, u8>(&mut x_host), x_norm_dev)?;
        be.d2h_copy_sync(bytemuck::cast_slice_mut::<u16, u8>(&mut out_host), out_dev)?;
        be.sync_compute()?;

        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::with_capacity(rows / 2 + 16); n_exp];
        for r in 0..rows {
            let g_row = &gate_host[r * n_exp..(r + 1) * n_exp];
            let mut logits = [0.0f32; 8];
            let mut m = f32::NEG_INFINITY;
            for ei in 0..n_exp {
                let v = bf16::from_bits(g_row[ei]).to_f32();
                logits[ei] = v;
                if v > m {
                    m = v;
                }
            }
            let mut sum = 0.0f32;
            for ei in 0..n_exp {
                logits[ei] = (logits[ei] - m).exp();
                sum += logits[ei];
            }
            let inv = 1.0f32 / sum.max(1e-20);
            for ei in 0..n_exp {
                logits[ei] *= inv;
            }
            // Top-2 without renormalization (`norm_topk_prob = false`!)
            let mut best0 = (0usize, -1.0f32);
            let mut best1 = (0usize, -1.0f32);
            for ei in 0..n_exp {
                let p = logits[ei];
                if p > best0.1 {
                    best1 = best0;
                    best0 = (ei, p);
                } else if p > best1.1 {
                    best1 = (ei, p);
                }
            }
            buckets[best0.0].push((r, best0.1));
            if n_exp > 1 {
                buckets[best1.0].push((r, best1.1));
            }
        }

        let mut gather_in = Vec::with_capacity((rows / 2 + 64) * d);
        let mut expert_res = Vec::new();
        for (ei, items) in buckets.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let m_e = items.len();
            gather_in.clear();
            gather_in.reserve(m_e * d);
            for &(r, _) in items {
                gather_in.extend_from_slice(&x_host[r * d..(r + 1) * d]);
            }
            be.h2d_copy_sync(expert_out_dev, bytemuck::cast_slice::<u16, u8>(&gather_in))?;
            Self::exec_swiglu_spec(
                be,
                &moe.experts[ei],
                blk_ptr,
                expert_out_dev,
                m_e,
                mid_2x,
                mid_1x,
                expert_out_dev,
                false,
                lscratch,
            )?;
            expert_res.resize(m_e * d, 0u16);
            be.d2h_copy_sync(
                bytemuck::cast_slice_mut::<u16, u8>(&mut expert_res),
                expert_out_dev,
            )?;
            be.sync_compute()?;
            for (bi_row, &(orig_r, weight)) in items.iter().enumerate() {
                let src = &expert_res[bi_row * d..(bi_row + 1) * d];
                let dst = &mut out_host[orig_r * d..(orig_r + 1) * d];
                for c in 0..d {
                    let cur = bf16::from_bits(dst[c]).to_f32();
                    let add = bf16::from_bits(src[c]).to_f32() * weight;
                    dst[c] = bf16::from_f32(cur + add).to_bits();
                }
            }
        }
        be.h2d_copy_sync(out_dev, bytemuck::cast_slice::<u16, u8>(&out_host))?;
        let _ = stream;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        s_txt_in: usize,
        pooled_bf16_dev: *const c_void,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(512 << 20)?;
        }
        let p = self.patch_size;
        let has_edit = self.edit_image_cond.is_some();
        let w_cat = if has_edit { w_orig * 2 } else { w_orig };
        let p_h = h_orig / p;
        let p_w = w_cat / p;
        let s_img = p_h * p_w;
        let d = self.hidden_size;

        // Decode HiDream multi-layer context layout:
        // - If `s_txt_in` is divisible by `33` (`s_txt_in >= 33 * 8`): `[T5 (L_tok), Llama_1..32 (32 * L_tok)]`!
        // - If `s_txt_in` is divisible by `49` (`s_txt_in >= 49 * 8`): `[Llama_sel_0..47 (48 * L_tok), T5 (L_tok)]`!
        // - Otherwise: single `[B, L_tok, 4096]` context broadcast to both T5 and Llama slots!
        let n_cap = self.caption_projections.len(); // 49
        let (ctx_layout, l_tok) = if n_cap == 49 && s_txt_in >= 33 * 8 && s_txt_in % 33 == 0 {
            (33usize, s_txt_in / 33)
        } else if n_cap == 49 && s_txt_in >= 49 * 8 && s_txt_in % 49 == 0 {
            (49usize, s_txt_in / 49)
        } else {
            (1usize, s_txt_in.max(1))
        };
        let l_init = 2 * l_tok; // `[proj_48(T5), proj_47(Llama_last)]`
        let l_txt_blk = 3 * l_tok; // `[initial_txt (2*L_tok), proj_bid(Llama_bid) (L_tok)]`
        let s_tot_blk = s_img + l_txt_blk;
        let s_base_joint = s_img + l_init;
        let rot_pairs = self.head_dim / 2;

        let pe_ptr = self.ensure_pe_table(p_h, p_w, l_txt_blk)?;
        let align = |v: usize| (v + 255) & !255;

        let max_rows = b * s_tot_blk.max(1);
        let max_inter = self.max_expert_inter;
        let max_k = max_inter.max(self.context_in_dim).max(d);
        let max_n = (12 * d).max(2 * max_inter);

        let mut cur = 0usize;
        let off_x_cat = cur;
        cur += if has_edit {
            align(b * self.in_channels * h_orig * w_cat * 4)
        } else {
            0
        };
        let off_patch_in = cur;
        cur += align(b * s_img * self.x_embedder.in_features * 2);
        let off_joint = cur; // `[B, s_tot_blk, D]`
        cur += align(b * s_tot_blk * d * 2);
        let off_img_sep = cur;
        cur += align(b * s_img * d * 2);
        let off_txt_work = cur; // `[B, l_txt_blk, D]`
        cur += align(b * l_txt_blk * d * 2);
        let off_cap_all = cur; // `[49, B, l_tok, D]` pre-projected once per step!
        cur += align(n_cap * b * l_tok * d * 2);
        let off_cap_in_slice = cur;
        cur += align(b * l_tok * self.context_in_dim * 2);

        let off_t_sin = cur;
        cur += align(b * 256 * 2);
        let off_adaln_in = cur;
        cur += align(b * d * 2);
        let off_silu_c = cur;
        cur += align(b * d * 2);
        let off_p_zero = cur;
        cur += align(b * self.pooled_in_dim * 2);
        let off_mod = cur;
        cur += align(b * 12 * d * 2);

        let off_norm = cur;
        cur += align(max_rows * d * 2);
        let off_qkv_i = cur;
        cur += align(max_rows * 3 * d * 2);
        let off_qkv_t = cur;
        cur += align(b * l_txt_blk * 3 * d * 2);
        let off_jq = cur;
        cur += align(max_rows * d * 2);
        let off_jk = cur;
        cur += align(max_rows * d * 2);
        let off_jv = cur;
        cur += align(max_rows * d * 2);
        let off_attn_out = cur;
        cur += align(max_rows * d * 2);
        let off_proj_out = cur;
        cur += align(max_rows * d * 2);
        let off_gate = cur;
        cur += align(max_rows * 8 * 2);
        let off_exp_tmp = cur;
        cur += align(max_rows * d * 2);
        let off_mid_2x = cur;
        cur += align(max_rows * 2 * max_inter * 2);
        let off_mid_1x = cur;
        cur += align(max_rows * max_inter * 2);
        let off_unpatch_full = cur;
        cur += if has_edit {
            align(b * self.out_channels * h_orig * w_cat * 4)
        } else {
            0
        };

        let off_q_i8 = cur;
        cur += if self.has_quant {
            align(max_rows * max_k + 4096)
        } else {
            4096
        };
        let off_row_sc = cur;
        cur += if self.has_quant {
            align(max_rows * 4 + 4096)
        } else {
            4096
        };
        let off_c_i32 = cur;
        cur += if self.has_quant {
            align((max_rows * max_n * 4).max(32 << 20))
        } else {
            4096
        };
        let off_act_buf = cur;
        cur += align(max_rows * max_k.max(2 * d) * 2 + 65536);

        let s_base = self.ensure_scratch(cur)?;
        let stem_base = self.stem_head_vmm.as_ptr();
        let stream = self.backend.compute_stream();
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };

        // 1. Optional `HiDream-E1` width concat `cat([x, image_cond], dim=-1)` + `(p1, p2, C)` (`c_innermost=1`) patchify!
        let (patch_src_ptr, patch_in_code) = if let Some((cond_addr, cond_dt, cb, ch, cw)) =
            self.edit_image_cond
        {
            if ch != h_orig || cw != w_orig {
                bail!("HiDream-E1 image_cond spatial ({ch},{cw}) != target ({h_orig},{w_orig})");
            }
            // Convert both `x_dev` and `cond_addr` to F32 `[B, C, H, 2*W]` on host/device via row copy
            let eb_x = x_dtype.byte_size();
            let eb_c = cond_dt.byte_size();
            if x_dtype != cond_dt {
                bail!("HiDream-E1 expects matching x and image_cond dtype");
            }
            let row_b = w_orig * eb_x;
            for bi in 0..b {
                let cbi = bi.min(cb.saturating_sub(1));
                for ci in 0..self.in_channels {
                    for yi in 0..h_orig {
                        let dst_row = s_base.add(
                            off_x_cat + ((bi * self.in_channels + ci) * h_orig + yi) * (2 * row_b),
                        );
                        let src_x = (x_dev as *const u8)
                            .add(((bi * self.in_channels + ci) * h_orig + yi) * row_b);
                        let src_c = (cond_addr as *const u8)
                            .add(((cbi * self.in_channels + ci) * h_orig + yi) * (w_orig * eb_c));
                        dinkster_hal::d2d_copy_async(
                            dst_row as *mut c_void,
                            src_x as *const c_void,
                            row_b,
                            stream,
                        )?;
                        dinkster_hal::d2d_copy_async(
                            dst_row.add(row_b) as *mut c_void,
                            src_c as *const c_void,
                            row_b,
                            stream,
                        )?;
                    }
                }
            }
            let code = match x_dtype {
                DType::BF16 => 1,
                DType::F16 => 2,
                _ => 0,
            };
            (s_base.add(off_x_cat) as *const c_void, code)
        } else {
            let code = match x_dtype {
                DType::BF16 => 1,
                DType::F16 => 2,
                _ => 0,
            };
            (x_dev, code)
        };

        dk_patchify_3d_ex_to_bf16(
            patch_src_ptr,
            s_base.add(off_patch_in) as *mut c_void,
            b as i32,
            self.in_channels as i32,
            1,
            h_orig as i32,
            w_cat as i32,
            1,
            p as i32,
            p as i32,
            1, // `c_innermost = 1` -> `(p1, p2, C)`!
            patch_in_code,
            stream,
        );
        let img_buf = s_base.add(off_img_sep) as *mut c_void;
        exec_linear(
            &self.backend,
            &self.x_embedder,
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

        // 2. `adaln_input = t_embedder(t_sin) + p_embedder(pooled)` -> `silu_c = silu(adaln_input)`
        let mut t_vec = Vec::with_capacity(b);
        for bi in 0..b {
            let tr = timesteps_host[bi.min(timesteps_host.len() - 1)];
            t_vec.push(if tr <= 1.0001 { tr * 1000.0 } else { tr });
        }
        let t_sin = build_flux_timestep_embedding_bf16(&t_vec, 256, 1.0);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_t_sin,
            bytemuck::cast_slice(&t_sin),
            stream,
        )?;
        let adaln_in = s_base.add(off_adaln_in) as *mut c_void;
        let silu_c = s_base.add(off_silu_c) as *mut c_void;
        exec_linear(
            &self.backend,
            &self.t_lin1,
            stem_base,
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
            silu_c,
            &lscratch,
        )?;
        dk_silu_bf16(silu_c, silu_c, (b * d) as i64, stream);
        exec_linear(
            &self.backend,
            &self.t_lin2,
            stem_base,
            silu_c,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            adaln_in,
            &lscratch,
        )?;

        let p_eff = if pooled_bf16_dev.is_null() {
            dinkster_hal::memset_async(
                s_base.add(off_p_zero) as *mut c_void,
                0,
                b * self.pooled_in_dim * 2,
                stream,
            )?;
            s_base.add(off_p_zero) as *const c_void
        } else {
            pooled_bf16_dev
        };
        exec_linear(
            &self.backend,
            &self.p_lin1,
            stem_base,
            p_eff,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            silu_c,
            &lscratch,
        )?;
        dk_silu_bf16(silu_c, silu_c, (b * d) as i64, stream);
        exec_linear(
            &self.backend,
            &self.p_lin2,
            stem_base,
            silu_c,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::AddResidual,
            adaln_in,
            std::ptr::null(),
            std::ptr::null(),
            adaln_in,
            &lscratch,
        )?;
        dk_silu_bf16(adaln_in, silu_c, (b * d) as i64, stream);

        // 3. Pre-project all `49` `caption_projection.{ci}` slices `[B, l_tok, D]` into `off_cap_all`
        let c_in_d = self.context_in_dim;
        for ci in 0..n_cap {
            let src_slice_idx = match ctx_layout {
                33 => {
                    if ci == 48 {
                        0usize // T5 is slot 0
                    } else {
                        1 + HIDREAM_LLAMA_LAYERS_48[ci.min(47)]
                    }
                }
                49 => ci,
                _ => 0,
            };
            let slice_src = if ctx_layout == 1 {
                if s_txt_in == 0 || context_bf16_dev.is_null() {
                    dinkster_hal::memset_async(
                        s_base.add(off_cap_in_slice) as *mut c_void,
                        0,
                        b * l_tok * c_in_d * 2,
                        stream,
                    )?;
                    s_base.add(off_cap_in_slice) as *const c_void
                } else {
                    context_bf16_dev
                }
            } else {
                dk_copy_2d_strided_bf16(
                    (context_bf16_dev as *const u8).add(src_slice_idx * l_tok * c_in_d * 2)
                        as *const c_void,
                    (s_txt_in * c_in_d) as i64,
                    c_in_d as i64,
                    s_base.add(off_cap_in_slice) as *mut c_void,
                    (l_tok * c_in_d) as i64,
                    c_in_d as i64,
                    b as i32,
                    l_tok as i32,
                    c_in_d as i32,
                    stream,
                );
                s_base.add(off_cap_in_slice) as *const c_void
            };
            let dst_ci = s_base.add(off_cap_all + ci * b * l_tok * d * 2) as *mut c_void;
            exec_linear(
                &self.backend,
                &self.caption_projections[ci],
                stem_base,
                slice_src,
                b * l_tok,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                dst_ci,
                &lscratch,
            )?;
        }

        // Assemble `initial_txt = cat([proj_48(T5), proj_47(Llama_last)], dim=1)` into `txt_work[:, 0..2*l_tok]`
        let txt_work = s_base.add(off_txt_work);
        let t5_slot = (n_cap - 1).min(48);
        let ll_last_slot = n_cap.saturating_sub(2).min(47);
        dk_copy_2d_strided_bf16(
            s_base.add(off_cap_all + t5_slot * b * l_tok * d * 2) as *const c_void,
            (l_tok * d) as i64,
            d as i64,
            txt_work as *mut c_void,
            (l_txt_blk * d) as i64,
            d as i64,
            b as i32,
            l_tok as i32,
            d as i32,
            stream,
        );
        dk_copy_2d_strided_bf16(
            s_base.add(off_cap_all + ll_last_slot * b * l_tok * d * 2) as *const c_void,
            (l_tok * d) as i64,
            d as i64,
            txt_work.add(l_tok * d * 2) as *mut c_void,
            (l_txt_blk * d) as i64,
            d as i64,
            b as i32,
            l_tok as i32,
            d as i32,
            stream,
        );

        let blocks_ref = &self.blocks;
        let num_double = self.num_double;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let joint_ptr = s_base.add(off_joint);
        let mod_ptr = s_base.add(off_mod);
        let norm_ptr = s_base.add(off_norm) as *mut c_void;
        let qkv_i_ptr = s_base.add(off_qkv_i);
        let qkv_t_ptr = s_base.add(off_qkv_t);
        let jq_ptr = s_base.add(off_jq);
        let jk_ptr = s_base.add(off_jk);
        let jv_ptr = s_base.add(off_jv);
        let attn_out_ptr = s_base.add(off_attn_out);
        let proj_out_ptr = s_base.add(off_proj_out) as *mut c_void;
        let gate_ptr = s_base.add(off_gate) as *mut c_void;
        let exp_tmp_ptr = s_base.add(off_exp_tmp) as *mut c_void;
        let mid_2x_ptr = s_base.add(off_mid_2x) as *mut c_void;
        let mid_1x_ptr = s_base.add(off_mid_1x) as *mut c_void;

        // Full-dim `RMSNorm(2560, eps=1e-5)` + `EmbedND` 2x2 RoPE (`has_weight=0`) + V copy
        let prep_qkv_full_rms_rope =
            |be: &CudaBackend,
             qkv_src: *const u8,
             rows_b: usize,
             seq_s: usize,
             q_rms_w: *const c_void,
             k_rms_w: *const c_void,
             pe_sub_ptr: *const f32,
             tmp_norm: *mut c_void,
             dst_q: *mut u8,
             dst_k: *mut u8,
             dst_v: *mut u8,
             dst_b_stride_elems: usize,
             dst_tok_off_elems: usize| {
                let st_s = be.compute_stream();
                // Q -> `tmp_norm` -> full-dim RMSNorm -> RoPE into `dst_q`
                dk_copy_2d_strided_bf16(
                    qkv_src as *const c_void,
                    (seq_s * 3 * d) as i64,
                    (3 * d) as i64,
                    tmp_norm,
                    (seq_s * d) as i64,
                    d as i64,
                    rows_b as i32,
                    seq_s as i32,
                    d as i32,
                    st_s,
                );
                dk_rms_norm_bf16(
                    tmp_norm,
                    q_rms_w,
                    tmp_norm,
                    (rows_b * seq_s) as i64,
                    d as i64,
                    HIDREAM_RMS_EPS,
                    0,
                    st_s,
                );
                dk_rms_rope_2x2_strided_bf16(
                    tmp_norm,
                    (seq_s * d) as i64,
                    d as i64,
                    std::ptr::null(),
                    pe_sub_ptr,
                    1,
                    rot_pairs as i32,
                    dst_q.add(dst_tok_off_elems * 2) as *mut c_void,
                    dst_b_stride_elems as i64,
                    d as i64,
                    rows_b as i32,
                    seq_s as i32,
                    num_heads as i32,
                    head_dim as i32,
                    0,
                    HIDREAM_RMS_EPS,
                    st_s,
                );

                // K -> `tmp_norm` -> full-dim RMSNorm -> RoPE into `dst_k`
                dk_copy_2d_strided_bf16(
                    qkv_src.add(d * 2) as *const c_void,
                    (seq_s * 3 * d) as i64,
                    (3 * d) as i64,
                    tmp_norm,
                    (seq_s * d) as i64,
                    d as i64,
                    rows_b as i32,
                    seq_s as i32,
                    d as i32,
                    st_s,
                );
                dk_rms_norm_bf16(
                    tmp_norm,
                    k_rms_w,
                    tmp_norm,
                    (rows_b * seq_s) as i64,
                    d as i64,
                    HIDREAM_RMS_EPS,
                    0,
                    st_s,
                );
                dk_rms_rope_2x2_strided_bf16(
                    tmp_norm,
                    (seq_s * d) as i64,
                    d as i64,
                    std::ptr::null(),
                    pe_sub_ptr,
                    1,
                    rot_pairs as i32,
                    dst_k.add(dst_tok_off_elems * 2) as *mut c_void,
                    dst_b_stride_elems as i64,
                    d as i64,
                    rows_b as i32,
                    seq_s as i32,
                    num_heads as i32,
                    head_dim as i32,
                    0,
                    HIDREAM_RMS_EPS,
                    st_s,
                );

                // V -> `dst_v`
                dk_copy_2d_strided_bf16(
                    qkv_src.add(2 * d * 2) as *const c_void,
                    (seq_s * 3 * d) as i64,
                    (3 * d) as i64,
                    dst_v.add(dst_tok_off_elems * 2) as *mut c_void,
                    dst_b_stride_elems as i64,
                    d as i64,
                    rows_b as i32,
                    seq_s as i32,
                    d as i32,
                    st_s,
                );
            };

        // 4. Stream all `16` double + `32` single blocks on `BlockStreamer` (`None` graph_sig because MoE routes dynamically on host)
        self.streamer.run_all(None, |bi, blk_ptr, be| {
            let b_stream = be.compute_stream();
            let blk_u8 = blk_ptr as *const u8;

            if bi == num_double {
                // Pack `[img_buf (s_img), initial_txt (l_init)]` into `joint_ptr[:, 0..s_base_joint]`
                dk_copy_2d_strided_bf16(
                    img_buf,
                    (s_img * d) as i64,
                    d as i64,
                    joint_ptr as *mut c_void,
                    (s_tot_blk * d) as i64,
                    d as i64,
                    b as i32,
                    s_img as i32,
                    d as i32,
                    b_stream,
                );
                dk_copy_2d_strided_bf16(
                    txt_work as *const c_void,
                    (l_txt_blk * d) as i64,
                    d as i64,
                    joint_ptr.add(s_img * d * 2) as *mut c_void,
                    (s_tot_blk * d) as i64,
                    d as i64,
                    b as i32,
                    l_init as i32,
                    d as i32,
                    b_stream,
                );
            }

            let cap_slot = bi.min(n_cap.saturating_sub(2));
            let cap_bi_ptr =
                s_base.add(off_cap_all + cap_slot * b * l_tok * d * 2) as *const c_void;

            match &blocks_ref[bi] {
                HiDreamBlockSpec::Double(db) => {
                    // Append `proj_{bi}(Llama[bi])` into `txt_work[:, l_init .. l_txt_blk]`
                    dk_copy_2d_strided_bf16(
                        cap_bi_ptr,
                        (l_tok * d) as i64,
                        d as i64,
                        txt_work.add(l_init * d * 2) as *mut c_void,
                        (l_txt_blk * d) as i64,
                        d as i64,
                        b as i32,
                        l_tok as i32,
                        d as i32,
                        b_stream,
                    );

                    exec_linear(
                        be,
                        &db.adaln,
                        blk_ptr,
                        silu_c,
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
                    let m_stride = (12 * d) as i64;
                    let sh_mi = mod_ptr as *const c_void;
                    let sc_mi = mod_ptr.add(d * 2) as *const c_void;
                    let gt_mi = mod_ptr.add(2 * d * 2) as *const c_void;
                    let sh_fi = mod_ptr.add(3 * d * 2) as *const c_void;
                    let sc_fi = mod_ptr.add(4 * d * 2) as *const c_void;
                    let gt_fi = mod_ptr.add(5 * d * 2) as *const c_void;
                    let sh_mt = mod_ptr.add(6 * d * 2) as *const c_void;
                    let sc_mt = mod_ptr.add(7 * d * 2) as *const c_void;
                    let gt_mt = mod_ptr.add(8 * d * 2) as *const c_void;
                    let sh_ft = mod_ptr.add(9 * d * 2) as *const c_void;
                    let sc_ft = mod_ptr.add(10 * d * 2) as *const c_void;
                    let gt_ft = mod_ptr.add(11 * d * 2) as *const c_void;

                    // Image QKV -> `jq/jk/jv[:, 0..s_img]` (IMAGE FIRST!)
                    dk_layernorm_adaln_bf16(
                        img_buf,
                        std::ptr::null(),
                        std::ptr::null(),
                        sh_mi,
                        m_stride,
                        0,
                        sc_mi,
                        m_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_ptr,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        HIDREAM_LN_EPS,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &db.qkv_i,
                        blk_ptr,
                        norm_ptr,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        qkv_i_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    prep_qkv_full_rms_rope(
                        be,
                        qkv_i_ptr,
                        b,
                        s_img,
                        blk_u8.add(db.q_rms_i_off) as *const c_void,
                        blk_u8.add(db.k_rms_i_off) as *const c_void,
                        pe_ptr,
                        norm_ptr,
                        jq_ptr,
                        jk_ptr,
                        jv_ptr,
                        s_tot_blk * d,
                        0,
                    );

                    // Text QKV -> `jq/jk/jv[:, s_img..s_tot_blk]`
                    dk_layernorm_adaln_bf16(
                        txt_work as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        sh_mt,
                        m_stride,
                        0,
                        sc_mt,
                        m_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_ptr,
                        b as i32,
                        l_txt_blk as i32,
                        d as i32,
                        HIDREAM_LN_EPS,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &db.qkv_t,
                        blk_ptr,
                        norm_ptr,
                        b * l_txt_blk,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        qkv_t_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    prep_qkv_full_rms_rope(
                        be,
                        qkv_t_ptr,
                        b,
                        l_txt_blk,
                        blk_u8.add(db.q_rms_t_off) as *const c_void,
                        blk_u8.add(db.k_rms_t_off) as *const c_void,
                        pe_ptr.add(s_img * rot_pairs * 4),
                        norm_ptr,
                        jq_ptr,
                        jk_ptr,
                        jv_ptr,
                        s_tot_blk * d,
                        s_img * d,
                    );

                    // Joint `[img, txt]` SDPA (`PAG`-aware)
                    flash_attn_bf16_pag_aware(
                        jq_ptr as *const c_void,
                        s_tot_blk * d,
                        d,
                        jk_ptr as *const c_void,
                        s_tot_blk * d,
                        d,
                        jv_ptr as *const c_void,
                        s_tot_blk * d,
                        d,
                        attn_out_ptr as *mut c_void,
                        b,
                        s_tot_blk,
                        s_tot_blk,
                        num_heads,
                        num_heads,
                        head_dim,
                        false,
                        b_stream,
                    )?;

                    // Image out + MoE `ff_i`
                    let i_attn_src = if b == 1 {
                        attn_out_ptr as *const c_void
                    } else {
                        dk_copy_2d_strided_bf16(
                            attn_out_ptr as *const c_void,
                            (s_tot_blk * d) as i64,
                            d as i64,
                            norm_ptr,
                            (s_img * d) as i64,
                            d as i64,
                            b as i32,
                            s_img as i32,
                            d as i32,
                            b_stream,
                        );
                        norm_ptr as *const c_void
                    };
                    exec_linear(
                        be,
                        &db.out_i,
                        blk_ptr,
                        i_attn_src,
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
                        gt_mi,
                        m_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );

                    dk_layernorm_adaln_bf16(
                        img_buf,
                        std::ptr::null(),
                        std::ptr::null(),
                        sh_fi,
                        m_stride,
                        0,
                        sc_fi,
                        m_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_ptr,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        HIDREAM_LN_EPS,
                        b_stream,
                    );
                    Self::exec_moe_ffn(
                        be,
                        &db.ff_i,
                        blk_ptr,
                        norm_ptr,
                        b * s_img,
                        d,
                        gate_ptr,
                        exp_tmp_ptr,
                        mid_2x_ptr,
                        mid_1x_ptr,
                        proj_out_ptr,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        img_buf,
                        proj_out_ptr,
                        (s_img * d) as i64,
                        d as i64,
                        gt_fi,
                        m_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );

                    // Text out + dense SwiGLU `ff_t` (note: only first `l_init` tokens persist to next block,
                    // and `ff_t` is token-wise so running on `l_txt_blk` or slicing `l_init` is identical!)
                    dk_copy_2d_strided_bf16(
                        attn_out_ptr.add(s_img * d * 2) as *const c_void,
                        (s_tot_blk * d) as i64,
                        d as i64,
                        norm_ptr,
                        (l_txt_blk * d) as i64,
                        d as i64,
                        b as i32,
                        l_txt_blk as i32,
                        d as i32,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &db.out_t,
                        blk_ptr,
                        norm_ptr,
                        b * l_txt_blk,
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
                        txt_work as *mut c_void,
                        proj_out_ptr,
                        (l_txt_blk * d) as i64,
                        d as i64,
                        gt_mt,
                        m_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        l_txt_blk as i32,
                        d as i32,
                        b_stream,
                    );
                    dk_layernorm_adaln_bf16(
                        txt_work as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        sh_ft,
                        m_stride,
                        0,
                        sc_ft,
                        m_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_ptr,
                        b as i32,
                        l_txt_blk as i32,
                        d as i32,
                        HIDREAM_LN_EPS,
                        b_stream,
                    );
                    Self::exec_swiglu_spec(
                        be,
                        &db.ff_t,
                        blk_ptr,
                        norm_ptr,
                        b * l_txt_blk,
                        mid_2x_ptr,
                        mid_1x_ptr,
                        proj_out_ptr,
                        false,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        txt_work as *mut c_void,
                        proj_out_ptr,
                        (l_txt_blk * d) as i64,
                        d as i64,
                        gt_ft,
                        m_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        l_txt_blk as i32,
                        d as i32,
                        b_stream,
                    );
                    Ok(())
                }
                HiDreamBlockSpec::Single(sb) => {
                    // Append `proj_{16+si}(Llama)` into `joint_ptr[:, s_base_joint .. s_tot_blk]`
                    dk_copy_2d_strided_bf16(
                        cap_bi_ptr,
                        (l_tok * d) as i64,
                        d as i64,
                        joint_ptr.add(s_base_joint * d * 2) as *mut c_void,
                        (s_tot_blk * d) as i64,
                        d as i64,
                        b as i32,
                        l_tok as i32,
                        d as i32,
                        b_stream,
                    );

                    exec_linear(
                        be,
                        &sb.adaln,
                        blk_ptr,
                        silu_c,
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
                    let m_stride = (6 * d) as i64;
                    let sh_m = mod_ptr as *const c_void;
                    let sc_m = mod_ptr.add(d * 2) as *const c_void;
                    let gt_m = mod_ptr.add(2 * d * 2) as *const c_void;
                    let sh_f = mod_ptr.add(3 * d * 2) as *const c_void;
                    let sc_f = mod_ptr.add(4 * d * 2) as *const c_void;
                    let gt_f = mod_ptr.add(5 * d * 2) as *const c_void;

                    dk_layernorm_adaln_bf16(
                        joint_ptr as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        sh_m,
                        m_stride,
                        0,
                        sc_m,
                        m_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_ptr,
                        b as i32,
                        s_tot_blk as i32,
                        d as i32,
                        HIDREAM_LN_EPS,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &sb.qkv,
                        blk_ptr,
                        norm_ptr,
                        b * s_tot_blk,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        qkv_i_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    prep_qkv_full_rms_rope(
                        be,
                        qkv_i_ptr,
                        b,
                        s_tot_blk,
                        blk_u8.add(sb.q_rms_off) as *const c_void,
                        blk_u8.add(sb.k_rms_off) as *const c_void,
                        pe_ptr,
                        norm_ptr,
                        jq_ptr,
                        jk_ptr,
                        jv_ptr,
                        s_tot_blk * d,
                        0,
                    );
                    flash_attn_bf16_pag_aware(
                        jq_ptr as *const c_void,
                        s_tot_blk * d,
                        d,
                        jk_ptr as *const c_void,
                        s_tot_blk * d,
                        d,
                        jv_ptr as *const c_void,
                        s_tot_blk * d,
                        d,
                        attn_out_ptr as *mut c_void,
                        b,
                        s_tot_blk,
                        s_tot_blk,
                        num_heads,
                        num_heads,
                        head_dim,
                        false,
                        b_stream,
                    )?;
                    exec_linear(
                        be,
                        &sb.out,
                        blk_ptr,
                        attn_out_ptr as *const c_void,
                        b * s_tot_blk,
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
                        joint_ptr as *mut c_void,
                        proj_out_ptr,
                        (s_tot_blk * d) as i64,
                        d as i64,
                        gt_m,
                        m_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_tot_blk as i32,
                        d as i32,
                        b_stream,
                    );

                    dk_layernorm_adaln_bf16(
                        joint_ptr as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        sh_f,
                        m_stride,
                        0,
                        sc_f,
                        m_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_ptr,
                        b as i32,
                        s_tot_blk as i32,
                        d as i32,
                        HIDREAM_LN_EPS,
                        b_stream,
                    );
                    Self::exec_moe_ffn(
                        be,
                        &sb.ff_i,
                        blk_ptr,
                        norm_ptr,
                        b * s_tot_blk,
                        d,
                        gate_ptr,
                        exp_tmp_ptr,
                        mid_2x_ptr,
                        mid_1x_ptr,
                        proj_out_ptr,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        joint_ptr as *mut c_void,
                        proj_out_ptr,
                        (s_tot_blk * d) as i64,
                        d as i64,
                        gt_f,
                        m_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_tot_blk as i32,
                        d as i32,
                        b_stream,
                    );
                    Ok(())
                }
            }
        })?;

        // 5. Slice `img_tokens = joint_ptr[:, 0..s_img]` -> `final_layer` -> `(p1, p2, C)` unpatchify -> `-output`!
        dk_copy_2d_strided_bf16(
            joint_ptr as *const c_void,
            (s_tot_blk * d) as i64,
            d as i64,
            img_buf,
            (s_img * d) as i64,
            d as i64,
            b as i32,
            s_img as i32,
            d as i32,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.final_adaln,
            stem_base,
            silu_c,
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
            img_buf,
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
            s_img as i32,
            d as i32,
            HIDREAM_LN_EPS,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.final_linear,
            stem_base,
            norm_ptr,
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
        if has_edit {
            let full_dst = s_base.add(off_unpatch_full) as *mut c_void;
            dk_unpatchify_3d_from_bf16(
                proj_out_ptr,
                (s_img * self.final_linear.out_features) as i64,
                full_dst,
                b as i32,
                self.out_channels as i32,
                1,
                h_orig as i32,
                w_cat as i32,
                1,
                p as i32,
                p as i32,
                1, // `c_innermost = 1`!
                out_code,
                stream,
            );
            dk_negate_inplace_any(
                full_dst,
                (b * self.out_channels * h_orig * w_cat) as i64,
                out_code,
                stream,
            );
            let eb_o = out_dtype.byte_size();
            let row_o = w_orig * eb_o;
            for bi in 0..b {
                for ci in 0..self.out_channels {
                    for yi in 0..h_orig {
                        let src_r = (full_dst as *const u8)
                            .add(((bi * self.out_channels + ci) * h_orig + yi) * (2 * row_o));
                        let dst_r = (out_dev as *mut u8)
                            .add(((bi * self.out_channels + ci) * h_orig + yi) * row_o);
                        dinkster_hal::d2d_copy_async(
                            dst_r as *mut c_void,
                            src_r as *const c_void,
                            row_o,
                            stream,
                        )?;
                    }
                }
            }
        } else {
            dk_unpatchify_3d_from_bf16(
                proj_out_ptr,
                (s_img * self.final_linear.out_features) as i64,
                out_dev,
                b as i32,
                self.out_channels as i32,
                1,
                h_orig as i32,
                w_orig as i32,
                1,
                p as i32,
                p as i32,
                1, // `c_innermost = 1`!
                out_code,
                stream,
            );
            // `hidream/model.py:829`: `return -output[:, :, :h, :w]`!
            dk_negate_inplace_any(
                out_dev,
                (b * self.out_channels * h_orig * w_orig) as i64,
                out_code,
                stream,
            );
        }

        let _ = dk_bias_add_residual_bf16;
        Ok(())
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "hidream",
            self.stem_head_vmm.len_bytes() + self.streamer.mapped_vmm_bytes(),
            scratch_estimate_bytes,
            Vec::new(),
        )
    }
}

impl ParkableStage for HiDreamEngine {
    fn stage_name(&self) -> &str {
        "hidream"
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
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        if let Some(v) = self.pe_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.pe_cap_bytes = 0;
        self.pe_key = (0, 0, 0);
        freed += self.streamer.park_to_pinned_host()?;
        freed += park_vmm_with_mirror(
            &self.backend,
            &mut self.stem_head_vmm,
            &mut self.stem_head_mirror,
        )?;
        self.parked = true;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = resume_vmm_from_mirror(
            &self.backend,
            &mut self.stem_head_vmm,
            &self.stem_head_mirror,
        )?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}
