//! Unified NextDiT Family Engine (`NextDiTEngine`: `Z-Image`, `Lumina2`, `OmniGen2`)
//.
//! Built on `BlockStreamer` (full VMM residency + async PCIe DMA streaming + per-block `CudaGraph`s),
//! ComfyUI's unified `[num_tokens, head_dim/2, 2, 2]` `EmbedND` RoPE (`dk_rms_rope_2x2_strided_bf16`),
//! fused `dk_rms_modulate_bf16` + `dk_rms_tanh_gated_residual_bf16`, fused sibling SwiGLU `[w1; w3]` /
//! GQA `[to_q; to_k; to_v]` projections, `CuTe FlashAttention-2` (including `head_dim = 96, 120, 128`
//! and GQA `21/7`, `24/8`, `30/30`), `AdapterHookRuntime`, 2D Spatial `CompositeWindowPlan`, and `ParkableStage`.

use crate::flux::{build_comfy_embed_nd_2x2_f32, build_flux_timestep_embedding_bf16};
use anyhow::{bail, Context, Result};
use dinkster_hal::{
    ComputeBackend, CudaBackend, CudaGraph, DType, PinnedHostBuffer, VmmAllocation,
};
use dinkster_kernels::{
    dk_copy_2d_strided_bf16, dk_fused_qk_rms_rope_2x2_inplace_bf16, dk_layernorm_adaln_bf16,
    dk_negate_inplace_any, dk_patchify_3d_ex_to_bf16, dk_rms_modulate_bf16, dk_rms_norm_bf16,
    dk_rms_rope_2x2_strided_bf16, dk_rms_tanh_gated_residual_bf16,
    dk_rms_tanh_resid_rms_modulate_bf16, dk_silu_bf16, dk_swiglu_bf16, dk_unpatchify_3d_from_bf16,
    flash_attn_bf16_checked, EpilogueMode, InputAct,
};
use dinkster_nn::adapter_hooks::{AdapterHookRuntime, AdapterHookSpec, LayerTargetDesc};
use dinkster_nn::orchestrator::{
    park_vmm_with_mirror, resume_vmm_from_mirror, ExactFootprint, ParkableStage,
};
use dinkster_nn::window_plan::{
    Canonical5DShape, CompositeWindowPlan, FamilyMediaDescriptor, GpuWindowMergeWorkspace,
    WindowPlanLayer,
};
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, BlobBuilder,
    BlobSink, BlockStreamer, LinearScratch, LinearSpec, SliceBlobWriter,
};
use dinkster_safetensors::SafetensorsFile;
use std::collections::HashSet;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NextDiTVariant {
    ZImage,
    Lumina2,
    OmniGen2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NextDiTStageKind {
    ContextRefiner,
    NoiseRefiner,
    JointLayer,
}

#[derive(Debug, Clone)]
pub(crate) struct NextDiTBlockSpec {
    pub(crate) stage: NextDiTStageKind,
    pub(crate) adaln: Option<LinearSpec>, // [4 * dim, adaln_dim]
    pub(crate) adaln_pre_silu: bool,
    pub(crate) attn_norm1_off: usize,
    pub(crate) attn_norm2_off: usize,
    pub(crate) ffn_norm1_off: usize,
    pub(crate) ffn_norm2_off: usize,
    pub(crate) qkv: LinearSpec, // [q_dim + 2 * kv_dim, dim]
    pub(crate) q_norm_off: usize,
    pub(crate) k_norm_off: usize,
    pub(crate) attn_out: LinearSpec,
    pub(crate) ffn_w13: LinearSpec, // [2 * ffn_dim, dim] (`[w1; w3]` or `[linear_1; linear_3]`)
    pub(crate) ffn_w2: LinearSpec,  // [dim, ffn_dim]
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct NextDiTBlockHookIds {
    pub(crate) adaln: Option<usize>,
    pub(crate) qkv: usize,
    pub(crate) attn_out: usize,
    pub(crate) ffn_w13: usize,
    pub(crate) ffn_w2: usize,
}

/// Per-stage hook interface for `NextDiTFunControlEngine` (`Z-Image-Turbo-Fun-Controlnet-Union-2.1` & `lite`).
pub trait NextDiTControlHook: Send {
    #[allow(clippy::too_many_arguments)]
    unsafe fn on_pre_noise_refiner(
        &mut self,
        backend: &CudaBackend,
        img_pre_refiner_bf16: *const c_void,
        noise_pe_f32: *const f32,
        adaln_raw_bf16: *const c_void,
        adaln_silu_bf16: *const c_void,
        b_lanes: usize,
        s_img_raw: usize,
        s_img_pad: usize,
        h_tok: usize,
        w_tok: usize,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    unsafe fn on_after_noise_refiner(
        &mut self,
        backend: &CudaBackend,
        refiner_idx: usize,
        img_stage_bf16: *mut c_void,
        noise_pe_f32: *const f32,
        adaln_raw_bf16: *const c_void,
        adaln_silu_bf16: *const c_void,
        b_lanes: usize,
        s_img_raw: usize,
        s_img_pad: usize,
        h_tok: usize,
        w_tok: usize,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    unsafe fn on_pre_joint_layers(
        &mut self,
        backend: &CudaBackend,
        joint_bf16: *const c_void,
        s_cap_pad: usize,
        b_lanes: usize,
        s_img_raw: usize,
        s_img_pad: usize,
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    unsafe fn on_after_joint_layer(
        &mut self,
        backend: &CudaBackend,
        joint_layer_idx: usize,
        total_joint_layers: usize,
        joint_bf16: *mut c_void,
        s_cap_pad: usize,
        noise_pe_f32: *const f32,
        adaln_raw_bf16: *const c_void,
        adaln_silu_bf16: *const c_void,
        b_lanes: usize,
        s_img_raw: usize,
        s_img_pad: usize,
        h_tok: usize,
        w_tok: usize,
    ) -> Result<()>;
}

#[derive(Debug, Clone, Copy)]
struct NextDiTStemHookIds {
    x_embedder: usize,
    cap_embedder: usize,
    t_in_0: usize,
    t_in_2: usize,
    final_adaln: usize,
    final_linear: usize,
}

fn pack_bf16_vec(st: &SafetensorsFile, key: &str, builder: &mut impl BlobSink) -> Result<usize> {
    let len = st.bf16_byte_len(key)?;
    let (off, dst) = builder.alloc_aligned_slice(len);
    st.write_bf16_into(key, dst)?;
    Ok(off)
}

fn detect_nextdit_prefix_and_variant(
    st: &SafetensorsFile,
) -> Result<(&'static str, NextDiTVariant)> {
    for cand in ["model.diffusion_model.", "diffusion_model.", ""] {
        if st.contains(&format!("{cand}cap_embedder.1.weight"))
            && st.contains(&format!("{cand}noise_refiner.0.attention.k_norm.weight"))
        {
            let dim = st.meta(&format!("{cand}cap_embedder.1.weight"))?.shape[0];
            let variant = if dim == 3840
                || st.contains(&format!("{cand}layers.0.adaLN_modulation.0.weight"))
            {
                NextDiTVariant::ZImage
            } else {
                NextDiTVariant::Lumina2
            };
            return Ok((cand, variant));
        }
        if st.contains(&format!(
            "{cand}time_caption_embed.timestep_embedder.linear_1.weight"
        )) && st.contains(&format!("{cand}layers.0.attn.to_q.weight"))
        {
            return Ok((cand, NextDiTVariant::OmniGen2));
        }
    }
    bail!("Checkpoint does not match NextDiT / Z-Image / Lumina2 / OmniGen2 architecture")
}

fn estimate_nextdit_block_bytes(
    st: &SafetensorsFile,
    bp: &str,
    variant: NextDiTVariant,
    modulated: bool,
) -> Result<usize> {
    let mut bytes = 4096usize;
    if variant == NextDiTVariant::OmniGen2 {
        if modulated {
            bytes += estimate_packed_linear_bytes(st, &format!("{bp}.norm1.linear"), DType::BF16)?;
        }
        for sub in [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "feed_forward.linear_1",
            "feed_forward.linear_2",
            "feed_forward.linear_3",
        ] {
            bytes += estimate_packed_linear_bytes(st, &format!("{bp}.{sub}"), DType::BF16)?;
        }
    } else {
        if modulated {
            let mod_key = if st.contains(&format!("{bp}.adaLN_modulation.0.weight")) {
                format!("{bp}.adaLN_modulation.0")
            } else {
                format!("{bp}.adaLN_modulation.1")
            };
            bytes += estimate_packed_linear_bytes(st, &mod_key, DType::BF16)?;
        }
        for sub in [
            "attention.qkv",
            "attention.out",
            "feed_forward.w1",
            "feed_forward.w2",
            "feed_forward.w3",
        ] {
            bytes += estimate_packed_linear_bytes(st, &format!("{bp}.{sub}"), DType::BF16)?;
        }
    }
    Ok((bytes + 4095) & !4095)
}

fn pack_nextdit_block(
    st: &SafetensorsFile,
    bp: &str,
    stage: NextDiTStageKind,
    variant: NextDiTVariant,
    modulated: bool,
    builder: &mut impl BlobSink,
) -> Result<NextDiTBlockSpec> {
    if variant == NextDiTVariant::OmniGen2 {
        let (adaln, attn_norm1_off) = if modulated {
            let lin = pack_linear(
                st,
                &format!("{bp}.norm1.linear"),
                DType::BF16,
                None,
                builder,
            )?;
            let n1 = pack_bf16_vec(st, &format!("{bp}.norm1.norm.weight"), builder)?;
            (Some(lin), n1)
        } else {
            (
                None,
                pack_bf16_vec(st, &format!("{bp}.norm1.weight"), builder)?,
            )
        };
        let attn_norm2_off = pack_bf16_vec(st, &format!("{bp}.norm2.weight"), builder)?;
        let ffn_norm1_off = pack_bf16_vec(st, &format!("{bp}.ffn_norm1.weight"), builder)?;
        let ffn_norm2_off = pack_bf16_vec(st, &format!("{bp}.ffn_norm2.weight"), builder)?;
        let qkv = pack_combined_linears(
            st,
            &[
                &format!("{bp}.attn.to_q"),
                &format!("{bp}.attn.to_k"),
                &format!("{bp}.attn.to_v"),
            ],
            DType::BF16,
            builder,
        )?;
        let q_norm_off = pack_bf16_vec(st, &format!("{bp}.attn.norm_q.weight"), builder)?;
        let k_norm_off = pack_bf16_vec(st, &format!("{bp}.attn.norm_k.weight"), builder)?;
        let attn_out = pack_linear(
            st,
            &format!("{bp}.attn.to_out.0"),
            DType::BF16,
            None,
            builder,
        )?;
        let ffn_w13 = pack_combined_linears(
            st,
            &[
                &format!("{bp}.feed_forward.linear_1"),
                &format!("{bp}.feed_forward.linear_3"),
            ],
            DType::BF16,
            builder,
        )?;
        let ffn_w2 = pack_linear(
            st,
            &format!("{bp}.feed_forward.linear_2"),
            DType::BF16,
            None,
            builder,
        )?;
        Ok(NextDiTBlockSpec {
            stage,
            adaln,
            adaln_pre_silu: true,
            attn_norm1_off,
            attn_norm2_off,
            ffn_norm1_off,
            ffn_norm2_off,
            qkv,
            q_norm_off,
            k_norm_off,
            attn_out,
            ffn_w13,
            ffn_w2,
        })
    } else {
        let (adaln, adaln_pre_silu) = if modulated {
            if st.contains(&format!("{bp}.adaLN_modulation.0.weight")) {
                (
                    Some(pack_linear(
                        st,
                        &format!("{bp}.adaLN_modulation.0"),
                        DType::BF16,
                        None,
                        builder,
                    )?),
                    false,
                )
            } else {
                (
                    Some(pack_linear(
                        st,
                        &format!("{bp}.adaLN_modulation.1"),
                        DType::BF16,
                        None,
                        builder,
                    )?),
                    true,
                )
            }
        } else {
            (None, false)
        };
        let attn_norm1_off = pack_bf16_vec(st, &format!("{bp}.attention_norm1.weight"), builder)?;
        let attn_norm2_off = pack_bf16_vec(st, &format!("{bp}.attention_norm2.weight"), builder)?;
        let ffn_norm1_off = pack_bf16_vec(st, &format!("{bp}.ffn_norm1.weight"), builder)?;
        let ffn_norm2_off = pack_bf16_vec(st, &format!("{bp}.ffn_norm2.weight"), builder)?;
        let qkv = pack_linear(
            st,
            &format!("{bp}.attention.qkv"),
            DType::BF16,
            None,
            builder,
        )?;
        let q_norm_off = pack_bf16_vec(st, &format!("{bp}.attention.q_norm.weight"), builder)?;
        let k_norm_off = pack_bf16_vec(st, &format!("{bp}.attention.k_norm.weight"), builder)?;
        let attn_out = pack_linear(
            st,
            &format!("{bp}.attention.out"),
            DType::BF16,
            None,
            builder,
        )?;
        let ffn_w13 = pack_combined_linears(
            st,
            &[
                &format!("{bp}.feed_forward.w1"),
                &format!("{bp}.feed_forward.w3"),
            ],
            DType::BF16,
            builder,
        )?;
        let ffn_w2 = pack_linear(
            st,
            &format!("{bp}.feed_forward.w2"),
            DType::BF16,
            None,
            builder,
        )?;
        Ok(NextDiTBlockSpec {
            stage,
            adaln,
            adaln_pre_silu,
            attn_norm1_off,
            attn_norm2_off,
            ffn_norm1_off,
            ffn_norm2_off,
            qkv,
            q_norm_off,
            k_norm_off,
            attn_out,
            ffn_w13,
            ffn_w2,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NextDiTStepGraphKey {
    sig: u64,
    x_ptr: usize,
    ctx_ptr: usize,
    out_ptr: usize,
    b_ctx: usize,
    s_cap_raw: usize,
    c: usize,
    h: usize,
    w: usize,
    in_code: i32,
    out_code: i32,
    y_off_bits: u32,
    x_off_bits: u32,
    residency_epoch: u64,
}

pub struct NextDiTEngine {
    backend: Arc<CudaBackend>,
    variant: NextDiTVariant,
    stem_head_vmm: VmmAllocation,
    stem_head_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,

    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    ffn_dim: usize,
    cap_feat_dim: usize,
    t_hidden_dim: usize,
    adaln_dim: usize,
    norm_eps: f32,
    qk_eps: f32,
    time_scale: f32,
    axes_dims: [usize; 3],
    rope_theta: f64,
    pad_tokens_multiple: Option<usize>,

    n_ctx_refiner: usize,
    n_noise_refiner: usize,
    n_joint_layers: usize,

    x_embedder: LinearSpec,
    cap_norm_off: usize,
    cap_embedder: LinearSpec,
    t_in_0: LinearSpec,
    t_in_2: LinearSpec,
    cap_pad_token_off: Option<usize>,
    x_pad_token_off: Option<usize>,
    final_adaln: LinearSpec,
    final_linear: LinearSpec,

    blocks: Vec<NextDiTBlockSpec>,
    block_caps: Vec<usize>,
    streamer: BlockStreamer,
    has_quant: bool,

    hook_targets: Vec<LayerTargetDesc>,
    stem_hook_ids: NextDiTStemHookIds,
    block_hook_ids: Vec<NextDiTBlockHookIds>,
    hook_rt: Option<AdapterHookRuntime>,

    window_layers: Vec<WindowPlanLayer>,
    window_ws: Option<GpuWindowMergeWorkspace>,
    window_sub_vmm: Option<VmmAllocation>,
    window_sub_cap: usize,
    window_step_idx: usize,
    window_last_t: Option<f32>,

    pe_vmm: Option<VmmAllocation>,
    pe_cap_bytes: usize,
    pe_key: (usize, usize, usize, u32, u32),

    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    t_pinned: Option<PinnedHostBuffer>,
    t_ring_idx: usize,
    warmed_sigs: HashSet<u64>,
    step_graphs: Vec<(NextDiTStepGraphKey, CudaGraph)>,
    control_hooks: Vec<*mut dyn NextDiTControlHook>,
}

unsafe impl Send for NextDiTEngine {}

impl NextDiTEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!("Failed to open NextDiT checkpoint {:?}", ckpt_path.as_ref())
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let (pfx, variant) = detect_nextdit_prefix_and_variant(st)?;
        let patch_size = 2usize;

        let x_emb_meta = st.meta(&format!("{pfx}x_embedder.weight"))?;
        let dim = x_emb_meta.shape[0];
        let in_channels = x_emb_meta.shape[1] / (patch_size * patch_size);
        let out_channels = in_channels;

        let (
            n_heads,
            n_kv_heads,
            head_dim,
            axes_dims,
            rope_theta,
            time_scale,
            norm_eps,
            qk_eps,
            pad_tokens_multiple,
        ) = match variant {
            NextDiTVariant::ZImage => {
                let hd = st
                    .meta(&format!("{pfx}layers.0.attention.q_norm.weight"))?
                    .shape[0];
                let qkv_out = st
                    .meta(&format!("{pfx}layers.0.attention.qkv.weight"))?
                    .shape[0];
                let nh = dim / hd;
                let nkv = (qkv_out - dim) / (2 * hd);
                let pad_mult = if st.contains(&format!("{pfx}cap_pad_token")) {
                    Some(32usize)
                } else {
                    None
                };
                (
                    nh,
                    nkv,
                    hd,
                    [32usize, 48, 48],
                    256.0f64,
                    1000.0f32,
                    1e-5f32,
                    f32::EPSILON,
                    pad_mult,
                )
            }
            NextDiTVariant::Lumina2 => {
                let hd = st
                    .meta(&format!("{pfx}layers.0.attention.q_norm.weight"))?
                    .shape[0];
                let qkv_out = st
                    .meta(&format!("{pfx}layers.0.attention.qkv.weight"))?
                    .shape[0];
                let nh = dim / hd;
                let nkv = (qkv_out - dim) / (2 * hd);
                (
                    nh,
                    nkv,
                    hd,
                    [32usize, 32, 32],
                    10000.0f64,
                    1.0f32,
                    1e-5f32,
                    f32::EPSILON,
                    None,
                )
            }
            NextDiTVariant::OmniGen2 => {
                let hd = st.meta(&format!("{pfx}layers.0.attn.norm_q.weight"))?.shape[0];
                let nh = dim / hd;
                let nkv = st.meta(&format!("{pfx}layers.0.attn.to_k.weight"))?.shape[0] / hd;
                (
                    nh,
                    nkv,
                    hd,
                    [40usize, 40, 40],
                    10000.0f64,
                    1000.0f32,
                    1e-5f32,
                    1e-5f32,
                    None,
                )
            }
        };

        let mut n_ctx_refiner = 0usize;
        while st.contains(&format!(
            "{pfx}context_refiner.{n_ctx_refiner}.ffn_norm1.weight"
        )) {
            n_ctx_refiner += 1;
        }
        let mut n_noise_refiner = 0usize;
        while st.contains(&format!(
            "{pfx}noise_refiner.{n_noise_refiner}.ffn_norm1.weight"
        )) {
            n_noise_refiner += 1;
        }
        let mut n_joint_layers = 0usize;
        while st.contains(&format!("{pfx}layers.{n_joint_layers}.ffn_norm1.weight")) {
            n_joint_layers += 1;
        }
        if n_joint_layers == 0 {
            bail!("NextDiT checkpoint has 0 joint transformer layers");
        }

        // Pack stem & head into persistent `stem_head_vmm`
        let mut stem_b = BlobBuilder::with_capacity(64 << 20);
        let x_embedder = pack_linear(
            st,
            &format!("{pfx}x_embedder"),
            DType::BF16,
            None,
            &mut stem_b,
        )?;
        let (cap_norm_off, cap_embedder, t_in_0, t_in_2, final_adaln, final_linear) =
            if variant == NextDiTVariant::OmniGen2 {
                let cn = pack_bf16_vec(
                    st,
                    &format!("{pfx}time_caption_embed.caption_embedder.0.weight"),
                    &mut stem_b,
                )?;
                let ce = pack_linear(
                    st,
                    &format!("{pfx}time_caption_embed.caption_embedder.1"),
                    DType::BF16,
                    None,
                    &mut stem_b,
                )?;
                let t0 = pack_linear(
                    st,
                    &format!("{pfx}time_caption_embed.timestep_embedder.linear_1"),
                    DType::BF16,
                    None,
                    &mut stem_b,
                )?;
                let t2 = pack_linear(
                    st,
                    &format!("{pfx}time_caption_embed.timestep_embedder.linear_2"),
                    DType::BF16,
                    None,
                    &mut stem_b,
                )?;
                let fa = pack_linear(
                    st,
                    &format!("{pfx}norm_out.linear_1"),
                    DType::BF16,
                    None,
                    &mut stem_b,
                )?;
                let fl = pack_linear(
                    st,
                    &format!("{pfx}norm_out.linear_2"),
                    DType::BF16,
                    None,
                    &mut stem_b,
                )?;
                (cn, ce, t0, t2, fa, fl)
            } else {
                let cn = pack_bf16_vec(st, &format!("{pfx}cap_embedder.0.weight"), &mut stem_b)?;
                let ce = pack_linear(
                    st,
                    &format!("{pfx}cap_embedder.1"),
                    DType::BF16,
                    None,
                    &mut stem_b,
                )?;
                let t0 = pack_linear(
                    st,
                    &format!("{pfx}t_embedder.mlp.0"),
                    DType::BF16,
                    None,
                    &mut stem_b,
                )?;
                let t2 = pack_linear(
                    st,
                    &format!("{pfx}t_embedder.mlp.2"),
                    DType::BF16,
                    None,
                    &mut stem_b,
                )?;
                let fa = pack_linear(
                    st,
                    &format!("{pfx}final_layer.adaLN_modulation.1"),
                    DType::BF16,
                    None,
                    &mut stem_b,
                )?;
                let fl = pack_linear(
                    st,
                    &format!("{pfx}final_layer.linear"),
                    DType::BF16,
                    None,
                    &mut stem_b,
                )?;
                (cn, ce, t0, t2, fa, fl)
            };

        let cap_pad_token_off = if st.contains(&format!("{pfx}cap_pad_token")) {
            Some(pack_bf16_vec(
                st,
                &format!("{pfx}cap_pad_token"),
                &mut stem_b,
            )?)
        } else {
            None
        };
        let x_pad_token_off = if st.contains(&format!("{pfx}x_pad_token")) {
            Some(pack_bf16_vec(
                st,
                &format!("{pfx}x_pad_token"),
                &mut stem_b,
            )?)
        } else {
            None
        };

        let cap_feat_dim = cap_embedder.in_features;
        let t_hidden_dim = t_in_0.out_features;
        let adaln_dim = t_in_2.out_features;

        let stem_blob = stem_b.finish_vec();
        let stem_head_vmm = VmmAllocation::alloc(backend, stem_blob.len().max(4096))?;
        stem_head_vmm.copy_from_host_async(0, &stem_blob, backend.compute_stream())?;
        backend.sync_compute()?;

        // Build exact block byte capacities for `BlockStreamer`:
        // Order: `[context_refiner.0..Nc, noise_refiner.0..Nn, layers.0..Nl]`
        let total_blocks = n_ctx_refiner + n_noise_refiner + n_joint_layers;
        let mut block_caps = Vec::with_capacity(total_blocks);
        let mut block_meta = Vec::with_capacity(total_blocks);
        for i in 0..n_ctx_refiner {
            let bp = format!("{pfx}context_refiner.{i}");
            block_caps.push(estimate_nextdit_block_bytes(st, &bp, variant, false)? + (1 << 20));
            block_meta.push((bp, NextDiTStageKind::ContextRefiner, false));
        }
        for i in 0..n_noise_refiner {
            let bp = format!("{pfx}noise_refiner.{i}");
            block_caps.push(estimate_nextdit_block_bytes(st, &bp, variant, true)? + (1 << 20));
            block_meta.push((bp, NextDiTStageKind::NoiseRefiner, true));
        }
        for i in 0..n_joint_layers {
            let bp = format!("{pfx}layers.{i}");
            block_caps.push(estimate_nextdit_block_bytes(st, &bp, variant, true)? + (1 << 20));
            block_meta.push((bp, NextDiTStageKind::JointLayer, true));
        }

        let headroom = (1280 << 20).min(backend.vram_budget_bytes() / 3);
        let (blocks, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            headroom,
            |bi, writer: &mut SliceBlobWriter<'_>| {
                let (ref bp, stage, modulated) = block_meta[bi];
                pack_nextdit_block(st, bp, stage, variant, modulated, writer)
            },
            |bi| {
                let (ref bp, stage, modulated) = block_meta[bi];
                let mut b = BlobBuilder::with_capacity(block_caps[bi]);
                let sp = pack_nextdit_block(st, bp, stage, variant, modulated, &mut b)?;
                Ok((sp, b.finish_vec()))
            },
        )?;

        let ffn_dim = blocks[0].ffn_w2.in_features;
        let mut has_quant = x_embedder.needs_quant_scratch()
            || cap_embedder.needs_quant_scratch()
            || final_adaln.needs_quant_scratch()
            || final_linear.needs_quant_scratch();
        for blk in &blocks {
            has_quant |= blk.qkv.needs_quant_scratch()
                || blk.attn_out.needs_quant_scratch()
                || blk.ffn_w13.needs_quant_scratch()
                || blk.ffn_w2.needs_quant_scratch()
                || blk
                    .adaln
                    .as_ref()
                    .map(|a| a.needs_quant_scratch())
                    .unwrap_or(false);
        }

        // Register `AdapterHookRuntime` targets across stem, head, and all blocks
        let mut hook_targets = Vec::new();
        let push_lin =
            |targets: &mut Vec<LayerTargetDesc>, suffix: &str, spec: &LinearSpec| -> usize {
                let id = targets.len();
                targets.push(LayerTargetDesc::single(
                    suffix.to_string(),
                    suffix.to_string(),
                    spec.in_features,
                    spec.out_features,
                    false,
                ));
                id
            };
        let push_fused = |targets: &mut Vec<LayerTargetDesc>,
                          id_name: &str,
                          spec: &LinearSpec,
                          siblings: Vec<(String, usize)>|
         -> usize {
            let id = targets.len();
            targets.push(LayerTargetDesc::fused_siblings(
                id_name.to_string(),
                siblings,
                spec.in_features,
            ));
            id
        };

        let stem_hook_ids = NextDiTStemHookIds {
            x_embedder: push_lin(&mut hook_targets, "x_embedder", &x_embedder),
            cap_embedder: push_lin(
                &mut hook_targets,
                if variant == NextDiTVariant::OmniGen2 {
                    "time_caption_embed.caption_embedder.1"
                } else {
                    "cap_embedder.1"
                },
                &cap_embedder,
            ),
            t_in_0: push_lin(
                &mut hook_targets,
                if variant == NextDiTVariant::OmniGen2 {
                    "time_caption_embed.timestep_embedder.linear_1"
                } else {
                    "t_embedder.mlp.0"
                },
                &t_in_0,
            ),
            t_in_2: push_lin(
                &mut hook_targets,
                if variant == NextDiTVariant::OmniGen2 {
                    "time_caption_embed.timestep_embedder.linear_2"
                } else {
                    "t_embedder.mlp.2"
                },
                &t_in_2,
            ),
            final_adaln: push_lin(
                &mut hook_targets,
                if variant == NextDiTVariant::OmniGen2 {
                    "norm_out.linear_1"
                } else {
                    "final_layer.adaLN_modulation.1"
                },
                &final_adaln,
            ),
            final_linear: push_lin(
                &mut hook_targets,
                if variant == NextDiTVariant::OmniGen2 {
                    "norm_out.linear_2"
                } else {
                    "final_layer.linear"
                },
                &final_linear,
            ),
        };

        let mut block_hook_ids = Vec::with_capacity(total_blocks);
        for ((bp, _, _), blk) in block_meta.iter().zip(blocks.iter()) {
            let rel = bp.strip_prefix(pfx).unwrap_or(bp.as_str());
            let adaln_id = blk.adaln.as_ref().map(|a| {
                let sfx = if variant == NextDiTVariant::OmniGen2 {
                    format!("{rel}.norm1.linear")
                } else if blk.adaln_pre_silu {
                    format!("{rel}.adaLN_modulation.1")
                } else {
                    format!("{rel}.adaLN_modulation.0")
                };
                push_lin(&mut hook_targets, &sfx, a)
            });
            let qkv_id = if variant == NextDiTVariant::OmniGen2 {
                let qd = n_heads * head_dim;
                let kvd = n_kv_heads * head_dim;
                push_fused(
                    &mut hook_targets,
                    &format!("{rel}.attn.qkv"),
                    &blk.qkv,
                    vec![
                        (format!("{rel}.attn.to_q"), qd),
                        (format!("{rel}.attn.to_k"), kvd),
                        (format!("{rel}.attn.to_v"), kvd),
                    ],
                )
            } else {
                push_lin(&mut hook_targets, &format!("{rel}.attention.qkv"), &blk.qkv)
            };
            let out_id = push_lin(
                &mut hook_targets,
                &format!(
                    "{rel}.{}",
                    if variant == NextDiTVariant::OmniGen2 {
                        "attn.to_out.0"
                    } else {
                        "attention.out"
                    }
                ),
                &blk.attn_out,
            );
            let w13_id = if variant == NextDiTVariant::OmniGen2 {
                push_fused(
                    &mut hook_targets,
                    &format!("{rel}.feed_forward.w13"),
                    &blk.ffn_w13,
                    vec![
                        (format!("{rel}.feed_forward.linear_1"), ffn_dim),
                        (format!("{rel}.feed_forward.linear_3"), ffn_dim),
                    ],
                )
            } else {
                push_fused(
                    &mut hook_targets,
                    &format!("{rel}.feed_forward.w13"),
                    &blk.ffn_w13,
                    vec![
                        (format!("{rel}.feed_forward.w1"), ffn_dim),
                        (format!("{rel}.feed_forward.w3"), ffn_dim),
                    ],
                )
            };
            let w2_id = push_lin(
                &mut hook_targets,
                &format!(
                    "{rel}.{}",
                    if variant == NextDiTVariant::OmniGen2 {
                        "feed_forward.linear_2"
                    } else {
                        "feed_forward.w2"
                    }
                ),
                &blk.ffn_w2,
            );
            block_hook_ids.push(NextDiTBlockHookIds {
                adaln: adaln_id,
                qkv: qkv_id,
                attn_out: out_id,
                ffn_w13: w13_id,
                ffn_w2: w2_id,
            });
        }

        Ok(Self {
            backend: Arc::clone(backend),
            variant,
            stem_head_vmm,
            stem_head_mirror: None,
            parked: false,
            in_channels,
            out_channels,
            patch_size,
            dim,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_dim,
            cap_feat_dim,
            t_hidden_dim,
            adaln_dim,
            norm_eps,
            qk_eps,
            time_scale,
            axes_dims,
            rope_theta,
            pad_tokens_multiple,
            n_ctx_refiner,
            n_noise_refiner,
            n_joint_layers,
            x_embedder,
            cap_norm_off,
            cap_embedder,
            t_in_0,
            t_in_2,
            cap_pad_token_off,
            x_pad_token_off,
            final_adaln,
            final_linear,
            blocks,
            block_caps,
            streamer,
            has_quant,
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
            t_pinned: None,
            t_ring_idx: 0,
            warmed_sigs: HashSet::new(),
            step_graphs: Vec::new(),
            control_hooks: Vec::new(),
        })
    }

    pub fn variant(&self) -> NextDiTVariant {
        self.variant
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

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn n_noise_refiner(&self) -> usize {
        self.n_noise_refiner
    }

    pub fn n_joint_layers(&self) -> usize {
        self.n_joint_layers
    }

    pub unsafe fn set_control_hooks(&mut self, hooks: Vec<*mut dyn NextDiTControlHook>) {
        self.control_hooks = hooks;
    }

    pub fn clear_control_hooks(&mut self) {
        self.control_hooks.clear();
    }

    pub fn cap_feat_dim(&self) -> usize {
        self.cap_feat_dim
    }

    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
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

    pub fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        if self.hook_rt.is_some() {
            self.backend.sync_compute()?;
        }
        self.warmed_sigs.clear();
        self.step_graphs.clear();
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
            self.step_graphs.clear();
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

    fn padded_len(&self, raw_len: usize) -> usize {
        if let Some(mult) = self.pad_tokens_multiple {
            ((raw_len + mult - 1) / mult) * mult
        } else {
            raw_len
        }
    }

    fn ensure_pe_table(
        &mut self,
        h_p: usize,
        w_p: usize,
        s_cap_raw: usize,
        y_patch_off: f32,
        x_patch_off: f32,
    ) -> Result<(*const f32, *const f32, *const f32)> {
        let s_cap_pad = self.padded_len(s_cap_raw);
        let s_img_raw = h_p * w_p;
        let s_img_pad = self.padded_len(s_img_raw);
        let full_key = (
            h_p,
            w_p,
            s_cap_raw,
            y_patch_off.to_bits(),
            x_patch_off.to_bits(),
        );
        let pair_floats = (self.head_dim / 2) * 4;
        if self.pe_key == full_key && self.pe_vmm.is_some() {
            let base = self.pe_vmm.as_ref().unwrap().as_ptr() as *const f32;
            let noise_pe = unsafe { base.add(s_cap_pad * pair_floats) };
            return Ok((base, noise_pe, base));
        }

        let s_tot = s_cap_pad + s_img_pad;
        let mut ids = vec![0.0f32; s_tot * 3];

        if self.variant == NextDiTVariant::OmniGen2 {
            // `omnigen2.py:219-247`:
            // Caption tokens `0..s_cap_raw`: `(l, l, l)`
            // Image tokens `s_cap_raw..s_cap_raw + h_p*w_p`: `(s_cap_raw, y_off + hp, x_off + wp)`
            for l in 0..s_cap_raw {
                let lf = l as f32;
                ids[l * 3] = lf;
                ids[l * 3 + 1] = lf;
                ids[l * 3 + 2] = lf;
            }
            let pe_shift = s_cap_raw as f32;
            for hp in 0..h_p {
                for wp in 0..w_p {
                    let row = s_cap_pad + hp * w_p + wp;
                    ids[row * 3] = pe_shift;
                    ids[row * 3 + 1] = y_patch_off + (hp as f32);
                    ids[row * 3 + 2] = x_patch_off + (wp as f32);
                }
            }
        } else {
            // `lumina/model.py:670-728`:
            // Caption tokens `0..s_cap_pad`: `(l + 1.0, 0.0, 0.0)`
            // Image tokens `0..h_p*w_p`: `(s_cap_pad + 1.0, y_off + hp, x_off + wp)`; extra pad tokens `(0, 0, 0)`.
            for l in 0..s_cap_pad {
                ids[l * 3] = (l as f32) + 1.0;
            }
            let start_t = (s_cap_pad as f32) + 1.0;
            for hp in 0..h_p {
                for wp in 0..w_p {
                    let row = s_cap_pad + hp * w_p + wp;
                    ids[row * 3] = start_t;
                    ids[row * 3 + 1] = y_patch_off + (hp as f32);
                    ids[row * 3 + 2] = x_patch_off + (wp as f32);
                }
            }
        }

        let pe_f32 = build_comfy_embed_nd_2x2_f32(&ids, s_tot, &self.axes_dims, self.rope_theta);
        let needed_bytes = (pe_f32.len() * 4).max(256);
        if self.pe_cap_bytes < needed_bytes || self.pe_vmm.is_none() {
            if self.pe_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.warmed_sigs.clear();
            self.step_graphs.clear();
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
        self.pe_key = full_key;
        let base = vmm_ref.as_ptr() as *const f32;
        let noise_pe = unsafe { base.add(s_cap_pad * pair_floats) };
        Ok((base, noise_pe, base))
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.warmed_sigs.clear();
            self.step_graphs.clear();
            self.streamer.invalidate_graphs();
            self.scratch_vmm = None;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn exec_block_adaln(
        backend: &CudaBackend,
        blk: &NextDiTBlockSpec,
        blk_hooks: &NextDiTBlockHookIds,
        hook_rt: Option<&AdapterHookRuntime>,
        hook_mid: *mut c_void,
        w_base: *const c_void,
        b: usize,
        dim: usize,
        adaln_raw_bf16: *const c_void,
        adaln_silu_bf16: *const c_void,
        mod_dst: *mut c_void,
        lscratch: &LinearScratch,
    ) -> Result<(
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        i64,
    )> {
        if let Some(ref adaln_spec) = blk.adaln {
            let ad_in = if blk.adaln_pre_silu {
                adaln_silu_bf16
            } else {
                adaln_raw_bf16
            };
            exec_linear(
                backend,
                adaln_spec,
                w_base,
                ad_in,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                mod_dst,
                lscratch,
            )?;
            if let (Some(rt), Some(hid)) = (hook_rt, blk_hooks.adaln) {
                rt.exec_site_idx_bf16(
                    hid,
                    ad_in,
                    mod_dst,
                    hook_mid,
                    b,
                    1,
                    std::ptr::null(),
                    false,
                )?;
            }
            let m_u8 = mod_dst as *const u8;
            let stride = (4 * dim) as i64;
            Ok((
                m_u8 as *const c_void,
                m_u8.add(dim * 2) as *const c_void,
                m_u8.add(2 * dim * 2) as *const c_void,
                m_u8.add(3 * dim * 2) as *const c_void,
                stride,
            ))
        } else {
            Ok((
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0i64,
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn exec_block(
        backend: &CudaBackend,
        blk: &NextDiTBlockSpec,
        blk_hooks: &NextDiTBlockHookIds,
        hook_rt: Option<&AdapterHookRuntime>,
        hook_mid: *mut c_void,
        w_base: *const c_void,
        x_buf: *mut c_void,
        s_len: usize,
        b: usize,
        dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        ffn_dim: usize,
        _adaln_dim: usize,
        norm_eps: f32,
        qk_eps: f32,
        pe_ptr: *const f32,
        adaln_raw_bf16: *const c_void,
        adaln_silu_bf16: *const c_void,
        cur_mod_buf: *mut c_void,
        next_mod_buf: *mut c_void,
        fused_from_prev: bool,
        fuse_into_next: Option<(&NextDiTBlockSpec, &NextDiTBlockHookIds, *const c_void)>,
        norm_buf: *mut c_void,
        qkv_buf: *mut c_void,
        q_rot_buf: *mut c_void,
        k_rot_buf: *mut c_void,
        attn_out_buf: *mut c_void,
        w13_buf: *mut c_void,
        ffn_mid_buf: *mut c_void,
        lscratch: &LinearScratch,
    ) -> Result<()> {
        let stream = backend.compute_stream();
        let w_u8 = w_base as *const u8;
        let rows = b * s_len;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let qkv_total = q_dim + 2 * kv_dim;

        // 1 & 2. Optional AdaLN `[B, 4 * dim]` + `norm_buf = RMSNorm(x, attn_norm1) * (1 + scale_msa)`
        //        Skipped when the preceding same-stage block already precomputed `cur_mod_buf` and fused
        //        `attn_norm1` modulation into its trailing `dk_rms_tanh_resid_rms_modulate_bf16`.
        let (gate_msa_ptr, scale_mlp_ptr, gate_mlp_ptr, mod_b_stride) = if fused_from_prev {
            if blk.adaln.is_some() {
                let m_u8 = cur_mod_buf as *const u8;
                (
                    m_u8.add(dim * 2) as *const c_void,
                    m_u8.add(2 * dim * 2) as *const c_void,
                    m_u8.add(3 * dim * 2) as *const c_void,
                    (4 * dim) as i64,
                )
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null(), 0i64)
            }
        } else {
            let (scale_msa_ptr, gm_ptr, sm_ptr, gmlp_ptr, stride) = Self::exec_block_adaln(
                backend,
                blk,
                blk_hooks,
                hook_rt,
                hook_mid,
                w_base,
                b,
                dim,
                adaln_raw_bf16,
                adaln_silu_bf16,
                cur_mod_buf,
                lscratch,
            )?;
            dk_rms_modulate_bf16(
                x_buf,
                w_u8.add(blk.attn_norm1_off) as *const c_void,
                scale_msa_ptr,
                stride,
                norm_buf,
                b as i32,
                s_len as i32,
                dim as i32,
                norm_eps,
                stream,
            );
            (gm_ptr, sm_ptr, gmlp_ptr, stride)
        };

        // 3. `qkv_buf = QKV(norm_buf)` -> `[B * S, q_dim + 2 * kv_dim]`
        exec_linear(
            backend,
            &blk.qkv,
            w_base,
            norm_buf,
            rows,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            qkv_buf,
            lscratch,
        )?;
        if let Some(rt) = hook_rt {
            rt.exec_site_idx_bf16(
                blk_hooks.qkv,
                norm_buf,
                qkv_buf,
                hook_mid,
                b,
                s_len,
                std::ptr::null(),
                false,
            )?;
        }

        // 4. Per-head QK RMSNorm + `EmbedND` 2x2 RoPE:
        //    Fast path (`(head_dim & 7) == 0`): single 4-warp in-place kernel directly inside `qkv_buf`,
        //    eliminating `q_rot_buf` + `k_rot_buf` HBM writes/reads and halving kernel launches!
        let qkv_b_stride = (s_len * qkv_total) as i64;
        let qkv_s_stride = qkv_total as i64;
        let rot_pairs = (head_dim / 2) as i32;
        let v_ptr = (qkv_buf as *const u8).add((q_dim + kv_dim) * 2) as *const c_void;
        if (head_dim & 7) == 0 {
            // `Q` normalized+rotated in-place inside `qkv_buf` (read 1x by FA2);
            // `K` written compactly into `k_rot_buf [B, S, kv_dim]` for dense L2 cache reuse across FA2 query tiles!
            dk_fused_qk_rms_rope_2x2_inplace_bf16(
                qkv_buf,
                qkv_b_stride,
                qkv_s_stride,
                q_dim as i32,
                k_rot_buf,
                w_u8.add(blk.q_norm_off) as *const c_void,
                w_u8.add(blk.k_norm_off) as *const c_void,
                pe_ptr,
                1,
                rot_pairs,
                b as i32,
                s_len as i32,
                n_heads as i32,
                n_kv_heads as i32,
                head_dim as i32,
                qk_eps,
                stream,
            );
            flash_attn_bf16_checked(
                qkv_buf,
                s_len * qkv_total,
                qkv_total,
                k_rot_buf,
                s_len * kv_dim,
                kv_dim,
                v_ptr,
                s_len * qkv_total,
                qkv_total,
                attn_out_buf,
                b,
                s_len,
                s_len,
                n_heads,
                n_kv_heads,
                head_dim,
                false,
                stream,
            )?;
        } else {
            dk_rms_rope_2x2_strided_bf16(
                qkv_buf,
                qkv_b_stride,
                qkv_s_stride,
                w_u8.add(blk.q_norm_off) as *const c_void,
                pe_ptr,
                1,
                rot_pairs,
                q_rot_buf,
                (s_len * q_dim) as i64,
                q_dim as i64,
                b as i32,
                s_len as i32,
                n_heads as i32,
                head_dim as i32,
                1,
                qk_eps,
                stream,
            );
            dk_rms_rope_2x2_strided_bf16(
                (qkv_buf as *const u8).add(q_dim * 2) as *const c_void,
                qkv_b_stride,
                qkv_s_stride,
                w_u8.add(blk.k_norm_off) as *const c_void,
                pe_ptr,
                1,
                rot_pairs,
                k_rot_buf,
                (s_len * kv_dim) as i64,
                kv_dim as i64,
                b as i32,
                s_len as i32,
                n_kv_heads as i32,
                head_dim as i32,
                1,
                qk_eps,
                stream,
            );
            flash_attn_bf16_checked(
                q_rot_buf,
                s_len * q_dim,
                q_dim,
                k_rot_buf,
                s_len * kv_dim,
                kv_dim,
                v_ptr,
                s_len * qkv_total,
                qkv_total,
                attn_out_buf,
                b,
                s_len,
                s_len,
                n_heads,
                n_kv_heads,
                head_dim,
                false,
                stream,
            )?;
        }

        // 6. `norm_buf = attn_out(attn_out_buf)` + `x += tanh(gate_msa) * RMSNorm(norm_buf, attn_norm2)`
        exec_linear(
            backend,
            &blk.attn_out,
            w_base,
            attn_out_buf,
            rows,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            norm_buf,
            lscratch,
        )?;
        if let Some(rt) = hook_rt {
            rt.exec_site_idx_bf16(
                blk_hooks.attn_out,
                attn_out_buf,
                norm_buf,
                hook_mid,
                b,
                s_len,
                std::ptr::null(),
                false,
            )?;
        }
        // Fused `x += tanh(gate_msa) * RMSNorm(norm_buf, attn_norm2)` + `norm_buf = RMSNorm(x, ffn_norm1) * (1 + scale_mlp)`.
        dk_rms_tanh_resid_rms_modulate_bf16(
            x_buf,
            norm_buf,
            w_u8.add(blk.attn_norm2_off) as *const c_void,
            gate_msa_ptr,
            mod_b_stride,
            w_u8.add(blk.ffn_norm1_off) as *const c_void,
            scale_mlp_ptr,
            mod_b_stride,
            norm_buf,
            b as i32,
            s_len as i32,
            dim as i32,
            norm_eps,
            stream,
        );

        // 7. FFN: `[w1; w3]` -> `SwiGLU` -> `w2` -> `x += tanh(gate_mlp) * RMSNorm(ffn_out, ffn_norm2)`
        exec_linear(
            backend,
            &blk.ffn_w13,
            w_base,
            norm_buf,
            rows,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            w13_buf,
            lscratch,
        )?;
        if let Some(rt) = hook_rt {
            rt.exec_site_idx_bf16(
                blk_hooks.ffn_w13,
                norm_buf,
                w13_buf,
                hook_mid,
                b,
                s_len,
                std::ptr::null(),
                false,
            )?;
        }
        dk_swiglu_bf16(w13_buf, ffn_mid_buf, rows as i64, ffn_dim as i64, stream);
        exec_linear(
            backend,
            &blk.ffn_w2,
            w_base,
            ffn_mid_buf,
            rows,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            norm_buf,
            lscratch,
        )?;
        if let Some(rt) = hook_rt {
            rt.exec_site_idx_bf16(
                blk_hooks.ffn_w2,
                ffn_mid_buf,
                norm_buf,
                hook_mid,
                b,
                s_len,
                std::ptr::null(),
                false,
            )?;
        }
        if let Some((next_blk, next_bh, next_w_base)) = fuse_into_next {
            let (next_scale_msa, _, _, _, next_stride) = Self::exec_block_adaln(
                backend,
                next_blk,
                next_bh,
                hook_rt,
                hook_mid,
                next_w_base,
                b,
                dim,
                adaln_raw_bf16,
                adaln_silu_bf16,
                next_mod_buf,
                lscratch,
            )?;
            let next_w_u8 = next_w_base as *const u8;
            dk_rms_tanh_resid_rms_modulate_bf16(
                x_buf,
                norm_buf,
                w_u8.add(blk.ffn_norm2_off) as *const c_void,
                gate_mlp_ptr,
                mod_b_stride,
                next_w_u8.add(next_blk.attn_norm1_off) as *const c_void,
                next_scale_msa,
                next_stride,
                norm_buf,
                b as i32,
                s_len as i32,
                dim as i32,
                norm_eps,
                stream,
            );
        } else {
            dk_rms_tanh_gated_residual_bf16(
                x_buf,
                norm_buf,
                w_u8.add(blk.ffn_norm2_off) as *const c_void,
                gate_mlp_ptr,
                mod_b_stride,
                b as i32,
                s_len as i32,
                dim as i32,
                norm_eps,
                stream,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        b: usize,
        c: usize,
        h: usize,
        w: usize,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_cap_raw: usize,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(512 << 20)?;
        }
        if !self.window_layers.is_empty() {
            let in_shape = Canonical5DShape::bchw(b, self.in_channels, h, w);
            let out_shape = Canonical5DShape::bchw(b, self.out_channels, h, w);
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
                    self.forward_tile_device(
                        sub_in_ptr,
                        b,
                        c,
                        sub_h,
                        sub_w,
                        x_dtype,
                        timesteps_host,
                        context_bf16_dev,
                        b_ctx,
                        s_cap_raw,
                        y_off,
                        x_off,
                        sub_out_ptr,
                        DType::BF16,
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
        self.forward_tile_device(
            x_dev,
            b,
            c,
            h,
            w,
            x_dtype,
            timesteps_host,
            context_bf16_dev,
            b_ctx,
            s_cap_raw,
            0.0,
            0.0,
            out_dev,
            out_dtype,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_tile_device(
        &mut self,
        x_dev: *const c_void,
        b: usize,
        c: usize,
        h: usize,
        w: usize,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        b_ctx: usize,
        s_cap_raw: usize,
        y_patch_off: f32,
        x_patch_off: f32,
        out_dev: *mut c_void,
        out_dtype: DType,
    ) -> Result<()> {
        if c != self.in_channels {
            bail!(
                "NextDiT expected in_channels={}, got c={c}",
                self.in_channels
            );
        }
        if timesteps_host.is_empty() || (timesteps_host.len() != 1 && timesteps_host.len() != b) {
            bail!(
                "NextDiT expected 1 or {b} timesteps, got {}",
                timesteps_host.len()
            );
        }
        if b_ctx != 1 && b_ctx != b {
            bail!("NextDiT expected b_ctx in {{1, {b}}}, got {b_ctx}");
        }

        let ps = self.patch_size;
        let h_p = (h + ps - 1) / ps;
        let w_p = (w + ps - 1) / ps;
        let s_img_raw = h_p * w_p;
        let s_cap_pad = self.padded_len(s_cap_raw);
        let s_img_pad = self.padded_len(s_img_raw);
        let s_joint = s_cap_pad + s_img_pad;
        let dim = self.dim;
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let qkv_total = q_dim + 2 * kv_dim;
        let patch_dim = self.in_channels * ps * ps;

        let (cap_pe_ptr, noise_pe_ptr, joint_pe_ptr) =
            self.ensure_pe_table(h_p, w_p, s_cap_raw, y_patch_off, x_patch_off)?;

        let align = |v: usize| (v + 255) & !255;
        let max_rows = b * s_joint;
        let hook_mid_bytes = self
            .hook_rt
            .as_ref()
            .map(|rt| rt.scratch_bytes_for_rows(max_rows))
            .unwrap_or(4096);

        let mut off = 0usize;
        let next = |off: &mut usize, bytes: usize| -> usize {
            let cur = *off;
            *off = align(cur + bytes.max(256));
            cur
        };

        let off_joint = next(&mut off, max_rows * dim * 2);
        let off_patch_in = next(&mut off, b * s_img_raw * patch_dim * 2);
        let off_cap_tmp = next(
            &mut off,
            b * s_cap_raw.max(1) * self.cap_feat_dim.max(dim) * 2,
        );
        let off_t_freq = next(&mut off, b * 256 * 2);
        let off_t_hid = next(&mut off, b * self.t_hidden_dim * 2);
        let off_adaln_raw = next(&mut off, b * self.adaln_dim * 2);
        let off_adaln_silu = next(&mut off, b * self.adaln_dim * 2);
        let off_mod0 = next(&mut off, b * 4 * dim * 2);
        let off_mod1 = next(&mut off, b * 4 * dim * 2);
        let off_norm = next(&mut off, max_rows * dim * 2);
        let off_qkv = next(&mut off, max_rows * qkv_total * 2);
        let off_q_rot = next(&mut off, max_rows * q_dim * 2);
        let off_k_rot = next(&mut off, max_rows * kv_dim * 2);
        let off_attn_out = next(&mut off, max_rows * q_dim * 2);
        let off_w13 = next(&mut off, max_rows * 2 * self.ffn_dim * 2);
        let off_ffn_mid = next(&mut off, max_rows * self.ffn_dim * 2);
        let off_final_out = next(&mut off, b * s_img_pad * patch_dim * 2);
        let off_hook_mid = next(&mut off, hook_mid_bytes);
        let max_k = dim.max(self.ffn_dim).max(self.cap_feat_dim);
        let max_n = (2 * self.ffn_dim).max(qkv_total).max(4 * dim);
        let off_ls_q = next(
            &mut off,
            if self.has_quant {
                max_rows * max_k + 4096
            } else {
                4096
            },
        );
        let off_ls_sc = next(
            &mut off,
            if self.has_quant {
                max_rows * (max_k / 16).max(4) * 4 + 4096
            } else {
                4096
            },
        );
        let off_ls_i32 = next(
            &mut off,
            if self.has_quant {
                (max_rows * max_n * 4).max(48 << 20)
            } else {
                4096
            },
        );
        let off_ls_act = next(
            &mut off,
            if self.has_quant {
                max_rows * (3 * max_k + max_n).max(2 * dim) * 2
            } else {
                max_rows * max_k.max(dim) * 2
            },
        );
        let off_extra_stage = if b > 1 {
            next(&mut off, b * (s_cap_pad + s_img_pad) * dim * 2)
        } else {
            0usize
        };
        let total_scratch = off;

        let base = self.ensure_scratch(total_scratch)?;
        let joint_buf = base.add(off_joint) as *mut c_void;
        let cap_region = joint_buf;
        let img_region = base.add(off_joint + s_cap_pad * dim * 2) as *mut c_void;
        let patch_in_buf = base.add(off_patch_in) as *mut c_void;
        let cap_tmp_buf = base.add(off_cap_tmp) as *mut c_void;
        let t_freq_buf = base.add(off_t_freq) as *mut c_void;
        let t_hid_buf = base.add(off_t_hid) as *mut c_void;
        let adaln_raw_buf = base.add(off_adaln_raw) as *mut c_void;
        let adaln_silu_buf = base.add(off_adaln_silu) as *mut c_void;
        let mod_buf0 = base.add(off_mod0) as *mut c_void;
        let mod_buf1 = base.add(off_mod1) as *mut c_void;
        let mod_buf = mod_buf0;
        let norm_buf = base.add(off_norm) as *mut c_void;
        let qkv_buf = base.add(off_qkv) as *mut c_void;
        let q_rot_buf = base.add(off_q_rot) as *mut c_void;
        let k_rot_buf = base.add(off_k_rot) as *mut c_void;
        let attn_out_buf = base.add(off_attn_out) as *mut c_void;
        let w13_buf = base.add(off_w13) as *mut c_void;
        let ffn_mid_buf = base.add(off_ffn_mid) as *mut c_void;
        let final_out_buf = base.add(off_final_out) as *mut c_void;
        let hook_mid = base.add(off_hook_mid) as *mut c_void;

        let lscratch = LinearScratch {
            q_act_i8: base.add(off_ls_q) as *mut i8,
            row_scales: base.add(off_ls_sc) as *mut f32,
            c_i32: base.add(off_ls_i32) as *mut i32,
            act_buf: base.add(off_ls_act) as *mut c_void,
        };

        let stream = self.backend.compute_stream();
        let stem_base = self.stem_head_vmm.as_ptr();
        let stem_u8 = stem_base as *const u8;

        let in_code = match x_dtype {
            DType::F32 => 0,
            DType::BF16 => 1,
            DType::F16 => 2,
            other => bail!("Unsupported NextDiT input dtype {other:?}"),
        };
        let out_code = match out_dtype {
            DType::F32 => 0,
            DType::BF16 => 1,
            DType::F16 => 2,
            other => bail!("Unsupported NextDiT output dtype {other:?}"),
        };

        // 1. Timestep embedding: `t_model = (1.0 - timestep) * time_scale` -> `[cos, sin]` 256-dim
        //    Copied from a 16-slot pinned host ring buffer so consecutive async steps never stall!
        let mut t_scaled = Vec::with_capacity(b);
        for bi in 0..b {
            let ts = if timesteps_host.len() == 1 {
                timesteps_host[0]
            } else {
                timesteps_host[bi]
            };
            t_scaled.push(1.0 - ts);
        }
        let t_emb_bf16 = build_flux_timestep_embedding_bf16(&t_scaled, 256, self.time_scale);
        let t_slot_bytes = (t_emb_bf16.len() * 2 + 255) & !255;
        let t_ring_need = (16 * t_slot_bytes).max(65536);
        if self
            .t_pinned
            .as_ref()
            .map(|p| p.as_slice().len() < t_ring_need)
            .unwrap_or(true)
        {
            self.backend.sync_compute()?;
            self.t_pinned = Some(PinnedHostBuffer::alloc(t_ring_need)?);
            self.t_ring_idx = 0;
        }
        let t_slot_off = (self.t_ring_idx & 15) * t_slot_bytes;
        self.t_ring_idx = self.t_ring_idx.wrapping_add(1);
        let t_raw = bytemuck::cast_slice(&t_emb_bf16);
        let pbuf = self.t_pinned.as_mut().unwrap();
        pbuf.as_mut_slice()[t_slot_off..t_slot_off + t_raw.len()].copy_from_slice(t_raw);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_t_freq,
            &pbuf.as_slice()[t_slot_off..t_slot_off + t_raw.len()],
            stream,
        )?;

        let (ws_ptr, ws_cap) = self.backend.workspace_ptr_and_cap();
        dinkster_kernels::dk_set_attention_workspace(ws_ptr, ws_cap);
        dinkster_nn::prewarm_attention_kernels();
        let attn_tag = dinkster_nn::current_effective_attention_graph_tag();
        let hook_mask = self
            .hook_rt
            .as_ref()
            .map(|rt| rt.active_hook_bitmask())
            .unwrap_or(0);
        let sig = ((b as u64) << 48)
            ^ ((s_cap_pad as u64) << 32)
            ^ ((s_img_pad as u64) << 16)
            ^ (hook_mask.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ attn_tag.wrapping_mul(0x517C_C1B7_2722_0A95).rotate_left(23);
        if !self.backend.is_capturing_graph()
            && self.streamer.govern_before_pointer_snapshot(64 << 20)? > 0
        {
            self.step_graphs.clear();
        }
        let all_resident = self.streamer.num_resident() == self.blocks.len();
        let step_key = NextDiTStepGraphKey {
            sig,
            x_ptr: x_dev as usize,
            ctx_ptr: context_bf16_dev as usize,
            out_ptr: out_dev as usize,
            b_ctx,
            s_cap_raw,
            c,
            h,
            w,
            in_code,
            out_code,
            y_off_bits: y_patch_off.to_bits(),
            x_off_bits: x_patch_off.to_bits(),
            residency_epoch: self.streamer.residency_epoch(),
        };
        let has_ctrl = !self.control_hooks.is_empty();
        if all_resident && !has_ctrl && self.warmed_sigs.contains(&sig) {
            if let Some((_, ref g)) = self.step_graphs.iter().find(|(k, _)| *k == step_key) {
                self.backend.launch_graph(g)?;
                return Ok(());
            }
        }
        let capturing_whole_step = all_resident && !has_ctrl && self.warmed_sigs.contains(&sig);
        if capturing_whole_step {
            self.backend.begin_graph_capture()?;
        }

        let step_body_res = (|| -> Result<()> {
            exec_linear(
                &self.backend,
                &self.t_in_0,
                stem_base,
                t_freq_buf,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                t_hid_buf,
                &lscratch,
            )?;
            if let Some(ref rt) = self.hook_rt {
                rt.exec_site_idx_bf16(
                    self.stem_hook_ids.t_in_0,
                    t_freq_buf,
                    t_hid_buf,
                    hook_mid,
                    b,
                    1,
                    std::ptr::null(),
                    false,
                )?;
            }
            dk_silu_bf16(t_hid_buf, t_hid_buf, (b * self.t_hidden_dim) as i64, stream);
            exec_linear(
                &self.backend,
                &self.t_in_2,
                stem_base,
                t_hid_buf,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                adaln_raw_buf,
                &lscratch,
            )?;
            if let Some(ref rt) = self.hook_rt {
                rt.exec_site_idx_bf16(
                    self.stem_hook_ids.t_in_2,
                    t_hid_buf,
                    adaln_raw_buf,
                    hook_mid,
                    b,
                    1,
                    std::ptr::null(),
                    false,
                )?;
            }
            dk_silu_bf16(
                adaln_raw_buf,
                adaln_silu_buf,
                (b * self.adaln_dim) as i64,
                stream,
            );

            // 2. Caption embedding (`RMSNorm(cap_feat_dim)` -> `cap_embedder` -> pad to `s_cap_pad` using `cap_pad_token`)
            // Keep `[B, s_cap_pad, dim]` in `norm_buf` during `context_refiner`, and `[B, s_img_pad, dim]` in `w13_buf` during `noise_refiner`?
            // Careful: `norm_buf` & `w13_buf` are block scratch! Allocate dedicated `cap_seq_buf` and `img_seq_buf`?
            // Look: for `b == 1`, `[cap (s_cap_pad) | img (s_img_pad)]` are ALREADY contiguous sub-slices of `joint_buf` (`cap_region` and `img_region`)!.
            // And for `b > 1`, we can refine `cap` in `joint_buf[0 .. b * s_cap_pad * dim]`? Wait: if we refine `cap` in `final_out_buf` (Wait: let's size `off_patch_in` to `b * s_cap_pad.max(s_img_pad) * dim * 2` so `patch_in_buf` holds `cap_seq [B, s_cap_pad, dim]` and `final_out_buf` holds `img_seq [B, s_img_pad, dim]`).
            // Even better: when `b == 1` (95% of runs), zero copy is needed (`cap_region` + `img_region` IS `joint_buf`), and when `b > 1`, two `dk_copy_2d_strided_bf16` calls assemble `[B, s_cap_pad + s_img_pad, dim]` into `joint_buf`.

            // Let's compute `cap_embedder` into `cap_tmp_buf [b_ctx, s_cap_raw, dim]`:
            if s_cap_raw > 0 {
                dk_rms_norm_bf16(
                    context_bf16_dev,
                    stem_u8.add(self.cap_norm_off) as *const c_void,
                    cap_tmp_buf,
                    (b_ctx * s_cap_raw) as i64,
                    self.cap_feat_dim as i64,
                    self.norm_eps,
                    0,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &self.cap_embedder,
                    stem_base,
                    cap_tmp_buf,
                    b_ctx * s_cap_raw,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    joint_buf, // temporary `[b_ctx, s_cap_raw, dim]`
                    &lscratch,
                )?;
                if let Some(ref rt) = self.hook_rt {
                    rt.exec_site_idx_bf16(
                        self.stem_hook_ids.cap_embedder,
                        cap_tmp_buf,
                        joint_buf,
                        hook_mid,
                        b_ctx,
                        s_cap_raw,
                        std::ptr::null(),
                        false,
                    )?;
                }
            }

            // Assemble `cap_seq [b, s_cap_pad, dim]` into `q_rot_buf` (before `context_refiner`, wait: `q_rot_buf` is used inside `exec_block`).
            // Let's place `cap_seq` right at the start of `joint_buf` (`[b, s_cap_pad, dim]`) while running `context_refiner`.
            // Look how clean that is:
            // Step A: Build `cap_seq [b, s_cap_pad, dim]` in `joint_buf[0 .. b * s_cap_pad * dim]` (broadcasting `b_ctx == 1 -> b` and filling `s_cap_raw..s_cap_pad` with `cap_pad_token`), then run `context_refiner` in-place on `joint_buf`.
            // Step B: If `b > 1`, strided-scatter `cap_seq [b, s_cap_pad, dim]` to `joint_buf[b, 0..s_cap_pad, dim]` (reverse batch order `bi = b-1 down to 1` or via `norm_buf`).
            if b_ctx == 1 && b == 1 && s_cap_pad == s_cap_raw {
                // `joint_buf` already holds `[1, s_cap_raw, dim]`.
            } else {
                // Copy raw `[b_ctx, s_cap_raw, dim]` from `joint_buf` to `norm_buf`, then scatter + pad into `joint_buf [b, s_cap_pad, dim]`
                if s_cap_raw > 0 {
                    dinkster_hal::d2d_copy_async(
                        norm_buf,
                        joint_buf,
                        b_ctx * s_cap_raw * dim * 2,
                        stream,
                    )?;
                    dk_copy_2d_strided_bf16(
                        norm_buf,
                        if b_ctx == 1 {
                            0
                        } else {
                            (s_cap_raw * dim) as i64
                        },
                        dim as i64,
                        joint_buf,
                        (s_cap_pad * dim) as i64,
                        dim as i64,
                        b as i32,
                        s_cap_raw as i32,
                        dim as i32,
                        stream,
                    );
                }
                if s_cap_pad > s_cap_raw {
                    let pad_extra = s_cap_pad - s_cap_raw;
                    if let Some(pad_off) = self.cap_pad_token_off {
                        let pad_src = stem_u8.add(pad_off) as *const c_void;
                        for bi in 0..b {
                            dk_copy_2d_strided_bf16(
                                pad_src,
                                0,
                                0, // stride 0 repeats `[1, dim]` across `pad_extra` rows!
                                (joint_buf as *mut u8).add(((bi * s_cap_pad + s_cap_raw) * dim) * 2)
                                    as *mut c_void,
                                (pad_extra * dim) as i64,
                                dim as i64,
                                1,
                                pad_extra as i32,
                                dim as i32,
                                stream,
                            );
                        }
                    }
                }
            }

            // 3. Patchify `x_dev` (`c_innermost = 1`) -> `patch_in_buf [b, s_img_raw, patch_dim]` -> `x_embedder` -> `norm_buf` -> assemble `img_seq [b, s_img_pad, dim]`
            dk_patchify_3d_ex_to_bf16(
                x_dev,
                patch_in_buf,
                b as i32,
                c as i32,
                1,
                h as i32,
                w as i32,
                1,
                ps as i32,
                ps as i32,
                1, // `c_innermost = 1` (`(pH, pW, C)`)
                in_code,
                stream,
            );

            // Run all blocks (`context_refiner` + `noise_refiner` + `joint layers`) in one `BlockStreamer::run_blocks` pass!
            // Before `noise_refiner` starts (at block `n_ctx_refiner`), we prepare `img_seq`.
            //Wait: `BlockStreamer::run_blocks` runs `bi = 0 .. blocks.len()`.
            // If `b == 1`:
            //   - `cap_seq` lives at `joint_buf[0 .. s_cap_pad * dim]` (`cap_region`).
            //   - `img_seq` lives at `joint_buf[s_cap_pad * dim .. (s_cap_pad + s_img_pad) * dim]` (`img_region`)
            //   - `context_refiner` (`0 .. n_ctx_refiner`) operates in-place on `cap_region` (`s_len = s_cap_pad`)
            //   - `noise_refiner` (`n_ctx_refiner .. n_ctx_refiner + n_noise_refiner`) operates in-place on `img_region` (`s_len = s_img_pad`)
            //   - `layers` (`n_ctx_refiner + n_noise_refiner .. total`) operates in-place on `joint_buf` (`s_len = s_joint`)
            //   ZERO copies between stages when `b == 1`.
            // And what when `b > 1` (e.g. `b == 2` batched CFG)?
            //   If we allocate a separate `img_stage_buf [b, s_img_pad, dim]` in scratch (only `b * s_img_pad * dim * 2` bytes = ~30 MiB), then:
            //   - Before `run_blocks`: `cap_seq [b, s_cap_pad, dim]` is in `cap_stage_buf`, AND `img_seq [b, s_img_pad, dim]` is ALREADY embedded & padded in `img_stage_buf`.
            //   - Right after the last refiner block (`bi + 1 == n_ctx_refiner + n_noise_refiner`), one tiny `dk_copy_2d_strided_bf16` pair interleaves `cap_stage_buf` + `img_stage_buf` into `joint_buf [b, s_cap_pad + s_img_pad, dim]` (and when `b == 1`, `cap_stage_buf == cap_region` and `img_stage_buf == img_region` so ZERO copy is needed even there!)

            let need_separate_stage = b > 1;
            let (cap_stage_ptr, img_stage_ptr) = if !need_separate_stage {
                // Embed `x` directly into `img_region`.
                exec_linear(
                    &self.backend,
                    &self.x_embedder,
                    stem_base,
                    patch_in_buf,
                    s_img_raw,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    if s_img_pad == s_img_raw {
                        img_region
                    } else {
                        norm_buf
                    },
                    &lscratch,
                )?;
                if let Some(ref rt) = self.hook_rt {
                    rt.exec_site_idx_bf16(
                        self.stem_hook_ids.x_embedder,
                        patch_in_buf,
                        if s_img_pad == s_img_raw {
                            img_region
                        } else {
                            norm_buf
                        },
                        hook_mid,
                        1,
                        s_img_raw,
                        std::ptr::null(),
                        false,
                    )?;
                }
                if s_img_pad > s_img_raw {
                    dinkster_hal::d2d_copy_async(
                        img_region,
                        norm_buf,
                        s_img_raw * dim * 2,
                        stream,
                    )?;
                    let pad_extra = s_img_pad - s_img_raw;
                    if let Some(pad_off) = self.x_pad_token_off {
                        dk_copy_2d_strided_bf16(
                            stem_u8.add(pad_off) as *const c_void,
                            0,
                            0,
                            (img_region as *mut u8).add(s_img_raw * dim * 2) as *mut c_void,
                            (pad_extra * dim) as i64,
                            dim as i64,
                            1,
                            pad_extra as i32,
                            dim as i32,
                            stream,
                        );
                    }
                }
                (cap_region, img_region)
            } else {
                let cap_st = base.add(off_extra_stage) as *mut c_void;
                let img_st = base.add(off_extra_stage + b * s_cap_pad * dim * 2) as *mut c_void;
                dinkster_hal::d2d_copy_async(cap_st, joint_buf, b * s_cap_pad * dim * 2, stream)?;
                exec_linear(
                    &self.backend,
                    &self.x_embedder,
                    stem_base,
                    patch_in_buf,
                    b * s_img_raw,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    norm_buf,
                    &lscratch,
                )?;
                if let Some(ref rt) = self.hook_rt {
                    rt.exec_site_idx_bf16(
                        self.stem_hook_ids.x_embedder,
                        patch_in_buf,
                        norm_buf,
                        hook_mid,
                        b,
                        s_img_raw,
                        std::ptr::null(),
                        false,
                    )?;
                }
                dk_copy_2d_strided_bf16(
                    norm_buf,
                    (s_img_raw * dim) as i64,
                    dim as i64,
                    img_st,
                    (s_img_pad * dim) as i64,
                    dim as i64,
                    b as i32,
                    s_img_raw as i32,
                    dim as i32,
                    stream,
                );
                if s_img_pad > s_img_raw {
                    let pad_extra = s_img_pad - s_img_raw;
                    if let Some(pad_off) = self.x_pad_token_off {
                        let pad_src = stem_u8.add(pad_off) as *const c_void;
                        for bi in 0..b {
                            dk_copy_2d_strided_bf16(
                                pad_src,
                                0,
                                0,
                                (img_st as *mut u8).add(((bi * s_img_pad + s_img_raw) * dim) * 2)
                                    as *mut c_void,
                                (pad_extra * dim) as i64,
                                dim as i64,
                                1,
                                pad_extra as i32,
                                dim as i32,
                                stream,
                            );
                        }
                    }
                }
                (cap_st, img_st)
            };

            let graph_sig = if !capturing_whole_step && !has_ctrl && self.warmed_sigs.contains(&sig)
            {
                Some(sig)
            } else {
                None
            };

            let blocks_ref = &self.blocks;
            let bhooks_ref = &self.block_hook_ids;
            let hook_rt_ref = self.hook_rt.as_ref();
            let ctrl_hooks_ref = &self.control_hooks;
            let n_ctx_ref = self.n_ctx_refiner;
            let n_nr_ref = self.n_noise_refiner;
            let n_jl_ref = self.n_joint_layers;
            let h_tok = (h + self.patch_size - 1) / self.patch_size;
            let w_tok = (w + self.patch_size - 1) / self.patch_size;
            let n_heads = self.n_heads;
            let n_kv_heads = self.n_kv_heads;
            let head_dim = self.head_dim;
            let ffn_dim = self.ffn_dim;
            let adaln_dim = self.adaln_dim;
            let norm_eps = self.norm_eps;
            let qk_eps = self.qk_eps;
            let last_refiner_idx = (self.n_ctx_refiner + self.n_noise_refiner).saturating_sub(1);
            let has_refiners = (self.n_ctx_refiner + self.n_noise_refiner) > 0;
            let res_ptrs: Vec<Option<*const c_void>> = (0..blocks_ref.len())
                .map(|i| self.streamer.resident_block_ptr(i))
                .collect();
            let mod_slots = [mod_buf0, mod_buf1];

            self.streamer.run_all(graph_sig, |bi, w_ptr, be| {
                let blk = &blocks_ref[bi];
                let bh = &bhooks_ref[bi];
                if has_ctrl && bi == n_ctx_ref && n_nr_ref > 0 {
                    for &hk in ctrl_hooks_ref {
                        (&mut *hk).on_pre_noise_refiner(
                            be,
                            img_stage_ptr as *const c_void,
                            noise_pe_ptr,
                            adaln_raw_buf,
                            adaln_silu_buf,
                            b,
                            s_img_raw,
                            s_img_pad,
                            h_tok,
                            w_tok,
                        )?;
                    }
                }
                if has_ctrl && bi == n_ctx_ref + n_nr_ref {
                    for &hk in ctrl_hooks_ref {
                        (&mut *hk).on_pre_joint_layers(
                            be,
                            joint_buf as *const c_void,
                            s_cap_pad,
                            b,
                            s_img_raw,
                            s_img_pad,
                        )?;
                    }
                }
                let (act_buf, s_len, pe_p) = match blk.stage {
                    NextDiTStageKind::ContextRefiner => (cap_stage_ptr, s_cap_pad, cap_pe_ptr),
                    NextDiTStageKind::NoiseRefiner => (img_stage_ptr, s_img_pad, noise_pe_ptr),
                    NextDiTStageKind::JointLayer => (joint_buf, s_joint, joint_pe_ptr),
                };
                let fused_from_prev = !has_ctrl
                    && bi > 0
                    && res_ptrs[bi - 1].is_some()
                    && res_ptrs[bi].is_some()
                    && blocks_ref[bi - 1].stage == blk.stage;
                let fuse_into_next = if !has_ctrl
                    && bi + 1 < blocks_ref.len()
                    && res_ptrs[bi].is_some()
                    && blocks_ref[bi + 1].stage == blk.stage
                {
                    res_ptrs[bi + 1].map(|nw| (&blocks_ref[bi + 1], &bhooks_ref[bi + 1], nw))
                } else {
                    None
                };
                let _sink_hint = dinkster_kernels::AttentionSinkHintGuard::new(
                    if blk.stage == NextDiTStageKind::JointLayer {
                        s_cap_pad as u32
                    } else {
                        0
                    },
                );
                Self::exec_block(
                    be,
                    blk,
                    bh,
                    hook_rt_ref,
                    hook_mid,
                    w_ptr,
                    act_buf,
                    s_len,
                    b,
                    dim,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    ffn_dim,
                    adaln_dim,
                    norm_eps,
                    qk_eps,
                    pe_p,
                    adaln_raw_buf,
                    adaln_silu_buf,
                    mod_slots[bi & 1],
                    mod_slots[(bi + 1) & 1],
                    fused_from_prev,
                    fuse_into_next,
                    norm_buf,
                    qkv_buf,
                    q_rot_buf,
                    k_rot_buf,
                    attn_out_buf,
                    w13_buf,
                    ffn_mid_buf,
                    &lscratch,
                )?;
                if has_ctrl && blk.stage == NextDiTStageKind::NoiseRefiner {
                    let ri = bi - n_ctx_ref;
                    for &hk in ctrl_hooks_ref {
                        (&mut *hk).on_after_noise_refiner(
                            be,
                            ri,
                            img_stage_ptr,
                            noise_pe_ptr,
                            adaln_raw_buf,
                            adaln_silu_buf,
                            b,
                            s_img_raw,
                            s_img_pad,
                            h_tok,
                            w_tok,
                        )?;
                    }
                }
                if has_ctrl && blk.stage == NextDiTStageKind::JointLayer {
                    let li = bi - (n_ctx_ref + n_nr_ref);
                    for &hk in ctrl_hooks_ref {
                        (&mut *hk).on_after_joint_layer(
                            be,
                            li,
                            n_jl_ref,
                            joint_buf,
                            s_cap_pad,
                            noise_pe_ptr,
                            adaln_raw_buf,
                            adaln_silu_buf,
                            b,
                            s_img_raw,
                            s_img_pad,
                            h_tok,
                            w_tok,
                        )?;
                    }
                }
                if need_separate_stage && has_refiners && bi == last_refiner_idx {
                    dk_copy_2d_strided_bf16(
                        cap_stage_ptr,
                        (s_cap_pad * dim) as i64,
                        dim as i64,
                        joint_buf,
                        (s_joint * dim) as i64,
                        dim as i64,
                        b as i32,
                        s_cap_pad as i32,
                        dim as i32,
                        be.compute_stream(),
                    );
                    dk_copy_2d_strided_bf16(
                        img_stage_ptr,
                        (s_img_pad * dim) as i64,
                        dim as i64,
                        (joint_buf as *mut u8).add(s_cap_pad * dim * 2) as *mut c_void,
                        (s_joint * dim) as i64,
                        dim as i64,
                        b as i32,
                        s_img_pad as i32,
                        dim as i32,
                        be.compute_stream(),
                    );
                }
                Ok(())
            })?;
            if !has_ctrl {
                self.warmed_sigs.insert(sig);
            }

            // 4. Final Layer:
            // Extract image slice `[B, s_img_raw, dim]` from `joint_buf[:, s_cap_pad : s_cap_pad + s_img_raw, :]`
            let img_final_in = if b == 1 {
                (joint_buf as *const u8).add(s_cap_pad * dim * 2) as *const c_void
            } else {
                dk_copy_2d_strided_bf16(
                    (joint_buf as *const u8).add(s_cap_pad * dim * 2) as *const c_void,
                    (s_joint * dim) as i64,
                    dim as i64,
                    norm_buf,
                    (s_img_raw * dim) as i64,
                    dim as i64,
                    b as i32,
                    s_img_raw as i32,
                    dim as i32,
                    stream,
                );
                norm_buf as *const c_void
            };

            // `scale = final_adaln(SiLU(adaln_raw))` (`[B, dim]`)
            exec_linear(
                &self.backend,
                &self.final_adaln,
                stem_base,
                adaln_silu_buf,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                mod_buf,
                &lscratch,
            )?;
            if let Some(ref rt) = self.hook_rt {
                rt.exec_site_idx_bf16(
                    self.stem_hook_ids.final_adaln,
                    adaln_silu_buf,
                    mod_buf,
                    hook_mid,
                    b,
                    1,
                    std::ptr::null(),
                    false,
                )?;
            }

            // `LayerNorm(x, affine=False, eps=1e-6) * (1 + scale)` (`shift = null`)
            dk_layernorm_adaln_bf16(
                img_final_in,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                mod_buf,
                dim as i64,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                q_rot_buf,
                b as i32,
                s_img_raw as i32,
                dim as i32,
                1e-6,
                stream,
            );
            exec_linear(
                &self.backend,
                &self.final_linear,
                stem_base,
                q_rot_buf,
                b * s_img_raw,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                final_out_buf,
                &lscratch,
            )?;
            if let Some(ref rt) = self.hook_rt {
                rt.exec_site_idx_bf16(
                    self.stem_hook_ids.final_linear,
                    q_rot_buf,
                    final_out_buf,
                    hook_mid,
                    b,
                    s_img_raw,
                    std::ptr::null(),
                    false,
                )?;
            }

            dk_unpatchify_3d_from_bf16(
                final_out_buf,
                (s_img_raw * patch_dim) as i64,
                out_dev,
                b as i32,
                self.out_channels as i32,
                1,
                h as i32,
                w as i32,
                1,
                ps as i32,
                ps as i32,
                1, // `c_innermost = 1`
                out_code,
                stream,
            );
            // Both `NextDiT` (`model.py:892`) and `OmniGen2` (`omnigen2.py:467`) return `-img`.
            dk_negate_inplace_any(
                out_dev,
                (b * self.out_channels * h * w) as i64,
                out_code,
                stream,
            );
            Ok(())
        })();

        if capturing_whole_step {
            let cap_res = self.backend.end_graph_capture();
            step_body_res?;
            if let Ok(g) = cap_res {
                self.backend.launch_graph(&g)?;
                if self.step_graphs.len() >= 4 {
                    self.step_graphs.remove(0);
                }
                self.step_graphs.push((step_key, g));
            } else {
                // Fallback if stream capture failed for any reason
                self.warmed_sigs.remove(&sig);
                return self.forward_tile_device(
                    x_dev,
                    b,
                    c,
                    h,
                    w,
                    x_dtype,
                    timesteps_host,
                    context_bf16_dev,
                    b_ctx,
                    s_cap_raw,
                    y_patch_off,
                    x_patch_off,
                    out_dev,
                    out_dtype,
                );
            }
        } else {
            step_body_res?;
        }
        Ok(())
    }

    /// Host convenience helper (`x_f32`: `[B, C, H, W]`, `context_bf16` or `context_f32`: `[B_ctx, S_cap, cap_feat_dim]`).
    pub fn forward_host_f32(
        &mut self,
        x_f32: &[f32],
        b: usize,
        c: usize,
        h: usize,
        w: usize,
        timesteps: &[f32],
        context_f32: &[f32],
        b_ctx: usize,
        s_cap: usize,
    ) -> Result<Vec<f32>> {
        if x_f32.len() != b * c * h * w {
            bail!("x_f32 length mismatch");
        }
        if context_f32.len() != b_ctx * s_cap * self.cap_feat_dim {
            bail!("context_f32 length mismatch");
        }
        let x_vmm = VmmAllocation::alloc(&self.backend, (x_f32.len() * 4).max(256))?;
        let out_vmm = VmmAllocation::alloc(&self.backend, (x_f32.len() * 4).max(256))?;
        let ctx_bf16: Vec<half::bf16> = context_f32
            .iter()
            .map(|&v| half::bf16::from_f32(v))
            .collect();
        let ctx_vmm = VmmAllocation::alloc(&self.backend, (ctx_bf16.len() * 2).max(256))?;

        let stream = self.backend.compute_stream();
        x_vmm.copy_from_host_async(0, bytemuck::cast_slice(x_f32), stream)?;
        if !ctx_bf16.is_empty() {
            ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;
        }
        unsafe {
            self.forward_device(
                x_vmm.as_ptr(),
                b,
                c,
                h,
                w,
                DType::F32,
                timesteps,
                ctx_vmm.as_ptr(),
                b_ctx,
                s_cap,
                out_vmm.ptr_offset(0),
                DType::F32,
            )?;
        }
        self.backend.sync_compute()?;
        out_vmm.download_vec::<f32>(0, x_f32.len())
    }

    pub fn exact_footprint(&self) -> ExactFootprint {
        ExactFootprint::new(
            self.stage_name(),
            self.stem_head_vmm.len_bytes()
                + self
                    .hook_rt
                    .as_ref()
                    .map(|h| h.exact_footprint(0).fixed_resident_bytes)
                    .unwrap_or(0),
            self.scratch_cap + self.pe_cap_bytes + self.window_sub_cap,
            self.block_caps.clone(),
        )
    }
}

impl ParkableStage for NextDiTEngine {
    fn stage_name(&self) -> &str {
        match self.variant {
            NextDiTVariant::ZImage => "nextdit_z_image",
            NextDiTVariant::Lumina2 => "nextdit_lumina2",
            NextDiTVariant::OmniGen2 => "nextdit_omnigen2",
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
        let mut freed = 0usize;
        self.warmed_sigs.clear();
        self.step_graphs.clear();
        self.t_pinned = None;
        self.t_ring_idx = 0;
        if let Some(v) = self.pe_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.pe_cap_bytes = 0;
        self.pe_key = (0, 0, 0, 0, 0);
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        if let Some(w) = self.window_ws.take() {
            freed += w.mapped_vmm_bytes();
        }
        if let Some(v) = self.window_sub_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.window_sub_cap = 0;
        freed += park_vmm_with_mirror(
            &self.backend,
            &mut self.stem_head_vmm,
            &mut self.stem_head_mirror,
        )?;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = 0usize;
        mapped += resume_vmm_from_mirror(
            &self.backend,
            &mut self.stem_head_vmm,
            &self.stem_head_mirror,
        )?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}
