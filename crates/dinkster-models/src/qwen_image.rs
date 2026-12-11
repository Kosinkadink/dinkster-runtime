//! Native `Qwen-Image` MMDiT Engine (`QwenImageEngine`: `Qwen-Image` `BF16`, `FP8 E4M3`, `INT8`, `W4A8`, `NVFP4`, `SVDQuant`)
//.
//! Built on `BlockStreamer` (96 GiB full VMM residency + 24 GiB / 12 GiB async DMA streaming + per-block `CUgraph`s),
//! sibling `img_qkv` (`[to_q, to_k, to_v]`) and `txt_qkv` (`[add_q_proj, add_k_proj, add_v_proj]`) GEMM fusion,
//! ComfyUI's unified `[1, S, D/2, 2, 2]` `EmbedND` (`[16, 56, 56]`, `theta = 10000`) RoPE + `RMSNorm(head_dim, eps=1e-6)`
//! (`dk_rms_rope_2x2_strided_bf16`), zero-copy `[txt; img]` joint `CuTe FlashAttention-2` (and `FP8 + PV-Skip`),
//! `AdapterHookRuntime`, `CompositeWindowPlan`, `ParkableStage`, and zero-copy `ControlNet` `ResidualInjectionSlot`s.

use crate::flux::{build_comfy_embed_nd_2x2_f32, build_flux_timestep_embedding_bf16};
use crate::unet::UnetModulatedResidualOp;
use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_copy_2d_strided_bf16, dk_flux_mlp_act_strided_bf16,
    dk_fp8_pvskip_attn_bf16, dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16,
    dk_gated_residual_adaln_bf16, dk_layernorm_adaln_bf16, dk_patchify_3d_to_bf16,
    dk_rms_norm_bf16, dk_scaled_add_bf16, dk_silu_bf16, dk_unpatchify_3d_from_bf16, EpilogueMode,
    InputAct,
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
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, par_copy_bytes,
    BlobBuilder, BlobSink, BlockStreamer, LinearScratch, LinearSpec, SliceBlobWriter,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::collections::HashSet;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const QWEN_IMAGE_EPS: f32 = 1e-6;

fn detect_qwen_image_prefix(st: &SafetensorsFile) -> Result<&'static str> {
    for cand in ["model.diffusion_model.", "diffusion_model.", ""] {
        if st.contains(&format!("{cand}img_in.weight"))
            && st.contains(&format!("{cand}txt_norm.weight"))
            && st.contains(&format!("{cand}transformer_blocks.0.attn.to_q.weight"))
        {
            return Ok(cand);
        }
    }
    bail!("Checkpoint does not match Qwen-Image MMDiT architecture (missing txt_norm / transformer_blocks.0.attn.to_q)")
}

fn pack_bf16_vec_weight(
    st: &SafetensorsFile,
    key: &str,
    builder: &mut impl BlobSink,
) -> Result<usize> {
    let len = st.bf16_byte_len(key)?;
    let (off, dst) = builder.alloc_aligned_slice(len);
    st.write_bf16_into(key, dst)?;
    Ok(off)
}

#[derive(Debug, Clone)]
pub(crate) struct QwenImageBlockSpec {
    pub img_mod: LinearSpec, // [6 * dim, dim]
    pub txt_mod: LinearSpec, // [6 * dim, dim]
    pub img_qkv: LinearSpec, // fused [to_q, to_k, to_v] -> [3 * dim, dim]
    pub txt_qkv: LinearSpec, // fused [add_q_proj, add_k_proj, add_v_proj] -> [3 * dim, dim]
    pub norm_q_off: usize,
    pub norm_k_off: usize,
    pub norm_added_q_off: usize,
    pub norm_added_k_off: usize,
    pub img_out: LinearSpec,     // attn.to_out.0
    pub txt_add_out: LinearSpec, // attn.to_add_out
    pub img_mlp_0: LinearSpec,   // img_mlp.net.0.proj
    pub img_mlp_2: LinearSpec,   // img_mlp.net.2
    pub txt_mlp_0: LinearSpec,   // txt_mlp.net.0.proj
    pub txt_mlp_2: LinearSpec,   // txt_mlp.net.2
    pub mlp_hidden_dim: usize,
}

pub(crate) fn pack_qwen_image_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    builder: &mut impl BlobSink,
) -> Result<QwenImageBlockSpec> {
    let bp = format!("{pfx}transformer_blocks.{idx}");
    let img_mod = pack_linear(st, &format!("{bp}.img_mod.1"), DType::BF16, None, builder)?;
    let txt_mod = pack_linear(st, &format!("{bp}.txt_mod.1"), DType::BF16, None, builder)?;
    let img_qkv = pack_combined_linears(
        st,
        &[
            &format!("{bp}.attn.to_q"),
            &format!("{bp}.attn.to_k"),
            &format!("{bp}.attn.to_v"),
        ],
        DType::BF16,
        builder,
    )?;
    let txt_qkv = pack_combined_linears(
        st,
        &[
            &format!("{bp}.attn.add_q_proj"),
            &format!("{bp}.attn.add_k_proj"),
            &format!("{bp}.attn.add_v_proj"),
        ],
        DType::BF16,
        builder,
    )?;
    let norm_q_off = pack_bf16_vec_weight(st, &format!("{bp}.attn.norm_q.weight"), builder)?;
    let norm_k_off = pack_bf16_vec_weight(st, &format!("{bp}.attn.norm_k.weight"), builder)?;
    let norm_added_q_off =
        pack_bf16_vec_weight(st, &format!("{bp}.attn.norm_added_q.weight"), builder)?;
    let norm_added_k_off =
        pack_bf16_vec_weight(st, &format!("{bp}.attn.norm_added_k.weight"), builder)?;
    let img_out = pack_linear(
        st,
        &format!("{bp}.attn.to_out.0"),
        DType::BF16,
        None,
        builder,
    )?;
    let txt_add_out = pack_linear(
        st,
        &format!("{bp}.attn.to_add_out"),
        DType::BF16,
        None,
        builder,
    )?;
    let img_mlp_0 = pack_linear(
        st,
        &format!("{bp}.img_mlp.net.0.proj"),
        DType::BF16,
        None,
        builder,
    )?;
    let img_mlp_2 = pack_linear(
        st,
        &format!("{bp}.img_mlp.net.2"),
        DType::BF16,
        None,
        builder,
    )?;
    let txt_mlp_0 = pack_linear(
        st,
        &format!("{bp}.txt_mlp.net.0.proj"),
        DType::BF16,
        None,
        builder,
    )?;
    let txt_mlp_2 = pack_linear(
        st,
        &format!("{bp}.txt_mlp.net.2"),
        DType::BF16,
        None,
        builder,
    )?;
    let mlp_hidden_dim = img_mlp_2.in_features;

    Ok(QwenImageBlockSpec {
        img_mod,
        txt_mod,
        img_qkv,
        txt_qkv,
        norm_q_off,
        norm_k_off,
        norm_added_q_off,
        norm_added_k_off,
        img_out,
        txt_add_out,
        img_mlp_0,
        img_mlp_2,
        txt_mlp_0,
        txt_mlp_2,
        mlp_hidden_dim,
    })
}

pub(crate) fn estimate_qwen_image_block_cap(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
) -> Result<usize> {
    let bp = format!("{pfx}transformer_blocks.{idx}");
    let sum = estimate_packed_linear_bytes(st, &format!("{bp}.img_mod.1"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.txt_mod.1"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.attn.to_q"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.attn.to_k"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.attn.to_v"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.attn.add_q_proj"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.attn.add_k_proj"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.attn.add_v_proj"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.attn.to_out.0"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.attn.to_add_out"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.img_mlp.net.0.proj"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.img_mlp.net.2"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.txt_mlp.net.0.proj"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.txt_mlp.net.2"), DType::BF16)?;
    Ok(sum + (3 << 20))
}

#[derive(Debug, Clone, Copy)]
struct QwenImageStemHookIds {
    img_in: usize,
    txt_in: usize,
    time_1: usize,
    time_2: usize,
    norm_out: usize,
    proj_out: usize,
}

#[derive(Debug, Clone, Copy)]
struct QwenImageBlockHookIds {
    img_mod: usize,
    txt_mod: usize,
    img_qkv: usize,
    txt_qkv: usize,
    img_out: usize,
    txt_add_out: usize,
    img_mlp_0: usize,
    img_mlp_2: usize,
    txt_mlp_0: usize,
    txt_mlp_2: usize,
}

pub struct QwenImageEngine {
    backend: Arc<CudaBackend>,
    stem_head_vmm: VmmAllocation,
    stem_head_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,

    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    dim: usize,
    num_heads: usize,
    head_dim: usize,
    joint_attention_dim: usize,
    mlp_hidden_dim: usize,
    axes_dim: Vec<usize>,
    theta: f64,
    num_layers: usize,
    has_int8: bool,

    img_in: LinearSpec,
    txt_norm_off: usize,
    txt_in: LinearSpec,
    time_linear_1: LinearSpec,
    time_linear_2: LinearSpec,
    addition_t_emb_off: Option<usize>, // [2, dim] BF16 when `use_additional_t_cond`
    norm_out_linear: LinearSpec,       // [2 * dim, dim] (`scale` first, `shift` second!)
    proj_out: LinearSpec,              // [out_channels * p * p, dim]

    blocks: Vec<QwenImageBlockSpec>,
    streamer: BlockStreamer,

    hook_targets: Vec<LayerTargetDesc>,
    stem_hook_ids: QwenImageStemHookIds,
    block_hook_ids: Vec<QwenImageBlockHookIds>,
    hook_rt: Option<AdapterHookRuntime>,

    window_layers: Vec<WindowPlanLayer>,
    window_ws: Option<GpuWindowMergeWorkspace>,
    window_sub_vmm: Option<VmmAllocation>,
    window_sub_cap: usize,
    window_step_idx: usize,
    window_last_t: Option<f32>,

    pe_vmm: Option<VmmAllocation>,
    pe_cap_bytes: usize,
    pe_key: (usize, usize, usize, usize, u32, u32),

    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    warmed_sigs: HashSet<u64>,
    pv_skip_eps: Option<f32>,
    pv_skip_counts_vmm: Option<VmmAllocation>,

    /// Per-block device BF16 residual slots `(bf16_dev_addr, strength)` for `QwenImageControlNetEngine`
    control_slots: Vec<Option<(usize, f32)>>,
    modulated_control_ops: Vec<Vec<UnetModulatedResidualOp>>,
    blockwise_hooks: Vec<*mut dyn QwenBlockWiseControlHook>,
}

unsafe impl Send for QwenImageEngine {}

/// Per-block hook interface for `QwenImageDiffSynthBlockWiseEngine` (`qwen_image_*_diffsynth_controlnet`).
pub trait QwenBlockWiseControlHook: Send {
    #[allow(clippy::too_many_arguments)]
    unsafe fn on_after_block(
        &mut self,
        backend: &CudaBackend,
        block_idx: usize,
        img_bf16_ptr: *mut c_void,
        b_lanes: usize,
        h_tok: usize,
        w_tok: usize,
        dim: usize,
    ) -> Result<()>;
}

impl QwenImageEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open Qwen-Image checkpoint {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_qwen_image_prefix(st)?;
        let patch_size = 2usize;
        let axes_dim = vec![16usize, 56, 56];
        let theta = 10000.0f64;

        let mut stem_builder = BlobBuilder::with_capacity(128 << 20);
        let img_in = pack_linear(
            st,
            &format!("{pfx}img_in"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let dim = img_in.out_features;
        let in_channels = img_in.in_features / (patch_size * patch_size);

        let head_dim = st
            .meta(&format!("{pfx}transformer_blocks.0.attn.norm_q.weight"))?
            .shape[0];
        if head_dim == 0 || dim % head_dim != 0 {
            bail!("Invalid Qwen-Image dim={dim} / head_dim={head_dim}");
        }
        let num_heads = dim / head_dim;

        let txt_norm_off =
            pack_bf16_vec_weight(st, &format!("{pfx}txt_norm.weight"), &mut stem_builder)?;
        let txt_in = pack_linear(
            st,
            &format!("{pfx}txt_in"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let joint_attention_dim = txt_in.in_features;

        let time_linear_1 = pack_linear(
            st,
            &format!("{pfx}time_text_embed.timestep_embedder.linear_1"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let time_linear_2 = pack_linear(
            st,
            &format!("{pfx}time_text_embed.timestep_embedder.linear_2"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let add_t_key = format!("{pfx}time_text_embed.addition_t_embedding.weight");
        let addition_t_emb_off = if st.contains(&add_t_key) {
            Some(pack_bf16_vec_weight(st, &add_t_key, &mut stem_builder)?)
        } else {
            None
        };

        let norm_out_linear = pack_linear(
            st,
            &format!("{pfx}norm_out.linear"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let proj_out = pack_linear(
            st,
            &format!("{pfx}proj_out"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let out_channels = proj_out.out_features / (patch_size * patch_size);

        let stem_vec = stem_builder.finish_vec();
        let stem_head_vmm = VmmAllocation::alloc(backend, stem_vec.len())?;
        {
            let chunk_cap = stem_vec.len().min(32 << 20).max(4096);
            let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
            let stream = backend.compute_stream();
            let mut off = 0usize;
            while off < stem_vec.len() {
                let take = (stem_vec.len() - off).min(chunk_cap);
                par_copy_bytes(
                    &mut pinned.as_mut_slice()[..take],
                    &stem_vec[off..off + take],
                );
                stem_head_vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
                backend.sync_compute()?;
                off += take;
            }
        }

        let mut num_layers = 0usize;
        while st.contains(&format!(
            "{pfx}transformer_blocks.{num_layers}.attn.to_q.weight"
        )) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("Qwen-Image checkpoint contains 0 transformer_blocks");
        }

        let mut block_caps = Vec::with_capacity(num_layers);
        for idx in 0..num_layers {
            block_caps.push(estimate_qwen_image_block_cap(st, pfx, idx)?);
        }
        let headroom = (1280 << 20).min(backend.vram_budget_bytes() / 3);
        let (blocks, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            headroom,
            |idx, writer: &mut SliceBlobWriter<'_>| pack_qwen_image_block(st, pfx, idx, writer),
            |idx| {
                let mut b = BlobBuilder::with_capacity(block_caps[idx]);
                let sp = pack_qwen_image_block(st, pfx, idx, &mut b)?;
                Ok((sp, b.finish_vec()))
            },
        )?;

        let mlp_hidden_dim = blocks
            .iter()
            .map(|b| b.mlp_hidden_dim)
            .max()
            .unwrap_or(4 * dim);

        let mut has_int8 = img_in.needs_quant_scratch()
            || txt_in.needs_quant_scratch()
            || time_linear_1.needs_quant_scratch()
            || time_linear_2.needs_quant_scratch()
            || norm_out_linear.needs_quant_scratch()
            || proj_out.needs_quant_scratch();
        for blk in &blocks {
            if blk.img_mod.needs_quant_scratch()
                || blk.txt_mod.needs_quant_scratch()
                || blk.img_qkv.needs_quant_scratch()
                || blk.txt_qkv.needs_quant_scratch()
                || blk.img_out.needs_quant_scratch()
                || blk.txt_add_out.needs_quant_scratch()
                || blk.img_mlp_0.needs_quant_scratch()
                || blk.img_mlp_2.needs_quant_scratch()
                || blk.txt_mlp_0.needs_quant_scratch()
                || blk.txt_mlp_2.needs_quant_scratch()
            {
                has_int8 = true;
                break;
            }
        }

        let mut hook_targets = Vec::with_capacity(8 + num_layers * 10);
        let push_single = |targets: &mut Vec<LayerTargetDesc>,
                           site: String,
                           pfx_s: String,
                           sp: &LinearSpec|
         -> usize {
            let idx = targets.len();
            targets.push(LayerTargetDesc::single(
                site,
                pfx_s,
                sp.in_features,
                sp.out_features,
                false,
            ));
            idx
        };
        let stem_hook_ids = QwenImageStemHookIds {
            img_in: push_single(&mut hook_targets, "img_in".into(), "img_in".into(), &img_in),
            txt_in: push_single(&mut hook_targets, "txt_in".into(), "txt_in".into(), &txt_in),
            time_1: push_single(
                &mut hook_targets,
                "time.1".into(),
                "time_text_embed.timestep_embedder.linear_1".into(),
                &time_linear_1,
            ),
            time_2: push_single(
                &mut hook_targets,
                "time.2".into(),
                "time_text_embed.timestep_embedder.linear_2".into(),
                &time_linear_2,
            ),
            norm_out: push_single(
                &mut hook_targets,
                "norm_out".into(),
                "norm_out.linear".into(),
                &norm_out_linear,
            ),
            proj_out: push_single(
                &mut hook_targets,
                "proj_out".into(),
                "proj_out".into(),
                &proj_out,
            ),
        };
        let mut block_hook_ids = Vec::with_capacity(num_layers);
        for (li, blk) in blocks.iter().enumerate() {
            let img_mod = push_single(
                &mut hook_targets,
                format!("blk.{li}.img_mod"),
                format!("transformer_blocks.{li}.img_mod.1"),
                &blk.img_mod,
            );
            let txt_mod = push_single(
                &mut hook_targets,
                format!("blk.{li}.txt_mod"),
                format!("transformer_blocks.{li}.txt_mod.1"),
                &blk.txt_mod,
            );
            let img_qkv = {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::fused_siblings(
                    format!("blk.{li}.img_qkv"),
                    vec![
                        (format!("transformer_blocks.{li}.attn.to_q"), dim),
                        (format!("transformer_blocks.{li}.attn.to_k"), dim),
                        (format!("transformer_blocks.{li}.attn.to_v"), dim),
                    ],
                    dim,
                ));
                idx
            };
            let txt_qkv = {
                let idx = hook_targets.len();
                hook_targets.push(LayerTargetDesc::fused_siblings(
                    format!("blk.{li}.txt_qkv"),
                    vec![
                        (format!("transformer_blocks.{li}.attn.add_q_proj"), dim),
                        (format!("transformer_blocks.{li}.attn.add_k_proj"), dim),
                        (format!("transformer_blocks.{li}.attn.add_v_proj"), dim),
                    ],
                    dim,
                ));
                idx
            };
            let img_out = push_single(
                &mut hook_targets,
                format!("blk.{li}.img_out"),
                format!("transformer_blocks.{li}.attn.to_out.0"),
                &blk.img_out,
            );
            let txt_add_out = push_single(
                &mut hook_targets,
                format!("blk.{li}.txt_add_out"),
                format!("transformer_blocks.{li}.attn.to_add_out"),
                &blk.txt_add_out,
            );
            let img_mlp_0 = push_single(
                &mut hook_targets,
                format!("blk.{li}.img_mlp.0"),
                format!("transformer_blocks.{li}.img_mlp.net.0.proj"),
                &blk.img_mlp_0,
            );
            let img_mlp_2 = push_single(
                &mut hook_targets,
                format!("blk.{li}.img_mlp.2"),
                format!("transformer_blocks.{li}.img_mlp.net.2"),
                &blk.img_mlp_2,
            );
            let txt_mlp_0 = push_single(
                &mut hook_targets,
                format!("blk.{li}.txt_mlp.0"),
                format!("transformer_blocks.{li}.txt_mlp.net.0.proj"),
                &blk.txt_mlp_0,
            );
            let txt_mlp_2 = push_single(
                &mut hook_targets,
                format!("blk.{li}.txt_mlp.2"),
                format!("transformer_blocks.{li}.txt_mlp.net.2"),
                &blk.txt_mlp_2,
            );
            block_hook_ids.push(QwenImageBlockHookIds {
                img_mod,
                txt_mod,
                img_qkv,
                txt_qkv,
                img_out,
                txt_add_out,
                img_mlp_0,
                img_mlp_2,
                txt_mlp_0,
                txt_mlp_2,
            });
        }

        Ok(Self {
            backend: Arc::clone(backend),
            stem_head_vmm,
            stem_head_mirror: None,
            parked: false,
            in_channels,
            out_channels,
            patch_size,
            dim,
            num_heads,
            head_dim,
            joint_attention_dim,
            mlp_hidden_dim,
            axes_dim,
            theta,
            num_layers,
            has_int8,
            img_in,
            txt_norm_off,
            txt_in,
            time_linear_1,
            time_linear_2,
            addition_t_emb_off,
            norm_out_linear,
            proj_out,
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
            pe_key: (0, 0, 0, 0, 0, 0),
            scratch_vmm: None,
            scratch_cap: 0,
            warmed_sigs: HashSet::new(),
            pv_skip_eps: None,
            pv_skip_counts_vmm: None,
            control_slots: vec![None; num_layers],
            modulated_control_ops: Vec::new(),
            blockwise_hooks: Vec::new(),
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

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn joint_attention_dim(&self) -> usize {
        self.joint_attention_dim
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }

    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub(crate) fn stem_specs(
        &self,
    ) -> (
        *const c_void,
        &LinearSpec,
        usize,
        &LinearSpec,
        &LinearSpec,
        &LinearSpec,
    ) {
        (
            self.stem_head_vmm.as_ptr(),
            &self.img_in,
            self.txt_norm_off,
            &self.txt_in,
            &self.time_linear_1,
            &self.time_linear_2,
        )
    }

    pub fn set_control_residual_slots(&mut self, slots: Vec<Option<(*const c_void, f32)>>) {
        self.control_slots.clear();
        self.control_slots.resize(self.num_layers, None);
        for (i, v) in slots.into_iter().take(self.num_layers).enumerate() {
            self.control_slots[i] = v.map(|(p, s)| (p as usize, s));
        }
    }

    pub fn add_modulated_control_ops(&mut self, ops: &[(usize, UnetModulatedResidualOp)]) {
        if self.modulated_control_ops.len() < self.num_layers {
            self.modulated_control_ops
                .resize_with(self.num_layers, Vec::new);
        }
        for &(layer_idx, op) in ops {
            if layer_idx < self.modulated_control_ops.len()
                && op.src_bf16_addr != 0
                && !op.table_ptr.is_null()
            {
                self.modulated_control_ops[layer_idx].push(op);
            }
        }
    }

    pub unsafe fn set_blockwise_hooks(&mut self, hooks: Vec<*mut dyn QwenBlockWiseControlHook>) {
        self.blockwise_hooks = hooks;
    }

    pub fn clear_control_residual_slots(&mut self) {
        for s in &mut self.control_slots {
            *s = None;
        }
        self.modulated_control_ops.clear();
        self.blockwise_hooks.clear();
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
        full_h_len: usize,
        full_w_len: usize,
        s_txt: usize,
        y_patch_off: f32,
        x_patch_off: f32,
    ) -> Result<*const f32> {
        let key = (
            h_len,
            w_len,
            full_h_len.wrapping_mul(65537) ^ full_w_len,
            s_txt,
            y_patch_off.to_bits(),
            x_patch_off.to_bits(),
        );
        if self.pe_key == key && self.pe_vmm.is_some() {
            return Ok(self.pe_vmm.as_ref().unwrap().as_ptr() as *const f32);
        }

        let s_img = h_len * w_len;
        let s_tot = s_txt + s_img;
        let mut ids = vec![0.0f32; s_tot * 3];

        // `txt_start = max(full_w_len // 2, full_h_len // 2)` -> `txt_ids[t] = (txt_start + t, txt_start + t, txt_start + t)`
        let txt_start = (full_w_len / 2).max(full_h_len / 2) as f32;
        for t in 0..s_txt {
            let v = txt_start + (t as f32);
            ids[t * 3] = v;
            ids[t * 3 + 1] = v;
            ids[t * 3 + 2] = v;
        }
        let h_center = (full_h_len / 2) as f32;
        let w_center = (full_w_len / 2) as f32;
        for hp in 0..h_len {
            for wp in 0..w_len {
                let row = s_txt + hp * w_len + wp;
                ids[row * 3] = 0.0;
                ids[row * 3 + 1] = y_patch_off + (hp as f32) - h_center;
                ids[row * 3 + 2] = x_patch_off + (wp as f32) - w_center;
            }
        }

        let pe_f32 = build_comfy_embed_nd_2x2_f32(&ids, s_tot, &self.axes_dim, self.theta);
        let needed_bytes = (pe_f32.len() * 4).max(256);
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
        let vmm = self.pe_vmm.as_ref().unwrap();
        vmm.copy_from_host_async(
            0,
            bytemuck::cast_slice(&pe_f32),
            self.backend.compute_stream(),
        )?;
        self.pe_key = key;
        Ok(vmm.as_ptr() as *const f32)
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
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        s_txt: usize,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(512 << 20)?;
        }
        if b == 0 || timesteps_host.is_empty() {
            bail!("QwenImageEngine::forward_device requires b >= 1 and non-empty timesteps");
        }

        let p = self.patch_size;
        let full_h_len = (h_orig + (p / 2)) / p;
        let full_w_len = (w_orig + (p / 2)) / p;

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
                let sub_in_bytes = align(b * self.in_channels * max_th * max_tw * in_eb);
                let sub_out_bytes = align(b * self.out_channels * max_th * max_tw * 2);
                let need_sub = sub_in_bytes + sub_out_bytes;
                if self.window_sub_cap < need_sub || self.window_sub_vmm.is_none() {
                    if self.window_sub_vmm.is_some() {
                        self.backend.sync_compute()?;
                    }
                    self.window_sub_vmm = None;
                    self.window_sub_vmm = Some(VmmAllocation::alloc(&self.backend, need_sub)?);
                    self.window_sub_cap = need_sub;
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

                let t0 = timesteps_host[0];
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

                for jw in &windows {
                    let sub_h = jw.h_indices.len();
                    let sub_w = jw.w_indices.len();
                    let sub_in_ptr = sub_base as *mut c_void;
                    let sub_out_ptr = sub_base.add(sub_in_bytes) as *mut c_void;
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
                        sub_out_ptr,
                        DType::BF16,
                        b,
                        sub_h,
                        sub_w,
                        full_h_len,
                        full_w_len,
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
            out_dev,
            out_dtype,
            b,
            h_orig,
            w_orig,
            full_h_len,
            full_w_len,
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
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        h_orig: usize,
        w_orig: usize,
        full_h_len: usize,
        full_w_len: usize,
        y_patch_off: f32,
        x_patch_off: f32,
    ) -> Result<()> {
        let p = self.patch_size;
        let h_len = (h_orig + (p / 2)) / p;
        let w_len = (w_orig + (p / 2)) / p;
        let s_img = h_len * w_len;
        let s_tot = s_txt + s_img;
        let d = self.dim;
        let ffn = self.mlp_hidden_dim;
        let rot_pairs = self.head_dim / 2;

        let pe_ptr = self.ensure_pe_table(
            h_len,
            w_len,
            full_h_len,
            full_w_len,
            s_txt,
            y_patch_off,
            x_patch_off,
        )?;
        let align = |v: usize| (v + 255) & !255;

        let max_rows = b * s_tot;
        let max_k = ffn.max(self.joint_attention_dim).max(d);
        let max_n = ffn.max(6 * d).max(3 * d);

        let mut cur = 0usize;
        let off_img = cur;
        cur += align(b * s_img * d * 2);
        let off_txt = cur;
        cur += align(b * s_txt * d * 2);
        let off_patch_in = cur;
        cur += align(b * s_img * self.img_in.in_features * 2);
        let off_t_sin = cur;
        cur += align(b * 256 * 2);
        let off_temb = cur;
        cur += align(b * d * 2);
        let off_silu_temb = cur;
        cur += align(b * d * 2);
        let off_mod_img = cur;
        cur += align(b * 6 * d * 2);
        let off_mod_txt = cur;
        cur += align(b * 6 * d * 2);
        let off_norm_buf = cur;
        cur += align(
            (max_rows + 128 * b) * d.max(self.joint_attention_dim) * 2
                + max_rows * (d / 8)
                + b * d * 16
                + 65536,
        );
        let off_qkv_out = cur;
        cur += align(max_rows * (3 * d).max(ffn) * 2);
        let off_mlp_act = cur;
        cur += align(max_rows * ffn.max(d) * 2);
        let off_joint_q = cur;
        cur += align(max_rows * d * 2);
        let off_joint_k = cur;
        cur += align(max_rows * d * 2);
        let off_joint_v = cur;
        cur += align(max_rows * d * 2);
        let off_attn_cat = cur;
        cur += align(max_rows * d * 2);
        let off_proj_out = cur;
        cur += align(max_rows * self.proj_out.out_features.max(d) * 2);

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
            align(max_rows * max_k * 2)
        };
        let off_hook_mid = cur;
        cur += self
            .hook_rt
            .as_ref()
            .map(|h| h.scratch_bytes_for_rows(max_rows))
            .unwrap_or(4096);

        let s_base = self.ensure_scratch(cur)?;
        let stem_base = self.stem_head_vmm.as_ptr();
        let stream = self.backend.compute_stream();
        let hook_mid_ptr = s_base.add(off_hook_mid) as *mut c_void;

        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };

        // 1. Patchify `[B, C, 1, H, W]` -> `[B, S_img, C * 4]` (`(C, pH, pW)` order) -> `img_in`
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
            1,
            h_orig as i32,
            w_orig as i32,
            1,
            p as i32,
            p as i32,
            in_code,
            stream,
        );

        let img_buf = s_base.add(off_img) as *mut c_void;
        let txt_buf = s_base.add(off_txt) as *mut c_void;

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

        // 2. `txt = txt_in(txt_norm(context))`
        dk_rms_norm_bf16(
            context_bf16_dev,
            (stem_base as *const u8).add(self.txt_norm_off) as *const c_void,
            s_base.add(off_norm_buf) as *mut c_void,
            (b * s_txt) as i64,
            self.joint_attention_dim as i64,
            QWEN_IMAGE_EPS,
            0,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.txt_in,
            stem_base,
            s_base.add(off_norm_buf) as *const c_void,
            b * s_txt,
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
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.txt_in,
                s_base.add(off_norm_buf) as *const c_void,
                txt_buf,
                hook_mid_ptr,
                b,
                s_txt,
                std::ptr::null(),
                false,
            )?;
        }

        // 3. `temb = linear_2(silu(linear_1(t_sin)))` (+ optional `addition_t_embedding[0]`) -> `silu_temb = silu(temb)`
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
        exec_linear(
            &self.backend,
            &self.time_linear_1,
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
            s_base.add(off_silu_temb) as *mut c_void,
            &lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.time_1,
                s_base.add(off_t_sin) as *const c_void,
                s_base.add(off_silu_temb) as *mut c_void,
                hook_mid_ptr,
                b,
                1,
                std::ptr::null(),
                false,
            )?;
        }
        dk_silu_bf16(
            s_base.add(off_silu_temb) as *const c_void,
            s_base.add(off_silu_temb) as *mut c_void,
            (b * d) as i64,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.time_linear_2,
            stem_base,
            s_base.add(off_silu_temb) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_temb) as *mut c_void,
            &lscratch,
        )?;
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.time_2,
                s_base.add(off_silu_temb) as *const c_void,
                s_base.add(off_temb) as *mut c_void,
                hook_mid_ptr,
                b,
                1,
                std::ptr::null(),
                false,
            )?;
        }
        if let Some(add_off) = self.addition_t_emb_off {
            for bi in 0..b {
                dk_add_inplace_bf16(
                    s_base.add(off_temb + bi * d * 2) as *mut c_void,
                    (stem_base as *const u8).add(add_off) as *const c_void,
                    d as i64,
                    stream,
                );
            }
        }
        dk_silu_bf16(
            s_base.add(off_temb) as *const c_void,
            s_base.add(off_silu_temb) as *mut c_void,
            (b * d) as i64,
            stream,
        );

        // 4. Stream / replay all 60 `QwenImageTransformerBlock`s!
        let hook_mask = self
            .hook_rt
            .as_ref()
            .map(|h| h.active_hook_bitmask() & 0xFFFF)
            .unwrap_or(0);
        let has_ctrl = self.control_slots.iter().any(|s| s.is_some())
            || self.modulated_control_ops.iter().any(|v| !v.is_empty())
            || !self.blockwise_hooks.is_empty();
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
        let ctrl_ref = &self.control_slots;
        let mod_ctrl_ref = &self.modulated_control_ops;
        let bw_hooks_ref = &self.blockwise_hooks;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let pe_txt_ptr = pe_ptr;
        let pe_img_ptr = pe_ptr.add(s_txt * rot_pairs * 4);

        let silu_temb_ptr = s_base.add(off_silu_temb) as *const c_void;
        let mod_img_ptr = s_base.add(off_mod_img);
        let mod_txt_ptr = s_base.add(off_mod_txt);
        let norm_buf_ptr = s_base.add(off_norm_buf) as *mut c_void;
        let qkv_out_ptr = s_base.add(off_qkv_out);
        let mlp_act_ptr = s_base.add(off_mlp_act) as *mut c_void;
        let joint_q_ptr = s_base.add(off_joint_q);
        let joint_k_ptr = s_base.add(off_joint_k);
        let joint_v_ptr = s_base.add(off_joint_v);
        let attn_cat_ptr = s_base.add(off_attn_cat);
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
                let blk = &blocks_ref[block_idx];
                let bh = &block_hooks_ref[block_idx];

                // 4a. `img_mod(silu_temb)` & `txt_mod(silu_temb)` -> `[shift1, scale1, gate1, shift2, scale2, gate2]`
                exec_linear(
                    be,
                    &blk.img_mod,
                    blk_gpu_ptr,
                    silu_temb_ptr,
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
                if let Some(rt) = hook_rt_ref {
                    rt.exec_site_idx_bf16(
                        bh.img_mod,
                        silu_temb_ptr,
                        mod_img_ptr as *mut c_void,
                        hook_mid_ptr,
                        b,
                        1,
                        std::ptr::null(),
                        false,
                    )?;
                }
                exec_linear(
                    be,
                    &blk.txt_mod,
                    blk_gpu_ptr,
                    silu_temb_ptr,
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
                if let Some(rt) = hook_rt_ref {
                    rt.exec_site_idx_bf16(
                        bh.txt_mod,
                        silu_temb_ptr,
                        mod_txt_ptr as *mut c_void,
                        hook_mid_ptr,
                        b,
                        1,
                        std::ptr::null(),
                        false,
                    )?;
                }

                let mod6_b_stride = (6 * d) as i64;
                let img_sh1 = mod_img_ptr as *const c_void;
                let img_sc1 = mod_img_ptr.add(d * 2) as *const c_void;
                let img_gt1 = mod_img_ptr.add(2 * d * 2) as *const c_void;
                let img_sh2 = mod_img_ptr.add(3 * d * 2) as *const c_void;
                let img_sc2 = mod_img_ptr.add(4 * d * 2) as *const c_void;
                let img_gt2 = mod_img_ptr.add(5 * d * 2) as *const c_void;

                let txt_sh1 = mod_txt_ptr as *const c_void;
                let txt_sc1 = mod_txt_ptr.add(d * 2) as *const c_void;
                let txt_gt1 = mod_txt_ptr.add(2 * d * 2) as *const c_void;
                let txt_sh2 = mod_txt_ptr.add(3 * d * 2) as *const c_void;
                let txt_sc2 = mod_txt_ptr.add(4 * d * 2) as *const c_void;
                let txt_gt2 = mod_txt_ptr.add(5 * d * 2) as *const c_void;

                let qkv_s_stride = (3 * d) as i64;
                let joint_b_stride = (s_tot * d) as i64;
                let img_joint_byte_off = s_txt * d * 2;

                let txt_qkv_ptr = qkv_out_ptr;
                let img_qkv_ptr = qkv_out_ptr.add(b * s_txt * 3 * d * 2);

                // 4b. Image QKV + Text QKV -> single 4-warp fused dual-stream QK-RMSNorm + 2x2 RoPE + V joint pack!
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
                    QWEN_IMAGE_EPS,
                    b_stream,
                );
                exec_linear(
                    be,
                    &blk.img_qkv,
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
                        bh.img_qkv,
                        norm_buf_ptr,
                        img_qkv_ptr as *mut c_void,
                        hook_mid_ptr,
                        b,
                        s_img,
                        std::ptr::null(),
                        false,
                    )?;
                }

                // 4c. Text QKV -> fused dual-stream joint pack into `joint_{q,k,v}[:, 0..s_tot]`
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
                    QWEN_IMAGE_EPS,
                    b_stream,
                );
                exec_linear(
                    be,
                    &blk.txt_qkv,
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
                        bh.txt_qkv,
                        norm_buf_ptr,
                        txt_qkv_ptr as *mut c_void,
                        hook_mid_ptr,
                        b,
                        s_txt,
                        std::ptr::null(),
                        false,
                    )?;
                }
                let img_qkv_b_stride = (s_img * 3 * d) as i64;
                let txt_qkv_b_stride = (s_txt * 3 * d) as i64;
                dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(
                    txt_qkv_ptr as *const c_void,
                    txt_qkv_b_stride,
                    qkv_s_stride,
                    blk_u8.add(blk.norm_added_q_off) as *const c_void,
                    blk_u8.add(blk.norm_added_k_off) as *const c_void,
                    pe_txt_ptr,
                    img_qkv_ptr as *const c_void,
                    img_qkv_b_stride,
                    qkv_s_stride,
                    blk_u8.add(blk.norm_q_off) as *const c_void,
                    blk_u8.add(blk.norm_k_off) as *const c_void,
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
                    QWEN_IMAGE_EPS,
                    b_stream,
                );

                // 4d. Joint CuTe FlashAttention-2 (or FP8 + PV-Skip) `[B, S_txt + S_img, H, head_dim]`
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
                        attn_cat_ptr as *mut c_void,
                        (s_tot * d) as i64,
                        d as i64,
                        head_dim as i64,
                        norm_buf_ptr,
                        (b * s_tot + 128 * b) * d * 2 + b * s_tot * (d / 8) + b * d * 16 + 65536,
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
                    let _sink_hint = dinkster_kernels::AttentionSinkHintGuard::new(s_txt as u32);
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
                        attn_cat_ptr as *mut c_void,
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

                let (txt_attn_src, img_attn_src) = if b == 1 {
                    (
                        attn_cat_ptr as *const c_void,
                        attn_cat_ptr.add(img_joint_byte_off) as *const c_void,
                    )
                } else {
                    dk_copy_2d_strided_bf16(
                        attn_cat_ptr as *const c_void,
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
                        attn_cat_ptr.add(img_joint_byte_off) as *const c_void,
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

                // 4e. Output projections + gated residuals
                exec_linear(
                    be,
                    &blk.img_out,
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
                        bh.img_out,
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
                    &blk.txt_add_out,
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
                        bh.txt_add_out,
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

                // 4f. Image FeedForward (`GELU(approximate="tanh")` + `net.2`)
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
                    QWEN_IMAGE_EPS,
                    b_stream,
                );
                exec_linear(
                    be,
                    &blk.img_mlp_0,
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
                    qkv_out_ptr as *mut c_void,
                    &lscratch,
                )?;
                if let Some(rt) = hook_rt_ref {
                    rt.exec_site_idx_bf16(
                        bh.img_mlp_0,
                        norm_buf_ptr,
                        qkv_out_ptr as *mut c_void,
                        hook_mid_ptr,
                        b,
                        s_img,
                        std::ptr::null(),
                        false,
                    )?;
                }
                dk_flux_mlp_act_strided_bf16(
                    qkv_out_ptr as *const c_void,
                    blk.mlp_hidden_dim as i64,
                    mlp_act_ptr,
                    blk.mlp_hidden_dim as i64,
                    (b * s_img) as i64,
                    blk.mlp_hidden_dim as i32,
                    0, // GELU(approximate="tanh")
                    b_stream,
                );
                exec_linear(
                    be,
                    &blk.img_mlp_2,
                    blk_gpu_ptr,
                    mlp_act_ptr,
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
                        bh.img_mlp_2,
                        mlp_act_ptr,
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

                // 4g. Text FeedForward (`GELU(approximate="tanh")` + `net.2`)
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
                    QWEN_IMAGE_EPS,
                    b_stream,
                );
                exec_linear(
                    be,
                    &blk.txt_mlp_0,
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
                    qkv_out_ptr as *mut c_void,
                    &lscratch,
                )?;
                if let Some(rt) = hook_rt_ref {
                    rt.exec_site_idx_bf16(
                        bh.txt_mlp_0,
                        norm_buf_ptr,
                        qkv_out_ptr as *mut c_void,
                        hook_mid_ptr,
                        b,
                        s_txt,
                        std::ptr::null(),
                        false,
                    )?;
                }
                dk_flux_mlp_act_strided_bf16(
                    qkv_out_ptr as *const c_void,
                    blk.mlp_hidden_dim as i64,
                    mlp_act_ptr,
                    blk.mlp_hidden_dim as i64,
                    (b * s_txt) as i64,
                    blk.mlp_hidden_dim as i32,
                    0,
                    b_stream,
                );
                exec_linear(
                    be,
                    &blk.txt_mlp_2,
                    blk_gpu_ptr,
                    mlp_act_ptr,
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
                        bh.txt_mlp_2,
                        mlp_act_ptr,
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

                // 4h. Optional ControlNet / DiffSynth BlockWise / Fun ControlNet residual injection
                for &hk_ptr in bw_hooks_ref {
                    (&mut *hk_ptr).on_after_block(be, block_idx, img_buf, b, h_len, w_len, d)?;
                }
                if let Some(Some((res_addr, scale))) = ctrl_ref.get(block_idx) {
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
                if let Some(ops) = mod_ctrl_ref.get(block_idx) {
                    for op in ops {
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
                Ok(())
            })?;

        if !has_ctrl {
            self.warmed_sigs.insert(sig);
        }

        // 5. `norm_out`: `scale, shift = norm_out.linear(silu_temb).chunk(2, dim=1)` (`scale` FIRST, `shift` SECOND)
        exec_linear(
            &self.backend,
            &self.norm_out_linear,
            stem_base,
            silu_temb_ptr,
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
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.norm_out,
                silu_temb_ptr,
                mod_img_ptr as *mut c_void,
                hook_mid_ptr,
                b,
                1,
                std::ptr::null(),
                false,
            )?;
        }
        let final_scale_ptr = mod_img_ptr as *const c_void;
        let final_shift_ptr = mod_img_ptr.add(d * 2) as *const c_void;
        dk_layernorm_adaln_bf16(
            img_buf,
            std::ptr::null(),
            std::ptr::null(),
            final_shift_ptr,
            (2 * d) as i64,
            0,
            final_scale_ptr,
            (2 * d) as i64,
            0,
            std::ptr::null(),
            std::ptr::null(),
            1,
            norm_buf_ptr,
            b as i32,
            s_img as i32,
            d as i32,
            QWEN_IMAGE_EPS,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.proj_out,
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
        if let Some(ref rt) = self.hook_rt {
            rt.exec_site_idx_bf16(
                self.stem_hook_ids.proj_out,
                norm_buf_ptr,
                proj_out_ptr,
                hook_mid_ptr,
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
            (s_img * self.proj_out.out_features) as i64,
            out_dev,
            b as i32,
            self.out_channels as i32,
            1,
            h_orig as i32,
            w_orig as i32,
            1,
            p as i32,
            p as i32,
            0, // `(C, pH, pW)` order
            out_code,
            stream,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_host_f32(
        &mut self,
        x: &[f32],
        timesteps: &[f32],
        context: &[f32],
        s_txt: usize,
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>> {
        if self.parked {
            self.resume_on_gpu(512 << 20)?;
        }
        let expected_x = b * self.in_channels * h * w;
        if x.len() != expected_x {
            bail!("x len {} != expected {}", x.len(), expected_x);
        }
        let expected_ctx = b * s_txt * self.joint_attention_dim;
        if context.len() != expected_ctx {
            bail!("context len {} != expected {}", context.len(), expected_ctx);
        }
        let stream = self.backend.compute_stream();
        let x_bf16: Vec<bf16> = x.iter().map(|&v| bf16::from_f32(v)).collect();
        let ctx_bf16: Vec<bf16> = context.iter().map(|&v| bf16::from_f32(v)).collect();
        let x_vmm = VmmAllocation::alloc(&self.backend, (x_bf16.len() * 2).max(256))?;
        x_vmm.copy_from_host_async(0, bytemuck::cast_slice(&x_bf16), stream)?;
        let ctx_vmm = VmmAllocation::alloc(&self.backend, (ctx_bf16.len() * 2).max(256))?;
        ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;
        let out_elems = b * self.out_channels * h * w;
        let out_vmm = VmmAllocation::alloc(&self.backend, (out_elems * 4).max(256))?;
        unsafe {
            self.forward_device(
                x_vmm.as_ptr(),
                DType::BF16,
                timesteps,
                ctx_vmm.as_ptr(),
                s_txt,
                out_vmm.ptr_offset(0),
                DType::F32,
                b,
                h,
                w,
            )?;
        }
        let mut out = vec![0.0f32; out_elems];
        out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut(&mut out), stream)?;
        self.backend.sync_compute()?;
        Ok(out)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "qwen_image_dit",
            self.stem_head_vmm.len_bytes(),
            scratch_estimate_bytes,
            self.streamer.block_caps_bytes(),
        )
    }
}

impl ParkableStage for QwenImageEngine {
    fn stage_name(&self) -> &str {
        "qwen_image_dit"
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
        self.pe_key = (0, 0, 0, 0, 0, 0);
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
