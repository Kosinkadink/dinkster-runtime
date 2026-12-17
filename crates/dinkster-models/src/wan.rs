//! Unified Cross-Attention Video DiT Engine (`WanEngine`: `Wan 2.1` & `Wan 2.2` `1.3B` / `5B TI2V` / `14B` T2V & I2V)
//! Built on `BlockStreamer` (96 GiB full VMM residency + 24 GiB / 8 GiB async DMA streaming + per-block `CudaGraph`s),
//! ComfyUI's unified `[1, S, D/2, 2, 2]` 3D `EmbedND` (`[44, 42, 42]`, `theta = 10000`) RoPE + full-inner `RMSNorm(dim)`
//! (`dk_rms_rope_2x2_strided_bf16` with `norm_mode = 2`), fused sibling `self_attn.{q,k,v}` GEMM,
//! zero-copy strided `V` `CuTe FlashAttention-2`, fused `[1, 6, dim]` `self.modulation + e` AdaLN
//! (supporting both uniform `[B]` and `Wan 2.2 TI2V` per-token `[B, L]` timesteps), and hoisted static cross-attention `K/V`.

use crate::flux::{build_comfy_embed_nd_2x2_f32, build_flux_timestep_embedding_bf16};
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
use dinkster_hal::{ComputeBackend, CudaBackend, DType, VmmAllocation};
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
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, BlobSink,
    BlockStreamer, LinearEncoding, LinearScratch, LinearSpec, ResidentPtrs,
};
use dinkster_safetensors::SafetensorsFile;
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

pub struct WanEngine {
    backend: Arc<CudaBackend>,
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
    window_sub_vmm: Option<VmmAllocation>,
    window_sub_cap: usize,
    window_step_idx: usize,
    window_last_t: Option<f32>,

    // Cached 3D RoPE `[1, f_p * h_p * w_p, head_dim/2, 2, 2]` (growth-only capacity for stable CUgraph ptrs)
    pe_vmm: Option<VmmAllocation>,
    pe_cap_bytes: usize,
    pe_key: (usize, usize, usize, u32, u32),

    // Hoisted static `ctx_emb` (`text_embedding(context)`) + optional per-layer `(K_ctx, V_ctx)` when all resident!
    ctx_cache_vmm: Option<VmmAllocation>,
    ctx_cache_cap: usize,
    cached_ctx_fp: u64,
    cached_b_ctx: usize,
    cached_s_txt: usize,
    cached_s_clip: usize,
    hoisted_all_kv: bool,

    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    warmed_sigs: HashSet<u64>,
    pv_skip_eps: Option<f32>,
    pv_skip_counts_vmm: Option<VmmAllocation>,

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

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_wan_prefix(st)?;
        let cap = crate::stem_capacity(
            st,
            pfx,
            &[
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
            ],
        )?;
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
        let text_dim = text_emb_0.in_features;
        let is_i2v = img_emb.is_some();
        let patch_vol = patch_size.0 * patch_size.1 * patch_size.2;
        let out_dim = head_linear.out_features / patch_vol;

        let mut num_layers = 0usize;
        while st.contains(&format!("{pfx}blocks.{num_layers}.self_attn.o.weight")) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("Wan checkpoint contains 0 blocks");
        }
        let ffn_dim = st.linear_logical_shape(&format!("{pfx}blocks.0.ffn.0"))?.0;

        let mut vace_layers = 0usize;
        if vace_patch_embedding.is_some() {
            while st.contains(&format!("{pfx}vace_blocks.{vace_layers}.after_proj.weight")) {
                vace_layers += 1;
            }
        }
        let vace_step = if vace_layers > 0 {
            (num_layers / vace_layers).max(1)
        } else {
            usize::MAX
        };
        let vace_idx_for_layer = move |idx: usize| -> Option<usize> {
            if vace_layers > 0 && idx % vace_step == 0 && (idx / vace_step) < vace_layers {
                Some(idx / vace_step)
            } else {
                None
            }
        };

        let mut block_caps = Vec::with_capacity(num_layers);
        for idx in 0..num_layers {
            let bp = format!("{pfx}blocks.{idx}");
            let mut sum =
                estimate_packed_linear_bytes(st, &format!("{bp}.self_attn.q"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.self_attn.k"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.self_attn.v"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.self_attn.o"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.cross_attn.q"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.cross_attn.k"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.cross_attn.v"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.cross_attn.o"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.ffn.0"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.ffn.2"), DType::BF16)?;
            if st.contains(&format!("{bp}.cross_attn.k_img.weight")) {
                sum += estimate_packed_linear_bytes(
                    st,
                    &format!("{bp}.cross_attn.k_img"),
                    DType::BF16,
                )? + estimate_packed_linear_bytes(
                    st,
                    &format!("{bp}.cross_attn.v_img"),
                    DType::BF16,
                )?;
            }
            if let Some(vi) = vace_idx_for_layer(idx) {
                let vp = format!("{pfx}vace_blocks.{vi}");
                sum += estimate_packed_linear_bytes(st, &format!("{vp}.self_attn.q"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{vp}.self_attn.k"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{vp}.self_attn.v"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{vp}.self_attn.o"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{vp}.cross_attn.q"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{vp}.cross_attn.k"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{vp}.cross_attn.v"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{vp}.cross_attn.o"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{vp}.ffn.0"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{vp}.ffn.2"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{vp}.after_proj"), DType::BF16)?;
                if st.contains(&format!("{vp}.before_proj.weight")) {
                    sum += estimate_packed_linear_bytes(
                        st,
                        &format!("{vp}.before_proj"),
                        DType::BF16,
                    )?;
                }
            }
            block_caps.push(sum + (4 << 20));
        }
        let headroom = (1280 << 20).min(backend.vram_budget_bytes() / 3);

        let (blocks, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "wan.blocks",
            &block_caps,
            headroom,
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
            window_sub_vmm: None,
            window_sub_cap: 0,
            window_step_idx: 0,
            window_last_t: None,
            pe_vmm: None,
            pe_cap_bytes: 0,
            pe_key: (0, 0, 0, 0, 0),
            ctx_cache_vmm: None,
            ctx_cache_cap: 0,
            cached_ctx_fp: 0,
            cached_b_ctx: 0,
            cached_s_txt: 0,
            cached_s_clip: 0,
            hoisted_all_kv: false,
            scratch_vmm: None,
            scratch_cap: 0,
            warmed_sigs: HashSet::new(),
            pv_skip_eps: None,
            pv_skip_counts_vmm: None,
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

    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    pub fn dim(&self) -> usize {
        self.dim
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

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_head.mapped_vmm_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self.pe_vmm.as_ref().map(|v| v.mapped_bytes()).unwrap_or(0)
            + self
                .ctx_cache_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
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

    fn ensure_pe_table(
        &mut self,
        f_p: usize,
        h_p: usize,
        w_p: usize,
        y_patch_off: f32,
        x_patch_off: f32,
    ) -> Result<*const f32> {
        let full_key = (f_p, h_p, w_p, y_patch_off.to_bits(), x_patch_off.to_bits());
        if self.pe_key == full_key && self.pe_vmm.is_some() {
            return Ok(self.pe_vmm.as_ref().unwrap().as_ptr() as *const f32);
        }
        let d = self.head_dim;
        let axes_dim = [d - 4 * (d / 6), 2 * (d / 6), 2 * (d / 6)];
        let num_tok = f_p * h_p * w_p;
        let mut ids = Vec::with_capacity(num_tok * 3);
        for ft in 0..f_p {
            for hp in 0..h_p {
                for wp in 0..w_p {
                    ids.push(ft as f32);
                    ids.push(y_patch_off + (hp as f32));
                    ids.push(x_patch_off + (wp as f32));
                }
            }
        }
        let pe_f32 = build_comfy_embed_nd_2x2_f32(&ids, num_tok, &axes_dim, 10000.0);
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
        lscratch: &LinearScratch,
    ) -> Result<()> {
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let stem = self.stem_head.hold_all()?;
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
            && self.ctx_cache_vmm.is_some()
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
            && self.ctx_cache_vmm.is_some()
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
        if self.ctx_cache_cap < total_needed {
            if self.ctx_cache_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
            self.ctx_cache_vmm = None;
            self.ctx_cache_vmm = Some(VmmAllocation::alloc(&self.backend, total_needed)?);
            self.ctx_cache_cap = total_needed;
        }

        let c_base = self.ctx_cache_vmm.as_ref().unwrap().as_ptr() as *mut u8;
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
            self.resume_on_gpu(512 << 20)?;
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
                let sub_base = self.window_sub_vmm.as_ref().unwrap().as_ptr() as *mut u8;
                let (pt, ph, pw) = self.patch_size;
                let full_fp = f_orig.div_ceil(pt);
                // Pre-size `pe_vmm` to `max_tf` up front so variable-length causal windows (`6` -> `7`)
                // never reallocate `pe_vmm` mid-step!
                let _ = self.ensure_pe_table(
                    max_tf.div_ceil(pt),
                    max_th.div_ceil(ph),
                    max_tw.div_ceil(pw),
                    0.0,
                    0.0,
                )?;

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
            self.resume_on_gpu(512 << 20)?;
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
        )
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
        lscratch: &LinearScratch,
    ) -> Result<()> {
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
        if !ran_pv {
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
            b * s_vid,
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
                lscratch.act_buf,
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
                lscratch.act_buf,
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
                lscratch,
            )?;
            if let (Some(rt), Some(h)) = (hook_rt_ref, bh) {
                rt.exec_site_idx_bf16(
                    h.ffn_2,
                    lscratch.act_buf,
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
                b * s_vid,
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
    ) -> Result<()> {
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let stem = self.stem_head.hold_all()?;
        let (pt, ph, pw) = self.patch_size;
        let f_p = f_orig.div_ceil(pt);
        let h_p = h_orig.div_ceil(ph);
        let w_p = w_orig.div_ceil(pw);
        let s_vid = f_p * h_p * w_p;
        let d = self.dim;
        let rot_pairs = self.head_dim / 2;

        let pe_ptr = self.ensure_pe_table(f_p, h_p, w_p, y_patch_off, x_patch_off)?;
        let align = |v: usize| (v + 255) & !255;

        // `timesteps_host`: `[b]` (`mod_s = 1`), `[b * f_p]` (per-frame -> expand to `s_vid`), or `[b * s_vid]` (per-token)
        let (t_expanded, mod_s) = if timesteps_host.len() <= b {
            let mut tv = Vec::with_capacity(b);
            for bi in 0..b {
                tv.push(timesteps_host[bi.min(timesteps_host.len() - 1)]);
            }
            (tv, 1usize)
        } else if timesteps_host.len() == b * f_p && f_p != s_vid {
            let hw_p = h_p * w_p;
            let mut tv = Vec::with_capacity(b * s_vid);
            for bi in 0..b {
                for fi in 0..f_p {
                    let v = timesteps_host[bi * f_p + fi];
                    for _ in 0..hw_p {
                        tv.push(v);
                    }
                }
            }
            (tv, s_vid)
        } else if timesteps_host.len() == b * s_vid {
            (timesteps_host.to_vec(), s_vid)
        } else {
            bail!(
                "WanEngine: unexpected timesteps_host len {} for b={b}, f_p={f_p}, s_vid={s_vid}",
                timesteps_host.len()
            );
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
        let off_patch_in = cur;
        cur += align(b * s_vid * max_patch_in_feat * 2);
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

        let s_base = self.ensure_scratch(cur)?;
        let hook_mid_ptr = s_base.add(off_hook_mid) as *mut c_void;
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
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
        exec_linear(
            &self.backend,
            &self.patch_embedding,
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

        // 2a-ext. Optional `WanCamera` Plucker adapter, `Wan2.2-S2V` `trainable_cond_mask` + `cond_encoder` + `CausalAudioEncoder`, and `WanAnimate` `pose_patch_embedding` + `FaceEncoder`!
        if let (Some(ref cam), Some(ref cam_nhwc)) =
            (&self.camera_adapter, &self.active_camera_nhwc_bf16)
        {
            if cam_nhwc.len() == b * f_orig * h_orig * w_orig * 1536 {
                self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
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
                    &lscratch,
                )?;
            }
        }
        if let Some(ref s2v) = self.s2v_spec {
            if let (Some(ref ce), Some(ref cv_f32)) =
                (&s2v.cond_encoder, &self.active_s2v_control_video_f32)
            {
                if cv_f32.len() == b * 16 * f_orig * h_orig * w_orig {
                    self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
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
                self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                    off_s2v_local,
                    bytemuck::cast_slice(&loc_bf16),
                    stream,
                )?;
                self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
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
                    &lscratch,
                )?;
            }
        }
        if let Some(ref anim) = self.animate_spec {
            if let (Some(ref ppe), Some((ref pose_f32, f_pose))) =
                (&anim.pose_patch_embedding, &self.active_animate_pose_f32)
            {
                if pose_f32.len() == b * 16 * (*f_pose) * h_orig * w_orig {
                    self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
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
                        &lscratch,
                    )?;
                }
            }
            if let Some((ref face_f32, t_px, feat_dim)) = self.active_animate_face_f32 {
                let (pre_bf16, t3) =
                    encode_wan_animate_face_pre_proj_bf16(anim, face_f32, b, t_px, feat_dim)?;
                let zero_mot = vec![0u8; b * f_p * 5 * d * 2];
                self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                    off_s2v_local,
                    &zero_mot,
                    stream,
                )?;
                if !pre_bf16.is_empty() {
                    self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                        off_norm_buf,
                        bytemuck::cast_slice(&pre_bf16),
                        stream,
                    )?;
                    self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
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
                        &lscratch,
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
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_t_sin,
            bytemuck::cast_slice(&t_sin_bf16),
            stream,
        )?;
        let n_mod = b * mod_s;
        exec_linear(
            &self.backend,
            &self.time_emb_0,
            stem_base,
            s_base.add(off_t_sin) as *const c_void,
            n_mod,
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
            n_mod,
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
            n_mod,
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
        let graph_sig = if n_vace == 0 && !has_mod_ctrl && self.warmed_sigs.contains(&sig) {
            Some(sig)
        } else {
            None
        };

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
        let c_base = self.ctx_cache_vmm.as_ref().unwrap().as_ptr() as *const u8;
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
        let (pv_skip_cnt_ptr, pv_tot_cnt_ptr) = if let Some(ref v) = self.pv_skip_counts_vmm {
            (v.ptr_offset(0) as *mut u64, v.ptr_offset(8) as *mut u64)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };

        let e0_s_stride = if mod_s > 1 { (6 * d) as i64 } else { 0 };
        let e0_b_stride = (mod_s * 6 * d) as i64;

        self.streamer.run_all(graph_sig, |li, blk_gpu_ptr, be| {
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
                            &lscratch,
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
                            &lscratch,
                        )?;
                    }
                }
            }
            Ok(())
        })?;

        if n_vace == 0 && !has_mod_ctrl {
            self.warmed_sigs.insert(sig);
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

        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            attn_out_ptr,
            (s_vid * self.head_linear.out_features) as i64,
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
            stream,
        );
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
        let x_vmm = VmmAllocation::alloc(&self.backend, x_bcfhw.len() * 4)?;
        x_vmm.copy_from_host_async(0, bytemuck::cast_slice(x_bcfhw), stream)?;

        let ctx_bf16: Vec<bf16> = context_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let fp = crate::conditioning_key(&ctx_bf16);
        let ctx_vmm = VmmAllocation::alloc(&self.backend, ctx_bf16.len() * 2)?;
        ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;

        let out_elems = b * self.out_dim * f_orig * h_orig * w_orig;
        let out_vmm = VmmAllocation::alloc(&self.backend, out_elems * 4)?;

        unsafe {
            self.forward_device(
                x_vmm.as_ptr(),
                DType::F32,
                timesteps,
                ctx_vmm.as_ptr(),
                b_ctx,
                s_txt,
                fp,
                std::ptr::null(),
                0,
                out_vmm.ptr_offset(0),
                DType::F32,
                b,
                f_orig,
                h_orig,
                w_orig,
            )?;
        }

        let mut out = vec![0.0f32; out_elems];
        out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut(&mut out), stream)?;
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
        let x_vmm = VmmAllocation::alloc(&self.backend, x_bcfhw.len() * 4)?;
        x_vmm.copy_from_host_async(0, bytemuck::cast_slice(x_bcfhw), stream)?;

        let ctx_bf16: Vec<bf16> = context_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let fp = crate::conditioning_key(&ctx_bf16);
        let ctx_vmm = VmmAllocation::alloc(&self.backend, ctx_bf16.len() * 2)?;
        ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;

        let vace_vmm = VmmAllocation::alloc(&self.backend, (vace_context_f32.len() * 4).max(256))?;
        vace_vmm.copy_from_host_async(0, bytemuck::cast_slice(vace_context_f32), stream)?;

        let out_elems = b * self.out_dim * f_orig * h_orig * w_orig;
        let out_vmm = VmmAllocation::alloc(&self.backend, out_elems * 4)?;

        unsafe {
            self.forward_vace_device(
                x_vmm.as_ptr(),
                DType::F32,
                timesteps,
                ctx_vmm.as_ptr(),
                b_ctx,
                s_txt,
                fp,
                std::ptr::null(),
                0,
                vace_vmm.as_ptr(),
                DType::F32,
                vace_strengths,
                out_vmm.ptr_offset(0),
                DType::F32,
                b,
                f_orig,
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
        if let Some(v) = self.ctx_cache_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.ctx_cache_cap = 0;
        self.cached_ctx_fp = 0;
        self.hoisted_all_kv = false;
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
// Multi-GPU Wan Engine (`Guidance` Split-CFG & `Window` Scatter-Gather)
// ============================================================================

#[derive(Clone)]
pub struct WanConditioning {
    pub context_bf16: Arc<Vec<bf16>>,
    pub b_ctx: usize,
    pub s_txt: usize,
    pub ctx_fp: u64,
    pub clip_fea_bf16: Option<Arc<Vec<bf16>>>,
    pub s_clip: usize,
}

impl WanConditioning {
    pub fn from_f32(
        context_f32: &[f32],
        b_ctx: usize,
        s_txt: usize,
        clip_f32: Option<&[f32]>,
        s_clip: usize,
    ) -> Self {
        let ctx_bf16: Vec<bf16> = context_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let text_key = crate::conditioning_key(&ctx_bf16);
        let fp = match clip_f32 {
            Some(clip) => crate::conditioning_key(&[text_key, crate::conditioning_key(clip)]),
            None => text_key,
        };
        Self {
            context_bf16: Arc::new(ctx_bf16),
            b_ctx,
            s_txt,
            ctx_fp: fp,
            clip_fea_bf16: clip_f32
                .map(|cf| Arc::new(cf.iter().map(|&v| bf16::from_f32(v)).collect())),
            s_clip,
        }
    }
}

#[test]
fn wan_context_distinguishes_edits_to_text_and_image_embeddings() {
    let key =
        |text: &[f32], image: &[f32]| WanConditioning::from_f32(text, 1, 1, Some(image), 1).ctx_fp;
    let mut text = vec![0.0; 4096];
    let mut image = vec![0.0; 1280];
    let initial = key(&text, &image);
    text[103] = 1.0;
    let edited = key(&text, &image);
    assert_ne!(initial, edited);
    image[103] = 1.0;
    assert_ne!(edited, key(&text, &image));
}

struct WanRankWorker {
    backend: Arc<CudaBackend>,
    engine: WanEngine,
    io_vmm: Option<VmmAllocation>,
    io_cap: usize,
    load_s: f64,
}

impl dinkster_samplers::multigpu::MultiGpuRankEvaluator for WanRankWorker {
    type Cond = WanConditioning;

    fn num_resident_blocks(&self) -> usize {
        self.engine.num_resident_blocks()
    }

    fn load_seconds(&self) -> f64 {
        self.load_s
    }

    fn eval_rank_velocity(
        &mut self,
        primary_x: &[f32],
        _secondary_x: &[f32],
        sigma: f32,
        _step_idx: usize,
        cond: &WanConditioning,
        geo: dinkster_samplers::LatentGeometry,
        window: Option<&dinkster_nn::window_plan::JointWindow>,
        out_primary: &mut [f32],
        _out_secondary: &mut [f32],
    ) -> Result<()> {
        self.backend.bind_thread();
        let b = primary_x
            .len()
            .checked_div(self.engine.in_dim * geo.vid_f * geo.vid_h * geo.vid_w)
            .unwrap_or(1)
            .max(1);
        let (_, ph, pw) = self.engine.patch_size;
        let (y_off, x_off) = if let Some(jw) = window {
            (
                (jw.h_indices.first().copied().unwrap_or(0) / ph) as f32,
                (jw.w_indices.first().copied().unwrap_or(0) / pw) as f32,
            )
        } else {
            (0.0, 0.0)
        };

        let align = |v: usize| (v + 255) & !255;
        let off_x = 0usize;
        let off_ctx = align(primary_x.len() * 4);
        let off_clip = align(off_ctx + cond.context_bf16.len() * 2);
        let clip_bytes = cond
            .clip_fea_bf16
            .as_ref()
            .map(|c| c.len() * 2)
            .unwrap_or(0);
        let off_out = align(off_clip + clip_bytes + 256);
        let total = off_out + align(out_primary.len() * 4);
        let aligned_cap = (total + 4095) & !4095;
        if self.io_cap < aligned_cap || self.io_vmm.is_none() {
            if self.io_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.io_vmm = None;
            self.io_vmm = Some(VmmAllocation::alloc(&self.backend, aligned_cap)?);
            self.io_cap = aligned_cap;
        }

        let stream = self.backend.compute_stream();
        let vref = self.io_vmm.as_ref().unwrap();
        let base = vref.as_ptr() as *mut u8;
        vref.copy_from_host_async(off_x, bytemuck::cast_slice(primary_x), stream)?;
        vref.copy_from_host_async(off_ctx, bytemuck::cast_slice(&cond.context_bf16), stream)?;
        let clip_ptr = if let Some(ref cf) = cond.clip_fea_bf16 {
            vref.copy_from_host_async(off_clip, bytemuck::cast_slice(cf), stream)?;
            unsafe { base.add(off_clip) as *const c_void }
        } else {
            std::ptr::null()
        };

        // Upstream Wan `ModelSamplingDiscreteFlow` passes `timestep = sigma * 1000.0` or raw `sigma` (`[0, 1] -> * 1000.0` if <= 1.0? Note: Wan `time_embedding` sinusoidal in `WanEngine` takes ComfyUI `timestep` directly; callers pass `timestep` via `sigma`).
        unsafe {
            self.engine.forward_single_window_device(
                base.add(off_x) as *const c_void,
                DType::F32,
                &[sigma],
                base.add(off_ctx) as *const c_void,
                cond.b_ctx,
                cond.s_txt,
                cond.ctx_fp,
                clip_ptr,
                cond.s_clip,
                base.add(off_out) as *mut c_void,
                DType::F32,
                b,
                geo.vid_f,
                geo.vid_h,
                geo.vid_w,
                y_off,
                x_off,
            )?;
        }
        vref.copy_to_host_async(off_out, bytemuck::cast_slice_mut(out_primary), stream)?;
        self.backend.sync_compute()
    }
}

pub struct WanMultiGpuEngine {
    workgroup: dinkster_samplers::multigpu::PersistentDiffusionWorkgroup<WanRankWorker>,
    in_dim: usize,
    out_dim: usize,
    text_dim: usize,
}

impl WanMultiGpuEngine {
    pub fn load(
        num_gpus: usize,
        per_gpu_budget_bytes: usize,
        ckpt_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let avail = CudaBackend::device_count();
        if avail < num_gpus {
            bail!("WanMultiGpuEngine requested {num_gpus} GPUs, only {avail} visible");
        }
        let ckpt_buf = ckpt_path.as_ref().to_path_buf();
        let st_probe = SafetensorsFile::open(&ckpt_buf)?;
        let pfx = detect_wan_prefix(&st_probe)?;
        let pe_meta = st_probe.meta(&format!("{pfx}patch_embedding.weight"))?;
        let in_dim = pe_meta.shape[1];
        let pt = pe_meta.shape[2];
        let ph = pe_meta.shape[3];
        let pw = pe_meta.shape[4];
        let head_meta = st_probe.meta(&format!("{pfx}head.head.weight"))?;
        let out_dim = head_meta.shape[0] / (pt * ph * pw);
        let text_dim = st_probe
            .meta(&format!("{pfx}text_embedding.0.weight"))?
            .shape[1];
        drop(st_probe);

        let workgroup = dinkster_samplers::multigpu::PersistentDiffusionWorkgroup::spawn(
            num_gpus,
            move |rank| {
                let t0 = std::time::Instant::now();
                let be = CudaBackend::new_on_device(rank, per_gpu_budget_bytes)?;
                be.bind_thread();
                let eng = WanEngine::load(&be, &ckpt_buf)?;
                Ok(WanRankWorker {
                    backend: be,
                    engine: eng,
                    io_vmm: None,
                    io_cap: 0,
                    load_s: t0.elapsed().as_secs_f64(),
                })
            },
        )?;

        Ok(Self {
            workgroup,
            in_dim,
            out_dim,
            text_dim,
        })
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.workgroup.world_size()
    }

    #[inline]
    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    #[inline]
    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    #[inline]
    pub fn text_dim(&self) -> usize {
        self.text_dim
    }

    #[inline]
    pub fn load_seconds(&self) -> f64 {
        self.workgroup.max_load_seconds()
    }

    #[inline]
    pub fn num_resident_blocks_min(&self) -> usize {
        self.workgroup.num_resident_blocks_min()
    }

    /// Evaluates one full denoising step across `P` GPUs in `Guidance` (split-CFG), `Window`
    /// (context-window scatter + slot-0 failure-checked packed gather), or `Auto`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_step_f32(
        &self,
        mode: dinkster_samplers::multigpu::MultiGpuDiffusionMode,
        x_bcfhw: &[f32],
        timestep: f32,
        step_idx: usize,
        pos_cond: &WanConditioning,
        neg_cond: Option<&WanConditioning>,
        cfg_scale: f32,
        window_layers: &[WindowPlanLayer],
        b: usize,
        f_orig: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<Vec<f32>> {
        use dinkster_samplers::multigpu::MultiGpuDiffusionMode;
        let out_shape = Canonical5DShape::bcthw(b, self.out_dim, f_orig, h_orig, w_orig);
        let geo = dinkster_samplers::LatentGeometry {
            primary_channels: self.out_dim,
            vid_f: f_orig,
            vid_h: h_orig,
            vid_w: w_orig,
            secondary_channels: 0,
            secondary_spatial_per_t: 0,
            aud_t: 0,
        };
        let plan_opt = if !window_layers.is_empty() {
            let pl = CompositeWindowPlan::compile(
                FamilyMediaDescriptor::wan_video_dit(),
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
                } else {
                    MultiGpuDiffusionMode::Guidance
                }
            }
            m => m,
        };

        match eff_mode {
            MultiGpuDiffusionMode::Window => {
                let plan = plan_opt.ok_or_else(|| {
                    anyhow::anyhow!("WanMultiGpuEngine Window mode requires active window_layers")
                })?;
                let (vp, _) = self.workgroup.eval_step_window_parallel(
                    &plan,
                    cfg_scale,
                    pos_cond,
                    neg_cond,
                    x_bcfhw,
                    &[],
                    timestep,
                    step_idx,
                    geo,
                )?;
                Ok(vp)
            }
            _ => {
                if let Some(nc) = neg_cond {
                    if (cfg_scale - 1.0).abs() > 1e-6 && self.world_size() >= 2 {
                        let (vp, _) = self.workgroup.eval_step_guidance(
                            cfg_scale,
                            pos_cond,
                            nc,
                            x_bcfhw,
                            &[],
                            timestep,
                            step_idx,
                            geo,
                        )?;
                        return Ok(vp);
                    }
                }
                bail!("WanMultiGpuEngine Guidance mode requires >= 2 GPUs and neg_cond with cfg_scale != 1.0")
            }
        }
    }
}
