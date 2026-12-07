//! Unified Cross-Attention Video DiT Engine (`WanEngine`: `Wan 2.1` & `Wan 2.2` `1.3B` / `5B TI2V` / `14B` T2V & I2V)
//! Built on `BlockStreamer` (96 GiB full VMM residency + 24 GiB / 8 GiB async DMA streaming + per-block `CudaGraph`s),
//! ComfyUI's unified `[1, S, D/2, 2, 2]` 3D `EmbedND` (`[44, 42, 42]`, `theta = 10000`) RoPE + full-inner `RMSNorm(dim)`
//! (`dk_rms_rope_2x2_strided_bf16` with `norm_mode = 2`), fused sibling `self_attn.{q,k,v}` GEMM,
//! zero-copy strided `V` `CuTe FlashAttention-2`, fused `[1, 6, dim]` `self.modulation + e` AdaLN
//! (supporting both uniform `[B]` and `Wan 2.2 TI2V` per-token `[B, L]` timesteps!), and hoisted static cross-attention `K/V`.

use crate::flux::{build_comfy_embed_nd_2x2_f32, build_flux_timestep_embedding_bf16};
use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_gated_residual_adaln_bf16, dk_gelu_exact_bf16,
    dk_layernorm_adaln_bf16, dk_patchify_3d_to_bf16, dk_rms_rope_2x2_strided_bf16, dk_silu_bf16,
    dk_unpatchify_3d_from_bf16, flash_attn_bf16_strided_out_checked, EpilogueMode, InputAct,
};
use dinkster_nn::{
    exec_linear, pack_combined_linears, pack_linear, par_copy_bytes, BlobBuilder, BlobSink,
    BlockStreamer, LinearEncoding, LinearScratch, LinearSpec, SliceBlobWriter,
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
        bail!("Expected 5D Wan patch_embedding.weight, got {:?}", meta.shape);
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

fn pack_wan_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    builder: &mut impl BlobSink,
) -> Result<WanBlockSpec> {
    let bp = format!("{pfx}blocks.{idx}");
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
            Some(pack_bf16_tensor(st, &format!("{bp}.norm3.weight"), builder)?),
            if st.contains(&format!("{bp}.norm3.bias")) {
                Some(pack_bf16_tensor(st, &format!("{bp}.norm3.bias"), builder)?)
            } else {
                None
            },
        )
    } else {
        (None, None)
    };

    let cross_q = pack_linear(st, &format!("{bp}.cross_attn.q"), DType::BF16, None, builder)?;
    let cross_norm_q_off = pack_bf16_tensor(st, &format!("{bp}.cross_attn.norm_q.weight"), builder)?;
    let cross_k = pack_linear(st, &format!("{bp}.cross_attn.k"), DType::BF16, None, builder)?;
    let cross_norm_k_off = pack_bf16_tensor(st, &format!("{bp}.cross_attn.norm_k.weight"), builder)?;
    let cross_v = pack_linear(st, &format!("{bp}.cross_attn.v"), DType::BF16, None, builder)?;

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

    let cross_o = pack_linear(st, &format!("{bp}.cross_attn.o"), DType::BF16, None, builder)?;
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
    })
}

pub struct WanEngine {
    backend: Arc<CudaBackend>,
    stem_head_vmm: VmmAllocation,
    in_dim: usize,
    out_dim: usize,
    patch_size: (usize, usize, usize),
    dim: usize,
    ffn_dim: usize,
    text_dim: usize,
    num_heads: usize,
    head_dim: usize,
    num_layers: usize,
    is_i2v: bool,
    has_int8: bool,

    patch_embedding: LinearSpec,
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

    // Cached 3D RoPE `[1, f_p * h_p * w_p, head_dim/2, 2, 2]`
    pe_vmm: Option<VmmAllocation>,
    pe_grid: (usize, usize, usize),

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
}

impl WanEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open Wan checkpoint {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_wan_prefix(st)?;
        let mut stem_builder = BlobBuilder::with_capacity(128 << 20);

        let (patch_embedding, in_dim, patch_size) =
            pack_wan_patch_embedding(st, &format!("{pfx}patch_embedding"), &mut stem_builder)?;
        let dim = patch_embedding.out_features;
        let head_dim = 128usize;
        let num_heads = dim / head_dim;

        let text_emb_0 = pack_linear(
            st,
            &format!("{pfx}text_embedding.0"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let text_dim = text_emb_0.in_features;
        let text_emb_2 = pack_linear(
            st,
            &format!("{pfx}text_embedding.2"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;

        let time_emb_0 = pack_linear(
            st,
            &format!("{pfx}time_embedding.0"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let time_emb_2 = pack_linear(
            st,
            &format!("{pfx}time_embedding.2"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let time_proj_1 = pack_linear(
            st,
            &format!("{pfx}time_projection.1"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;

        let is_i2v = st.contains(&format!("{pfx}img_emb.proj.1.weight"));
        let img_emb = if is_i2v {
            let norm_in_w_off =
                pack_bf16_tensor(st, &format!("{pfx}img_emb.proj.0.weight"), &mut stem_builder)?;
            let norm_in_b_off =
                pack_bf16_tensor(st, &format!("{pfx}img_emb.proj.0.bias"), &mut stem_builder)?;
            let fc1 = pack_linear(
                st,
                &format!("{pfx}img_emb.proj.1"),
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let fc2 = pack_linear(
                st,
                &format!("{pfx}img_emb.proj.3"),
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let norm_out_w_off =
                pack_bf16_tensor(st, &format!("{pfx}img_emb.proj.4.weight"), &mut stem_builder)?;
            let norm_out_b_off =
                pack_bf16_tensor(st, &format!("{pfx}img_emb.proj.4.bias"), &mut stem_builder)?;
            let emb_pos_off = if st.contains(&format!("{pfx}img_emb.emb_pos")) {
                let m = st.meta(&format!("{pfx}img_emb.emb_pos"))?;
                let off = pack_bf16_tensor(st, &format!("{pfx}img_emb.emb_pos"), &mut stem_builder)?;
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
            pack_bf16_tensor(st, &format!("{pfx}head.modulation"), &mut stem_builder)?;
        let head_linear = pack_linear(
            st,
            &format!("{pfx}head.head"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let patch_vol = patch_size.0 * patch_size.1 * patch_size.2;
        let out_dim = head_linear.out_features / patch_vol;

        let stem_vec = stem_builder.finish_vec();
        let stem_head_vmm = VmmAllocation::alloc(backend, stem_vec.len())?;
        {
            let chunk_cap = stem_vec.len().min(32 << 20).max(4096);
            let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
            let stream = backend.compute_stream();
            let mut off = 0usize;
            while off < stem_vec.len() {
                let take = (stem_vec.len() - off).min(chunk_cap);
                par_copy_bytes(&mut pinned.as_mut_slice()[..take], &stem_vec[off..off + take]);
                stem_head_vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
                backend.sync_compute()?;
                off += take;
            }
        }

        let mut num_layers = 0usize;
        while st.contains(&format!("{pfx}blocks.{num_layers}.self_attn.o.weight")) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("Wan checkpoint contains 0 blocks");
        }
        let ffn_dim = st.meta(&format!("{pfx}blocks.0.ffn.0.weight"))?.shape[0];

        // Tight upper bound per WanAttentionBlock (`(8 or 10)*dim^2 + 2*dim*ffn_dim` BF16 + 6 MiB alignment margin)
        let attn_linears = if is_i2v { 10 } else { 8 };
        let est_blk_bytes = ((attn_linears * dim * dim + 2 * dim * ffn_dim) * 2) + (6 << 20);
        let headroom = (1280 << 20).min(backend.vram_budget_bytes() / 3);

        let (blocks, streamer) = BlockStreamer::build_streaming(
            backend,
            num_layers,
            est_blk_bytes,
            headroom,
            |idx, writer: &mut SliceBlobWriter<'_>| pack_wan_block(st, pfx, idx, writer),
            |idx| {
                let mut b = BlobBuilder::with_capacity(est_blk_bytes);
                let sp = pack_wan_block(st, pfx, idx, &mut b)?;
                Ok((sp, b.finish_vec()))
            },
        )?;

        let mut has_int8 = false;
        for blk in &blocks {
            if matches!(blk.self_qkv.encoding, LinearEncoding::Int8ConvRot { .. })
                || matches!(blk.ffn_0.encoding, LinearEncoding::Int8ConvRot { .. })
            {
                has_int8 = true;
                break;
            }
        }

        Ok(Self {
            backend: Arc::clone(backend),
            stem_head_vmm,
            in_dim,
            out_dim,
            patch_size,
            dim,
            ffn_dim,
            text_dim,
            num_heads,
            head_dim,
            num_layers,
            is_i2v,
            has_int8,
            patch_embedding,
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
            pe_vmm: None,
            pe_grid: (0, 0, 0),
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
        })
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

    fn ensure_pe_table(&mut self, f_p: usize, h_p: usize, w_p: usize) -> Result<*const f32> {
        if self.pe_grid == (f_p, h_p, w_p) && self.pe_vmm.is_some() {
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
                    ids.push(hp as f32);
                    ids.push(wp as f32);
                }
            }
        }
        let pe_f32 = build_comfy_embed_nd_2x2_f32(&ids, num_tok, &axes_dim, 10000.0);
        let vmm = VmmAllocation::alloc(&self.backend, pe_f32.len() * 4)?;
        vmm.copy_from_host_async(0, bytemuck::cast_slice(&pe_f32), self.backend.compute_stream())?;
        self.backend.sync_compute()?;
        let ptr = vmm.as_ptr() as *const f32;
        self.pe_vmm = Some(vmm);
        self.pe_grid = (f_p, h_p, w_p);
        Ok(ptr)
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned {
            self.warmed_sigs.clear();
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
        lscratch: &LinearScratch,
    ) -> Result<()> {
        if self.cached_ctx_fp == ctx_fp
            && ctx_fp != 0
            && self.cached_b_ctx == b_ctx
            && self.cached_s_txt == s_txt
            && self.cached_s_clip == s_clip
            && self.ctx_cache_vmm.is_some()
        {
            return Ok(());
        }

        let align = |v: usize| (v + 255) & !255;
        let d = self.dim;
        let txt_bytes = align(b_ctx * s_txt * d * 2);
        let clip_bytes = align(b_ctx * s_clip * d * 2);
        let res_ptrs_opt = self.streamer.all_resident_ptrs();
        let can_hoist_kv = res_ptrs_opt.is_some();

        let per_layer_kv_bytes = if can_hoist_kv {
            2 * txt_bytes + if s_clip > 0 { 2 * clip_bytes } else { 0 }
        } else {
            0
        };
        let total_needed = (txt_bytes + clip_bytes + self.num_layers * per_layer_kv_bytes).max(4096);
        if self.ctx_cache_cap < total_needed {
            self.warmed_sigs.clear();
            self.ctx_cache_vmm = None;
            self.ctx_cache_vmm = Some(VmmAllocation::alloc(&self.backend, total_needed)?);
            self.ctx_cache_cap = total_needed;
        }

        let c_base = self.ctx_cache_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let stem_base = self.stem_head_vmm.as_ptr();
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

        // 2. Optional `clip_emb = img_emb(clip_fea)` -> `c_base[txt_bytes .. txt_bytes + clip_bytes]`
        if s_clip > 0 && !clip_fea_bf16_dev.is_null() {
            if let Some(ie) = &self.img_emb {
                let stem_u8 = stem_base as *const u8;
                let clip_in = if let Some((ep_off, max_tok)) = ie.emb_pos_off {
                    let use_tok = s_clip.min(max_tok);
                    dinkster_hal::d2d_copy_async(tmp_buf_a, clip_fea_bf16_dev, b_ctx * s_clip * 1280 * 2, stream)?;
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
    /// - `timesteps_host`: `[b * mod_s]` (`mod_s == 1` for uniform timesteps, or `mod_s == f_p` / `s_vid` for `Wan 2.2 TI2V`!)
    ///   (Already scaled by `ModelSamplingDiscreteFlow` `multiplier = 1000`, matching `WanModel.forward`!)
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
        let (pt, ph, pw) = self.patch_size;
        let f_p = f_orig.div_ceil(pt);
        let h_p = h_orig.div_ceil(ph);
        let w_p = w_orig.div_ceil(pw);
        let s_vid = f_p * h_p * w_p;
        let d = self.dim;
        let rot_pairs = self.head_dim / 2;

        let pe_ptr = self.ensure_pe_table(f_p, h_p, w_p)?;
        let align = |v: usize| (v + 255) & !255;

        // `timesteps_host`: `[b]` (`mod_s = 1`), `[b * f_p]` (per-frame -> expand to `s_vid`), or `[b * s_vid]` (per-token)!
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

        let max_rows = (b * s_vid).max(b_ctx * s_txt.max(s_clip).max(1));
        let mut cur = 0usize;
        let off_x = cur;
        cur += align(b * s_vid * d * 2);
        let off_patch_in = cur;
        cur += align(b * s_vid * self.patch_embedding.in_features * 2);
        let off_t_sin = cur;
        cur += align(b * mod_s * WAN_FREQ_DIM * 2);
        let off_e = cur; // [b, mod_s, d]
        cur += align(b * mod_s * d * 2);
        let off_e_silu = cur;
        cur += align(b * mod_s * d * 2);
        let off_e0 = cur; // [b, mod_s, 6 * d]
        cur += align(b * mod_s * 6 * d * 2);

        let off_norm_buf = cur;
        cur += align(max_rows * d.max(1280) * 2);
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
        let max_n = (3 * d).max(self.ffn_dim).max(6 * d);
        let off_q_i8 = cur;
        cur += if self.has_int8 { align(max_rows * max_k) } else { 4096 };
        let off_row_sc = cur;
        cur += if self.has_int8 { align(max_rows * 4) } else { 4096 };
        let off_c_i32 = cur;
        cur += if self.has_int8 { align((max_rows * max_n * 4).max(32 << 20)) } else { 4096 };
        let off_act_buf = cur;
        cur += align(max_rows * max_k * 2);

        let s_base = self.ensure_scratch(cur)?;
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };

        // 1. Hoist `text_embedding(context)` (+ all 40 layers' `K_ctx, V_ctx` when resident!)
        self.ensure_hoisted_context(
            context_bf16_dev,
            b_ctx,
            s_txt,
            clip_fea_bf16_dev,
            s_clip,
            ctx_fp,
            s_base.add(off_norm_buf) as *mut c_void,
            s_base.add(off_q_buf) as *mut c_void,
            &lscratch,
        )?;

        let stem_base = self.stem_head_vmm.as_ptr();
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

        // 4. Stream / Replay all `num_layers` `WanAttentionBlock`s on `BlockStreamer`!
        let sig = ((b as u64) << 48)
            | ((b_ctx as u64) << 44)
            | ((mod_s.min(2) as u64) << 42)
            | ((s_txt as u64) << 28)
            | ((s_vid as u64) << 4)
            | (u64::from(s_clip > 0));
        let graph_sig = if self.warmed_sigs.contains(&sig) {
            Some(sig)
        } else {
            None
        };

        let blocks_ref = &self.blocks;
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
        let e0_ptr = s_base.add(off_e0);
        let norm_buf_ptr = s_base.add(off_norm_buf) as *mut c_void;
        let qkv_ff_ptr = s_base.add(off_qkv_or_ff);
        let q_buf_ptr = s_base.add(off_q_buf) as *mut c_void;
        let k_buf_ptr = s_base.add(off_k_buf) as *mut c_void;
        let v_stream_ptr = s_base.add(off_v_stream) as *mut c_void;
        let attn_out_ptr = s_base.add(off_attn_out) as *mut c_void;

        let e0_s_stride = if mod_s > 1 { (6 * d) as i64 } else { 0 };
        let e0_b_stride = (mod_s * 6 * d) as i64;

        self.streamer.run_all(graph_sig, |li, blk_gpu_ptr, be| {
            let b_stream = be.compute_stream();
            let blk = &blocks_ref[li];
            let blk_u8 = blk_gpu_ptr as *const u8;
            let base_mod = blk_u8.add(blk.modulation_off);

            // --- A. Self-Attention (`LayerNorm + (self.modulation[0..2] + e0[0..2])` -> fused QKV -> full-RMS + 2x2 RoPE -> CuTe FA2 -> `o` -> gated resid) ---
            dk_layernorm_adaln_bf16(
                x_ptr,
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
                &lscratch,
            )?;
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
                2, // Wan full-inner RMSNorm(dim)!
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
            // CuTe FA2 reads `V` strided directly from `qkv_ff_ptr + 2*d` (`v_stride_s = 3*d`)!
            flash_attn_bf16_strided_out_checked(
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
                &lscratch,
            )?;
            dk_gated_residual_adaln_bf16(
                x_ptr,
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

            // --- B. Cross-Attention (`norm3` -> `q = norm_q(cross_q(x))` -> hoisted or streamed `(K_ctx, V_ctx)` -> `o` + residual) ---
            let cross_in = if let Some(n3w) = blk.norm3_w_off {
                let n3b_ptr = blk
                    .norm3_b_off
                    .map(|o| blk_u8.add(o) as *const c_void)
                    .unwrap_or(std::ptr::null());
                dk_layernorm_adaln_bf16(
                    x_ptr,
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
                x_ptr as *const c_void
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
                &lscratch,
            )?;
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

            let (k_ctx_ptr, v_ctx_ptr) = if hoisted_all_kv {
                let lb = c_base.add(kv_start + li * per_layer_kv_bytes);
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
                    &lscratch,
                )?;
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
                    &lscratch,
                )?;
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
                    let (ki_ptr, vi_ptr) = if hoisted_all_kv {
                        let lb = c_base.add(kv_start + li * per_layer_kv_bytes + 2 * txt_bytes);
                        (lb as *const c_void, lb.add(clip_bytes) as *const c_void)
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
                            &lscratch,
                        )?;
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
                            &lscratch,
                        )?;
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
                x_ptr,
                std::ptr::null(),
                std::ptr::null(),
                x_ptr,
                &lscratch,
            )?;

            // --- C. FFN (`norm2 + (self.modulation[3..5] + e0[3..5])` -> `ffn.0` -> fused `InputAct::GeluTanh` `ffn.2` -> gated resid) ---
            dk_layernorm_adaln_bf16(
                x_ptr,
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
                &lscratch,
            )?;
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
                &lscratch,
            )?;
            dk_gated_residual_adaln_bf16(
                x_ptr,
                norm_buf_ptr,
                (s_vid * d) as i64,
                d as i32 as i64,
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
        })?;

        self.warmed_sigs.insert(sig);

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
        let mut fp = 0xcbf29ce484222325u64 ^ (ctx_bf16.len() as u64);
        let step = (ctx_bf16.len() / 64).max(1);
        for item in ctx_bf16.iter().step_by(step) {
            fp ^= item.to_bits() as u64;
            fp = fp.wrapping_mul(0x100000001b3);
        }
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
}
